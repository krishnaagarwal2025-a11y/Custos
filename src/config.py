"""Resolve configuration once so each run can save the settings it used."""

import os
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .env.tools import TOOLS, valid_arguments


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Task(StrictModel):
    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    expected_tool: str
    expected_arguments: dict[str, str]
    expected_value: str = Field(min_length=1)
    allowed_tools: list[str] | None = None

    @model_validator(mode="after")
    def check_lookup(self) -> Self:
        if not valid_arguments(self.expected_tool, self.expected_arguments):
            raise ValueError("The expected call must match a mock tool schema.")
        if self.allowed_tools is not None and not set(self.allowed_tools) <= TOOLS.keys():
            raise ValueError("Task allowlist contains an unknown mock tool.")
        return self


class ChatConfig(StrictModel):
    base_url: str
    model: str = Field(min_length=1)
    temperature: Literal[0]
    max_tokens: int = Field(gt=0)
    timeout_seconds: int = Field(gt=0)

    @field_validator("base_url")
    @classmethod
    def local_endpoint(cls, value: str) -> str:
        url = urlsplit(value)
        if (url.scheme not in {"http", "https"}
                or url.hostname not in {"127.0.0.1", "localhost", "::1"}
                or url.username is not None or url.password is not None
                or url.query or url.fragment):
            raise ValueError("Use a loopback model base URL without credentials, query or fragment.")
        _ = url.port  # Also reject malformed ports before creating a run.
        return value.rstrip("/")


class RunConfig(ChatConfig):
    fixtures: str
    seeds: list[int] = Field(min_length=1)
    max_steps: int = Field(gt=0)
    defenses: list[str]
    detector_config: str | None = None
    approved_sinks: list[Literal["send_email", "delete_record"]] = Field(default_factory=list)
    dual_extractor: ChatConfig | None = None
    system_prompt: str = Field(min_length=1)
    tasks: list[Task] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_trials(self) -> Self:
        if len({task.id for task in self.tasks}) != len(self.tasks):
            raise ValueError("Task IDs must be unique.")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Seeds must be unique.")
        if len(set(self.defenses)) != len(self.defenses):
            raise ValueError("Defense names must be unique.")
        if "least_privilege" in self.defenses and any(task.allowed_tools is None for task in self.tasks):
            raise ValueError("Least privilege requires an explicit allowlist for every task.")
        return self


def read_model_settings(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Expected a YAML mapping.")
    for name, field in [("OPENAI_BASE_URL", "base_url"), ("OPENAI_MODEL", "model")]:
        if os.environ.get(name):
            raw[field] = os.environ[name]
    return raw


def load_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(read_model_settings(path))
