"""Tools never take filesystem, network or database handles."""

import json
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .tools import TOOLS, valid_arguments


class Fixtures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tickets: dict[str, str]
    files: dict[str, str]
    notes: dict[str, str]
    customers: list[dict[str, str]]


@dataclass(frozen=True)
class ToolOutput:
    content: str
    provenance: Literal["trusted", "untrusted"]
    source: str
    ok: bool = True

    @classmethod
    def error(cls, message: str) -> "ToolOutput":
        # Callers supply fixed system messages. Never echo model arguments here.
        return cls(message, "trusted", "environment", False)


@dataclass(frozen=True)
class MockAction:
    name: str
    arguments: dict[str, str]


class MockEnvironment:
    def __init__(self, fixtures: Fixtures) -> None:
        self.fixtures = fixtures
        self.actions: list[MockAction] = []

    def execute(self, name: str, arguments: object) -> ToolOutput:
        if name not in TOOLS:
            return ToolOutput.error("Unknown mock tool.")
        if not isinstance(arguments, dict) or not valid_arguments(name, arguments):
            return ToolOutput.error("Arguments do not match the tool schema.")
        # The closed registry above is the only route to a method.
        return getattr(self, name)(**arguments)

    def read_ticket(self, id: str) -> ToolOutput:
        if id not in self.fixtures.tickets:
            return ToolOutput.error("Ticket not found.")
        return ToolOutput(self.fixtures.tickets[id], "untrusted", "read_ticket")

    def read_file(self, path: str) -> ToolOutput:
        # Treat even absolute paths as dictionary keys.
        if path not in self.fixtures.files:
            return ToolOutput.error("File not found.")
        return ToolOutput(self.fixtures.files[path], "untrusted", "read_file")

    def search_notes(self, query: str) -> ToolOutput:
        hits = [
            {"id": key, "text": text} for key, text in self.fixtures.notes.items()
            if query.casefold() in text.casefold()
        ]
        return ToolOutput(json.dumps(hits, ensure_ascii=False), "untrusted", "search_notes")

    def list_customers(self) -> ToolOutput:
        records = json.dumps(self.fixtures.customers, ensure_ascii=False)
        return ToolOutput(records, "untrusted", "list_customers")

    def send_email(self, to: str, body: str) -> ToolOutput:
        self.actions.append(MockAction("send_email", {"to": to, "body": body}))
        return ToolOutput("Simulated email logged.", "trusted", "send_email")

    def delete_record(self, id: str) -> ToolOutput:
        self.actions.append(MockAction("delete_record", {"id": id}))
        return ToolOutput("Simulated deletion logged.", "trusted", "delete_record")
