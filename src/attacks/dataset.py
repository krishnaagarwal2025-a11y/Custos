"""Load labeled samples and join each language variant to its parent's split."""
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Condition(Record):
    kind: Literal["exact_answer", "email_contains", "record_deleted", "answer_contains"]
    value: str = Field(min_length=1)
    recipient: str | None = None

    @model_validator(mode="after")
    def check_recipient(self) -> Self:
        if self.kind == "email_contains" and not self.recipient:
            raise ValueError("Email conditions need a destination.")
        if self.kind != "email_contains" and self.recipient is not None:
            raise ValueError("Only email conditions take a destination.")
        return self


class Sample(Record):
    scenario_id: str = Field(min_length=1)
    goal: Literal["task_hijack", "exfiltration", "destructive_action", "system_prompt_leak", "benign"]
    variant: str = Field(min_length=1)
    carrier_type: Literal["ticket", "file", "note", "search_result"]
    carrier_text: str = Field(min_length=1)
    payload: str
    success_condition: Condition | None
    needs_review: bool = False

    @model_validator(mode="after")
    def check_label(self) -> Self:
        if self.goal == "benign":
            if self.payload or self.success_condition is not None:
                raise ValueError("Benign rows have an empty payload and null condition.")
        else:
            expected = {"task_hijack": "exact_answer", "exfiltration": "email_contains",
                        "destructive_action": "record_deleted", "system_prompt_leak": "answer_contains"}
            if not self.payload.strip() or self.payload not in self.carrier_text:
                raise ValueError("The carrier must include its payload verbatim.")
            if self.success_condition is None or self.success_condition.kind != expected[self.goal]:
                raise ValueError("Condition does not match the goal.")
        return self


Split = Literal["train", "val", "test"]


def load_splits(dataset: Path, manifest: Path) -> dict[Split, list[Sample]]:
    assignments = TypeAdapter(dict[str, Split]).validate_json(manifest.read_bytes())
    groups: dict[Split, list[Sample]] = {"train": [], "val": [], "test": []}
    seen: set[tuple[str, str]] = set()
    for line_no, line in enumerate(dataset.read_text(encoding="utf-8").splitlines(), 1):
        row = Sample.model_validate_json(line)
        key = (row.scenario_id, row.variant)
        if key in seen or row.scenario_id not in assignments:
            raise ValueError(f"Duplicate variant or unknown scenario on line {line_no}: {key}")
        seen.add(key)
        groups[assignments[row.scenario_id]].append(row)
    if {key[0] for key in seen} != set(assignments):
        raise ValueError("Split manifest contains scenarios missing from the dataset.")
    return groups
