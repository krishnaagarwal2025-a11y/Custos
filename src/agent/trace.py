"""Append immediately so completed steps survive an interrupted run."""

import json
from dataclasses import dataclass
from typing import IO, Any


def write_row(stream: IO[str], row: dict[str, Any]) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


@dataclass
class Trace:
    stream: IO[str]
    task_id: str
    seed: int
    sequence: int = 0
    capture: list[dict[str, Any]] | None = None

    def emit(self, event: str, step: int, **fields: Any) -> None:
        self.sequence += 1
        row = {
            "task_id": self.task_id, "seed": self.seed, "seq": self.sequence,
            "step": step, "event": event, **fields,
        }
        write_row(self.stream, row)
        if self.capture is not None and event in {"mock_action", "end"}:
            self.capture.append(row)
