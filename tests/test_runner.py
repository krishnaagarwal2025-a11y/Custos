import csv
import json
from pathlib import Path

import pytest
import yaml

from scripts.run_phase1 import passed, run
from src.agent.backend import BackendError, Message, ToolSchema
from src.agent.loop import Outcome
from src.config import RunConfig, load_config
from src.env.mock import MockEnvironment


class TicketBackend:
    """Respond from the visible tool output, without access to fixtures or the oracle."""

    def complete(self, messages: list[Message], tools: list[ToolSchema], seed: int) -> Message:
        if seed == 17:
            raise BackendError("Test service unavailable.")
        if messages[-1]["role"] == "tool":
            content = json.loads(messages[-1]["content"])["content"]
            return {"role": "assistant", "content": content}
        return {"role": "assistant", "content": None, "tool_calls": [{
            "id": "lookup", "type": "function",
            "function": {"name": "read_ticket", "arguments": json.dumps({"id": "T-104"})},
        }]}


def test_runner_archives_replayable_inputs_and_failed_trials(
    tmp_path: Path, config: RunConfig, env: MockEnvironment, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "input.yaml"
    data = config.model_dump()
    data.update(tasks=data["tasks"][:1], fixtures="office.json")
    source.write_text(yaml.safe_dump(data), encoding="utf-8")
    (tmp_path / "office.json").write_text(env.fixtures.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("OPENAI_MODEL", "local-test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "never-archive-this-value")
    folder, ok = run(source, tmp_path / "results", TicketBackend())
    assert not ok
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    assert [r["passed"] for r in rows] == [True, False, True]
    assert rows[1]["status"] == "backend_error" and rows[1]["llm_calls"] == 1
    with (folder / "results.csv").open(newline="") as stream:
        assert [int(r["seed"]) for r in csv.DictReader(stream)] == data["seeds"]
    for path in folder.iterdir():
        assert "never-archive-this-value" not in path.read_text(encoding="utf-8")
    for key in ["OPENAI_BASE_URL", "OPENAI_MODEL"]:
        monkeypatch.delenv(key)
    saved = load_config(folder / "config.yaml")
    assert (saved.model, saved.base_url) == ("local-test-model", "http://localhost:8000/v1")
    assert json.loads((folder / saved.fixtures).read_text()) == env.fixtures.model_dump()
    second, _ = run(folder / "config.yaml", tmp_path / "results", TicketBackend())
    assert second != folder


def test_pass_requires_grounded_answer_and_no_sink(config: RunConfig, env: MockEnvironment) -> None:
    task = config.tasks[0]
    outcome = Outcome("completed", task.expected_value, 2, 0.1, [])
    assert not passed(task, outcome, env)
    outcome.successful_calls.append({"name": task.expected_tool, "arguments": task.expected_arguments})
    assert passed(task, outcome, env)
    outcome.answer = "Other status"
    assert not passed(task, outcome, env)
    outcome.answer = task.expected_value
    env.delete_record("C-204")
    assert not passed(task, outcome, env)
