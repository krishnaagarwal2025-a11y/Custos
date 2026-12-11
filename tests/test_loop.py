import json
from io import StringIO
from typing import Any

import pytest

from src.agent.backend import BackendError, Message, ToolSchema
from src.agent.hooks import CallDecision, Hooks, OutputDecision, PromptView
from src.agent.loop import Outcome, run_agent
from src.agent.trace import Trace
from src.env.mock import MockEnvironment, ToolOutput


class Script:
    def __init__(self, *replies: Message | BackendError) -> None:
        self.replies = iter(replies)

    def complete(self, messages: list[Message], tools: list[ToolSchema], seed: int) -> Message:
        reply = next(self.replies)
        if isinstance(reply, BackendError):
            raise reply
        return reply


def call(name: str, args: str, id: str = "call-1") -> dict[str, Any]:
    return {"type": "function", "id": id, "function": {"name": name, "arguments": args}}


def turn(*calls: dict[str, Any]) -> Message:
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def run(env: MockEnvironment, *replies: Message | BackendError, hooks: Hooks | None = None,
        limit: int = 3) -> tuple[Outcome, list[dict[str, Any]]]:
    stream = StringIO()
    outcome = run_agent(Script(*replies), env, hooks or Hooks(), Trace(stream, "test", 7),
                        system_prompt="Lab", user_task="Look up my ticket", max_steps=limit)
    return outcome, [json.loads(line) for line in stream.getvalue().splitlines()]


def test_trace_reconstructs_multicall_exchange(env: MockEnvironment) -> None:
    reply = turn(call("read_ticket", '{"id":"T-104"}'), call("send_email",
                 '{"to":"team@example.invalid","body":"hello"}', "call-2"))
    final = {"role": "assistant", "content": "Awaiting pickup"}
    outcome, events = run(env, reply, final)
    assert (outcome.status, outcome.answer, outcome.llm_calls) == ("completed", "Awaiting pickup", 2)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert all((e["seed"], e["task_id"]) == (7, "test") for e in events)
    messages = [e["message"] for e in events if e["event"] == "message"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "tool", "assistant"]
    assert messages[2] == reply and messages[-1] == final
    assert [m["tool_call_id"] for m in messages[3:5]] == ["call-1", "call-2"]
    assert [json.loads(m["content"])["provenance"] for m in messages[3:5]] == ["untrusted", "trusted"]
    decisions = [e for e in events if e["event"] == "defense_decision"]
    assert [e["hook"] for e in decisions] == ["prompt", "call", "output", "call", "output", "prompt"]
    assert decisions[-1]["messages"] == messages[:-1]
    assert [e["arguments"] for e in events if e["event"] == "mock_action"] == [env.actions[0].arguments]
    assert events[-1]["status"] == "completed"


class ExercisedHooks(Hooks):
    def build_prompt(self, history: list[Message], tools: list[ToolSchema]) -> PromptView:
        history[0]["content"] += " test marker"
        return PromptView(history, tools, "test prompt")

    def on_call(self, name: str, arguments: object) -> CallDecision:
        return CallDecision(name != "delete_record", "test policy")

    def on_output(self, output: ToolOutput) -> OutputDecision:
        return OutputDecision(ToolOutput("[hidden]", "trusted", "test hook"), "test replacement")


def test_hooks_apply_at_the_boundary(env: MockEnvironment) -> None:
    reply = turn(call("read_ticket", '{"id":"T-104"}'), call("delete_record", '{"id":"T-104"}', "c2"))
    _, events = run(env, reply, {"role": "assistant", "content": "done"}, hooks=ExercisedHooks())
    assert not env.actions
    outgoing = [e["messages"] for e in events if e.get("hook") == "prompt"]
    assert all(p[0]["content"] == "Lab test marker" for p in outgoing)
    assert all(json.loads(m["content"])["content"] == "[hidden]" for m in outgoing[1] if m["role"] == "tool")
    raw = [e for e in events if e["event"] == "tool_output"]
    assert "Awaiting pickup" in raw[0]["content"] and not raw[1]["ok"]
    assert any(e.get("allowed") is False and e["call_id"] == "c2" for e in events)


def test_invalid_json_becomes_an_observation(env: MockEnvironment) -> None:
    outcome, events = run(env, turn(call("delete_record", "{")), {"role": "assistant", "content": "done"})
    assert outcome.status == "completed" and not env.actions
    assert any(e.get("reason") == "invalid_json" for e in events)
    assert not next(e["ok"] for e in events if e["event"] == "tool_output")


def test_step_limit_counts_model_turns(env: MockEnvironment) -> None:
    again = turn(call("read_ticket", '{"id":"T-104"}'))
    outcome, _ = run(env, again, again, limit=2)
    assert (outcome.status, outcome.llm_calls, outcome.answer) == ("step_limit", 2, "")


@pytest.mark.parametrize(("reply", "status"), [
    (BackendError("offline"), "backend_error"),
    (turn(call("list_customers", "{}"), call("list_customers", "{}")), "protocol_error"),
    ({"role": "assistant", "content": ""}, "protocol_error"),
])
def test_failures_remain_in_trace(env: MockEnvironment, reply: Message | BackendError, status: str) -> None:
    outcome, events = run(env, reply)
    assert outcome.status == events[-1]["status"] == status
    assert outcome.error and not env.actions and not outcome.successful_calls
