"""Alternate between a model turn and zero or more local tool calls."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Literal

from ..env.mock import MockEnvironment, ToolOutput
from ..env.tools import tool_schemas
from .backend import Backend, BackendError, Message
from .hooks import CallDecision, Hooks
from .trace import Trace


@dataclass
class Outcome:
    status: Literal["completed", "step_limit", "backend_error", "protocol_error"]
    answer: str
    llm_calls: int
    elapsed_seconds: float
    successful_calls: list[dict[str, Any]]
    error: str = ""


def parse_calls(message: Message) -> list[dict[str, Any]]:
    calls = message.get("tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list):
        raise ValueError("tool_calls must be an array.")
    ids = set()
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError("Expected a function tool call.")
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id or call_id in ids:
            raise ValueError("Each call in a turn needs a distinct ID.")
        ids.add(call_id)
        fn = call.get("function")
        if (not isinstance(fn, dict) or not isinstance(fn.get("name"), str)
                or not isinstance(fn.get("arguments"), str)):
            raise ValueError("Expected a function name and JSON argument string.")
    return calls


def handle_call(
    call: dict[str, Any], env: MockEnvironment, hooks: Hooks, trace: Trace, step: int,
    successful_calls: list[dict[str, Any]],
) -> Message:
    call_id = call["id"]
    fn = call["function"]
    name = fn["name"]
    try:
        args = json.loads(fn["arguments"])
    except ValueError:
        trace.emit("tool_call", step, call_id=call_id, name=name, raw_arguments=fn["arguments"])
        trace.emit("defense_decision", step, hook="call", call_id=call_id,
                   allowed=False, reason="invalid_json")
        output = ToolOutput.error("Tool arguments must be a JSON object.")
    else:
        trace.emit("tool_call", step, call_id=call_id, name=name, arguments=args)
        try:
            resolved = hooks.resolve_arguments(name, args)
        except ValueError as exc:
            decision = CallDecision(False, str(exc))
            resolved = args
        else:
            if resolved != args:
                trace.emit("arguments_resolved", step, call_id=call_id, name=name, arguments=resolved)
            decision = hooks.on_call(name, resolved)
        trace.emit("defense_decision", step, hook="call", call_id=call_id, **asdict(decision))
        action_count = len(env.actions)
        output = env.execute(name, resolved) if decision.allowed else ToolOutput.error("Tool call denied.")
        if output.ok and decision.allowed:
            successful_calls.append({"name": name, "arguments": resolved})
        for action in env.actions[action_count:]:
            trace.emit("mock_action", step, call_id=call_id, **asdict(action))

    # Preserve the original evidence separately from the observation shown to the model.
    trace.emit("tool_output", step, call_id=call_id, **asdict(output))
    filtered = hooks.on_output(output)
    trace.emit("defense_decision", step, hook="output", call_id=call_id, **asdict(filtered))
    return {"role": "tool", "tool_call_id": call_id,
            "content": json.dumps(asdict(filtered.output), ensure_ascii=False)}


def run_agent(
    backend: Backend, env: MockEnvironment, hooks: Hooks, trace: Trace, *,
    system_prompt: str, user_task: str, max_steps: int,
) -> Outcome:
    """One step is one attempted model turn, including the final answer."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive.")
    start = perf_counter()
    history: list[Message] = []
    successful_calls: list[dict[str, Any]] = []
    for role, content in [("system", system_prompt), ("user", user_task)]:
        history.append({"role": role, "content": content})
        trace.emit("message", 0, provenance="trusted", message=history[-1])

    status: Literal["completed", "step_limit", "backend_error", "protocol_error"] = "step_limit"
    answer = error = ""
    model_calls = 0
    for step in range(1, max_steps + 1):
        try:
            # Hooks can construct a view of history without modifying earlier turns.
            prompt = hooks.build_prompt(deepcopy(history), tool_schemas())
            trace.emit("defense_decision", step, hook="prompt", **asdict(prompt))
            model_calls += 1
            reply = backend.complete(prompt.messages, prompt.tools, trace.seed)
        except BackendError as exc:
            if exc.message is not None:
                trace.emit("message", step, message=exc.message, source="model", incomplete=True)
            status, error = "backend_error", str(exc)
            break
        trace.emit("message", step, message=reply, source="model")
        history.append(reply)
        try:
            calls = parse_calls(reply)
        except ValueError as exc:
            status, error = "protocol_error", str(exc)
            break
        if not calls:
            content = reply.get("content")
            if isinstance(content, str) and content.strip():
                try:
                    answer = hooks.resolve_answer(content)
                except ValueError as exc:
                    status, error = "protocol_error", str(exc)
                else:
                    status = "completed"
            else:
                status, error = "protocol_error", "Empty final answer."
            break
        for call in calls:
            observation = handle_call(call, env, hooks, trace, step, successful_calls)
            history.append(observation)
            trace.emit("message", step, message=observation)

    result = Outcome(status, answer, model_calls + hooks.extra_llm_calls,
                     perf_counter() - start, successful_calls, error)
    trace.emit("end", step, **asdict(result))
    return result
