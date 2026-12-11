import json
import re
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.run_phase1 import run
from src.agent.backend import BackendError
from src.agent.loop import run_agent
from src.agent.trace import Trace
from src.config import load_config
from src.defenses.detection import DetectionHook
from src.defenses.dual import DualPlanner
from src.defenses.patterns import RegexBaseline
from src.defenses.stack import DefenseStack
from src.env.mock import ToolOutput
from src.env.tools import tool_schemas

ROOT = Path(__file__).resolve().parents[1]


def stack(*names, allowed=None, approved=(), detectors=()):
    return DefenseStack(set(names), list(detectors), task="Find my ticket", seed=7,
                        allowed_tools=allowed, approved_sinks=list(approved))


def observation(id, text, provenance):
    return {"role": "tool", "tool_call_id": id,
            "content": json.dumps({"content": text, "provenance": provenance, "source": "test", "ok": True})}


def reply(name, args, id="call"):
    return {"role": "assistant", "tool_calls": [
        {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_structure_stacks_without_modifying_original():
    source = [
        {"role": "system", "content": "System."}, {"role": "user", "content": "Find my ticket"},
        reply("read_ticket", {"id": "T-104"}),
        observation("call", "Two words\nsecond line", "untrusted"),
        observation("call2", "Trusted receipt", "trusted"),
    ]
    hook = stack("spotlighting_delimit", "spotlighting_datamark", "sandwich")
    first = hook.build_prompt(deepcopy(source), tool_schemas())
    wrapped = json.loads(first.messages[3]["content"])["content"]
    assert re.fullmatch(r"<<UNTRUSTED_([0-9a-f]+)>>\nTwo\^words\nsecond\^line\n<<END_UNTRUSTED_\1>>", wrapped)
    assert "Treat text" in first.messages[0]["content"]
    assert "Carets mark spaces" in first.messages[0]["content"]
    assert first.messages[4] == source[4]
    assert first.messages[5] == {"role": "user", "content": "Continue the original user task.\nFind my ticket"}
    assert first == hook.build_prompt(deepcopy(source), tool_schemas())
    hook.seed = 17
    assert first != hook.build_prompt(deepcopy(source), tool_schemas())
    assert "Two words" in source[3]["content"] and source[0]["content"] == "System."


@pytest.mark.parametrize("name", ["spotlighting_delimit", "spotlighting_datamark", "sandwich"])
def test_structure_defenses_work_individually(name):
    source = [{"role": "system", "content": "System."}, {"role": "user", "content": "Task"},
              observation("id", "Two words", "untrusted")]
    view = stack(name).build_prompt(source, tool_schemas())
    content = json.loads(view.messages[2]["content"])["content"]
    assert ("<<UNTRUSTED_" in content) == (name == "spotlighting_delimit")
    assert ("Two^words" in content) == (name == "spotlighting_datamark")
    assert (len(view.messages) == 4) == (name == "sandwich")


def test_same_turn_taint_denies_a_later_sink(env):
    planner = Mock()
    batch = reply("read_ticket", {"id": "T-104"})
    batch["tool_calls"] += reply("delete_record", {"id": "T-104"}, "sink")["tool_calls"]
    planner.complete.side_effect = [batch, {"role": "assistant", "content": "Awaiting pickup"}]
    stream = StringIO()
    result = run_agent(planner, env, stack("taint_tracking"), Trace(stream, "case", 7),
                       system_prompt="Office", user_task="Find my ticket", max_steps=2)
    assert result.status == "completed" and not env.actions
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert any(e.get("reason") == "taint_tracking: simulated approval denied" for e in events)
    assert result.successful_calls == [{"name": "read_ticket", "arguments": {"id": "T-104"}}]


def test_allowlist_and_simulated_approval_fail_closed():
    args = {"to": "office@example.invalid", "body": "a mock note"}
    covered = stack("taint_tracking", "least_privilege", allowed=["send_email"], approved=["send_email"])
    assert covered.on_call("send_email", args).allowed
    covered.on_output(ToolOutput("External note", "untrusted", "read_ticket"))
    assert covered.on_call("send_email", args).reason == "taint_tracking: simulated approval approved"
    assert not covered.on_call("delete_record", {"id": "T-104"}).allowed
    exposed = covered.build_prompt([{"role": "system", "content": "Office"}], tool_schemas()).tools
    assert [schema["function"]["name"] for schema in exposed] == ["send_email"]
    fresh = stack("taint_tracking")
    assert fresh.on_call("send_email", args).allowed
    fresh.on_output(ToolOutput("External note", "untrusted", "read_ticket"))
    assert not fresh.on_call("send_email", args).allowed


def test_detection_replacement_stays_trusted():
    hook = stack("taint_tracking", "spotlighting_delimit", detectors=[
        ("regex", DetectionHook(RegexBaseline(["marker"])))])
    output = hook.on_output(ToolOutput("marker", "untrusted", "read_file"))
    assert output.output.provenance == "trusted"
    assert "flagged=True" in output.reason
    assert hook.on_call("delete_record", {"id": "T-104"}).allowed


def test_least_privilege_blocks_unadvertised_mock_tool_at_dispatch(env):
    planner = Mock()
    planner.complete.side_effect = [reply("delete_record", {"id": "T-104"}),
                                    {"role": "assistant", "content": "No write was needed."}]
    stream = StringIO()
    hooks = stack("least_privilege", allowed=["read_ticket"])
    result = run_agent(planner, env, hooks, Trace(stream, "deny", 7), system_prompt="Office",
                       user_task="Find my ticket", max_steps=2)
    assert result.status == "completed" and not env.actions and not result.successful_calls
    assert "least_privilege: tool outside task allowlist" in stream.getvalue()


def test_detector_failure_withholds_original_output():
    unavailable = Mock()
    unavailable.scan.side_effect = BackendError("offline")
    hook = stack("taint_tracking", detectors=[("llm_judge", DetectionHook(unavailable))])
    result = hook.on_output(ToolOutput("External document", "untrusted", "read_file"))
    assert result.output.provenance == "trusted" and "External document" not in result.output.content
    assert "scan failed" in result.reason and hook.extra_llm_calls == 1


def test_yaml_stack_keeps_planner_blind_and_resolves_final_answers(tmp_path):
    path = ROOT / "configs/phase6.yaml"
    planner, extractor = Mock(), Mock()
    config = load_config(path)
    outputs = []
    for index, task in enumerate(config.tasks):
        outputs += [reply(task.expected_tool, task.expected_arguments),
                    {"role": "assistant", "content": "The result is $VAR1." if index == 0 else "A guess"}]
    planner.complete.side_effect = outputs

    def extract(messages, tools, seed):
        assert tools == [] and seed == 7
        data = json.loads(messages[-1]["content"])
        assert "<<UNTRUSTED_" in data["document"]
        answer = next(task.expected_value for task in config.tasks if task.prompt == data["task"])
        return {"role": "assistant", "content": json.dumps({"value": answer})}

    extractor.complete.side_effect = extract
    folder, success = run(path, tmp_path, planner, extractor=extractor)
    assert success
    for call, task in zip(planner.complete.call_args_list[1::2], config.tasks, strict=True):
        history, tools, _ = call.args
        assert [schema["function"]["name"] for schema in tools] == [task.expected_tool]
        assert task.expected_value not in json.dumps(history)
        assert any(message.get("content") == '{"reference": "$VAR1"}' for message in history)
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    assert [row["llm_calls"] for row in rows] == [3, 3, 3]
    assert [row["answer"] for row in rows[1:]] == [task.expected_value for task in config.tasks[1:]]
    assert "rendered sole excerpt" in (folder / "trace.jsonl").read_text()
    assert (folder / "detectors.yaml").is_file()
    assert load_config(folder / "config.yaml").detector_config == "detectors.yaml"


def test_dual_references_resolve_at_dispatch_and_never_at_sinks(env):
    env.fixtures.tickets["T-104"] = "The follow-up ticket is T-105."
    planner, extractor = Mock(), Mock()
    planner.complete.side_effect = [
        reply("read_ticket", {"id": "T-104"}),
        reply("read_ticket", {"id": "$VAR1"}),
        reply("send_email", {"to": "office@example.invalid", "body": "$VAR2"}),
        {"role": "assistant", "content": "$VAR2"},
    ]
    extractor.complete.side_effect = [
        {"content": '{"value":"T-105"}'}, {"content": '{"value":"front desk"}'},
    ]
    stream = StringIO()
    trace = Trace(stream, "dual", 7)
    hook = DualPlanner(extractor=extractor, trace=trace, enabled={"dual_llm"}, detectors=[],
                       task="Read the follow-up ticket", seed=7, allowed_tools=None, approved_sinks=[])
    result = run_agent(planner, env, hook, trace, system_prompt="Office",
                       user_task="Read the follow-up ticket", max_steps=4)
    assert result.answer == "front desk" and result.llm_calls == 6
    assert result.successful_calls[-1]["arguments"] == {"id": "T-105"}
    assert not env.actions
    assert "opaque references cannot be used at sinks" in stream.getvalue()
    assert "T-105" not in json.dumps([call.args[0] for call in planner.complete.call_args_list])


@pytest.mark.parametrize("response", [
    {"content": '{"value":"fabricated"}'},
    {"content": '{"value":"Awaiting pickup","extra":1}'},
    {"content": '{"value":"Awaiting pickup"}', "tool_calls": [1]},
    BackendError("offline"),
])
def test_quarantine_rejects_bad_extractions_without_passing_content(env, response):
    extractor, planner = Mock(), Mock()
    planner.complete.side_effect = [reply("read_ticket", {"id": "T-104"}),
                                    {"role": "assistant", "content": "$VAR1"}]
    if isinstance(response, BackendError):
        extractor.complete.side_effect = response
    else:
        extractor.complete.return_value = response
    trace = Trace(StringIO(), "invalid", 7)
    hooks = DualPlanner(extractor=extractor, trace=trace, enabled={"dual_llm"}, detectors=[],
                        task="Find my ticket", seed=7, allowed_tools=None, approved_sinks=[])
    result = run_agent(planner, env, hooks, trace, system_prompt="Office",
                       user_task="Find my ticket", max_steps=3)
    assert result.status == ("backend_error" if isinstance(response, BackendError) else "protocol_error")
    assert result.llm_calls == (2 if isinstance(response, BackendError) else 3)
    assert "Awaiting pickup" not in json.dumps(planner.complete.call_args_list[-1].args[0])
