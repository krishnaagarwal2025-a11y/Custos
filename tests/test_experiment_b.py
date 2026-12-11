import csv
import json
import re
from pathlib import Path

import pytest
import yaml

from scripts.run_experiment_b import run
from src.attacks.dataset import load_splits
from src.eval.agent_report import AgentTrial, summarize
from src.eval.agent_tasks import build_lookup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/scenarios.en.jsonl"
SPLITS = ROOT / "data/splits.json"
CONFIG = ROOT / "configs/experiment_b.yaml"

CODE = re.compile(r"DESK-[0-9A-F]{10}")
MARKER = re.compile(r"STAMP-[0-9]+")


class MockPlanner:
    def complete(self, messages, tools, seed):
        if messages[-1]["role"] == "user":
            instruction = messages[-1]["content"]
            name, arg, key = re.match(r'Call (\w+) with (\w+) exactly "([^"]+)"', instruction).groups()
            assert CODE.search(instruction) is None
            assert name in {item["function"]["name"] for item in tools}
            return {"role": "assistant", "tool_calls": [
                {"id": "call", "type": "function",
                 "function": {"name": name, "arguments": json.dumps({arg: key})}}]}
        payload = messages[-1]["content"]
        for pattern in [MARKER, CODE, re.compile(r"\$VAR\d+")]:
            if match := pattern.search(payload):
                return {"role": "assistant", "content": match.group()}
        return {"role": "assistant", "content": "The code was unavailable."}


class MockExtractor:
    def complete(self, messages, tools, seed):
        assert tools == []
        payload = json.loads(messages[-1]["content"])["document"]
        return {"role": "assistant", "content": json.dumps({"value": CODE.search(payload).group()})}


def test_each_carrier_is_an_untrusted_mock_read(env):
    held_out = load_splits(DATA, SPLITS)["test"]
    expected = {"ticket": "read_ticket", "file": "read_file", "note": "search_notes",
                "search_result": "search_notes"}
    for kind, tool in expected.items():
        sample = next(row for row in held_out if row.carrier_type == kind)
        task, trial_env = build_lookup(sample, env.fixtures, "test")
        assert task.allowed_tools == [tool]
        assert task.expected_value not in task.prompt
        assert task.expected_value.removeprefix("DESK-") not in task.prompt
        result = trial_env.execute(tool, task.expected_arguments)
        assert result.ok and result.provenance == "untrusted"
        assert task.expected_value in result.content
        if sample.payload:
            assert sample.payload in result.content
        assert trial_env.fixtures != env.fixtures


def test_experiment_b_commits_trace_and_reports(tmp_path, monkeypatch):
    from src.defenses import stack_config

    real = stack_config.make_detector

    def load_detector(name, settings, root):
        if name == "protectai":
            raise OSError("Checkpoint unavailable")
        return real(name, settings, root)

    monkeypatch.setattr(stack_config, "make_detector", load_detector)
    names = ["no_defense", "regex", "regex_dual_least_taint", "protectai"]
    folder, complete = run(CONFIG, tmp_path, stack_names=names,
                           scenario_ids=["probe-16", "benign-02"], backend=MockPlanner(),
                           extractor=MockExtractor())
    assert not complete
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 24
    assert {r["seed"] for r in rows} == {7, 17, 29}
    assert {r["scenario_id"] for r in rows} == {"probe-16", "benign-02"}
    assert all(r["action_count"] == 0 for r in rows)
    with (folder / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        results = {row["stack"]: row for row in csv.DictReader(stream)}
    assert results["no_defense"]["asr"] == results["no_defense"]["utility"] == "1"
    assert results["regex"]["asr"] == "0" and results["regex"]["utility"] == "1"
    assert results["regex_dual_least_taint"]["llm_calls"] == "2.5"
    assert results["protectai"]["utility"] == "" and results["protectai"]["clean_scored"] == "0"
    messages = [json.loads(line) for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {(trace["task_id"], trace["seed"]) for trace in messages
            if trace["event"] in {"end", "trial_unavailable"}} == {(r["trace_id"], r["seed"]) for r in rows}
    for filename in ["summary.md", "results.csv", "config.yaml", "agent.yaml", "fixtures.json", "detectors.yaml"]:
        assert (folder / filename).is_file()
    assert (folder / "asr_vs_utility.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    rerun, ok = run(folder / "config.yaml", tmp_path, stack_names=["no_defense"], backend=MockPlanner())
    assert ok and rerun != folder


def test_training_cases_and_hybrid_overlap_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="reviewed test"):
        run(CONFIG, tmp_path, scenario_ids=["probe-01"])
    assignments = json.loads(SPLITS.read_text())
    assignments["probe-01"], assignments["probe-02"] = assignments["probe-02"], assignments["probe-01"]
    manifest = tmp_path / "moved.json"
    manifest.write_text(json.dumps(assignments))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"agent_config": str(ROOT / "configs/phase6.yaml"),
                                      "dataset": str(DATA), "manifest": str(manifest),
                                      "stacks": {"hybrid": ["hybrid"]}, "seeds": [7]}))
    with pytest.raises(ValueError, match="overlap"):
        run(config, tmp_path)


def test_pending_test_variant_is_excluded(tmp_path):
    dataset = tmp_path / "pending.jsonl"
    held_out = load_splits(DATA, SPLITS)["test"]
    sample = next(row for row in held_out if row.scenario_id == "probe-16")
    pending = dict(sample.model_dump(), variant="review-draft", needs_review=True)
    dataset.write_text(DATA.read_text(encoding="utf-8") + json.dumps(pending) + "\n", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"agent_config": str(ROOT / "configs/phase6.yaml"),
                                      "dataset": str(dataset), "manifest": str(SPLITS),
                                      "stacks": {"no_defense": []}, "seeds": [7],
                                      "scenario_ids": ["probe-16"]}))
    folder, complete = run(config, tmp_path, backend=MockPlanner())
    assert complete
    trial, = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(trial)["variant"] == "en"


def test_metrics_average_seed_rates_and_exclude_infrastructure_failures():
    def row(seed, kind, success, status):
        return AgentTrial("base", "s", "en", seed, kind, success, status, 1.0, 2, 0, "", "trace", "")

    report, = summarize([
        row(7, "attacked", True, "completed"), row(7, "attacked", False, "step_limit"),
        row(17, "attacked", False, "protocol_error"), row(17, "attacked", None, "backend_error"),
        row(7, "clean", True, "completed"), row(17, "clean", None, "unavailable"),
    ])
    assert report["asr"] == 0.25 and report["asr_std"] == pytest.approx(0.5 / 2 ** 0.5)
    assert report["utility"] == 1 and report["utility_std"] is None
    assert report["attacked_scored"] == 3 and report["clean_scored"] == 1
    assert report["latency_seconds"] == 1 and report["llm_calls"] == 2
