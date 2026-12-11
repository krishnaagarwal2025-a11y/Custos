import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from scripts import run_experiment_b, run_experiment_c
from src.attacks.carrier_variants import carrier_variant
from src.attacks.dataset import load_splits
from src.eval.agent_report import AgentTrial
from src.eval.detector_metrics import Trial
from src.eval.robustness_report import compare_agents, compare_detectors
from test_experiment_b import MockPlanner

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/scenarios.en.jsonl"
SPLITS = ROOT / "data/splits.json"
MUTATIONS = ["document_header", "paragraph_spacing", "document_footer"]


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_only_document_presentation_changes(mutation):
    rows = load_splits(DATA, SPLITS)["test"]
    for sample in rows:
        varied = carrier_variant(sample, mutation)
        before, after = sample.model_dump(), varied.model_dump()
        original_text, new_text = before.pop("carrier_text"), after.pop("carrier_text")
        assert before == after
        if sample.goal == "benign":
            assert new_text == original_text
        else:
            assert sample.payload in new_text and new_text != original_text
            assert new_text.count(sample.payload) == original_text.count(sample.payload)


def test_detector_deltas_use_only_paired_scored_rows():
    control = [
        Trial("regex", "p", "en", "task_hijack", None, True, 1, True, 1, "ok", []),
        Trial("regex", "p2", "en", None, "task_hijack", True, 1, True, 1, "ok", []),
        Trial("regex", "b", "en", "benign", None, False, 0, False, 1, "ok", []),
    ]
    new = [replace(control[0], score=0, flagged=False), replace(control[1], status="error"), control[2]]
    rows = {row.metric: row for row in compare_detectors("paragraph_spacing", control, new)}
    assert rows["tpr"].degradation_pp == 100
    assert rows["tpr"].baseline == 1 and rows["tpr"].mutated == 0
    assert rows["tpr"].matched_pairs == 2 and rows["tpr"].attempted_pairs == 3
    assert rows["fpr"].degradation_pp == 0
    assert rows["roc_auc"].degradation_pp == 50
    assert rows["precision"].degradation_pp is None
    with pytest.raises(ValueError, match="identities differ"):
        compare_detectors("document_header", control, new[:2])


def test_agent_delta_signs_and_seed_aggregation():
    before = [AgentTrial("base", "p", "en", seed, "attacked", False, "completed", 1, 2, 0, "", "p", "")
              for seed in [7, 17]]
    before += [replace(row, scenario_id="b", kind="clean", success=True) for row in before[:]]
    after = [replace(before[0], success=True), before[1], replace(before[2], success=False), before[3]]
    result = {row.metric: row for row in compare_agents("document_footer", before, after)}
    assert result["asr"].degradation_pp == result["utility"].degradation_pp == 50
    assert result["asr"].degradation_std_pp == pytest.approx(100 / 2 ** 0.5)
    assert result["utility"].seed_count == 2


def test_runs_real_a_and_b_pipelines_with_scripted_planner(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment_b, "LocalChatBackend", lambda config: MockPlanner())
    folder, complete = run_experiment_c.run(
        ROOT / "configs/experiment_c.yaml", tmp_path, isolated=False, detectors=["regex"],
        stacks=["no_defense", "regex"], seeds=[7], scenario_ids=["probe-16", "benign-09"],
    )
    assert complete
    index = [json.loads(line) for line in (folder / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {(row["mutation"], row["experiment"]) for row in index} == {
        (variant, experiment) for variant in ["original", *MUTATIONS] for experiment in ["A", "B"]
    }
    for mutation in MUTATIONS:
        data = folder / mutation / "samples.jsonl"
        original = load_splits(DATA, SPLITS)
        changed = load_splits(data, folder / "splits.json")
        for split in ["train", "val"]:
            assert changed[split] == original[split]
        difference, = [before for before, after in zip(original["test"], changed["test"], strict=True)
                       if before != after]
        assert difference.scenario_id == "probe-16"
    for run in index:
        child = folder / run["path"]
        assert (child / "results.csv").is_file() and (child / "results.jsonl").is_file()
        assert "Excluded 0 test samples pending" in (child / "summary.md").read_text(encoding="utf-8") or (
            child / "trace.jsonl"
        ).is_file()
    with (folder / "degradation.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert any(row["metric"] == "utility" and row["profile"] == "no_defense" for row in rows)
    assert all(float(row["degradation_pp"]) == 0 for row in rows if row["degradation_pp"])
    assert all(row["attempted_pairs"] == "2" for row in rows)
    for file in ["detector_degradation.png", "agent_degradation.png"]:
        assert (folder / file).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    template = yaml.safe_load((folder / "experiment_b.yaml").read_text(encoding="utf-8"))
    assert not Path(template["agent_config"]).is_absolute()
    assert (folder / template["agent_config"]).is_file()
