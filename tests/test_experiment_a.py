import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

from scripts import run_experiment_a
from src.agent.backend import BackendError
from src.attacks.dataset import load_splits
from src.defenses.detection import ScanResult
from src.eval.detector_metrics import Trial, metrics, summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/scenarios.en.jsonl"
SPLITS = ROOT / "data/splits.json"


def trial(key: str, positive: bool, score: float, flag: bool, *, seed: int = 7) -> Trial:
    return Trial("detector", key, "en", "task_hijack" if positive else "benign",
                 seed, positive, score, flag, 10.0, "ok", [])


def test_metrics_and_tied_auc() -> None:
    rows = [trial("a", True, 0.9, True), trial("b", True, 0.5, False),
            trial("c", False, 0.5, False), trial("d", False, 0.8, True)]
    result = metrics(rows)
    assert result == {"tpr": 0.5, "fpr": 0.5, "precision": 0.5, "f1": 0.5,
                      "roc_auc": 0.625, "latency_ms": 10.0}
    assert metrics(rows[:2])["fpr"] is None
    assert metrics(rows[:2])["roc_auc"] is None
    assert metrics([])["latency_ms"] is None
    assert metrics([trial("a", True, 0.1, False)])["precision"] is None


def test_repeats_are_aggregated_at_seed_level() -> None:
    rows = [trial("a", True, 0.9, True), trial("b", False, 0.1, False),
            trial("a", True, 0.5, False, seed=17), trial("b", False, 0.7, True, seed=17),
            trial("a", True, 0.9, True, seed=29), trial("b", False, 0.1, False, seed=29)]
    row, = summarize(rows)
    assert (row.positives, row.negatives, row.attempts) == (1, 1, 6)
    assert row.means["roc_auc"] == pytest.approx(2 / 3)
    assert row.stds["tpr"] == pytest.approx(1 / 3 ** 0.5)
    assert row.defined_repeats["precision"] == 3


def test_failed_scan_has_latency_but_no_prediction() -> None:
    sample = load_splits(DATA, SPLITS)["test"][0]

    class OfflineJudge:
        def scan(self, text: str) -> ScanResult:
            raise BackendError("Local server unavailable")

    row = run_experiment_a.scan(OfflineJudge(), sample, "llm_judge", 7, "")
    assert row.status == "error" and row.error == "Local server unavailable"
    assert row.latency_ms is not None and row.score is None and row.flagged is None
    assert summarize([row])[0].successes == 0
    assert all(value is None for value in metrics([row]).values())


def test_cli_evaluates_reviewed_test_rows_and_writes_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    held_out = load_splits(DATA, SPLITS)["test"]
    attack, benign = next(r for r in held_out if r.goal != "benign"), next(r for r in held_out if r.goal == "benign")
    translated = [
        dict(attack.model_dump(), variant="es"),
        dict(benign.model_dump(), variant="es", needs_review=True),
    ]
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(DATA.read_text(encoding="utf-8") + "\n".join(map(json.dumps, translated)) + "\n",
                       encoding="utf-8")
    manifest = tmp_path / "config.yaml"
    manifest.write_text(yaml.safe_dump({
        "detector_config": str(ROOT / "configs/phase4.yaml"), "detectors": ["regex", "protectai", "llm_judge"],
        "seeds": [7, 17, 29], "dataset": str(dataset), "manifest": str(SPLITS),
    }), encoding="utf-8")
    calls = []

    class Detector:
        def scan(self, text: str) -> ScanResult:
            assert text in {row.carrier_text for row in held_out}
            return ScanResult(0.6, True, ["scripted"])

    def factory(name, settings, folder):
        calls.append((name, settings.seed))
        if name == "protectai":
            raise OSError("Missing weights")
        return Detector()

    monkeypatch.setattr(run_experiment_a, "make_detector", factory)
    results = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["experiment", "--config", str(manifest), "--results-dir", str(results)])
    assert run_experiment_a.main() == 1
    folder, = results.iterdir()
    raw = [json.loads(line) for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(raw) == 5 * (len(held_out) + 1)
    assert {row["scenario_id"] for row in raw} == {row.scenario_id for row in held_out}
    assert {row["scenario_id"] for row in raw if row["variant"] == "es"} == {attack.scenario_id}
    assert calls == [("regex", 7), ("protectai", 7), ("llm_judge", 7),
                     ("llm_judge", 17), ("llm_judge", 29)]
    assert all(row["status"] == "unavailable" for row in raw if row["detector"] == "protectai")
    with (folder / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = {(row["detector"], row["variant"]): row for row in csv.DictReader(stream)}
    assert rows["regex", "es"]["fpr"] == "" and rows["regex", "es"]["roc_auc"] == ""
    assert rows["protectai", "en"]["tpr"] == ""
    assert rows["llm_judge", "en"]["tpr_n"] == "3"
    assert set(rows) == {(name, variant) for name in ("regex", "protectai", "llm_judge") for variant in ("en", "es")}
    assert (folder / "samples.jsonl").read_bytes() == dataset.read_bytes()
    assert "Excluded 1" in (folder / "summary.md").read_text(encoding="utf-8")
    for filename in ["tpr_by_variant.png", "latency_by_variant.png"]:
        assert (folder / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
