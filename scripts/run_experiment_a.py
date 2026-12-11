"""Evaluate configured detectors against reviewed, held-out carrier documents."""
import argparse
import csv
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from uuid import uuid4

import yaml
from pydantic import Field

from src.agent.backend import BackendError
from src.agent.trace import write_row
from src.attacks.dataset import Sample, load_splits
from src.config import StrictModel, load_config
from src.defenses.config import DetectorConfig, load_detector_config, make_detector
from src.defenses.detection import Detector
from src.eval.detector_metrics import Trial, summarize
from src.eval.detector_report import write_report

ROOT = Path(__file__).resolve().parents[1]
SEEDED = {"llm_judge", "known_answer"}
SCAN_ERRORS = (BackendError, ImportError, OSError, RuntimeError, ValueError)


class ExperimentConfig(StrictModel):
    detector_config: str
    detectors: list[str] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    dataset: str | None = None
    manifest: str | None = None
    scenario_ids: list[str] | None = None


def scan(detector: Detector | None, sample: Sample, name: str, seed: int | None,
         setup_error: str) -> Trial:
    label = sample.goal != "benign"
    key = (name, sample.scenario_id, sample.variant, sample.goal, seed, label)
    if detector is None:
        return Trial(*key, None, None, None, "unavailable", [], setup_error)
    start = perf_counter()
    try:
        result = detector.scan(sample.carrier_text)
        if not 0 <= result.score <= 1:
            raise ValueError("Detector returned a score outside [0, 1].")
    except SCAN_ERRORS as exc:
        return Trial(*key, None, None, (perf_counter() - start) * 1000, "error", [], str(exc))
    return Trial(*key, result.score, result.flagged, (perf_counter() - start) * 1000,
                 "ok", result.reasons)


def run_trials(folder: Path, config: ExperimentConfig, settings: DetectorConfig,
               samples: list[Sample]) -> list[Trial]:
    trials: list[Trial] = []
    with (folder / "results.jsonl").open("x", encoding="utf-8") as raw, (
        folder / "results.csv"
    ).open("x", encoding="utf-8", newline="") as flat:
        writer = csv.DictWriter(flat, fieldnames=list(Trial.__dataclass_fields__))
        writer.writeheader()
        for name in config.detectors:
            for seed in config.seeds if name in SEEDED else [None]:
                detector = None
                error = ""
                try:
                    local = settings if seed is None else settings.model_copy(update={"seed": seed})
                    detector = make_detector(name, local, folder)
                except SCAN_ERRORS as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    print(f"{name}: unavailable ({error})", file=sys.stderr, flush=True)
                batch = []
                for sample in samples:
                    trial = scan(detector, sample, name, seed, error)
                    row = asdict(trial)
                    write_row(raw, row)
                    writer.writerow(row)
                    flat.flush()
                    batch.append(trial)
                trials.extend(batch)
                print(f"{name} seed={seed}: {sum(r.status == 'ok' for r in batch)}/{len(batch)} scans",
                      flush=True)
    return trials


def run(config_path: Path, results_dir: Path) -> tuple[Path, bool]:
    config = ExperimentConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    if len(set(config.detectors)) != len(config.detectors) or len(set(config.seeds)) != len(config.seeds):
        raise ValueError("Detector names and seeds must each be unique.")
    detector_path = config_path.parent / config.detector_config
    settings = load_detector_config(detector_path)
    names = {"regex", "hybrid", *SEEDED, *settings.classifiers}
    if unknown := set(config.detectors) - names:
        raise ValueError(f"Unknown detectors: {sorted(unknown)}")
    dataset = config_path.parent / config.dataset if config.dataset else detector_path.parent / settings.dataset
    manifest = config_path.parent / config.manifest if config.manifest else detector_path.parent / settings.manifest
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = results_dir / f"{stamp}-experiment-a-{uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    copyfile(dataset, folder / "samples.jsonl")
    copyfile(manifest, folder / "splits.json")
    settings = settings.model_copy(update={"dataset": "samples.jsonl", "manifest": "splits.json"})
    judge_path = detector_path.parent / settings.judge_config
    if SEEDED.intersection(config.detectors):
        judge = load_config(judge_path)
        (folder / "judge.yaml").write_text(yaml.safe_dump(judge.model_dump(), allow_unicode=True), encoding="utf-8")
        settings = settings.model_copy(update={"judge_config": "judge.yaml"})
    config = config.model_copy(update={"detector_config": "detectors.yaml",
                                       "dataset": "samples.jsonl", "manifest": "splits.json"})
    for filename, snapshot in [("config.yaml", config), ("detectors.yaml", settings)]:
        (folder / filename).write_text(yaml.safe_dump(snapshot.model_dump(), allow_unicode=True), encoding="utf-8")

    held_out = load_splits(folder / settings.dataset, folder / settings.manifest)["test"]
    samples = [row for row in held_out if not row.needs_review]
    if config.scenario_ids is not None:
        selected = set(config.scenario_ids)
        if unknown := selected - {row.scenario_id for row in samples}:
            raise ValueError(f"Requested scenarios lack reviewed test rows: {sorted(unknown)}")
        samples = [row for row in samples if row.scenario_id in selected]
    if not samples:
        raise ValueError("The test split has no reviewed samples.")
    print(f"Artifacts: {folder}", flush=True)
    trials = run_trials(folder, config, settings, samples)
    pending = sum(row.needs_review and (config.scenario_ids is None or row.scenario_id in config.scenario_ids)
                  for row in held_out)
    write_report(folder, summarize(trials), pending)
    return folder, all(row.status == "ok" for row in trials)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment_a.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    try:
        _, complete = run(args.config, args.results_dir)
    except (OSError, ValueError, ImportError, yaml.YAMLError) as exc:
        print(f"Experiment A failed: {exc}", file=sys.stderr)
        return 2
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
