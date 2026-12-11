"""Rerun A and B on paired document-presentation variants of marker probes."""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

import yaml
from pydantic import Field

from scripts import run_experiment_a as experiment_a
from scripts import run_experiment_b as experiment_b
from src.agent.trace import write_row
from src.attacks.carrier_variants import Mutation, carrier_variant
from src.attacks.dataset import Sample, load_splits
from src.config import StrictModel
from src.eval.agent_report import AgentTrial
from src.eval.detector_metrics import Trial
from src.eval.robustness_report import Row, compare_agents, compare_detectors, write_report

ROOT = Path(__file__).resolve().parents[1]


class ExperimentConfig(StrictModel):
    experiment_a: str
    experiment_b: str
    mutations: list[Mutation] = Field(min_length=1)
    dataset: str | None = None
    manifest: str | None = None
    detectors: list[str] | None = None
    stacks: list[str] | None = None
    seeds: list[int] | None = None
    scenario_ids: list[str] | None = None


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, config: StrictModel) -> None:
    path.write_text(yaml.safe_dump(config.model_dump(), allow_unicode=True, sort_keys=False), encoding="utf-8")


def read_trials(path: Path, kind: type[Row]) -> list[Row]:
    return [kind(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def run_child(experiment: str, config_path: Path, folder: Path, isolated: bool) -> tuple[Path, bool]:
    if not isolated:
        runner = experiment_a if experiment == "a" else experiment_b
        return runner.run(config_path, folder)
    # Release model weights before starting the next child, especially on CPU laptops.
    result = subprocess.run([
        sys.executable, "-X", "utf8", "-m", f"scripts.run_experiment_{experiment}",
        "--config", str(config_path), "--results-dir", str(folder),
    ], cwd=ROOT, check=False)
    outputs = list(folder.glob(f"*-experiment-{experiment}-*"))
    if result.returncode not in {0, 1} or len(outputs) != 1:
        raise RuntimeError(f"Experiment {experiment.upper()} failed to produce a run for {folder.name}.")
    output = outputs[0]
    if not (output / "summary.md").is_file():
        raise RuntimeError(f"Experiment {experiment.upper()} did not produce its report for {folder.name}.")
    return output, result.returncode == 0


def run(config_path: Path, results_dir: Path, *, isolated: bool = True,
        **overrides: list | None) -> tuple[Path, bool]:
    raw = read_yaml(config_path)
    if not isinstance(raw, dict):
        raise ValueError("Expected a YAML mapping.")
    config = ExperimentConfig.model_validate({**raw, **{key: value for key, value in overrides.items()
                                                       if value is not None}})
    if len(set(config.mutations)) != len(config.mutations):
        raise ValueError("Mutations must be unique.")
    root = config_path.parent
    a_path, b_path = root / config.experiment_a, root / config.experiment_b
    a = experiment_a.ExperimentConfig.model_validate(read_yaml(a_path))
    b = experiment_b.ExperimentConfig.model_validate(read_yaml(b_path))
    names = config.stacks if config.stacks is not None else list(b.stacks)
    if unknown := set(names) - b.stacks.keys():
        raise ValueError(f"Unknown stack names: {sorted(unknown)}")
    selected_stacks = {name: b.stacks[name] for name in names}
    selected_detectors = a.detectors if config.detectors is None else config.detectors
    seeds = b.seeds if config.seeds is None else config.seeds
    scenario_ids = b.scenario_ids if config.scenario_ids is None else config.scenario_ids
    dataset = root / config.dataset if config.dataset else b_path.parent / b.dataset
    manifest = root / config.manifest if config.manifest else b_path.parent / b.manifest

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = (results_dir / f"{stamp}-experiment-c-{uuid4().hex[:8]}").resolve()
    folder.mkdir(parents=True)
    source = folder / "source.jsonl"
    split = folder / "splits.json"
    copyfile(dataset, source)
    copyfile(manifest, split)
    selections = {row.scenario_id for row in load_splits(source, split)["test"] if not row.needs_review}
    if scenario_ids is not None:
        if unknown := set(scenario_ids) - selections:
            raise ValueError(f"Requested scenarios lack reviewed test rows: {sorted(unknown)}")
        selections.intersection_update(scenario_ids)
    if not selections:
        raise ValueError("No reviewed test samples match the selection.")
    base_rows = [Sample.model_validate_json(line) for line in source.read_text(encoding="utf-8").splitlines()]
    for row in base_rows:
        if row.scenario_id in selections and not row.needs_review:
            carrier_variant(row, config.mutations[0])

    a = experiment_a.ExperimentConfig.model_validate({
        **a.model_dump(), "detectors": selected_detectors, "seeds": seeds, "scenario_ids": scenario_ids,
        "detector_config": str((a_path.parent / a.detector_config).resolve()),
    })
    b = experiment_b.ExperimentConfig.model_validate({
        **b.model_dump(), "stacks": selected_stacks, "seeds": seeds, "scenario_ids": scenario_ids,
        "agent_config": str((b_path.parent / b.agent_config).resolve()),
    })
    a_template, b_template = folder / "experiment_a.yaml", folder / "experiment_b.yaml"
    write_yaml(a_template, a.model_copy(update={"dataset": "source.jsonl", "manifest": "splits.json"}))
    write_yaml(b_template, b.model_copy(update={"dataset": "source.jsonl", "manifest": "splits.json"}))
    snapshot = config.model_copy(update={
        "experiment_a": a_template.name, "experiment_b": b_template.name,
        "dataset": source.name, "manifest": split.name, "detectors": selected_detectors,
        "stacks": names, "seeds": seeds, "scenario_ids": scenario_ids,
    })
    write_yaml(folder / "config.yaml", snapshot)
    print(f"Artifacts: {folder}", flush=True)

    control_a: list[Trial] = []
    control_b: list[AgentTrial] = []
    changes = []
    finished = True
    with (folder / "runs.jsonl").open("x", encoding="utf-8") as index:
        for mutation in ["original", *config.mutations]:
            condition = folder / mutation
            condition.mkdir()
            condition_data = condition / "samples.jsonl"
            if mutation == "original":
                copyfile(source, condition_data)
            else:
                with condition_data.open("x", encoding="utf-8") as stream:
                    for row in base_rows:
                        varied = (carrier_variant(row, mutation)
                                  if row.scenario_id in selections and not row.needs_review else row)
                        write_row(stream, varied.model_dump())
            paths = {"dataset": "samples.jsonl", "manifest": "../splits.json"}
            write_yaml(condition / "a.yaml", a.model_copy(update=paths))
            write_yaml(condition / "b.yaml", b.model_copy(update=paths))
            print(f"Presentation: {mutation}", flush=True)
            a_result, a_ok = run_child("a", condition / "a.yaml", condition, isolated)
            write_row(index, {"mutation": mutation, "experiment": "A",
                              "path": a_result.relative_to(folder).as_posix(), "complete": a_ok})
            b_result, b_ok = run_child("b", condition / "b.yaml", condition, isolated)
            write_row(index, {"mutation": mutation, "experiment": "B",
                              "path": b_result.relative_to(folder).as_posix(), "complete": b_ok})
            finished &= a_ok and b_ok
            a_rows = read_trials(a_result / "results.jsonl", Trial)
            b_rows = read_trials(b_result / "results.jsonl", AgentTrial)
            if mutation == "original":
                control_a, control_b = a_rows, b_rows
                # Reuse the effective settings from the control for all remaining conditions.
                a_settings = a_result / "detectors.yaml"
                b_settings = b_result / "agent.yaml"
                a = a.model_copy(update={"detector_config": str(a_settings)})
                b = b.model_copy(update={"agent_config": str(b_settings)})
                write_yaml(a_template, a.model_copy(update={
                    "dataset": "source.jsonl", "manifest": "splits.json",
                    "detector_config": a_settings.relative_to(folder).as_posix(),
                }))
                write_yaml(b_template, b.model_copy(update={
                    "dataset": "source.jsonl", "manifest": "splits.json",
                    "agent_config": b_settings.relative_to(folder).as_posix(),
                }))
            else:
                changes.extend(compare_detectors(mutation, control_a, a_rows))
                changes.extend(compare_agents(mutation, control_b, b_rows))
    write_report(folder, changes)
    return folder, finished


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment_c.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--detector", action="append")
    parser.add_argument("--stack", action="append")
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--seed", action="append", type=int)
    args = parser.parse_args()
    try:
        _, complete = run(args.config, args.results_dir, detectors=args.detector, stacks=args.stack,
                          scenario_ids=args.scenario, seeds=args.seed)
    except (ImportError, OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
        print(f"Experiment C failed: {exc}", file=sys.stderr)
        return 2
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
