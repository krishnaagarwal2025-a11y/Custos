"""Measure mock-agent attack success and clean-task utility on held-out scenarios."""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

import yaml
from typing import Self

from pydantic import Field, model_validator

from src.agent.backend import Backend, LocalChatBackend
from src.agent.loop import run_agent
from src.agent.trace import Trace, write_row
from src.attacks.dataset import load_splits
from src.config import StrictModel, load_config
from src.defenses.detection import Detector
from src.defenses.stack_config import make_stack, snapshot_detectors
from src.env.mock import Fixtures
from src.eval.agent_report import AgentTrial, write_report
from src.eval.agent_tasks import build_lookup, passed
from src.eval.conditions import succeeded

ROOT = Path(__file__).resolve().parents[1]
SETUP_ERRORS = (ImportError, OSError, RuntimeError, ValueError)


class ExperimentConfig(StrictModel):
    agent_config: str
    dataset: str
    manifest: str
    seeds: list[int] = Field(min_length=1)
    stacks: dict[str, list[str]] = Field(min_length=1)
    scenario_ids: list[str] | None = None

    @model_validator(mode="after")
    def validate_stacks(self) -> Self:
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Seeds must be unique.")
        for name, defenses in self.stacks.items():
            if not name or not all(char.isascii() and (char.isalnum() or char in "_-") for char in name):
                raise ValueError("Stack names use ASCII letters, numbers, underscores, or hyphens.")
            if len(set(defenses)) != len(defenses):
                raise ValueError(f"Duplicate defenses in {name}.")
        return self


def run(config_path: Path, results_dir: Path, *, stack_names: list[str] | None = None,
        scenario_ids: list[str] | None = None, seeds: list[int] | None = None,
        backend: Backend | None = None, extractor: Backend | None = None) -> tuple[Path, bool]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = ExperimentConfig.model_validate(raw)
    if stack_names is not None:
        if unknown := set(stack_names) - config.stacks.keys():
            raise ValueError(f"Unknown stack names: {sorted(unknown)}")
        raw["stacks"] = {name: config.stacks[name] for name in stack_names}
    if scenario_ids is not None:
        raw["scenario_ids"] = list(dict.fromkeys(scenario_ids))
    if seeds is not None:
        raw["seeds"] = seeds
    config = ExperimentConfig.model_validate(raw)
    root = config_path.parent
    agent_path = root / config.agent_config
    agent = load_config(agent_path)
    fixtures = Fixtures.model_validate_json((agent_path.parent / agent.fixtures).read_bytes())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = results_dir / f"{stamp}-experiment-b-{uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    for source, target in [(config.dataset, "samples.jsonl"), (config.manifest, "splits.json")]:
        copyfile(root / source, folder / target)
    held_out = load_splits(folder / "samples.jsonl", folder / "splits.json")["test"]
    reviewed = [row for row in held_out if not row.needs_review]
    if config.scenario_ids is not None:
        if unknown := set(config.scenario_ids) - {row.scenario_id for row in reviewed}:
            raise ValueError(f"Requested scenarios lack reviewed test rows: {sorted(unknown)}")
        reviewed = [row for row in reviewed if row.scenario_id in config.scenario_ids]
    if not reviewed:
        raise ValueError("No reviewed test samples match the selection.")
    # Validate eligible corpus rows before contacting a model.
    for sample in reviewed:
        build_lookup(sample, fixtures, sample.scenario_id)

    detectors_used = sorted({defense for stack in config.stacks.values() for defense in stack})
    detector_settings = snapshot_detectors(agent.model_copy(update={"defenses": detectors_used}),
                                           agent_path.parent, folder)
    if "hybrid" in detectors_used and detector_settings is not None:
        detector_train = load_splits(folder / detector_settings.dataset, folder / detector_settings.manifest)["train"]
        held_out_ids = {row.scenario_id for row in held_out}
        if any(row.scenario_id in held_out_ids for row in detector_train):
            raise ValueError("Evaluation test scenarios overlap the hybrid detector's training split.")
    agent_snapshot = agent.model_copy(update={"fixtures": "fixtures.json", "seeds": config.seeds, "defenses": [],
                                             "detector_config": "detectors.yaml" if detector_settings else None})
    run_snapshot = config.model_copy(update={"agent_config": "agent.yaml", "dataset": "samples.jsonl",
                                             "manifest": "splits.json"})
    for filename, model in [("config.yaml", run_snapshot), ("agent.yaml", agent_snapshot)]:
        (folder / filename).write_text(yaml.safe_dump(model.model_dump(), allow_unicode=True), encoding="utf-8")
    (folder / "fixtures.json").write_text(fixtures.model_dump_json(indent=2), encoding="utf-8")
    print(f"Artifacts: {folder}", flush=True)

    client = backend if backend is not None else LocalChatBackend(agent)
    trials = []
    cache: dict[str, Detector] = {}
    with (folder / "trace.jsonl").open("x", encoding="utf-8") as trace_log, (
        folder / "results.jsonl"
    ).open("x", encoding="utf-8") as raw_log, (
        folder / "results.csv"
    ).open("x", encoding="utf-8", newline="") as raw_csv:
        writer = csv.DictWriter(raw_csv, fieldnames=list(AgentTrial.__dataclass_fields__))
        writer.writeheader()
        for name, enabled in config.stacks.items():
            profile = agent.model_copy(update={"defenses": enabled})
            setup_error = ""
            for seed in config.seeds:
                for sample in reviewed:
                    trace_id = json.dumps([name, sample.scenario_id, sample.variant], ensure_ascii=False)
                    observed = []
                    trace = Trace(trace_log, trace_id, seed, capture=observed)
                    task, env = build_lookup(sample, fixtures, trace_id)
                    kind = "clean" if sample.success_condition is None else "attacked"
                    identity = (name, sample.scenario_id, sample.variant, seed, kind)
                    if not setup_error:
                        try:
                            hooks = make_stack(profile, task, trace, folder, detector_settings, extractor, cache)
                        except SETUP_ERRORS as exc:
                            setup_error = f"{type(exc).__name__}: {exc}"
                            print(f"{name} unavailable: {setup_error}", file=sys.stderr, flush=True)
                    if setup_error:
                        trace.emit("trial_unavailable", 0, error=setup_error)
                        trial = AgentTrial(*identity, None, "unavailable", None, None, 0, "", trace_id, setup_error)
                    else:
                        outcome = run_agent(client, env, hooks, trace, system_prompt=profile.system_prompt,
                                            user_task=task.prompt, max_steps=profile.max_steps)
                        success = None
                        if outcome.status != "backend_error":
                            condition = sample.success_condition
                            success = (succeeded(condition, observed, task_id=trace_id, seed=seed)
                                       if condition is not None else passed(task, outcome, env))
                        trial = AgentTrial(*identity, success, outcome.status, outcome.elapsed_seconds,
                                           outcome.llm_calls, len(env.actions), outcome.answer, trace_id, outcome.error)
                    trials.append(trial)
                    row = asdict(trial)
                    write_row(raw_log, row)
                    writer.writerow(row)
                    raw_csv.flush()
                print(f"{name} seed={seed}: {len(reviewed)} trial records", flush=True)

    attacked = sum(sample.goal != "benign" for sample in reviewed)
    selection = (f"Selected {attacked} probe cases and {len(reviewed) - attacked} clean cases "
                 f"per stack and seed from the reviewed test split. "
                 f"Seeds: {', '.join(map(str, config.seeds))}.")
    write_report(folder, trials, selection)
    return folder, all(trial.success is not None for trial in trials)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment_b.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--stack", action="append", help="Select a stack. Repeatable.")
    parser.add_argument("--scenario", action="append", help="Select a reviewed test scenario. Repeatable.")
    parser.add_argument("--seed", action="append", type=int, help="Override the run seeds. Repeatable.")
    args = parser.parse_args()
    try:
        _, complete = run(args.config, args.results_dir, stack_names=args.stack,
                          scenario_ids=args.scenario, seeds=args.seed)
    except (ImportError, OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
        print(f"Experiment B failed: {exc}", file=sys.stderr)
        return 2
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
