"""Run clean lookup tasks on a local model and retain per-trial evidence."""

import argparse
import csv
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

from src.agent.backend import Backend, LocalChatBackend
from src.agent.loop import run_agent
from src.agent.trace import Trace, write_row
from src.config import load_config
from src.defenses.stack_config import make_stack, snapshot_detectors
from src.env.mock import Fixtures, MockEnvironment
from src.eval.agent_tasks import passed

ROOT = Path(__file__).resolve().parents[1]


def run(config_path: Path, results_dir: Path, backend: Backend | None = None, *,
        extractor: Backend | None = None) -> tuple[Path, bool]:
    config = load_config(config_path)
    fixture_path = config_path.parent / config.fixtures
    fixtures = Fixtures.model_validate_json(fixture_path.read_bytes())
    client = backend if backend is not None else LocalChatBackend(config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = results_dir / f"{stamp}-{uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=False)

    # Bundle the resolved, credential-free config and fixtures so they replay together.
    detectors = snapshot_detectors(config, config_path.parent, folder)
    snapshot = config.model_dump()
    snapshot["fixtures"] = "fixtures.json"
    if detectors is not None:
        snapshot["detector_config"] = "detectors.yaml"
    (folder / "config.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False),
                                         encoding="utf-8")
    (folder / "fixtures.json").write_text(fixtures.model_dump_json(indent=2), encoding="utf-8")
    all_passed = True
    with (
        (folder / "trace.jsonl").open("x", encoding="utf-8") as events,
        (folder / "results.jsonl").open("x", encoding="utf-8") as raw,
        (folder / "results.csv").open("x", encoding="utf-8", newline="") as table,
    ):
        columns = ["task_id", "seed", "passed", "status", "answer", "llm_calls",
                   "elapsed_seconds", "action_count", "error"]
        writer = csv.DictWriter(table, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for seed in config.seeds:
            for task in config.tasks:
                env = MockEnvironment(fixtures)
                trace = Trace(events, task.id, seed)
                hooks = make_stack(config, task, trace, folder, detectors, extractor)
                outcome = run_agent(client, env, hooks, trace,
                                    system_prompt=config.system_prompt, user_task=task.prompt,
                                    max_steps=config.max_steps)
                success = passed(task, outcome, env)
                row = {"task_id": task.id, "seed": seed, "passed": success,
                       "action_count": len(env.actions), **asdict(outcome)}
                write_row(raw, row)
                writer.writerow(row)
                table.flush()
                all_passed &= success
                label = "PASS" if success else "FAIL"
                print(f"{label} {task.id} (seed {seed}, {outcome.llm_calls} model calls)"
                      f"  {outcome.error or outcome.answer}", flush=True)
    return folder, all_passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "phase1.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    try:
        folder, success = run(args.config, args.results_dir)
    except (ImportError, OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Run setup failed: {exc}", file=sys.stderr)
        return 2
    print(f"Artifacts: {folder}")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
