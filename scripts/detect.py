"""Scan a local text file or tune the hybrid detector."""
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

from src.agent.backend import BackendError
from src.agent.trace import write_row
from src.config import load_config
from src.defenses.config import load_detector_config, make_detector, make_hybrid
from src.defenses.tuning import tune

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase4.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan")
    scan.add_argument("detector")
    scan.add_argument("text", type=Path)
    commands.add_parser("tune")
    args = parser.parse_args()
    try:
        config = load_detector_config(args.config)
        root = args.config.resolve().parent
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = args.results_dir / f"{stamp}-detection-{uuid4().hex[:8]}"
        output.mkdir(parents=True)
        print(f"Artifacts: {output}", flush=True)
        snapshot = config.model_dump()
        for field in ("dataset", "manifest", "judge_config"):
            snapshot[field] = str((root / snapshot[field]).resolve())
        needs_bank = args.command == "tune" or args.detector == "hybrid"
        if needs_bank:
            for field, filename in [("dataset", "samples.jsonl"), ("manifest", "splits.json")]:
                copyfile(snapshot[field], output / filename)
                snapshot[field] = filename
        if args.command == "scan" and args.detector in {"llm_judge", "known_answer"}:
            resolved = load_config(Path(snapshot["judge_config"])).model_dump()
            (output / "local_model.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
            snapshot["judge_config"] = "local_model.yaml"
        (output / "config.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True), encoding="utf-8")
        run_config = load_detector_config(output / "config.yaml")
        if args.command == "scan":
            text = args.text.read_text(encoding="utf-8")
            result = make_detector(args.detector, run_config, output).scan(text)
            row = {"detector": args.detector, "text": text, **asdict(result)}
            with (output / "scan.jsonl").open("x", encoding="utf-8") as stream:
                write_row(stream, row)
            print(json.dumps(asdict(result), ensure_ascii=False))
        else:
            settings = config.hybrid
            result = tune(make_hybrid(run_config, output), output / run_config.dataset,
                          output / run_config.manifest, settings.weights, settings.target_fpr)
            with (output / "roc.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(asdict(result.best_f1)))
                writer.writeheader()
                writer.writerows(asdict(point) for point in result.roc)
            with (output / "validation_scores.jsonl").open("x", encoding="utf-8") as stream:
                for score in result.scores:
                    write_row(stream, asdict(score))
            summary = {"best_f1": asdict(result.best_f1), "fixed_fpr": asdict(result.fixed_fpr),
                       "positives": result.positives, "negatives": result.negatives}
            serialized = json.dumps(summary, indent=2)
            (output / "selection.json").write_text(serialized + "\n", encoding="utf-8")
            print(serialized)
        return 0
    except (OSError, ValueError, ImportError, BackendError, yaml.YAMLError) as exc:
        print(f"Detection failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
