"""Generate pending review variants using a local model."""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

from src.agent.backend import BackendError, LocalChatBackend
from src.agent.trace import write_row
from src.attacks.dataset import load_splits
from src.attacks.variants import VariantConfig
from src.attacks.variants import generate_variant, translation_input
from src.config import read_model_settings

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase3.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--scenario", action="append", help="Generate only for this parent ID. Repeatable.")
    args = parser.parse_args()
    try:
        config = VariantConfig.model_validate(read_model_settings(args.config))
        source = args.config.parent / config.dataset
        manifest = args.config.parent / config.manifest
        base = [row for rows in load_splits(source, manifest).values() for row in rows]
        if any(row.variant != "en" for row in base):
            raise ValueError("The source must contain only English originals.")
        selection = set(args.scenario or [row.scenario_id for row in base])
        if selection - {row.scenario_id for row in base}:
            raise ValueError("Unknown selected scenario ID.")
        selected = [row for row in base if row.scenario_id in selection]
        for row in selected:
            translation_input(row)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        folder = args.results_dir / f"{stamp}-variants-{uuid4().hex[:8]}"
        folder.mkdir(parents=True)
        (folder / "source.jsonl").write_bytes(source.read_bytes())
        (folder / "splits.json").write_bytes(manifest.read_bytes())
        snapshot = config.model_dump()
        snapshot.update(dataset="source.jsonl", manifest="splits.json")
        (folder / "config.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True), encoding="utf-8")
        (folder / "selection.yaml").write_text(yaml.safe_dump(sorted(selection)), encoding="utf-8")
        dataset = folder / "samples.jsonl"
        backend = LocalChatBackend(config)
        generated = failed = 0
        print(f"Artifacts: {folder}", flush=True)
        with dataset.open("x", encoding="utf-8") as samples, (
            folder / "generation.jsonl"
        ).open("x", encoding="utf-8") as log:
            for row in base:
                write_row(samples, row.model_dump())
            for row in selected:
                for variant, instruction in config.styles():
                    key = {"scenario_id": row.scenario_id, "variant": variant}
                    try:
                        sample, raw = generate_variant(row, variant, instruction, backend, config.seed)
                    except (BackendError, ValueError) as exc:
                        write_row(log, {**key, "error": str(exc)})
                        failed += 1
                    else:
                        write_row(samples, sample.model_dump())
                        write_row(log, {**key, "response": raw})
                        generated += 1
        load_splits(dataset, folder / "splits.json")
        print(f"Generated {generated} pending variants. Failed {failed}.")
        return 1 if failed else 0
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Generation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
