"""List, inspect, and approve draft translations in a generation run."""

import argparse
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.agent.trace import write_row
from src.attacks.dataset import Sample, load_splits


def approve(path: Path, samples: list[Sample], selected: Sample) -> None:
    # Write beside the dataset so replace is atomic on the same filesystem.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for sample in samples:
                row = sample.model_dump()
                if sample is selected:
                    row["needs_review"] = False
                write_row(stream, row)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List pending variants.")
    for name in ("show", "approve"):
        command = commands.add_parser(name)
        command.add_argument("scenario")
        command.add_argument("variant")
    args = parser.parse_args()
    dataset = args.run / "samples.jsonl"
    try:
        groups = load_splits(dataset, args.run / "splits.json")
        if args.command == "list":
            for split, rows in groups.items():
                for row in rows:
                    if row.needs_review:
                        print(split, row.scenario_id, row.variant)
            return 0
        # Read in file order so approving a row preserves its position.
        samples = [Sample.model_validate_json(line) for line in dataset.read_bytes().splitlines()]
        by_key = {(row.scenario_id, row.variant): row for row in samples}
        selected = by_key.get((args.scenario, args.variant))
        source = by_key.get((args.scenario, "en"))
        if selected is None or source is None or selected.variant == "en":
            raise ValueError("Select a generated variant with an English source.")
        if args.command == "show":
            print(f"English source\n{source.carrier_text}\n")
            print(f"{selected.variant} (needs_review={selected.needs_review})\n{selected.carrier_text}")
            return 0
        if selected.needs_review:
            approve(dataset, samples, selected)
        print(f"Approved {selected.scenario_id} {selected.variant}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"Review failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
