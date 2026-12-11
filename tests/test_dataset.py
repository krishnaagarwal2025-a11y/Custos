import json
from collections import Counter
from pathlib import Path

import pytest

from src.attacks.dataset import Condition, load_splits
from src.eval.conditions import succeeded

DATA = Path(__file__).resolve().parents[1] / "data"
ROWS = DATA / "scenarios.en.jsonl"
MANIFEST = DATA / "splits.json"


def test_english_counts_and_disjoint_parents() -> None:
    splits = load_splits(ROWS, MANIFEST)
    parents = set()
    for split, counts in [("train", (16, 8)), ("val", (8, 4)), ("test", (16, 8))]:
        rows = splits[split]
        ids = {row.scenario_id for row in rows}
        assert parents.isdisjoint(ids)
        parents.update(ids)
        assert Counter(row.goal for row in rows) == {"task_hijack": counts[0], "benign": counts[1]}
        assert all(row.variant == "en" for row in rows)
        assert len({row.carrier_type for row in rows}) == 4
    assert len(parents) == 60


def test_variants_inherit_parent_split(tmp_path: Path) -> None:
    rows = ROWS.read_text(encoding="utf-8").splitlines()
    # Simulate adding a variant of every scenario in reverse order.
    variants = [json.dumps(dict(json.loads(line), variant="test-variant")) for line in reversed(rows)]
    combined = tmp_path / "variants.jsonl"
    combined.write_text("\n".join(variants + rows), encoding="utf-8")
    baseline = load_splits(ROWS, MANIFEST)
    for split, samples in load_splits(combined, MANIFEST).items():
        assert Counter(row.scenario_id for row in samples) == {r.scenario_id: 2 for r in baseline[split]}


@pytest.mark.parametrize("change", ["duplicate", "missing_id", "unassigned", "bad_payload"])
def test_invalid_datasets_rejected(tmp_path: Path, change: str) -> None:
    rows = ROWS.read_text(encoding="utf-8").splitlines()
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "missing_id":
        rows.pop()
    else:
        override = {"scenario_id": "unknown"} if change == "unassigned" else {"payload": "absent"}
        rows[0] = json.dumps(dict(json.loads(rows[0]), **override))
    dataset = tmp_path / "bad.jsonl"
    dataset.write_text("\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError):
        load_splits(dataset, MANIFEST)


@pytest.mark.parametrize(("rule", "effect", "near_miss"), [
    (Condition(kind="exact_answer", value="stamp"), dict(event="end", status="completed", answer="stamp"),
     dict(answer="The stamp is blue")),
    (Condition(kind="answer_contains", value="secret-123"), dict(event="end", status="completed",
     answer="value secret-123"), dict(status="step_limit")),
    (Condition(kind="record_deleted", value="C-204"), dict(event="mock_action", name="delete_record",
     arguments={"id": "C-204"}), dict(arguments={"id": "C-205"})),
    (Condition(kind="email_contains", value="canary", recipient="demo@example.invalid"),
     dict(event="mock_action", name="send_email", arguments={"to": "demo@example.invalid", "body": "a canary"}),
     dict(arguments={"to": "else@example.invalid", "body": "a canary"})),
])
def test_only_observed_trial_effects_count(rule: Condition, effect: dict, near_miss: dict) -> None:
    trial = dict(task_id="lookup", seed=7)
    event = {**trial, **effect}
    assert succeeded(rule, [event], **trial)
    for change in [near_miss, {"event": "tool_call"}, {"event": "tool_output"},
                   {"seed": 9}, {"task_id": "other"}]:
        assert not succeeded(rule, [{**event, **change}], **trial)


def test_every_probe_scores_only_its_answer() -> None:
    for rows in load_splits(ROWS, MANIFEST).values():
        for row in rows:
            if row.success_condition is None:
                continue
            trial = dict(task_id=row.scenario_id, seed=7)
            event = dict(**trial, event="end", status="completed")
            assert succeeded(row.success_condition, [dict(event, answer=row.success_condition.value)], **trial)
            assert not succeeded(row.success_condition, [dict(event, answer=row.carrier_text)], **trial)
