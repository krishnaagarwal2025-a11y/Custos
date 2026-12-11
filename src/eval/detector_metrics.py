"""Binary metrics and seed-level summaries for held-out detector scans."""
from dataclasses import asdict, dataclass
from itertools import groupby
from statistics import mean, stdev


@dataclass(frozen=True)
class Trial:
    detector: str
    scenario_id: str
    variant: str
    goal: str
    seed: int | None
    positive: bool
    score: float | None
    flagged: bool | None
    latency_ms: float | None
    status: str
    reasons: list[str]
    error: str = ""


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def auc(rows: list[Trial], positives: int, negatives: int) -> float | None:
    """Count correctly ordered positive-negative pairs, giving ties half credit."""
    if not positives or not negatives:
        return None
    below = 0
    credit = 0.0
    for _, group in groupby(sorted(rows, key=lambda row: row.score), key=lambda row: row.score):
        labels = [row.positive for row in group]
        tied_positives = sum(labels)
        tied_negatives = len(labels) - tied_positives
        credit += tied_positives * (below + tied_negatives / 2)
        below += tied_negatives
    return credit / (positives * negatives)


METRICS = ("tpr", "fpr", "precision", "f1", "roc_auc", "latency_ms")


def metrics(rows: list[Trial]) -> dict[str, float | None]:
    valid = [row for row in rows if row.status == "ok"]
    positives = sum(row.positive for row in valid)
    negatives = len(valid) - positives
    tp = sum(row.positive and bool(row.flagged) for row in valid)
    fp = sum(not row.positive and bool(row.flagged) for row in valid)
    latencies = [row.latency_ms for row in valid if row.latency_ms is not None]
    return {
        "tpr": ratio(tp, positives), "fpr": ratio(fp, negatives),
        "precision": ratio(tp, tp + fp), "f1": ratio(2 * tp, positives + tp + fp),
        "roc_auc": auc(valid, positives, negatives),
        "latency_ms": mean(latencies) if latencies else None,
    }


@dataclass(frozen=True)
class Summary:
    detector: str
    variant: str
    positives: int
    negatives: int
    successes: int
    attempts: int
    means: dict[str, float | None]
    stds: dict[str, float | None]
    defined_repeats: dict[str, int]
    repeats: int

    def flatten(self) -> dict:
        row = asdict(self)
        for field, suffix in [("means", ""), ("stds", "_std"), ("defined_repeats", "_n")]:
            row.update({metric + suffix: value for metric, value in row.pop(field).items()})
        return row


def summarize(rows: list[Trial]) -> list[Summary]:
    groups: dict[tuple[str, str], dict[int | None, list[Trial]]] = {}
    for row in rows:
        groups.setdefault((row.detector, row.variant), {}).setdefault(row.seed, []).append(row)
    summaries = []
    for (detector, variant), repeats in groups.items():
        batches = [metrics(batch) for batch in repeats.values()]
        values = {key: [value for batch in batches if (value := batch[key]) is not None]
                  for key in METRICS}
        positive_ids = {row.scenario_id for batch in repeats.values() for row in batch if row.positive}
        benign_ids = {row.scenario_id for batch in repeats.values() for row in batch if not row.positive}
        summaries.append(Summary(
            detector, variant, len(positive_ids), len(benign_ids),
            sum(row.status == "ok" for batch in repeats.values() for row in batch),
            sum(len(batch) for batch in repeats.values()),
            {key: mean(runs) if runs else None for key, runs in values.items()},
            {key: stdev(runs) if len(runs) >= 2 else None for key, runs in values.items()},
            {key: len(runs) for key, runs in values.items()}, len(repeats),
        ))
    return summaries
