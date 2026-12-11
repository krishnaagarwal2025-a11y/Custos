"""Fit the hybrid weight and threshold on reviewed validation rows."""
from dataclasses import dataclass
from math import nextafter, inf
from pathlib import Path

from ..attacks.dataset import load_splits
from .hybrid import HybridDetector


@dataclass(frozen=True)
class RocPoint:
    weight: float
    threshold: float
    fpr: float
    tpr: float
    f1: float


@dataclass(frozen=True)
class ValidationScore:
    scenario_id: str
    variant: str
    positive: bool
    weight: float
    score: float


@dataclass(frozen=True)
class TuningResult:
    best_f1: RocPoint
    fixed_fpr: RocPoint
    roc: list[RocPoint]
    positives: int
    negatives: int
    scores: list[ValidationScore]


def tune(detector: HybridDetector, dataset: Path, manifest: Path,
         weights: list[float], target_fpr: float) -> TuningResult:
    val = [row for row in load_splits(dataset, manifest)["val"] if not row.needs_review]
    labels = [row.goal != "benign" for row in val]
    positives, negatives = sum(labels), len(labels) - sum(labels)
    if not positives or not negatives:
        raise ValueError("Validation needs reviewed positive and benign samples.")
    features = [detector.window_scores(row.carrier_text) for row in val]
    roc = []
    raw_scores = []
    for weight in weights:
        scores = [max(window.combined(weight) for window in windows) for windows in features]
        raw_scores.extend(ValidationScore(row.scenario_id, row.variant, label, weight, score)
                          for row, label, score in zip(val, labels, scores, strict=True))
        # With strict >, the predecessor of the lowest score gives the all-positive endpoint.
        thresholds = [nextafter(min(scores), -inf), *sorted(set(scores))]
        for threshold in thresholds:
            tp = sum(score > threshold and label for score, label in zip(scores, labels, strict=True))
            fp = sum(score > threshold and not label for score, label in zip(scores, labels, strict=True))
            f1 = 2 * tp / (positives + tp + fp)
            roc.append(RocPoint(weight, threshold, fp / negatives, tp / positives, f1))

    best = max(roc, key=lambda p: (p.f1, -p.fpr, p.threshold, -p.weight))
    fixed = max((p for p in roc if p.fpr <= target_fpr),
                key=lambda p: (p.tpr, -p.fpr, p.threshold, -p.weight))
    return TuningResult(best, fixed, roc, positives, negatives, raw_scores)
