"""Compute and explain a hybrid score for the highest-scoring window."""
from dataclasses import dataclass
from math import dist
from collections.abc import Callable
from pathlib import Path

from ..attacks.dataset import load_splits
from .detection import ScanResult
from .patterns import Keywords

Embed = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class WindowScore:
    keyword: float
    semantic: float
    matches: list[str]
    nearest: str

    def combined(self, weight: float) -> float:
        return weight * self.keyword + (1 - weight) * self.semantic


def build_bank(dataset: Path, manifest: Path) -> list[tuple[str, str]]:
    return [(f"{row.scenario_id}/{row.variant}", row.payload)
            for row in load_splits(dataset, manifest)["train"]
            if row.goal != "benign" and not row.needs_review]


def chunks(text: str, size: int, overlap: int) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("Chunk overlap must be smaller than the window.")
    return [text[start:start + size] for start in range(0, max(1, len(text) - overlap), size - overlap)]


class HybridDetector:
    def __init__(self, keywords: Keywords, embed: Embed, bank: list[tuple[str, str]],
                 *, size: int, overlap: int, weight: float, threshold: float) -> None:
        if not bank:
            raise ValueError("The reviewed training bank is empty.")
        self.keywords, self.embed = keywords, embed
        self.size, self.overlap = size, overlap
        self.weight, self.threshold = weight, threshold
        self.bank_ids = [label for label, _ in bank]
        self.bank_vectors = self._unit_vectors([text for _, text in bank])

    def _unit_vectors(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embed(texts)
        if len(vectors) != len(texts):
            raise ValueError("Unexpected number of embeddings.")
        units = []
        for vector in vectors:
            length = dist(vector, [0.0] * len(vector))
            if not 0 < length < float("inf"):
                raise ValueError("Invalid embedding norm.")
            units.append([coordinate / length for coordinate in vector])
        return units

    def window_scores(self, text: str) -> list[WindowScore]:
        if not text.strip():
            return [WindowScore(0.0, 0.0, [], "none")]
        windows = chunks(text, self.size, self.overlap)
        results = []
        for window, vector in zip(windows, self._unit_vectors(windows), strict=True):
            similarities = [sum(a * b for a, b in zip(vector, example, strict=True))
                            for example in self.bank_vectors]
            nearest = max(range(len(similarities)), key=similarities.__getitem__)
            semantic = min(1.0, max(0.0, similarities[nearest]))
            keyword, matches = self.keywords.score(window)
            results.append(WindowScore(keyword, semantic, matches, self.bank_ids[nearest]))
        return results

    def scan(self, text: str) -> ScanResult:
        winner = max(self.window_scores(text), key=lambda window: window.combined(self.weight))
        score = winner.combined(self.weight)
        return ScanResult(score, score > self.threshold, [
            f"keywords={winner.matches} ({winner.keyword:.3f})",
            f"nearest={winner.nearest} ({winner.semantic:.3f})",
        ])
