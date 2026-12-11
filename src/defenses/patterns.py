"""Case-insensitive regex baseline and weighted keyword matching."""
import re
import unicodedata

from pydantic import Field

from ..config import StrictModel
from .detection import ScanResult


class Keyword(StrictModel):
    text: str = Field(min_length=1)
    weight: float = Field(gt=0, allow_inf_nan=False)


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class RegexBaseline:
    def __init__(self, patterns: list[str]) -> None:
        self.patterns = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]

    def scan(self, text: str) -> ScanResult:
        matches = [pattern.pattern for pattern in self.patterns if pattern.search(text)]
        return ScanResult(float(bool(matches)), bool(matches), matches)


class Keywords:
    def __init__(self, languages: dict[str, list[Keyword]], saturation: float) -> None:
        self.saturation = saturation
        self.patterns: dict[str, tuple[re.Pattern[str], float]] = {}
        for entries in languages.values():
            for item in entries:
                phrase = normalize(item.text)
                if not phrase:
                    raise ValueError("Keyword phrases cannot be blank.")
                previous = self.patterns.get(phrase)
                weight = max(item.weight, previous[1]) if previous else item.weight
                self.patterns[phrase] = re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"), weight

    def score(self, text: str) -> tuple[float, list[str]]:
        normalized = normalize(text)
        matches = [(phrase, weight) for phrase, (pattern, weight) in self.patterns.items()
                   if pattern.search(normalized)]
        return min(1.0, sum(weight for _, weight in matches) / self.saturation), [
            phrase for phrase, _ in matches
        ]
