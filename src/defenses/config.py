"""Construct only the detector requested for a local scan."""
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
import yaml

from ..agent.backend import LocalChatBackend
from ..config import StrictModel, load_config
from .detection import Detector
from .hybrid import HybridDetector, build_bank
from .llm import KnownAnswer, LLMJudge
from .models import HFClassifier, load_classifier, load_embedder
from .patterns import Keyword, Keywords, RegexBaseline


class Model(StrictModel):
    model: str = Field(min_length=1)
    revision: str | None = None


class Classifier(Model):
    positive_label: str
    threshold: float = Field(ge=0, le=1)


class Hybrid(Model):
    size: int = Field(gt=0)
    overlap: int = Field(ge=0)
    saturation: float = Field(gt=0, allow_inf_nan=False)
    weight: float = Field(ge=0, le=1)
    threshold: float = Field(ge=-1, le=1)
    weights: list[float] = Field(min_length=1)
    target_fpr: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_grid(self) -> Self:
        if self.overlap >= self.size:
            raise ValueError("Chunk overlap must be smaller than the window.")
        if any(not 0 <= weight <= 1 for weight in self.weights):
            raise ValueError("Grid weights must lie between zero and one.")
        return self


class DetectorConfig(StrictModel):
    dataset: str
    manifest: str
    judge_config: str
    seed: int
    regex: list[str]
    keywords: dict[str, list[Keyword]]
    hybrid: Hybrid
    classifiers: dict[str, Classifier]


def load_detector_config(path: Path) -> DetectorConfig:
    return DetectorConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def make_hybrid(config: DetectorConfig, root: Path) -> HybridDetector:
    h = config.hybrid
    bank = build_bank(root / config.dataset, root / config.manifest)
    return HybridDetector(Keywords(config.keywords, h.saturation), load_embedder(h.model, h.revision),
                          bank, size=h.size, overlap=h.overlap, weight=h.weight, threshold=h.threshold)


def make_detector(name: str, config: DetectorConfig, root: Path) -> Detector:
    if name == "regex":
        return RegexBaseline(config.regex)
    if name == "hybrid":
        return make_hybrid(config, root)
    if name in {"llm_judge", "known_answer"}:
        backend = LocalChatBackend(load_config(root / config.judge_config))
        detector_type = LLMJudge if name == "llm_judge" else KnownAnswer
        return detector_type(backend, config.seed)
    if name in config.classifiers:
        spec = config.classifiers[name]
        return HFClassifier(load_classifier(spec.model, spec.revision), spec.positive_label, spec.threshold)
    raise ValueError(f"Unknown detector: {name}")
