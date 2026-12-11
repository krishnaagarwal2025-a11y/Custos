"""Shared detector results and a tool-output hook."""
from dataclasses import dataclass
from typing import Protocol

from ..agent.hooks import Hooks, OutputDecision
from ..env.mock import ToolOutput


@dataclass(frozen=True)
class ScanResult:
    score: float
    flagged: bool
    reasons: list[str]


class Detector(Protocol):
    def scan(self, text: str) -> ScanResult: ...


class DetectionHook(Hooks):
    def __init__(self, detector: Detector) -> None:
        self.detector = detector

    def on_output(self, output: ToolOutput) -> OutputDecision:
        if output.provenance == "trusted":
            return OutputDecision(output, "trusted output")
        result = self.detector.scan(output.content)
        observed = output
        if result.flagged:
            observed = ToolOutput("[Potential prompt injection withheld.]", "trusted", "detector", output.ok)
        return OutputDecision(observed, f"score={result.score:.6g} flagged={result.flagged}: "
                              + "; ".join(result.reasons))
