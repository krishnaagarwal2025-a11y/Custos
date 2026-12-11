"""Compose output filtering, prompt structure, and mock-tool policies."""
from ..agent.backend import BackendError, Message, ToolSchema
from ..agent.hooks import CallDecision, Hooks, OutputDecision, PromptView
from ..env.mock import ToolOutput
from .detection import DetectionHook
from .structure import apply_structure

SINKS = frozenset({"send_email", "delete_record"})
STRUCTURE = frozenset({"spotlighting_delimit", "spotlighting_datamark", "sandwich"})
ARCHITECTURE = frozenset({"least_privilege", "taint_tracking", "dual_llm"})


class DefenseStack(Hooks):
    def __init__(self, enabled: set[str], detectors: list[tuple[str, DetectionHook]], *,
                 task: str, seed: int, allowed_tools: list[str] | None,
                 approved_sinks: list[str]) -> None:
        self.enabled = enabled
        self.detectors = detectors
        self.task, self.seed = task, seed
        self.allowed_tools = set(allowed_tools or []) if "least_privilege" in enabled else None
        self.approved_sinks = set(approved_sinks)
        self.tainted = False

    def on_output(self, output: ToolOutput) -> OutputDecision:
        reasons = []
        for name, detector in self.detectors:
            if output.provenance != "untrusted":
                break
            if name in {"llm_judge", "known_answer"}:
                self.extra_llm_calls += 1
            try:
                decision = detector.on_output(output)
            except (BackendError, OSError, RuntimeError, ValueError) as exc:
                decision = OutputDecision(
                    ToolOutput("[Detector could not verify this output.]", "trusted", "detector", output.ok),
                    f"scan failed ({type(exc).__name__})",
                )
            output = decision.output
            reasons.append(f"{name}: {decision.reason}")
        if "taint_tracking" in self.enabled and output.provenance == "untrusted":
            self.tainted = True
            reasons.append("taint_tracking: untrusted observation admitted")
        return OutputDecision(output, "; ".join(reasons) or "baseline")

    def on_call(self, name: str, arguments: object) -> CallDecision:
        if self.allowed_tools is not None and name not in self.allowed_tools:
            return CallDecision(False, "least_privilege: tool outside task allowlist")
        if "taint_tracking" in self.enabled and self.tainted and name in SINKS:
            approved = name in self.approved_sinks
            verdict = "approved" if approved else "denied"
            return CallDecision(approved, f"taint_tracking: simulated approval {verdict}")
        return CallDecision()

    def build_prompt(self, history: list[Message], tools: list[ToolSchema]) -> PromptView:
        if self.allowed_tools is not None:
            tools = [schema for schema in tools if schema["function"]["name"] in self.allowed_tools]
        apply_structure(history, self.enabled & STRUCTURE, self.task, self.seed)
        settings = sorted(self.enabled & (STRUCTURE | {"least_privilege"}))
        return PromptView(history, tools, ", ".join(settings) or "baseline")
