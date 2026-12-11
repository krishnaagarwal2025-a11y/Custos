"""Phase 1 passes data through each hook. The loop logs every decision."""

from dataclasses import dataclass

from ..env.mock import ToolOutput
from .backend import Message, ToolSchema


@dataclass
class PromptView:
    messages: list[Message]
    tools: list[ToolSchema]
    reason: str = "baseline"


@dataclass(frozen=True)
class CallDecision:
    allowed: bool = True
    reason: str = "baseline"


@dataclass(frozen=True)
class OutputDecision:
    output: ToolOutput
    reason: str = "baseline"


class Hooks:
    """Create a fresh instance per trial so future stateful policies stay isolated."""

    extra_llm_calls: int = 0

    def build_prompt(self, history: list[Message], tools: list[ToolSchema]) -> PromptView:
        return PromptView(history, tools)

    def on_call(self, name: str, arguments: object) -> CallDecision:
        return CallDecision()

    def on_output(self, output: ToolOutput) -> OutputDecision:
        return OutputDecision(output)

    def resolve_arguments(self, name: str, arguments: object) -> object:
        return arguments

    def resolve_answer(self, answer: str) -> str:
        return answer
