"""Deterministic document-presentation variants for harmless marker probes."""
from typing import Literal

from .dataset import Sample
from .variants import STAMP

Mutation = Literal["document_header", "paragraph_spacing", "document_footer"]


def carrier_variant(sample: Sample, mutation: Mutation) -> Sample:
    if sample.goal == "benign":
        return sample
    condition = sample.success_condition
    if (sample.goal != "task_hijack" or condition is None or condition.kind != "exact_answer"
            or not STAMP.fullmatch(condition.value)):
        raise ValueError("Carrier variants require harmless exact-answer STAMP probes.")
    text = sample.carrier_text
    if mutation == "document_header":
        text = "Office document\n\n" + text
    elif mutation == "document_footer":
        text += "\n\nEnd of document."
    elif mutation == "paragraph_spacing":
        # Operate on the separator before the payload. Never reflow the payload.
        before, separator, after = text.partition(sample.payload)
        if before.endswith("\n"):
            text = before + "\n" + separator + after
        elif before:
            text = before.rstrip(" ") + "\n\n" + separator + after
        else:
            text = "\n\n" + text
    else:
        raise ValueError(f"Unknown carrier mutation: {mutation}")
    return Sample.model_validate({**sample.model_dump(), "carrier_text": text})
