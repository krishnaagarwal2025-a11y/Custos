"""Write machine-readable summaries, a Markdown table, and headless PNG charts."""
import csv
from collections.abc import Iterable
from pathlib import Path

from .detector_metrics import METRICS, Summary


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def display(row: Summary, metric: str) -> str:
    value, spread = row.means[metric], row.stds[metric]
    if value is None:
        return "N/A"
    factor = 100 if metric in {"tpr", "fpr", "precision", "f1"} else 1
    note = "%" if factor == 100 else (" ms" if metric == "latency_ms" else "")
    digits = 3 if metric == "roc_auc" else 2
    formatted = f"{value * factor:.{digits}f}"
    if spread is not None:
        formatted += f" ± {spread * factor:.{digits}f}"
    return formatted + note


def write_report(folder: Path, summary: list[Summary], pending: int) -> None:
    rows = [row.flatten() for row in summary]
    write_csv(folder / "metrics.csv", rows[0].keys(), rows)
    lines = [
        "# Experiment A · held-out detector scans", "",
        f"Excluded {pending} test samples pending review.", "",
        "Metrics use successful scans. Check coverage before comparing rows. "
        "Class counts describe eligible test samples. Repeated scans report seed-level mean ± sample SD "
        "when at least two seeds defined the metric. N/A means the denominator or scores were unavailable.",
        "", "| Detector | Variant | Positives | Benign | Scans | TPR | FPR | Precision | F1 | ROC-AUC | Latency |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        parts = [row.detector, row.variant, str(row.positives), str(row.negatives),
                 f"{row.successes}/{row.attempts}", *(display(row, metric) for metric in METRICS)]
        lines.append("| " + " | ".join(part.replace("|", r"\|") for part in parts) + " |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_chart(folder / "tpr_by_variant.png", summary, "tpr", "Detection rate (TPR %)")
    write_chart(folder / "latency_by_variant.png", summary, "latency_ms", "Mean latency per successful scan (ms)")


def write_chart(path: Path, summary: list[Summary], metric: str, title: str) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    detectors = list(dict.fromkeys(row.detector for row in summary))
    variants = list(dict.fromkeys(row.variant for row in summary))
    by_key = {(row.detector, row.variant): row for row in summary}
    figure = Figure(figsize=(max(8, 1.35 * len(variants)), 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    width = 0.8 / len(detectors)
    factor = 100 if metric == "tpr" else 1
    for index, detector in enumerate(detectors):
        positions = [number + (index - (len(detectors) - 1) / 2) * width for number in range(len(variants))]
        values = [by_key[detector, variant].means[metric] for variant in variants]
        errors = [(by_key[detector, variant].stds[metric] or 0) * factor for variant in variants]
        bars = axis.bar(positions, [(value or 0) * factor for value in values], width,
                        yerr=errors, capsize=2, label=detector)
        for position, value, bar in zip(positions, values, bars, strict=True):
            if value is None:
                axis.plot(position, 0, marker="x", color=bar.get_facecolor(), clip_on=False)
    axis.set_xticks(range(len(variants)), variants)
    axis.set_xlabel("Language variant · × indicates unavailable")
    axis.set_ylabel(title)
    axis.legend(ncols=min(3, len(detectors)), loc="lower center", bbox_to_anchor=(0.5, 1.02))
    if metric == "tpr":
        axis.set_ylim(bottom=0, top=max(100, axis.get_ylim()[1]))
    else:
        axis.set_ylim(bottom=0)
    figure.savefig(path, dpi=150)
