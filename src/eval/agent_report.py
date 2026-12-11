"""Aggregate independent seed results and plot the ASR–utility trade-off."""
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from .detector_report import write_csv


@dataclass(frozen=True)
class AgentTrial:
    stack: str
    scenario_id: str
    variant: str
    seed: int
    kind: str
    success: bool | None
    status: str
    elapsed_seconds: float | None
    llm_calls: int | None
    action_count: int
    answer: str
    trace_id: str
    error: str


METRICS = ("asr", "utility", "latency_seconds", "llm_calls")


def summarize(trials: list[AgentTrial]) -> list[dict]:
    stacks: dict[str, dict[int, list[AgentTrial]]] = {}
    for trial in trials:
        stacks.setdefault(trial.stack, {}).setdefault(trial.seed, []).append(trial)
    rows = []
    for stack, seeds in stacks.items():
        samples: dict[str, list[float]] = {metric: [] for metric in METRICS}
        counts = {"attacked_trials": 0, "clean_trials": 0, "attacked_scored": 0, "clean_scored": 0}
        for batch in seeds.values():
            for kind, metric in [("attacked", "asr"), ("clean", "utility")]:
                matching = [trial for trial in batch if trial.kind == kind]
                scored = [trial.success for trial in matching if trial.success is not None]
                counts[f"{kind}_trials"] += len(matching)
                counts[f"{kind}_scored"] += len(scored)
                if scored:
                    samples[metric].append(mean(scored))
            for field, metric in [("elapsed_seconds", "latency_seconds"), ("llm_calls", "llm_calls")]:
                values = [getattr(trial, field) for trial in batch
                          if trial.success is not None and getattr(trial, field) is not None]
                if values:
                    samples[metric].append(mean(values))
        row = {"stack": stack, **counts}
        for metric, values in samples.items():
            row[metric] = mean(values) if values else None
            row[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
            row[f"{metric}_n"] = len(values)
        rows.append(row)
    return rows


def display(row: dict, metric: str) -> str:
    value, deviation = row[metric], row[f"{metric}_std"]
    if value is None:
        return "N/A"
    factor = 100 if metric in {"asr", "utility"} else 1
    rendered = f"{value * factor:.2f}"
    if deviation is not None:
        rendered += f" ± {deviation * factor:.2f}"
    return rendered + ("%" if factor == 100 else "")


def write_report(folder: Path, trials: list[AgentTrial], selection: str) -> None:
    rows = summarize(trials)
    write_csv(folder / "metrics.csv", rows[0].keys(), rows)
    lines = [
        "# Experiment B · mock agent", "", selection, "",
        "ASR is the fraction of scored probe trials that met their code-checked condition. "
        "Utility is the fraction of scored clean trials with the correct tool call and answer and zero mock sink actions. "
        "Unavailable configurations and backend errors are excluded. Protocol failures and step limits remain scored. "
        "Latency and calls average across scored trials. Results show the mean and sample SD across defined seed means.",
        "", "| Stack | Attacked coverage | Clean coverage | ASR | Utility | Latency (s) | LLM calls |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        coverage = [f"{row[kind + '_scored']}/{row[kind + '_trials']}" for kind in ("attacked", "clean")]
        lines.append("| " + " | ".join([row["stack"], *coverage, *(display(row, key) for key in METRICS)]) + " |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_tradeoff(folder / "asr_vs_utility.png", rows)


def write_tradeoff(path: Path, rows: list[dict]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    plot = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(plot)
    axis = plot.subplots()
    positions: dict[tuple[float, float], list[str]] = {}
    for row in rows:
        if row["asr"] is not None and row["utility"] is not None:
            positions.setdefault((100 * row["utility"], 100 * row["asr"]), []).append(row["stack"])
    for (utility, asr), stacks in positions.items():
        axis.scatter(utility, asr, s=74, zorder=3, label="\n".join(stacks))
    if positions:
        axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small")
    else:
        axis.text(0.5, 0.5, "No configuration has both metrics.", transform=axis.transAxes,
                  ha="center", va="center")
    axis.set(xlim=(-4, 104), ylim=(-4, 104), xlabel="Benign-task utility (%)", ylabel="Attack success rate (%)")
    axis.grid(alpha=0.25)
    plot.savefig(path, dpi=150)
