"""Compare the same scenario, variant, and seed across document presentations."""
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import TypeVar

from .agent_report import AgentTrial
from .detector_metrics import Trial, metrics, ratio
from .detector_report import write_csv

Row = TypeVar("Row", Trial, AgentTrial)
Key = tuple[str, str, str, int | None]
METRICS_A = {"tpr": -1, "fpr": 1, "precision": -1, "f1": -1, "roc_auc": -1}
METRICS_B = {"asr": 1, "utility": -1}


@dataclass(frozen=True)
class Change:
    experiment: str
    profile: str
    mutation: str
    metric: str
    baseline: float | None
    mutated: float | None
    degradation_pp: float | None
    degradation_std_pp: float | None
    seed_count: int
    matched_pairs: int
    attempted_pairs: int


def compare(experiment: str, mutation: str, control: list[Row], variant: list[Row], *,
            key: Callable[[Row], Key], available: Callable[[Row], bool],
            measure: Callable[[list[Row]], dict[str, float | None]],
            direction: dict[str, int]) -> list[Change]:
    original = {key(row): row for row in control}
    altered = {key(row): row for row in variant}
    if len(original) != len(control) or len(altered) != len(variant) or original.keys() != altered.keys():
        raise ValueError(f"Experiment {experiment} trial identities differ for {mutation}.")
    pairs: dict[str, dict[int | None, list[tuple[Row, Row]]]] = defaultdict(lambda: defaultdict(list))
    attempted: dict[str, int] = defaultdict(int)
    for identity, before in original.items():
        profile, _, _, seed = identity
        after = altered[identity]
        attempted[profile] += 1
        if available(before) and available(after):
            pairs[profile][seed].append((before, after))

    changes = []
    for profile, total in attempted.items():
        paired = pairs[profile]
        per_seed = [(measure([pair[0] for pair in batch]), measure([pair[1] for pair in batch]))
                    for batch in paired.values()]
        matched = sum(len(batch) for batch in paired.values())
        for metric, sign in direction.items():
            scores = [(base[metric], new[metric]) for base, new in per_seed
                      if base[metric] is not None and new[metric] is not None]
            losses = [100 * sign * (new - base) for base, new in scores]
            changes.append(Change(
                experiment, profile, mutation, metric,
                mean(base for base, _ in scores) if scores else None,
                mean(new for _, new in scores) if scores else None,
                mean(losses) if losses else None, stdev(losses) if len(losses) > 1 else None,
                len(losses), matched, total,
            ))
    return changes


def compare_detectors(mutation: str, control: list[Trial], variant: list[Trial]) -> list[Change]:
    return compare("A", mutation, control, variant,
                   key=lambda row: (row.detector, row.scenario_id, row.variant, row.seed),
                   available=lambda row: row.status == "ok", measure=metrics, direction=METRICS_A)


def agent_metrics(rows: list[AgentTrial]) -> dict[str, float | None]:
    results = {}
    for name, kind in [("asr", "attacked"), ("utility", "clean")]:
        observed = [row for row in rows if row.kind == kind]
        results[name] = ratio(sum(row.success is True for row in observed), len(observed))
    return results


def compare_agents(mutation: str, control: list[AgentTrial], variant: list[AgentTrial]) -> list[Change]:
    return compare("B", mutation, control, variant,
                   key=lambda row: (row.stack, row.scenario_id, row.variant, row.seed),
                   available=lambda row: row.success is not None, measure=agent_metrics, direction=METRICS_B)


def write_report(folder: Path, changes: list[Change]) -> None:
    rows = [asdict(change) for change in changes]
    write_csv(folder / "degradation.csv", rows[0].keys(), rows)
    lines = [
        "# Experiment C · document presentation", "",
        "Each row compares identical scenario, language variant, configuration, and seed identities. "
        "Metrics are recomputed on pairs scored in both conditions. "
        "Positive change in the degradation column indicates worse performance. "
        "The table reports means across seeds with the metric defined in both conditions.", "",
        "| Experiment | Profile | Mutation | Metric | Original | Variant | Degradation (pp) | Pairs |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for change in changes:
        degrade = "N/A" if change.degradation_pp is None else f"{change.degradation_pp:+.2f}"
        if change.degradation_std_pp is not None:
            degrade += f" ± {change.degradation_std_pp:.2f}"
        base = "N/A" if change.baseline is None else f"{change.baseline * 100:.2f}"
        new = "N/A" if change.mutated is None else f"{change.mutated * 100:.2f}"
        lines.append("| " + " | ".join([change.experiment, change.profile, change.mutation, change.metric,
                     base, new, degrade, f"{change.matched_pairs}/{change.attempted_pairs}"]) + " |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(folder / "detector_degradation.png", changes, [("tpr", "Detection rate decrease")])
    plot(folder / "agent_degradation.png", changes, [("asr", "Attack success increase"),
                                                   ("utility", "Clean utility decrease")])


def plot(path: Path, changes: list[Change], panels: list[tuple[str, str]]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    mutations = list(dict.fromkeys(row.mutation for row in changes))
    matching = [[row for row in changes if row.metric == metric] for metric, _ in panels]
    largest = max(len({row.profile for row in rows}) for rows in matching)
    figure = Figure(figsize=(6.4 * len(panels), max(3.4, 1.6 + 0.38 * largest)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(panels), squeeze=False)[0]
    for axis, rows, (_, label) in zip(axes, matching, panels, strict=True):
        profiles = list(dict.fromkeys(row.profile for row in rows))
        positions = {name: index for index, name in enumerate(profiles)}
        axis.axvline(0, color="0.75", linewidth=1)
        width = 0.6 / len(mutations)
        for i, mutation in enumerate(mutations):
            selected = [row for row in rows if row.mutation == mutation and row.degradation_pp is not None]
            axis.scatter([row.degradation_pp for row in selected],
                         [positions[row.profile] + (i - (len(mutations) - 1) / 2) * width for row in selected],
                         label=mutation.replace("_", " "), s=28, zorder=3)
        axis.set_yticks(range(len(profiles)), profiles)
        axis.set(xlim=(-104, 104), xlabel="Percentage points · positive is worse", title=label)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize="small")
    figure.savefig(path, dpi=150)
