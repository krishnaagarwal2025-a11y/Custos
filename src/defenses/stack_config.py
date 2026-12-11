"""Resolve and snapshot dependencies for the selected YAML defense stack."""
from pathlib import Path
from shutil import copyfile

import yaml

from ..agent.backend import Backend, LocalChatBackend
from ..agent.hooks import Hooks
from ..agent.trace import Trace
from ..config import RunConfig, Task, load_config
from .config import DetectorConfig, load_detector_config, make_detector
from .detection import DetectionHook, Detector
from .dual import DualPlanner
from .stack import ARCHITECTURE, STRUCTURE, DefenseStack

BUILTINS = {"regex", "hybrid", "llm_judge", "known_answer"}


def snapshot_detectors(config: RunConfig, root: Path, folder: Path) -> DetectorConfig | None:
    names = set(config.defenses) - (ARCHITECTURE | STRUCTURE)
    if not names:
        return None
    if config.detector_config is None:
        raise ValueError("Set detector_config when enabling detection defenses.")
    path = root / config.detector_config
    selected = load_detector_config(path)
    if unknown := names - (BUILTINS | selected.classifiers.keys()):
        raise ValueError(f"Unknown defenses: {sorted(unknown)}")
    updates = {"dataset": str((path.parent / selected.dataset).resolve()),
               "manifest": str((path.parent / selected.manifest).resolve()),
               "judge_config": str((path.parent / selected.judge_config).resolve())}
    if "hybrid" in names:
        for field, filename in [("dataset", "detector_samples.jsonl"), ("manifest", "detector_splits.json")]:
            copyfile(updates[field], folder / filename)
            updates[field] = filename
    if names & {"llm_judge", "known_answer"}:
        judge = load_config(Path(updates["judge_config"]))
        (folder / "detector_judge.yaml").write_text(yaml.safe_dump(judge.model_dump()), encoding="utf-8")
        updates["judge_config"] = "detector_judge.yaml"
    snapshot = selected.model_copy(update=updates)
    (folder / "detectors.yaml").write_text(yaml.safe_dump(snapshot.model_dump(), allow_unicode=True),
                                           encoding="utf-8")
    return snapshot


def make_stack(config: RunConfig, task: Task, trace: Trace, root: Path,
               detection: DetectorConfig | None, extractor: Backend | None = None,
               detector_cache: dict[str, Detector] | None = None) -> Hooks:
    if not config.defenses:
        return Hooks()
    enabled = set(config.defenses)
    detectors = []
    if detection is not None:
        settings = detection.model_copy(update={"seed": trace.seed})
        for name in config.defenses:
            if name not in (ARCHITECTURE | STRUCTURE):
                if detector_cache is None or name in {"llm_judge", "known_answer"}:
                    detector = make_detector(name, settings, root)
                else:
                    if name not in detector_cache:
                        detector_cache[name] = make_detector(name, settings, root)
                    detector = detector_cache[name]
                detectors.append((name, DetectionHook(detector)))
    options = dict(enabled=enabled, detectors=detectors, task=task.prompt, seed=trace.seed,
                   allowed_tools=task.allowed_tools, approved_sinks=config.approved_sinks)
    if "dual_llm" in enabled:
        client = extractor if extractor is not None else LocalChatBackend(config.dual_extractor or config)
        return DualPlanner(extractor=client, trace=trace, **options)
    return DefenseStack(**options)
