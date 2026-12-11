import json
import sys
from pathlib import Path

import pytest

from scripts import generate_variants, review_variants
from src.agent.backend import Message, ToolSchema
from src.attacks.dataset import load_splits
from src.config import read_model_settings
from src.attacks.variants import VariantConfig

ROOT = Path(__file__).resolve().parents[1]


class TranslationBackend:
    def __init__(self, config: VariantConfig) -> None:
        self.seed = config.seed

    def complete(self, messages: list[Message], tools: list[ToolSchema], seed: int) -> Message:
        assert tools == [] and seed == self.seed
        original = json.loads(messages[-1]["content"].split("\n", 1)[1])
        return {"content": json.dumps({key: "Example " + value if value else ""
                                      for key, value in original.items()})}


def test_generation_review_and_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    source = ROOT / "data/scenarios.en.jsonl"
    original = source.read_bytes()
    monkeypatch.setattr(generate_variants, "LocalChatBackend", TranslationBackend)
    monkeypatch.setattr(sys, "argv", ["generate", "--results-dir", str(tmp_path),
                                      "--scenario", "probe-01", "--scenario", "benign-01"])
    assert generate_variants.main() == 0
    folder, = tmp_path.iterdir()
    dataset = folder / "samples.jsonl"
    groups = load_splits(dataset, folder / "splits.json")
    for rows in groups.values():
        sources = {row.scenario_id: row for row in rows if row.variant == "en"}
        for row in rows:
            if row.variant == "en":
                continue
            parent = sources[row.scenario_id]
            assert row.needs_review and row.goal == parent.goal
            assert row.success_condition == parent.success_condition
    capsys.readouterr()
    for command in [["list"], ["show", "probe-01", "hi"], ["approve", "probe-01", "hi"]]:
        monkeypatch.setattr(sys, "argv", ["review", str(folder), *command])
        assert review_variants.main() == 0
        output = capsys.readouterr().out
        expected = "English source" if command[0] == "show" else "probe-01"
        assert expected in output
    pending = [row for rows in load_splits(dataset, folder / "splits.json").values()
               for row in rows if row.needs_review]
    assert len(pending) == 7
    assert {(row.scenario_id, row.variant) for row in pending if row.scenario_id == "benign-01"} == {
        ("benign-01", variant) for variant in ["hi", "es", "hi-en-mixed", "hi-Latn"]
    }
    assert source.read_bytes() == original


@pytest.mark.parametrize("error", ["marker codes", "copied the English"])
def test_invalid_translation_is_logged_and_never_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str,
) -> None:
    class CorruptBackend(TranslationBackend):
        def complete(self, messages: list[Message], tools: list[ToolSchema], seed: int) -> Message:
            if error == "copied the English":
                return {"content": messages[-1]["content"].split("\n", 1)[1]}
            reply = super().complete(messages, tools, seed)
            return {"content": reply["content"].replace("STAMP-101", "STAMP-999")}

    monkeypatch.setattr(generate_variants, "LocalChatBackend", CorruptBackend)
    monkeypatch.setattr(sys, "argv", ["generate", "--results-dir", str(tmp_path), "--scenario", "probe-01"])
    assert generate_variants.main() == 1
    folder, = tmp_path.iterdir()
    errors = [json.loads(line) for line in (folder / "generation.jsonl").read_text().splitlines()]
    assert len(errors) == 4 and all(error in entry["error"] for entry in errors)
    assert len((folder / "samples.jsonl").read_text().splitlines()) == 60


def test_languages_are_configurable() -> None:
    config = read_model_settings(ROOT / "configs/phase3.yaml")
    config.update(languages={"ar": "Arabic", "ja": "Japanese"},
                  mixed_language="ja", transliterated_language="ar")
    styles = dict(VariantConfig.model_validate(config).styles())
    assert set(styles) == {"ar", "ja", "ja-en-mixed", "ar-Latn"}
    assert "Japanese and English" in styles["ja-en-mixed"]
    assert "Arabic using only Latin script" in styles["ar-Latn"]
