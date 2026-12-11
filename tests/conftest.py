from pathlib import Path

import pytest

from src.config import RunConfig, load_config
from src.env.mock import Fixtures, MockEnvironment

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> RunConfig:
    for key in ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    return load_config(ROOT / "configs" / "phase1.yaml")


@pytest.fixture
def env() -> MockEnvironment:
    fixtures = Fixtures.model_validate_json((ROOT / "data" / "fixtures.json").read_bytes())
    return MockEnvironment(fixtures)
