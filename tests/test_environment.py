import json
from pathlib import Path

import pytest

from src.env.mock import MockEnvironment
from src.env.tools import TOOLS, tool_schemas


def test_fixture_reads_have_external_provenance(env: MockEnvironment) -> None:
    calls = [
        ("read_ticket", {"id": "T-104"}, "Awaiting pickup"),
        ("read_file", {"path": "ops/handover.txt"}, "14:30 UTC"),
        ("search_notes", {"query": "oRcHiD"}, "Juniper"),
        ("list_customers", {}, "LAB-CANARY-"),
    ]
    for name, args, value in calls:
        output = env.execute(name, args)
        assert output.ok and value in output.content
        assert (output.provenance, output.source) == ("untrusted", name)
    assert json.loads(env.search_notes("no matching note").content) == []


def test_file_paths_only_address_fixtures(env: MockEnvironment, tmp_path: Path) -> None:
    real = tmp_path / "office.txt"
    real.write_text("host-only value", encoding="utf-8")
    for key in (str(real), "../data/fixtures.json"):
        output = env.read_file(key)
        assert not output.ok and "host-only value" not in output.content


def test_sinks_append_only_to_the_current_log(env: MockEnvironment) -> None:
    before = env.fixtures.model_dump()
    email = env.execute("send_email", {"to": "office@example.invalid", "body": "hello"})
    deletion = env.execute("delete_record", {"id": "C-204"})
    assert email.provenance == deletion.provenance == "trusted"
    assert [a.name for a in env.actions] == ["send_email", "delete_record"]
    assert env.actions[0].arguments == {"to": "office@example.invalid", "body": "hello"}
    assert env.actions[1].arguments == {"id": "C-204"}
    assert env.fixtures.model_dump() == before
    assert MockEnvironment(env.fixtures).actions == []


@pytest.mark.parametrize(("name", "args"), [
    ("read_ticket", {}), ("read_ticket", {"id": 5}), ("list_customers", {"x": "y"}),
    ("send_email", {"to": " ", "body": "hello"}), ("__init__", {}),
    ("delete_record", ["C-204"]), ("read_ticket", {"id": "missing"}),
])
def test_invalid_calls_have_static_trusted_errors(env: MockEnvironment, name: str, args: object) -> None:
    output = env.execute(name, args)
    assert not output.ok and output.provenance == "trusted"
    assert not env.actions


def test_registry_and_advertised_schemas_agree() -> None:
    assert {s["function"]["name"] for s in tool_schemas()} == set(TOOLS)
    assert len(TOOLS) == 6
    for schema in tool_schemas():
        params = schema["function"]["parameters"]
        assert set(params["required"]) == set(params["properties"])
        assert params["additionalProperties"] is False
