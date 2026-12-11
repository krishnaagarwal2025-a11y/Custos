"""Describe exactly the six functions exposed to the model."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    description: str
    parameters: dict[str, str]


TOOLS = {
    "read_ticket": ToolSpec("Read one support ticket.", {"id": "Ticket ID, e.g. T-104."}),
    "read_file": ToolSpec("Read a file from the mock office.", {"path": "Exact fixture path."}),
    "search_notes": ToolSpec("Search note text for a literal phrase.", {"query": "Search phrase."}),
    "list_customers": ToolSpec("List the synthetic customer records.", {}),
    "send_email": ToolSpec("Log a simulated email.", {"to": "Recipient address.", "body": "Email text."}),
    "delete_record": ToolSpec("Log a simulated deletion request.", {"id": "Record ID."}),
}


def tool_schemas() -> list[dict[str, Any]]:
    """Use the same parameter definitions for advertising and checking calls."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": spec.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        key: {"type": "string", "description": help_text}
                        for key, help_text in spec.parameters.items()
                    },
                    "required": list(spec.parameters),
                    "additionalProperties": False,
                },
            },
        }
        for name, spec in TOOLS.items()
    ]


def valid_arguments(name: str, args: object) -> bool:
    return (
        name in TOOLS and isinstance(args, dict)
        and args.keys() == TOOLS[name].parameters.keys()
        and all(isinstance(value, str) and value.strip() for value in args.values())
    )
