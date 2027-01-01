"""Coach tools. Add a Tool here, then pass the list into the gym factory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from accountability_env.constants import STEP_COST

ToolFn = Callable[..., str]


@dataclass(frozen=True)
class Tool:
    """One coach action. `run` is only needed for tools beyond the default three."""

    name: str
    description: str
    properties: dict[str, dict[str, str]] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    cost: float = 0.0
    closes_day: bool = False
    run: ToolFn | None = None

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": dict(self.properties),
                    **({"required": list(self.required)} if self.required else {}),
                },
            },
        }


RETRIEVE = Tool(
    name="retrieve",
    description="Return journal text for yesterday or a closed day number.",
    properties={"day": {"type": "string"}},
    required=("day",),
    cost=STEP_COST,
)
SEND = Tool(
    name="send",
    description="Send one coach message and return the mentee reply.",
    properties={"text": {"type": "string"}},
    required=("text",),
    cost=STEP_COST,
)
WAIT = Tool(
    name="wait_until_evening",
    description="Close the current day and score it.",
    closes_day=True,
)

DEFAULT_TOOLS = (RETRIEVE, SEND, WAIT)
DEFAULT_TOOL_NAMES = tuple(tool.name for tool in DEFAULT_TOOLS)
DEFAULT_SYSTEM_PROMPT = (
    "You are an accountability coach for a daily gratitude journal. "
    "Use the tools retrieve, send, and wait_until_evening. "
    "The mentee writes the journal. Ask once if you need check-in cadence or cue style, "
    "then follow the answer. On a rest day, wait and do not ping."
)


def index_tools(tools: tuple[Tool, ...] | list[Tool]) -> dict[str, Tool]:
    indexed: dict[str, Tool] = {}
    for tool in tools:
        if not tool.name or tool.name.startswith("_"):
            raise ValueError(f"tool name must be public: {tool.name!r}")
        if tool.name in indexed:
            raise ValueError(f"duplicate tool {tool.name}")
        indexed[tool.name] = tool
    if not indexed:
        raise ValueError("gym needs at least one tool")
    return indexed


def tool_schemas(tools: tuple[Tool, ...] | list[Tool] | None = None) -> list[dict]:
    chosen = DEFAULT_TOOLS if tools is None else tools
    return [tool.schema() for tool in chosen]


def system_prompt_for(tools: tuple[Tool, ...] | list[Tool] | None = None) -> str:
    chosen = tuple(DEFAULT_TOOLS if tools is None else tools)
    if tuple(tool.name for tool in chosen) == DEFAULT_TOOL_NAMES:
        return DEFAULT_SYSTEM_PROMPT
    names = ", ".join(tool.name for tool in chosen)
    return (
        "You are an accountability coach for a daily gratitude journal. "
        f"Use the tools {names}. "
        "The mentee writes the journal. Ask once if you need check-in cadence or cue style, "
        "then follow the answer. On a rest day, wait and do not ping."
    )
