"""Tools: a name, a description, a Pydantic argument model, and a function.

The argument model is the single source of truth: it produces the JSON schema the
model sees AND validates whatever the model sends back. A *terminal* tool ends the
agent's run: its validated arguments ARE the agent's structured output. This is more
reliable than asking for JSON in free text and parsing it afterwards.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


def _clean(schema: Any) -> Any:
    """Drop pydantic's 'title' keys: noise for the model, and tokens on every call."""
    if isinstance(schema, dict):
        return {k: _clean(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_clean(v) for v in schema]
    return schema


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any], str | Awaitable[str]] | None = None
    terminal: bool = False
    # Terminal tools only: semantic check of the output against the run so far (e.g.
    # "are the citations grounded?"). Returns an error message for the model, or None.
    check: Callable[[Any, list[dict]], str | None] | None = None

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _clean(self.args_model.model_json_schema()),
            },
        }

    async def run(self, args: BaseModel) -> str:
        assert self.fn is not None, f"tool {self.name} has no function"
        out = self.fn(args)
        return await out if inspect.isawaitable(out) else out


def terminal_tool(
    name: str,
    description: str,
    model: type[BaseModel],
    check: Callable[[Any, list[dict]], str | None] | None = None,
) -> Tool:
    return Tool(name, description, model, None, terminal=True, check=check)
