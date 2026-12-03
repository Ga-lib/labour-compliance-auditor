"""The agent loop, written out by hand.

    while not done:
        check budgets                       -> stop safely if any is exhausted
        response = model(messages, tools)
        if it called tools:
            run them (concurrently)         -> errors go BACK to the model as text
            if a terminal tool validated    -> done, return its structured output
        else:
            remind it to finish via the terminal tool

Design rules for long-horizon agents:
- Every run ends with a stop_reason. "completed" is only one of several outcomes, and
  the caller must handle the others (max_steps, token budget, deadline).
- Tool errors and invalid arguments do not crash the run. The model sees the error and
  can correct itself, which is most of what makes an agent robust.
- Budgets are shared objects, so the planner and all parallel workers draw from one
  pool and the whole run is bounded, not just each agent.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from auditor.llm import ChatLLM, LLMResponse, ToolCall
from auditor.tools.base import Tool

MAX_TOOL_OUTPUT_CHARS = 4000


class Budget:
    """Run-wide limits shared by every agent in one audit."""

    def __init__(self, max_tokens: int, max_seconds: float, clock=time.monotonic):
        self.max_tokens, self.clock = max_tokens, clock
        self.deadline = clock() + max_seconds
        self.tokens_used = 0
        self.llm_calls = 0

    def charge(self, resp: LLMResponse) -> None:
        self.tokens_used += resp.total_tokens
        self.llm_calls += 1

    def exhausted(self) -> str | None:
        if self.tokens_used >= self.max_tokens:
            return "token_budget"
        if self.clock() >= self.deadline:
            return "deadline"
        return None


@dataclass
class AgentResult:
    name: str
    output: BaseModel | None
    stop_reason: str  # completed | max_steps | token_budget | deadline
    steps: int
    tokens: int
    messages: list[dict] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)  # names, in order


async def _execute(
    call: ToolCall, tools: dict[str, Tool], messages: list[dict]
) -> tuple[str, BaseModel | None]:
    """Run one tool call. Returns (text for the model, validated output if terminal)."""
    tool = tools.get(call.name)
    if tool is None:
        return f"Error: unknown tool '{call.name}'. Available: {', '.join(tools)}.", None
    try:
        args = tool.args_model.model_validate(json.loads(call.arguments or "{}"))
    except (json.JSONDecodeError, ValidationError) as e:
        return f"Error: invalid arguments for {call.name}: {e}. Fix them and call again.", None
    if tool.terminal:
        if tool.check and (problem := tool.check(args, messages)):
            return f"Rejected: {problem}", None  # the model can fix it and resubmit
        return "Submitted.", args
    try:
        out = await tool.run(args)
    except Exception as e:  # a failing tool is information for the model, not a crash
        return f"Error: {call.name} failed: {type(e).__name__}: {e}", None
    if len(out) > MAX_TOOL_OUTPUT_CHARS:
        out = out[:MAX_TOOL_OUTPUT_CHARS] + "\n[output truncated]"
    return out, None


async def run_agent(
    *,
    name: str,
    llm: ChatLLM,
    system: str,
    user: str,
    tools: list[Tool],
    budget: Budget,
    max_steps: int,
) -> AgentResult:
    by_name = {t.name: t for t in tools}
    terminal = next(t.name for t in tools if t.terminal)
    schemas = [t.schema() for t in tools]
    messages: list[dict] = [{"role": "system", "content": system},
                            {"role": "user", "content": user}]  # fmt: skip
    tokens, called = 0, []

    def result(output, reason, step):
        return AgentResult(name, output, reason, step, tokens, messages, called)

    for step in range(1, max_steps + 1):
        if reason := budget.exhausted():
            return result(None, reason, step - 1)
        resp = await llm.chat(messages, schemas)
        budget.charge(resp)
        tokens += resp.total_tokens
        messages.append(resp.as_message())

        if not resp.tool_calls:
            reminder = (f"Do not answer in plain text. Call a tool with valid JSON arguments, "
                        f"and finish by calling `{terminal}`.")  # fmt: skip
            messages.append({"role": "user", "content": reminder})
            continue

        # Parallel tool calls from one turn run concurrently.
        outcomes = await asyncio.gather(*(_execute(c, by_name, messages) for c in resp.tool_calls))
        done = None
        for c, (text, output) in zip(resp.tool_calls, outcomes, strict=True):
            called.append(c.name)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": text})
            if output is not None and done is None:
                done = output
        if done is not None:
            return result(done, "completed", step)
    return result(None, "max_steps", max_steps)
