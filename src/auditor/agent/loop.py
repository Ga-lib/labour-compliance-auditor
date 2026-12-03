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
from auditor.tracing.otel import KIND, clip, tracer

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
    """Run one tool call inside a TOOL span; the span records how the call ended."""
    attrs = {KIND: "TOOL", "tool.name": call.name, "input.value": clip(call.arguments)}
    with tracer().start_as_current_span(f"tool {call.name}", attributes=attrs) as span:
        text, output = await _execute_inner(call, tools, messages)
        status = ("ok" if not text.startswith(("Error", "Rejected")) else
                  "rejected" if text.startswith("Rejected") else
                  "invalid_args" if "invalid arguments" in text else "error")  # fmt: skip
        span.set_attribute("tool.status", status)
        span.set_attribute("output.value", clip(text, 4000))
        return text, output


async def _execute_inner(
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
    attrs = {KIND: "AGENT", "agent.name": name, "input.value": clip(user, 4000)}
    with tracer().start_as_current_span(f"agent {name}", attributes=attrs) as span:
        r = await _run_agent(name=name, llm=llm, system=system, user=user, tools=tools,
                             budget=budget, max_steps=max_steps)  # fmt: skip
        span.set_attribute("agent.stop_reason", r.stop_reason)
        span.set_attribute("agent.steps", r.steps)
        span.set_attribute("agent.tokens", r.tokens)
        if r.output is not None:
            span.set_attribute("output.value", clip(r.output.model_dump_json(), 4000))
        return r


async def _llm_call(llm: ChatLLM, messages: list[dict], schemas: list[dict]) -> LLMResponse:
    attrs = {KIND: "LLM", "llm.model_name": llm.model, "input.value": clip(messages)}
    with tracer().start_as_current_span("llm", attributes=attrs) as span:
        resp = await llm.chat(messages, schemas)
        span.set_attribute("llm.token_count.prompt", resp.prompt_tokens)
        span.set_attribute("llm.token_count.completion", resp.completion_tokens)
        span.set_attribute("llm.token_count.total", resp.total_tokens)
        # Span duration = rate-limit wait + model time; keep them separable.
        span.set_attribute("llm.rate_limit_wait_ms", round(resp.queued_ms, 1))
        span.set_attribute("llm.tool_calls", [c.name for c in resp.tool_calls])
        span.set_attribute("output.value", clip(resp.content or "", 4000))
        if resp.content and resp.content.startswith("[output could not be parsed"):
            span.set_attribute("llm.parse_failure", True)
        return resp


async def _run_agent(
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
        resp = await _llm_call(llm, messages, schemas)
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
