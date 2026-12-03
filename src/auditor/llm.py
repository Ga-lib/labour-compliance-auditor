"""Chat models with tool calling, behind one small async interface.

GroqChat     - real model on Groq's free tier, with a token-rate limiter.
ScriptedLLM  - replays pre-written responses; makes agent tests deterministic and free.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, exactly as the model produced it


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    queued_ms: float = 0.0  # time spent waiting for the rate limiter before the call

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_message(self) -> dict:
        """The assistant turn, in the OpenAI-compatible format Groq expects back."""
        msg: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]  # fmt: skip
        return msg


class ChatLLM(Protocol):
    model: str

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse: ...


class AsyncTokenLimiter:
    """Keep tokens used in any 60 s window under `tpm`, shared by all concurrent callers.

    With several workers on one model, the limit is a shared resource: without this,
    parallel agents burst past 8K tokens/min and spend their time in 429 back-offs.
    """

    def __init__(self, tpm: int, clock: Callable[[], float] = time.monotonic):
        self.tpm, self.clock = tpm, clock
        self.events: deque[list] = deque()  # [timestamp, tokens], mutable so it can be settled
        self.lock = asyncio.Lock()

    def _used(self, now: float) -> int:
        while self.events and now - self.events[0][0] >= 60:
            self.events.popleft()
        return sum(t for _, t in self.events)

    async def acquire(self, estimate: int) -> list:
        """Wait until `estimate` tokens fit in the window, then reserve them.

        Returns the reservation; pass it to settle() with the real usage afterwards.
        """
        estimate = min(estimate, self.tpm)
        async with self.lock:  # one waiter at a time keeps the order fair
            while self._used(self.clock()) + estimate > self.tpm:
                await asyncio.sleep(max(0.5, 60 - (self.clock() - self.events[0][0])))
            entry = [self.clock(), estimate]
            self.events.append(entry)
            return entry

    @staticmethod
    def settle(entry: list, actual: int) -> None:
        entry[1] = actual


# Groq returns HTTP 400 when the model produces text it cannot turn into a tool call
# (gpt-oss sometimes writes "We need to produce plan." instead of calling the tool).
# That is a model mistake, not a broken request: hand it back to the agent loop as a
# plain-text turn, and the loop will remind the model to call the tool properly.
RECOVERABLE_CODES = {"output_parse_failed", "tool_use_failed"}


def recover_tool_parse_error(err: Exception) -> LLMResponse | None:
    body = getattr(err, "body", None)
    if not isinstance(body, dict):
        return None
    info = body.get("error", body)
    if not isinstance(info, dict) or info.get("code") not in RECOVERABLE_CODES:
        return None
    text = str(info.get("failed_generation") or "")[:500]
    return LLMResponse(content=f"[output could not be parsed as a tool call] {text}")


class GroqChat:
    def __init__(
        self,
        api_key: str,
        model: str,
        reasoning_effort: str = "low",
        tpm: int = 7500,
        json_mode: bool = False,
    ):
        from groq import AsyncGroq

        self.client = AsyncGroq(api_key=api_key, max_retries=6)
        self.model = model
        self.extra: dict = {"reasoning_effort": reasoning_effort} if "gpt-oss" in model else {}
        if json_mode:
            self.extra["response_format"] = {"type": "json_object"}
        self.limiter = AsyncTokenLimiter(tpm)

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        estimate = len(json.dumps(messages)) // 4 + 800
        t0 = time.monotonic()
        reservation = await self.limiter.acquire(estimate)
        queued_ms = (time.monotonic() - t0) * 1000
        kwargs = {"tools": tools, "tool_choice": "auto"} if tools else {}
        try:
            r = await self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=0, **kwargs, **self.extra
            )
        except Exception as e:
            if (recovered := recover_tool_parse_error(e)) is None:
                raise
            self.limiter.settle(reservation, estimate)  # usage unknown: keep the estimate
            recovered.queued_ms = queued_ms
            return recovered
        m = r.choices[0].message
        resp = LLMResponse(
            content=m.content,
            tool_calls=[
                ToolCall(c.id, c.function.name, c.function.arguments or "{}")
                for c in (m.tool_calls or [])
            ],
            prompt_tokens=r.usage.prompt_tokens if r.usage else 0,
            completion_tokens=r.usage.completion_tokens if r.usage else 0,
            queued_ms=queued_ms,
        )
        self.limiter.settle(reservation, resp.total_tokens)
        return resp


Step = LLMResponse | Callable[[list[dict]], LLMResponse]


class ScriptedLLM:
    """Returns the scripted responses in order. A step may be a function of the
    messages so far, to assert on what the agent sent or react to tool results."""

    def __init__(self, steps: list[Step], model: str = "scripted"):
        self.steps, self.model = list(steps), model
        self.calls: list[list[dict]] = []

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        if not self.steps:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        step = self.steps.pop(0)
        return step(messages) if callable(step) else step


def call(name: str, args: dict, id: str | None = None) -> LLMResponse:
    """Test helper: a response with one tool call."""
    return LLMResponse(None, [ToolCall(id or f"call_{name}", name, json.dumps(args))], 100, 20)
