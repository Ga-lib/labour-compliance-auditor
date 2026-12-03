"""OpenTelemetry tracing with OpenInference attribute names.

One audit = one trace:

    audit (CHAIN)
    ├── agent planner (AGENT)
    │   └── llm (LLM)                       model, tokens, latency
    ├── agent worker:C01 (AGENT)            stop_reason, steps, tokens
    │   ├── llm (LLM)
    │   ├── tool search_act (TOOL)          arguments, result, status
    │   ├── llm (LLM)
    │   └── tool submit_finding (TOOL)      status: ok | rejected | invalid_args
    └── agent worker:C02 ...                (runs concurrently with C01)

Attribute names follow the OpenInference conventions, so Arize Phoenix renders the
spans as LLM / tool / agent steps with token counts. Spans go to a JSONL file (always,
for CI and offline analysis) and optionally to an OTLP collector such as Phoenix.

Async context: OTel stores the current span in a contextvar, and asyncio tasks copy the
context when created, so worker spans nest under the audit span without extra code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

KIND = "openinference.span.kind"
MAX_ATTR_CHARS = 20_000


def tracer() -> trace.Tracer:
    return trace.get_tracer("auditor")


def clip(value: Any, limit: int = MAX_ATTR_CHARS) -> str:
    s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + "…[truncated]"


def span_to_dict(s: ReadableSpan) -> dict:
    ctx = s.get_span_context()
    return {
        "name": s.name,
        "trace_id": f"{ctx.trace_id:032x}",
        "span_id": f"{ctx.span_id:016x}",
        "parent_id": f"{s.parent.span_id:016x}" if s.parent else None,
        "start_ns": s.start_time,
        "end_ns": s.end_time,
        "duration_ms": round((s.end_time - s.start_time) / 1e6, 1) if s.end_time else None,
        "status": s.status.status_code.name,
        "attributes": dict(s.attributes or {}),
        "events": [{"name": e.name, "attributes": dict(e.attributes or {})} for e in s.events],
    }


class JsonlSpanExporter(SpanExporter):
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans) -> SpanExportResult:
        with self.path.open("a", encoding="utf-8") as f:
            for s in spans:
                f.write(json.dumps(span_to_dict(s), ensure_ascii=False, default=str) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def setup_tracing(
    jsonl_path: Path | None = None,
    otlp_endpoint: str | None = None,
    extra: list[SpanExporter] | None = None,
) -> TracerProvider:
    """Install a global tracer provider. Call once per process (CLI or eval run)."""
    provider = TracerProvider(resource=Resource.create({"service.name": "labour-auditor"}))
    if jsonl_path:
        provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(jsonl_path)))
    if otlp_endpoint:  # e.g. http://localhost:6006/v1/traces for Arize Phoenix
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))
    for exp in extra or []:
        provider.add_span_processor(SimpleSpanProcessor(exp))
    trace.set_tracer_provider(provider)
    return provider
