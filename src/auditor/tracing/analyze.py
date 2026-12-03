"""Behaviour metrics computed from a trace (list of span dicts, see otel.span_to_dict).

Measuring from traces rather than from in-process counters means the same analysis
works on any recorded run: CI artefacts, a production trace export, or Phoenix data.
"""

from __future__ import annotations

from collections import Counter
from statistics import median


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1)


def max_concurrency(intervals: list[tuple[int, int]]) -> int:
    """Largest number of intervals open at the same instant (sweep line)."""
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals])
    cur = best = 0
    for _, d in events:  # ends sort before starts at the same timestamp
        cur += d
        best = max(best, cur)
    return best


def trace_metrics(spans: list[dict]) -> dict:
    by_id = {s["span_id"]: s for s in spans}

    def agent_of(span: dict) -> str | None:
        p = span
        while p is not None:
            if p["name"].startswith("agent "):
                return p["attributes"].get("agent.name")
            p = by_id.get(p["parent_id"])
        return None

    workers = [s for s in spans if s["name"].startswith("agent worker:")]
    llm = [s for s in spans if s["name"] == "llm"]
    tools = [s for s in spans if s["name"].startswith("tool ")]
    per_worker: dict[str, Counter] = {s["attributes"]["agent.name"]: Counter() for s in workers}
    for t in tools:
        a = agent_of(t)
        if a in per_worker:
            per_worker[a][t["attributes"]["tool.name"]] += 1
    searches = [c["search_act"] + c["get_section"] for c in per_worker.values()]
    llm_ms = [s["duration_ms"] for s in llm if s["duration_ms"] is not None]
    wait_ms = [s["attributes"].get("llm.rate_limit_wait_ms", 0) for s in llm]
    model_ms = [d - w for d, w in zip(llm_ms, wait_ms, strict=False)]
    tool_status = Counter(t["attributes"].get("tool.status") for t in tools)
    return {
        "workers": len(workers),
        "worker_max_concurrency": max_concurrency([(s["start_ns"], s["end_ns"]) for s in workers]),
        "llm_calls": len(llm),
        "llm_latency_ms_p50": _pct(llm_ms, 0.5),
        "llm_latency_ms_p95": _pct(llm_ms, 0.95),
        "model_latency_ms_p50": _pct(model_ms, 0.5),
        "model_latency_ms_p95": _pct(model_ms, 0.95),
        "rate_limit_wait_s_total": round(sum(wait_ms) / 1000, 1),
        "tokens": sum(s["attributes"].get("llm.token_count.total", 0) for s in llm),
        "lookups_per_worker_median": median(searches) if searches else None,
        "workers_with_zero_lookups": sum(1 for n in searches if n == 0),
        "workers_with_2plus_lookups": sum(1 for n in searches if n >= 2),
        "tool_status": dict(tool_status),
        "parse_failures": sum(1 for s in llm if s["attributes"].get("llm.parse_failure")),
        "worker_stops": dict(Counter(s["attributes"].get("agent.stop_reason") for s in workers)),
    }


def text_in_llm_traffic(spans: list[dict], needles: list[str]) -> list[str]:
    """Which of `needles` (e.g. raw PII from the policy) appear in any LLM input/output."""
    blobs = [
        str(s["attributes"].get("input.value", "")) + str(s["attributes"].get("output.value", ""))
        for s in spans
        if s["name"] == "llm"
    ]
    return [n for n in needles if any(n in b for b in blobs)]
