"""Tracing: span tree shape, attributes, and metrics computed from traces."""

import json

from auditor.agent.orchestrator import Deps, audit
from auditor.config import Settings
from auditor.llm import ScriptedLLM, call
from auditor.tracing.analyze import max_concurrency, text_in_llm_traffic, trace_metrics
from auditor.tracing.otel import JsonlSpanExporter
from tests.test_agent import FakeLaw, finding
from tests.test_guardrails import PLAN, POLICY, _worker_ok


async def _run(policy=POLICY, worker_steps=None, parallel=1):
    steps = worker_steps or (_worker_ok("C01", "overtime", "108")
                             + _worker_ok("C02", "sick leave", "116"))  # fmt: skip
    s = Settings(_env_file=None, max_parallel_workers=parallel)
    planner = ScriptedLLM([call("submit_plan", PLAN)])
    return await audit(policy, Deps(planner, ScriptedLLM(steps), FakeLaw(), s), "acme")


async def test_span_tree(spans):
    await _run()
    sp = spans()
    by_id = {s["span_id"]: s for s in sp}
    root = next(s for s in sp if s["name"] == "audit")
    assert root["parent_id"] is None and root["attributes"]["openinference.span.kind"] == "CHAIN"
    assert root["attributes"]["audit.violations"] == 2
    assert len({s["trace_id"] for s in sp}) == 1  # one audit = one trace

    agents = [s for s in sp if s["name"].startswith("agent ")]
    assert {a["attributes"]["agent.name"] for a in agents} == {"planner", "worker:C01",
                                                               "worker:C02"}  # fmt: skip
    assert all(a["parent_id"] == root["span_id"] for a in agents)
    for s in sp:  # every llm/tool span hangs under an agent span
        if s["name"] == "llm" or s["name"].startswith("tool "):
            assert by_id[s["parent_id"]]["name"].startswith("agent ")

    llm = [s for s in sp if s["name"] == "llm"]
    assert all(s["attributes"]["llm.token_count.total"] == 120 for s in llm)
    assert all(s["attributes"]["llm.rate_limit_wait_ms"] == 0 for s in llm)
    tools = [s for s in sp if s["name"] == "tool search_act"]
    assert tools[0]["attributes"]["tool.status"] == "ok" and "§108" in tools[0]["attributes"][
        "output.value"]  # fmt: skip


async def test_rejected_submission_is_visible_in_trace(spans):
    steps = [call("submit_finding", finding("C01", secs=["108"]))]  # cites without searching
    steps += _worker_ok("C01", "overtime", "108") + _worker_ok("C02", "sick leave", "116")
    await _run(worker_steps=steps)
    m = trace_metrics(spans())
    assert m["tool_status"]["rejected"] == 1
    assert m["workers"] == 2 and m["worker_stops"] == {"completed": 2}
    assert m["lookups_per_worker_median"] == 2 and m["workers_with_zero_lookups"] == 0
    assert m["workers_with_2plus_lookups"] == 2  # search + full read, the new minimum
    assert m["rate_limit_wait_s_total"] == 0 and m["model_latency_ms_p50"] is not None


async def test_pii_check_on_llm_traffic(spans):
    policy = POLICY + "\n3. HR contact: Mr. Karim Hossain, 01712345678."
    await _run(
        policy=policy,
        worker_steps=_worker_ok("C01", "overtime", "108")
        + _worker_ok("C02", "sick leave", "116")
        + _worker_ok("C03", "sick", "116"),
    )
    sp = spans()
    assert text_in_llm_traffic(sp, ["Karim Hossain", "01712345678"]) == []
    assert text_in_llm_traffic(sp, ["Overtime at 1.5 times basic"]) != []  # check works


def test_max_concurrency():
    assert max_concurrency([(0, 10), (5, 15), (12, 20)]) == 2
    assert max_concurrency([(0, 5), (5, 10)]) == 1  # touching intervals do not overlap
    assert max_concurrency([]) == 0


def test_jsonl_exporter_roundtrip(tmp_path, spans):
    from opentelemetry import trace

    with trace.get_tracer("t").start_as_current_span("x", attributes={"a": 1}):
        pass
    raw = spans()
    assert raw and raw[0]["attributes"] == {"a": 1}
    from tests.conftest import _EXPORTER  # the JSONL exporter writes one object per span

    exp = JsonlSpanExporter(tmp_path / "t.jsonl")
    exp.export(_EXPORTER.get_finished_spans())
    rows = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert rows[0]["name"] == "x" and rows[0]["duration_ms"] is not None
