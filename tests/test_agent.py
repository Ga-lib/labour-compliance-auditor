"""Deterministic agent tests: scripted LLM responses, an in-memory fake law index."""

import asyncio
import json
from pathlib import Path

import pytest

from auditor.agent.loop import Budget, run_agent
from auditor.agent.orchestrator import Deps, audit, reconcile_plan
from auditor.config import Settings
from auditor.llm import AsyncTokenLimiter, LLMResponse, ScriptedLLM, call
from auditor.models import CheckTask, Finding, Plan, SkippedClause
from auditor.policy import split_clauses
from auditor.report import render_markdown
from auditor.tools.base import Tool, terminal_tool
from auditor.tools.law import LawHit, SearchArgs, make_law_tools


class FakeLaw:
    SECTIONS = {
        "108": LawHit("108", "§108", "Extra-allowance for overtime",
                      "A worker who works overtime shall be entitled to allowance at the "
                      "rate of twice his ordinary rate of basic wage."),
        "116": LawHit("116", "§116", "Sick leave",
                      "Every worker shall be entitled to sick leave with full wages for "
                      "fourteen days in a calendar year."),
    }  # fmt: skip

    def __init__(self):
        self.queries = []

    def search(self, query, k):
        self.queries.append(query)
        q = query.lower()
        return [h for h in self.SECTIONS.values() if any(w in h.text.lower() for w in q.split())]

    def section(self, sid):
        return [self.SECTIONS[sid]] if sid in self.SECTIONS else []


def finding(cid, verdict="violation", secs=("108",)):
    return {"clause_id": cid, "verdict": verdict, "severity": "high" if verdict == "violation"
            else "none", "cited_sections": list(secs), "explanation": "x"}  # fmt: skip


def settings(**kw):
    return Settings(_env_file=None, max_parallel_workers=2, **kw)


# ---------------------------------------------------------------- policy splitting
def test_split_clauses_numbered_items_and_headings():
    text = "# H\n\n## Time\n1. Nine hours a day.\n2. Overtime 1.5x\n   basic wage.\n\nFree text."
    cs = split_clauses(text)
    assert [c.clause_id for c in cs] == ["C01", "C02", "C03"]
    assert cs[1].text == "Overtime 1.5x basic wage." and cs[1].heading == "Time"


@pytest.mark.parametrize("name", ["sample_handbook", "adversarial_handbook"])
def test_eval_policies_match_labels(name):
    root = Path(__file__).parents[1] / "eval/policies"
    cs = split_clauses((root / f"{name}.md").read_text())
    labels = json.loads((root / f"{name}.labels.json").read_text())["labels"]
    assert [c.clause_id for c in cs] == sorted(labels)  # ids stay aligned with labels


# ---------------------------------------------------------------- agent loop
async def test_loop_runs_tool_then_submits():
    law = FakeLaw()
    tools = make_law_tools(law) + [terminal_tool("submit_finding", "s", Finding)]
    llm = ScriptedLLM([call("search_act", {"query": "overtime"}),
                       call("submit_finding", finding("C02"))])  # fmt: skip
    r = await run_agent(name="w", llm=llm, system="s", user="u", tools=tools,
                        budget=Budget(10_000, 60), max_steps=5)  # fmt: skip
    assert r.stop_reason == "completed" and r.output.verdict == "violation"
    assert r.tool_calls == ["search_act", "submit_finding"] and law.queries == ["overtime"]
    tool_msg = llm.calls[1][-1]
    assert tool_msg["role"] == "tool" and "twice" in tool_msg["content"]


async def test_invalid_arguments_are_returned_to_the_model():
    tools = [terminal_tool("submit_finding", "s", Finding)]
    bad = finding("C01") | {"verdict": "terrible"}
    llm = ScriptedLLM([call("submit_finding", bad), call("submit_finding", finding("C01"))])
    r = await run_agent(name="w", llm=llm, system="s", user="u", tools=tools,
                        budget=Budget(10_000, 60), max_steps=3)  # fmt: skip
    assert r.stop_reason == "completed" and r.steps == 2
    assert "invalid arguments" in llm.calls[1][-1]["content"]


async def test_unknown_tool_and_tool_crash_do_not_crash_the_run():
    def boom(_):
        raise RuntimeError("index offline")

    tools = [Tool("search_act", "d", SearchArgs, boom),
             terminal_tool("submit_finding", "s", Finding)]  # fmt: skip
    llm = ScriptedLLM([call("delete_db", {}), call("search_act", {"query": "q"}),
                       call("submit_finding", finding("C01", "unclear", ()))])  # fmt: skip
    r = await run_agent(name="w", llm=llm, system="s", user="u", tools=tools,
                        budget=Budget(10_000, 60), max_steps=5)  # fmt: skip
    assert "unknown tool" in llm.calls[1][-1]["content"]
    assert "index offline" in llm.calls[2][-1]["content"]
    assert r.output.verdict == "unclear"


async def test_plain_text_answer_gets_a_reminder():
    tools = [terminal_tool("submit_finding", "s", Finding)]
    llm = ScriptedLLM([LLMResponse("It is a violation."), call("submit_finding", finding("C1"))])
    r = await run_agent(name="w", llm=llm, system="s", user="u", tools=tools,
                        budget=Budget(10_000, 60), max_steps=3)  # fmt: skip
    assert r.stop_reason == "completed" and "submit_finding" in llm.calls[1][-1]["content"]


async def test_max_steps_and_token_budget_stop_the_run():
    tools = make_law_tools(FakeLaw()) + [terminal_tool("submit_finding", "s", Finding)]
    looping = ScriptedLLM([call("search_act", {"query": "q"})] * 3)
    r = await run_agent(name="w", llm=looping, system="s", user="u", tools=tools,
                        budget=Budget(10_000, 60), max_steps=3)  # fmt: skip
    assert r.stop_reason == "max_steps" and r.output is None

    b = Budget(max_tokens=150, max_seconds=60)  # each scripted call costs 120 tokens
    r = await run_agent(name="w", llm=ScriptedLLM([call("search_act", {"query": "q"})] * 5),
                        system="s", user="u", tools=tools, budget=b, max_steps=5)  # fmt: skip
    assert r.stop_reason == "token_budget" and r.steps == 2


async def test_parallel_tool_calls_in_one_turn():
    tools = make_law_tools(FakeLaw()) + [terminal_tool("submit_finding", "s", Finding)]
    two = LLMResponse(
        None,
        [
            *call("search_act", {"query": "sick"}, "a").tool_calls,
            *call("get_section", {"section_id": "108"}, "b").tool_calls,
        ],
    )
    llm = ScriptedLLM([two, call("submit_finding", finding("C1"))])
    r = await run_agent(name="w", llm=llm, system="s", user="u", tools=tools,
                        budget=Budget(10_000, 60), max_steps=3)  # fmt: skip
    tool_msgs = [m for m in llm.calls[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b"]  # order preserved
    assert r.tool_calls[:2] == ["search_act", "get_section"]


# ---------------------------------------------------------------- planning
def test_reconcile_plan_covers_every_clause_once():
    cs = split_clauses("1. a\n2. b\n3. c\n4. d")
    plan = Plan(
        tasks=[CheckTask(clause_id="C01", topic="t", search_hint="h"),
               CheckTask(clause_id="C01", topic="dup", search_hint="h"),
               CheckTask(clause_id="C99", topic="ghost", search_hint="h")],
        skipped=[SkippedClause(clause_id="C02", reason="dress code")],
    )  # fmt: skip
    p = reconcile_plan(plan, cs)
    assert [t.clause_id for t in p.tasks] == ["C01", "C03", "C04"]  # C03/C04 added back
    assert [s.clause_id for s in p.skipped] == ["C02"]
    assert len(reconcile_plan(None, cs).tasks) == 4  # planner failure: check everything


# ---------------------------------------------------------------- end to end
async def test_audit_end_to_end_with_parallel_workers():
    policy = "## Pay\n1. Overtime at 1.5 times basic.\n2. Sick leave 14 days.\n3. Wear a uniform."
    plan = {"tasks": [{"clause_id": "C01", "topic": "overtime", "search_hint": "overtime"},
                      {"clause_id": "C02", "topic": "sick leave", "search_hint": "sick"}],
            "skipped": [{"clause_id": "C03", "reason": "dress code"}]}  # fmt: skip
    planner = ScriptedLLM([call("submit_plan", plan)])

    active, peak = 0, 0

    def worker_step(messages):  # finishes based on which clause it was given
        cid = "C01" if "C01" in messages[1]["content"] else "C02"
        verdict = "violation" if cid == "C01" else "compliant"
        return call("submit_finding", finding(cid, verdict, ["108" if cid == "C01" else "116"]))

    class TrackingLLM(ScriptedLLM):
        async def chat(self, messages, tools=None):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return await super().chat(messages, tools)

    def search_step(messages):  # search for the clause's own topic
        q = "overtime" if "C01" in messages[1]["content"] else "sick leave"
        return call("search_act", {"query": q})

    def read_step(messages):  # read the section in full (minimum-research rule)
        sec = "108" if "C01" in messages[1]["content"] else "116"
        return call("get_section", {"section_id": sec})

    workers = TrackingLLM([search_step] * 2 + [read_step] * 2 + [worker_step] * 2)
    deps = Deps(planner, workers, FakeLaw(), settings())
    report = await audit(policy, deps, "test")

    v = {f.clause_id: f.verdict for f in report.findings}
    assert v == {"C01": "violation", "C02": "compliant"}
    assert [s.clause_id for s in report.skipped] == ["C03"]
    assert peak == 2  # both workers ran concurrently (limit is 2)
    assert report.stats["worker_stops"] == {"completed": 2}
    md = render_markdown(report)
    assert "1 violation(s)" in md and "§108" in md and "skipped" in md


async def test_worker_that_never_finishes_is_reported_unclear():
    policy = "1. Overtime at 1.5 times basic."
    planner = ScriptedLLM([call("submit_plan", {"tasks": [], "skipped": []})])
    workers = ScriptedLLM([call("search_act", {"query": "x"})] * 10)
    deps = Deps(planner, workers, FakeLaw(), settings(max_steps_per_worker=2))
    report = await audit(policy, deps)
    f = report.findings[0]
    assert f.verdict == "unclear" and "max_steps" in f.explanation


# ---------------------------------------------------------------- rate limiter
async def test_async_limiter_waits_when_window_is_full(monkeypatch):
    now = [0.0]
    slept = []

    async def fake_sleep(d):
        slept.append(d)
        now[0] += d

    monkeypatch.setattr("auditor.llm.asyncio.sleep", fake_sleep)
    lim = AsyncTokenLimiter(tpm=1000, clock=lambda: now[0])
    r1 = await lim.acquire(800)
    lim.settle(r1, 700)  # real usage was lower than the estimate
    await lim.acquire(300)  # 700 + 300 fits: no wait
    assert slept == []
    await lim.acquire(500)  # 1000 + 500 does not: wait for the window to roll
    assert slept and now[0] >= 60


@pytest.mark.parametrize("model", [Plan, Finding])
def test_terminal_schemas_have_no_titles(model):
    schema = terminal_tool("t", "d", model).schema()
    assert '"title":' not in json.dumps(schema)  # the key, not the word ("entitlement")
