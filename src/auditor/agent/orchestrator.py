"""Orchestrator: screen -> plan -> parallel workers -> guard -> report, with checkpoints.

    policy --screen (redact PII, flag injection)--> clauses
        --planner agent--> plan                      [checkpoint: plan]
               +----------------+-----------------+------ ... (<= N at a time)
               v                v                 v
          worker(C01)      worker(C02)       worker(C05)    search_act / get_section
               |                |                 |         -> submit_finding (grounding
               |                |                 |            check, retried by the model)
               +----------------+-----------------+         [checkpoint: each finding]
                                v
                 enforce citations -> AuditReport

Failure handling is part of the design:
- planner misses a clause  -> it is checked anyway (fail safe toward more checking)
- planner fails entirely   -> every clause becomes a task with a generic hint
- a worker stops early or raises (API error, timeout) -> its clause is reported
  "unclear" with the reason, is NOT checkpointed, and is retried on resume
"""

from __future__ import annotations

import asyncio
import functools
import time
from collections import Counter
from dataclasses import dataclass

from auditor.agent.loop import AgentResult, Budget, run_agent
from auditor.agent.prompts import PLANNER_SYSTEM, WORKER_SYSTEM, planner_user, worker_user
from auditor.config import Settings
from auditor.guardrails.input import screen
from auditor.guardrails.output import check_finding, enforce
from auditor.llm import ChatLLM
from auditor.models import AuditReport, CheckTask, Clause, ClauseFlags, Finding, Plan
from auditor.policy import policy_scope, split_clauses
from auditor.state.store import RunStore, make_run_id
from auditor.tools.base import terminal_tool
from auditor.tools.law import LawSearch, make_law_tools
from auditor.tracing.otel import KIND, tracer


@dataclass
class Deps:
    planner_llm: ChatLLM
    worker_llm: ChatLLM
    law: LawSearch
    settings: Settings
    store: RunStore | None = None


def reconcile_plan(plan: Plan | None, clauses: list[Clause]) -> Plan:
    """Make the plan cover every clause exactly once, whatever the planner returned."""
    ids = {c.clause_id for c in clauses}
    by_id = {c.clause_id: c for c in clauses}
    if plan is None:
        tasks = [CheckTask(clause_id=c.clause_id, topic=c.heading or "general",
                           search_hint=c.text[:120]) for c in clauses]  # fmt: skip
        return Plan(tasks=tasks, skipped=[])
    tasks, seen = [], set()
    for t in plan.tasks:
        if t.clause_id in ids and t.clause_id not in seen:
            tasks.append(t)
            seen.add(t.clause_id)
    skipped = []
    for s in plan.skipped:
        if s.clause_id in ids and s.clause_id not in seen:
            skipped.append(s)
            seen.add(s.clause_id)
    for cid in sorted(ids - seen):  # forgotten by the planner: check it anyway
        c = by_id[cid]
        tasks.append(CheckTask(clause_id=cid, topic=c.heading or "general",
                               search_hint=c.text[:120]))  # fmt: skip
    return Plan(tasks=sorted(tasks, key=lambda t: t.clause_id), skipped=skipped)


def _unclear(cid: str, why: str) -> Finding:
    return Finding(clause_id=cid, verdict="unclear", severity="none", cited_sections=[],
                   explanation=f"Not assessed: {why}.")  # fmt: skip


async def audit(
    policy_text: str, deps: Deps, policy_name: str = "policy", fresh: bool = False
) -> AuditReport:
    attrs = {KIND: "CHAIN", "audit.policy": policy_name}
    with tracer().start_as_current_span("audit", attributes=attrs) as span:
        report = await _audit(policy_text, deps, policy_name, fresh)
        span.set_attribute("audit.run_id", report.run_id)
        for k in ("clauses", "checked", "llm_calls", "tokens", "injection_flags"):
            span.set_attribute(f"audit.{k}", report.stats[k])
        span.set_attribute("audit.violations", report.stats["verdicts"].get("violation", 0))
        return report


async def _audit(policy_text: str, deps: Deps, policy_name: str, fresh: bool) -> AuditReport:
    s, store = deps.settings, deps.store
    started = time.monotonic()
    budget = Budget(s.max_total_tokens, s.max_run_seconds)

    # 0. Input guardrails: redact once, before anything is sent to an LLM.
    scope = policy_scope(policy_text)
    raw_clauses = split_clauses(policy_text)
    screened = {c.clause_id: screen(c.text) for c in raw_clauses}
    clauses = [c.model_copy(update={"text": screened[c.clause_id].text}) for c in raw_clauses]
    by_id = {c.clause_id: c for c in clauses}
    scope = screen(scope).text if scope else None

    run_id = make_run_id("\n".join(c.text for c in clauses), s.planner_model, s.worker_model)
    resumed = False
    if store:
        if fresh:
            store.reset(run_id)
        resumed = store.start(run_id, policy_name)
    done = store.load_findings(run_id) if store else {}

    # 1. Plan (reused from the checkpoint when resuming)
    planner: AgentResult | None = None
    plan = store.load_plan(run_id) if store else None
    planner_stop = "checkpoint"
    if plan is None:
        try:
            planner = await run_agent(
                name="planner", llm=deps.planner_llm, system=PLANNER_SYSTEM,
                user=planner_user(clauses, scope), budget=budget, max_steps=3,
                tools=[terminal_tool("submit_plan", "Submit the audit plan.", Plan)],
            )  # fmt: skip
            planner_stop = planner.stop_reason
        except Exception as e:  # planner down: fall back to checking every clause
            planner_stop = f"error ({type(e).__name__})"
        output = planner.output if planner else None
        plan = reconcile_plan(output, clauses)  # type: ignore[arg-type]
        if store and output is not None:
            store.save_plan(run_id, plan)

    # 2. Workers for clauses without a checkpointed finding, at most N concurrently.
    sem = asyncio.Semaphore(s.max_parallel_workers)
    tools = make_law_tools(deps.law) + [
        terminal_tool(
            "submit_finding",
            "Submit the finding for this clause.",
            Finding,
            check=functools.partial(check_finding, require_full_read=s.require_full_read),
        )
    ]
    todo = [t for t in plan.tasks if t.clause_id not in done]

    async def check(task: CheckTask) -> AgentResult | BaseException:
        async with sem:
            try:
                return await run_agent(
                    name=f"worker:{task.clause_id}", llm=deps.worker_llm, system=WORKER_SYSTEM,
                    user=worker_user(by_id[task.clause_id], task, scope), tools=tools,
                    budget=budget, max_steps=s.max_steps_per_worker,
                )  # fmt: skip
            except Exception as e:  # isolate failures: one worker cannot sink the run
                return e

    results = await asyncio.gather(*(check(t) for t in todo))

    # 3. Output guardrails + checkpoint + assemble
    flags = {c.clause_id: ClauseFlags(clause_id=c.clause_id,
                                      injection=screened[c.clause_id].injection_hits,
                                      redactions=dict(screened[c.clause_id].redactions))
             for c in clauses}  # fmt: skip
    findings: dict[str, Finding] = dict(done)
    stops: Counter = Counter()
    for task, r in zip(todo, results, strict=True):
        cid = task.clause_id
        if isinstance(r, BaseException):
            stops["error"] += 1
            findings[cid] = _unclear(cid, f"the agent failed ({type(r).__name__})")
            continue
        stops[r.stop_reason] += 1
        if isinstance(r.output, Finding):
            f, dropped = enforce(r.output.model_copy(update={"clause_id": cid}), r.messages)
            flags[cid].dropped_citations = dropped
            findings[cid] = f
            if store:
                store.save_finding(run_id, f, r.tokens, r.steps, r.tool_calls)
        else:
            findings[cid] = _unclear(cid, f"the agent stopped early ({r.stop_reason})")

    ordered = [findings[t.clause_id] for t in plan.tasks]
    complete = len(stops) == 0 or set(stops) == {"completed"}
    if store:
        store.finish(run_id, "completed" if complete else "partial")

    worker_results = [r for r in results if isinstance(r, AgentResult)]
    all_results = ([planner] if planner else []) + worker_results
    stats = {
        "clauses": len(clauses),
        "checked": len(plan.tasks),
        "skipped": len(plan.skipped),
        "resumed": resumed,
        "from_checkpoint": len(done),
        "verdicts": dict(Counter(f.verdict for f in ordered)),
        "planner_stop": planner_stop,
        "worker_stops": dict(stops),
        "llm_calls": budget.llm_calls,
        "tokens": budget.tokens_used,
        "tool_calls": dict(Counter(n for r in all_results for n in r.tool_calls)),
        "rejected_submissions": sum(
            1
            for r in worker_results
            for m in r.messages
            if m.get("role") == "tool" and m.get("content", "").startswith("Rejected:")
        ),  # fmt: skip
        "redactions": dict(sum((Counter(f.redactions) for f in flags.values()), Counter())),
        "injection_flags": sum(bool(f.injection) for f in flags.values()),
        "seconds": round(time.monotonic() - started, 1),
    }
    return AuditReport(
        policy_name=policy_name, run_id=run_id, scope=scope, clauses=clauses, findings=ordered,
        skipped=plan.skipped,
        flags=[f for f in flags.values() if f.injection or f.redactions or f.dropped_citations],
        stats=stats,
    )  # fmt: skip
