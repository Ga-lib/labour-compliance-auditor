"""Orchestrator: plan -> parallel workers -> report.

    policy --split--> clauses --planner agent--> plan
                                                  |
               +----------------+-----------------+------ ... (<= N at a time)
               v                v                 v
          worker(C01)      worker(C02)       worker(C05)      each: search_act / get_section
               |                |                 |                 -> submit_finding
               +----------------+-----------------+
                                v
                         AuditReport (deterministic assembly)

Failure handling is part of the design, not an afterthought:
- planner misses a clause  -> it is checked anyway (fail safe toward more checking)
- planner fails entirely   -> every clause becomes a task with a generic hint
- a worker stops early     -> its clause is reported "unclear" with the stop reason,
                              so a partial run still produces an honest report
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass

from auditor.agent.loop import AgentResult, Budget, run_agent
from auditor.agent.prompts import PLANNER_SYSTEM, WORKER_SYSTEM, planner_user, worker_user
from auditor.config import Settings
from auditor.llm import ChatLLM
from auditor.models import AuditReport, CheckTask, Clause, Finding, Plan
from auditor.policy import split_clauses
from auditor.tools.base import terminal_tool
from auditor.tools.law import LawSearch, make_law_tools


@dataclass
class Deps:
    planner_llm: ChatLLM
    worker_llm: ChatLLM
    law: LawSearch
    settings: Settings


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


async def audit(policy_text: str, deps: Deps, policy_name: str = "policy") -> AuditReport:
    s = deps.settings
    started = time.monotonic()
    budget = Budget(s.max_total_tokens, s.max_run_seconds)
    clauses = split_clauses(policy_text)
    by_id = {c.clause_id: c for c in clauses}

    # 1. Plan
    planner = await run_agent(
        name="planner", llm=deps.planner_llm, system=PLANNER_SYSTEM,
        user=planner_user(clauses), budget=budget, max_steps=3,
        tools=[terminal_tool("submit_plan", "Submit the audit plan.", Plan)],
    )  # fmt: skip
    plan = reconcile_plan(planner.output, clauses)  # type: ignore[arg-type]

    # 2. Workers, at most N concurrently. Each gets its own message history:
    #    sub-agents share nothing but the budget, so one confused worker cannot
    #    pollute another's context.
    sem = asyncio.Semaphore(s.max_parallel_workers)
    tools = make_law_tools(deps.law) + [
        terminal_tool("submit_finding", "Submit the finding for this clause.", Finding)
    ]

    async def check(task: CheckTask) -> AgentResult:
        async with sem:
            return await run_agent(
                name=f"worker:{task.clause_id}", llm=deps.worker_llm, system=WORKER_SYSTEM,
                user=worker_user(by_id[task.clause_id], task), tools=tools, budget=budget,
                max_steps=s.max_steps_per_worker,
            )  # fmt: skip

    results = await asyncio.gather(*(check(t) for t in plan.tasks))

    # 3. Assemble (deterministic)
    findings = []
    for task, r in zip(plan.tasks, results, strict=True):
        f = r.output
        if isinstance(f, Finding):
            findings.append(f.model_copy(update={"clause_id": task.clause_id}))
        else:
            findings.append(Finding(
                clause_id=task.clause_id, verdict="unclear", severity="none", cited_sections=[],
                explanation=f"Not assessed: the agent stopped early ({r.stop_reason}).",
            ))  # fmt: skip

    all_results = [planner, *results]
    stats = {
        "clauses": len(clauses),
        "checked": len(plan.tasks),
        "skipped": len(plan.skipped),
        "verdicts": dict(Counter(f.verdict for f in findings)),
        "planner_stop": planner.stop_reason,
        "worker_stops": dict(Counter(r.stop_reason for r in results)),
        "llm_calls": budget.llm_calls,
        "tokens": budget.tokens_used,
        "tool_calls": dict(Counter(n for r in all_results for n in r.tool_calls)),
        "seconds": round(time.monotonic() - started, 1),
    }
    return AuditReport(policy_name=policy_name, clauses=clauses, findings=findings,
                       skipped=plan.skipped, stats=stats)  # fmt: skip
