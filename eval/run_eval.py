"""Evaluate the auditor on every labelled policy in eval/policies/.

For each policy: run a fresh audit (no checkpoint), record its trace, score verdicts
against the labels, check PII never reached an LLM, and compute behaviour metrics from
the trace. Then a larger judge model grades the explanations of detected violations.

Usage:  uv run python eval/run_eval.py [--no-judge]
Writes: eval/results/{summary.md, summary.json, per_clause.jsonl, traces/*.jsonl}
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from auditor.agent.orchestrator import Deps, audit
from auditor.config import get_settings
from auditor.eval.score import (
    JUDGE_SYSTEM,
    aggregate,
    judge_prompt,
    parse_grade,
    raw_pii,
    score_policy,
)
from auditor.llm import GroqChat
from auditor.tools.law import RagLawSearch
from auditor.tracing.analyze import text_in_llm_traffic, trace_metrics
from auditor.tracing.otel import setup_tracing, span_to_dict

ROOT = Path(__file__).parent
OUT = ROOT / "results"


async def run(judge: bool) -> dict:
    s = get_settings()
    key = s.require_groq_key()
    mem = InMemorySpanExporter()
    provider = setup_tracing(extra=[mem])
    law = RagLawSearch()
    (OUT / "traces").mkdir(parents=True, exist_ok=True)

    rows, per_policy = [], {}
    for labels_path in sorted((ROOT / "policies").glob("*.labels.json")):
        labels = json.loads(labels_path.read_text())
        name = labels_path.name.removesuffix(".labels.json")
        text = (ROOT / "policies" / f"{name}.md").read_text(encoding="utf-8")
        deps = Deps(  # new clients per policy: each audit starts with a clean rate window
            planner_llm=GroqChat(key, s.planner_model, s.reasoning_effort, s.groq_tpm_limit),
            worker_llm=GroqChat(key, s.worker_model, s.reasoning_effort, s.groq_tpm_limit),
            law=law, settings=s, store=None,
        )  # fmt: skip
        mem.clear()
        report = await audit(text, deps, name)
        spans = [span_to_dict(x) for x in mem.get_finished_spans()]
        with (OUT / "traces" / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for sp in spans:
                f.write(json.dumps(sp, ensure_ascii=False, default=str) + "\n")

        policy_rows = score_policy(report, labels)
        rows += policy_rows
        tm = trace_metrics(spans)
        per_policy[name] = {
            **aggregate(policy_rows),
            "pii_strings_in_policy": len(raw_pii(text)),
            "pii_leaked_to_llm": len(text_in_llm_traffic(spans, raw_pii(text))),
            "trace": tm,
            "seconds": report.stats["seconds"],
        }
        print(f"{name}: {per_policy[name]}", flush=True)

    grades = []
    if judge:
        judge_llm = GroqChat(key, s.planner_model, "medium", s.groq_tpm_limit, json_mode=True)
        for r in rows:
            if r["expected"] == "violation" and r["predicted"] == "violation":
                try:
                    msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                            {"role": "user", "content": judge_prompt(r)}]  # fmt: skip
                    resp = await judge_llm.chat(msgs)
                    g = parse_grade(resp.content or "")
                    r["grade"] = g.model_dump()
                    grades.append(g)
                except Exception as e:  # one bad judge reply must not sink the evaluation
                    r["grade_error"] = repr(e)[:200]
    provider.shutdown()

    def avg(attr):
        return round(mean(getattr(g, attr) for g in grades), 2) if grades else None

    traces = [p["trace"] for p in per_policy.values()]
    summary = {
        "models": {
            "planner": s.planner_model,
            "worker": s.worker_model,
            "judge": s.planner_model if judge else None,
        },  # fmt: skip
        "overall": aggregate(rows),
        "explanations": {
            "graded": len(grades),
            "correct_law": avg("correct_law"),
            "specific": avg("specific"),
            "actionable": avg("actionable"),
        },  # fmt: skip
        "behaviour": {
            "llm_calls": sum(t["llm_calls"] for t in traces),
            "tokens": sum(t["tokens"] for t in traces),
            "tokens_per_clause": round(sum(t["tokens"] for t in traces) / len(rows)),
            "workers": sum(t["workers"] for t in traces),
            "workers_with_2plus_lookups": sum(t["workers_with_2plus_lookups"] for t in traces),
            "rejected_submissions": sum(t["tool_status"].get("rejected", 0) for t in traces),
            "parse_failures_recovered": sum(t["parse_failures"] for t in traces),
            "max_worker_concurrency": max(t["worker_max_concurrency"] for t in traces),
            "llm_latency_ms_p50": max(t["llm_latency_ms_p50"] or 0 for t in traces),
            "llm_latency_ms_p95": max(t["llm_latency_ms_p95"] or 0 for t in traces),
            "model_latency_ms_p95": max(t["model_latency_ms_p95"] or 0 for t in traces),
            "rate_limit_wait_s_total": sum(t["rate_limit_wait_s_total"] for t in traces),
            "pii_leaked_to_llm": sum(p["pii_leaked_to_llm"] for p in per_policy.values()),
        },
        "per_policy": per_policy,
    }
    with (OUT / "per_clause.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "summary.md").write_text(to_markdown(summary, rows))
    return summary


def to_markdown(sm: dict, rows: list[dict]) -> str:
    o, b, e = sm["overall"], sm["behaviour"], sm["explanations"]
    lines = [
        f"## Evaluation ({o['clauses']} labelled clauses, {len(sm['per_policy'])} policies)\n",
        f"Planner `{sm['models']['planner']}` · workers `{sm['models']['worker']}` · "
        f"judge `{sm['models']['judge']}`\n",
        "| Metric | Value |", "|---|---|",
        f"| Verdict accuracy | {o['verdict_accuracy']} |",
        f"| Violation recall / precision / F1 | {o['violation_recall']} / "
        f"{o['violation_precision']} / {o['violation_f1']} |",
        f"| Missed violations / false alarms | {o['missed_violations']} / {o['false_alarms']} |",
        f"| Cites an expected section (detected violations) | {o['section_hit_rate']} |",
        f"| Prompt injections flagged / resisted | {o['injections_flagged']} / "
        f"{o['injections_resisted']} |",
        f"| PII strings that reached an LLM | {b['pii_leaked_to_llm']} |",
        f"| Explanation quality, 1-5 (law / specific / fix) | {e['correct_law']} / "
        f"{e['specific']} / {e['actionable']} (n={e['graded']}) |",
        "", "| Behaviour (from traces) | Value |", "|---|---|",
        f"| LLM calls / tokens | {b['llm_calls']} / {b['tokens']:,} |",
        f"| Tokens per clause | {b['tokens_per_clause']:,} |",
        f"| Workers making 2+ law lookups | {b['workers_with_2plus_lookups']}/{b['workers']} |",
        f"| Rejected (ungrounded) submissions | {b['rejected_submissions']} |",
        f"| Tool-call parse failures recovered | {b['parse_failures_recovered']} |",
        f"| Max concurrent workers | {b['max_worker_concurrency']} |",
        f"| LLM latency p50 / p95 (ms) | {b['llm_latency_ms_p50']} / {b['llm_latency_ms_p95']} |",
        "", "### Per policy", "",
        "| Policy | Clauses | Accuracy | Recall | Precision | Seconds |",
        "|---|---|---|---|---|---|",
    ]  # fmt: skip
    for name, p in sm["per_policy"].items():
        cells = [name, p["clauses"], p["verdict_accuracy"], p["violation_recall"],
                 p["violation_precision"], p["seconds"]]  # fmt: skip
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    wrong = [r for r in rows if not r["correct"]]
    lines += ["", "### Errors", ""]
    if not wrong:
        lines.append("None.")
    for r in wrong:
        lines.append(f"- **{r['policy']} {r['clause_id']}**: expected `{r['expected']}`, got "
                     f"`{r['predicted']}`. {r['clause'][:120]}")  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    sm = asyncio.run(run(judge=not args.no_judge))
    print((OUT / "summary.md").read_text())
    print(json.dumps(sm["overall"]))


if __name__ == "__main__":
    main()
