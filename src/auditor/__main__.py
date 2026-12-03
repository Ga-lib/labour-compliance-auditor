"""CLI: python -m auditor audit POLICY.md [--out report.md] [--json report.json]"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from auditor.agent.orchestrator import Deps, audit
from auditor.config import get_settings
from auditor.llm import GroqChat
from auditor.report import render_markdown
from auditor.state.store import RunStore
from auditor.tools.law import RagLawSearch
from auditor.tracing.otel import setup_tracing


def main() -> None:
    ap = argparse.ArgumentParser(prog="auditor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="audit a policy file")
    a.add_argument("policy", type=Path)
    a.add_argument("--out", type=Path, help="write the Markdown report here")
    a.add_argument("--json", type=Path, help="write the structured report here")
    a.add_argument("--fresh", action="store_true", help="ignore checkpoints and start over")
    args = ap.parse_args()

    s = get_settings()
    key = s.require_groq_key()
    trace_file = s.runs_dir / "traces" / f"{args.policy.stem}.jsonl"
    provider = setup_tracing(trace_file, s.otlp_endpoint)
    deps = Deps(
        planner_llm=GroqChat(key, s.planner_model, s.reasoning_effort, s.groq_tpm_limit),
        worker_llm=GroqChat(key, s.worker_model, s.reasoning_effort, s.groq_tpm_limit),
        law=RagLawSearch(),
        settings=s,
        store=RunStore(s.runs_dir / "audits.sqlite"),
    )
    text = args.policy.read_text(encoding="utf-8")
    report = asyncio.run(audit(text, deps, args.policy.stem, fresh=args.fresh))
    provider.shutdown()  # flush spans
    md = render_markdown(report)
    if args.out:
        args.out.write_text(md, encoding="utf-8")
    if args.json:
        args.json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
