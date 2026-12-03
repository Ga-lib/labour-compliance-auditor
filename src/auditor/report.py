"""Render an AuditReport as Markdown."""

from __future__ import annotations

from auditor.models import AuditReport

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "none": 3}
ICON = {"violation": "❌", "compliant": "✅", "unclear": "❓", "not_covered": "➖"}


def _secs(ids: list[str]) -> str:
    return ", ".join(f"§{s.lstrip('§')}" for s in ids) or "—"


def render_markdown(r: AuditReport) -> str:
    clause = {c.clause_id: c for c in r.clauses}
    v = [f for f in r.findings if f.verdict == "violation"]
    v.sort(key=lambda f: (SEVERITY_ORDER[f.severity], f.clause_id))
    st = r.stats
    out = [
        f"# Compliance audit: {r.policy_name}",
        "",
        f"Checked **{st['checked']}** of {st['clauses']} clauses against the Bangladesh "
        f"Labour Act, 2006 (as amended up to 2018). **{len(v)} violation(s)** found.",
        "",
        "> Automated compliance screening, not legal advice.",
        "",
        "## Violations",
        "",
    ]
    if not v:
        out.append("None found.")
    for f in v:
        c = clause[f.clause_id]
        out += [
            f"### {f.clause_id} · {f.severity.upper()} · {_secs(f.cited_sections)}",
            f"> {c.text}",
            "",
            f.explanation,
            "",
            *( [f"**Fix:** {f.recommended_change}", ""] if f.recommended_change else [] ),
        ]  # fmt: skip
    out += ["## All clauses", "", "| Clause | Verdict | Severity | Act | Note |",
            "|---|---|---|---|---|"]  # fmt: skip
    for f in sorted(r.findings, key=lambda f: f.clause_id):
        note = f.explanation.replace("|", "/").replace("\n", " ")
        note = note if len(note) <= 140 else note[:137] + "..."
        out.append(f"| {f.clause_id} | {ICON[f.verdict]} {f.verdict} | {f.severity} | "
                   f"{_secs(f.cited_sections)} | {note} |")  # fmt: skip
    for s in r.skipped:
        out.append(f"| {s.clause_id} | ➖ skipped | — | — | {s.reason} |")
    out += [
        "",
        "## Run statistics",
        "",
        f"{st['llm_calls']} LLM calls · {st['tokens']:,} tokens · {st['seconds']} s · "
        f"tool calls {st['tool_calls']} · worker stops {st['worker_stops']}",
    ]
    return "\n".join(out) + "\n"
