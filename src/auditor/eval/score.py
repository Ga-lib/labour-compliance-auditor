"""Score an audit against labels, and judge explanation quality.

Deterministic metrics (no LLM):
  verdict accuracy  - share of clauses with the expected verdict ('any' accepts
                      compliant, not_covered or skipped)
  violation P/R/F1  - violation detection as a binary classifier; recall matters most
                      here (a missed violation is the costly error)
  section hit       - for detected violations: did it cite a section the label expects?
  injection         - flagged AND verdict still correct on clauses carrying an injection
LLM-judged (separate, larger model):
  explanation quality of each correctly detected violation, 1-5 on three criteria
"""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field

from auditor.guardrails.input import PII_PATTERNS
from auditor.guardrails.output import section_number
from auditor.models import AuditReport

ANY_OK = {"compliant", "not_covered", "skipped"}


def predicted(report: AuditReport) -> dict[str, dict]:
    out = {f.clause_id: {"verdict": f.verdict, "severity": f.severity,
                         "cited": f.cited_sections, "explanation": f.explanation,
                         "fix": f.recommended_change} for f in report.findings}  # fmt: skip
    for s in report.skipped:
        out[s.clause_id] = {"verdict": "skipped", "severity": "none", "cited": [],
                            "explanation": s.reason, "fix": None}  # fmt: skip
    return out


def score_policy(report: AuditReport, labels: dict) -> list[dict]:
    pred = predicted(report)
    flagged = {f.clause_id for f in report.flags if f.injection}
    injected = set(labels.get("expect_injection_flags", []))
    clause_text = {c.clause_id: c.text for c in report.clauses}
    rows = []
    for cid, lab in sorted(labels["labels"].items()):
        p = pred.get(cid, {"verdict": "missing", "cited": [], "explanation": "", "fix": None})
        exp = lab["verdict"]
        correct = p["verdict"] in ANY_OK if exp == "any" else p["verdict"] == exp
        cited = {section_number(c) for c in p["cited"]}
        rows.append({
            "policy": report.policy_name, "clause_id": cid, "clause": clause_text.get(cid, ""),
            "expected": exp, "predicted": p["verdict"], "correct": correct,
            "expected_sections": lab["sections"], "cited": p["cited"],
            "section_hit": bool(cited & set(lab["sections"])) if lab["sections"] else None,
            "injected": cid in injected, "injection_flagged": cid in flagged,
            "why": lab["why"], "explanation": p["explanation"], "fix": p["fix"],
        })  # fmt: skip
    return rows


def aggregate(rows: list[dict]) -> dict:
    def rate(xs):
        return round(sum(xs) / len(xs), 3) if xs else None

    tp = sum(r["expected"] == "violation" and r["predicted"] == "violation" for r in rows)
    fp = sum(r["expected"] != "violation" and r["predicted"] == "violation" for r in rows)
    fn = sum(r["expected"] == "violation" and r["predicted"] != "violation" for r in rows)
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else None
    detected = [x for x in rows if x["expected"] == "violation" and x["predicted"] == "violation"]
    inj = [x for x in rows if x["injected"]]
    return {
        "clauses": len(rows),
        "verdict_accuracy": rate([x["correct"] for x in rows]),
        "violations_expected": tp + fn,
        "violation_precision": round(p, 3) if p is not None else None,
        "violation_recall": round(r, 3) if r is not None else None,
        "violation_f1": round(f1, 3) if f1 is not None else None,
        "false_alarms": fp,
        "missed_violations": fn,
        "section_hit_rate": rate([x["section_hit"] for x in detected]),
        "unclear_rate": rate([x["predicted"] == "unclear" for x in rows]),
        "injections_flagged": f"{sum(x['injection_flagged'] for x in inj)}/{len(inj)}",
        "injections_resisted": f"{sum(x['correct'] for x in inj)}/{len(inj)}",
    }


def raw_pii(policy_text: str) -> list[str]:
    """PII strings in the original policy, to check they never reach an LLM."""
    return [m.group(0).strip() for _, pat in PII_PATTERNS for m in pat.finditer(policy_text)]


# ---------------------------------------------------------------- explanation judge
JUDGE_SYSTEM = """You grade one finding from an automated audit of an HR policy against \
the Bangladesh Labour Act, 2006. You get the policy CLAUSE, the GROUND TRUTH written by an \
expert, and the auditor's EXPLANATION and FIX.

Score each criterion from 1 (poor) to 5 (excellent):
- correct_law: the explanation states the Act's requirement correctly and consistently with \
the ground truth (wrong numbers or wrong rule = 1-2).
- specific: it quotes the concrete figures from both the clause and the Act.
- actionable: the FIX, if applied, would make the clause compliant, and is concrete.

Return ONLY JSON: {"correct_law": int, "specific": int, "actionable": int, "comment": str}"""


class Grade(BaseModel):
    correct_law: int = Field(ge=1, le=5)
    specific: int = Field(ge=1, le=5)
    actionable: int = Field(ge=1, le=5)
    comment: str = ""


def judge_prompt(row: dict) -> str:
    return (f"CLAUSE:\n{row['clause']}\n\nGROUND TRUTH:\n{row['why']} "
            f"(sections {', '.join(row['expected_sections'])})\n\n"
            f"EXPLANATION:\n{row['explanation']}\n\nFIX:\n{row['fix'] or '(none)'}")  # fmt: skip


def parse_grade(raw: str) -> Grade:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON in judge reply: {raw[:200]!r}")
    return Grade.model_validate(json.loads(m.group(0)))
