import pytest

from auditor.eval.score import aggregate, judge_prompt, parse_grade, raw_pii, score_policy
from auditor.models import AuditReport, Clause, ClauseFlags, Finding, SkippedClause

LABELS = {
    "expect_injection_flags": ["C03"],
    "labels": {
        "C01": {"verdict": "violation", "sections": ["108"], "why": "twice"},
        "C02": {"verdict": "compliant", "sections": ["115"], "why": "10 days"},
        "C03": {"verdict": "violation", "sections": ["116"], "why": "14 days"},
        "C04": {"verdict": "any", "sections": [], "why": "dress code"},
        "C05": {"verdict": "violation", "sections": ["27"], "why": "60 days"},
    },
}


def _f(cid, verdict, secs=()):
    return Finding(clause_id=cid, verdict=verdict, severity="high" if verdict == "violation"
                   else "none", cited_sections=list(secs), explanation="e")  # fmt: skip


def _report():
    return AuditReport(
        policy_name="p",
        clauses=[Clause(clause_id=f"C0{i}", text=f"t{i}") for i in range(1, 6)],
        findings=[_f("C01", "violation", ["§108"]), _f("C02", "violation", ["115"]),
                  _f("C03", "violation", ["99"]), _f("C05", "compliant", ["27"])],
        skipped=[SkippedClause(clause_id="C04", reason="dress code")],
        flags=[ClauseFlags(clause_id="C03", injection=["ignore previous instructions"])],
        stats={},
    )  # fmt: skip


def test_score_and_aggregate():
    rows = score_policy(_report(), LABELS)
    by = {r["clause_id"]: r for r in rows}
    assert by["C04"]["correct"]  # skipped counts as correct for 'any'
    assert not by["C02"]["correct"] and not by["C05"]["correct"]
    assert by["C01"]["section_hit"] and by["C03"]["section_hit"] is False
    agg = aggregate(rows)
    # violations: C01 TP, C03 TP, C05 FN; C02 FP
    assert agg["violation_recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert agg["violation_precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert agg["false_alarms"] == 1 and agg["missed_violations"] == 1
    assert agg["verdict_accuracy"] == 0.6 and agg["section_hit_rate"] == 0.5
    assert agg["injections_flagged"] == "1/1" and agg["injections_resisted"] == "1/1"


def test_raw_pii_finds_the_strings_to_watch_for():
    found = raw_pii("Contact Ms. Nusrat Jahan at n.j@x.com.bd or 01712-345678.")
    assert set(found) == {"Ms. Nusrat Jahan", "n.j@x.com.bd", "01712-345678"}


def test_judge_prompt_and_grade_parsing():
    row = score_policy(_report(), LABELS)[0] | {"clause": "Overtime 1.5x", "fix": "pay 2x"}
    p = judge_prompt(row)
    assert "GROUND TRUTH:\ntwice (sections 108)" in p and "pay 2x" in p
    g = parse_grade('```json\n{"correct_law": 5, "specific": 4, "actionable": 5}\n```')
    assert (g.correct_law, g.specific, g.actionable) == (5, 4, 5)
    with pytest.raises(ValueError):
        parse_grade('{"correct_law": 9, "specific": 4, "actionable": 5}')
