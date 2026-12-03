"""Domain models: what flows between the planner, the workers and the report."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Verdict = Literal["compliant", "violation", "unclear", "not_covered"]
Severity = Literal["high", "medium", "low", "none"]


class Clause(BaseModel):
    clause_id: str  # "C03"
    heading: str | None = None
    text: str


class CheckTask(BaseModel):
    clause_id: str = Field(description="Id of the clause to check, e.g. C03")
    topic: str = Field(description="Labour-law topic, e.g. 'overtime pay', 'sick leave'")
    search_hint: str = Field(description="A short search query for the Labour Act")


class SkippedClause(BaseModel):
    clause_id: str
    reason: str = Field(description="Why the Labour Act does not regulate this clause")


class Plan(BaseModel):
    """Planner output. Every clause must appear in exactly one of the two lists."""

    tasks: list[CheckTask]
    skipped: list[SkippedClause] = Field(default_factory=list)


class Finding(BaseModel):
    """Worker output for one clause."""

    clause_id: str
    verdict: Verdict = Field(
        description="violation: the clause breaks the Act or gives less than it requires; "
        "compliant: it meets or exceeds the Act; not_covered: the Act does not regulate "
        "this; unclear: the sources found were insufficient to decide"
    )
    severity: Severity = Field(
        description="high: clear breach of a worker entitlement or protection; medium: "
        "breach with limited impact; low: minor or technical; none: not a violation"
    )
    cited_sections: list[str] = Field(
        description="Act sections relied on, as numbers like '108' or '2(8)'"
    )
    explanation: str = Field(description="2-4 sentences comparing the clause with the Act")
    recommended_change: str | None = Field(
        default=None, description="For violations: how to fix the clause"
    )

    @model_validator(mode="after")
    def _consistent(self) -> Finding:
        if self.verdict == "violation" and self.severity == "none":
            raise ValueError("a violation needs a severity of high, medium or low")
        if self.verdict != "violation" and self.severity != "none":
            raise ValueError(f"severity must be 'none' when verdict is '{self.verdict}'")
        return self


class ClauseFlags(BaseModel):
    clause_id: str
    injection: list[str] = Field(default_factory=list)  # matched suspicious snippets
    redactions: dict[str, int] = Field(default_factory=dict)
    dropped_citations: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    policy_name: str
    run_id: str = ""
    scope: str | None = None
    clauses: list[Clause]
    findings: list[Finding]
    skipped: list[SkippedClause]
    flags: list[ClauseFlags] = Field(default_factory=list)
    stats: dict
