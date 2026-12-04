"""Output guardrails: a finding is accepted only if its citations are grounded.

A cited section must (1) exist in the Act, and (2) have appeared in the text this
worker actually received from its tools. A model can know that "section 108 is about
overtime" from pre-training, but the audit must rest on the text it read, not on
memory, so a citation it never retrieved is rejected.

The check runs INSIDE the agent loop: a rejected submission goes back to the model with
the reason, and it can search again and resubmit. Only if it never produces a grounded
finding does the orchestrator downgrade the result (see `enforce`).
"""

from __future__ import annotations

import re

from auditor.models import Finding

# "[§27(1)-(3A)] Termination..." headers emitted by the law tools
_TOOL_CITATION = re.compile(r"^\[§(\d{1,3}[A-Z]?)", re.MULTILINE)
_SECTION_NUMBER = re.compile(r"(\d{1,3}[A-Z]?)")


def section_number(ref: str) -> str | None:
    """'§4(8)-(12)' -> '4', 'Section 108' -> '108', '2(8)' -> '2', 'Schedule 1' -> None."""
    if "schedule" in ref.lower():
        return None
    m = _SECTION_NUMBER.search(ref)
    return m.group(1).upper() if m else None


def sections_seen(messages: list[dict]) -> set[str]:
    """Every section number that appeared in this agent's tool results."""
    seen: set[str] = set()
    for m in messages:
        if m.get("role") == "tool":
            seen.update(s.upper() for s in _TOOL_CITATION.findall(m.get("content", "")))
    return seen


def sections_read_in_full(messages: list[dict]) -> set[str]:
    """Section numbers returned by `get_section` calls (full text, not a search snippet)."""
    full_read_ids = {
        c["id"]
        for m in messages
        if m.get("role") == "assistant"
        for c in m.get("tool_calls") or []
        if c["function"]["name"] == "get_section"
    }
    return {
        s.upper()
        for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id") in full_read_ids
        for s in _TOOL_CITATION.findall(m.get("content", ""))
    }


def check_finding(f: Finding, messages: list[dict], require_full_read: bool = True) -> str | None:
    """Return an error for the model, or None if the finding is acceptable."""
    if f.verdict in ("violation", "compliant") and not f.cited_sections:
        return "A violation or compliant verdict must cite at least one section you read."
    seen = sections_seen(messages)
    bad = [c for c in f.cited_sections if section_number(c) not in seen]
    if bad:
        return (
            f"These cited sections were not in your search results: {bad}. Cite only "
            f"sections you retrieved ({sorted(seen) or 'none yet'}); search again if needed."
        )
    # Minimum research: a decisive verdict must rest on the full text of a section, not
    # only on a 180-word search snippet that may cut off an exception or a condition.
    if require_full_read and f.verdict in ("violation", "compliant"):
        cited = {section_number(c) for c in f.cited_sections} - {None}
        if cited and not cited & sections_read_in_full(messages):
            first = sorted(cited)[0]
            return (
                f"Before deciding, read the full text of a section you rely on: call "
                f"get_section with section_id '{first}', then submit again."
            )
    return None


def enforce(f: Finding, messages: list[dict]) -> tuple[Finding, list[str]]:
    """Final safety net after the loop: drop ungrounded citations; a violation or
    compliance verdict left with no grounded citation becomes 'unclear'."""
    seen = sections_seen(messages)
    keep = [c for c in f.cited_sections if section_number(c) in seen]
    dropped = [c for c in f.cited_sections if c not in keep]
    if not dropped:
        return f, []
    update: dict = {"cited_sections": keep}
    if not keep and f.verdict in ("violation", "compliant"):
        note = " [Downgraded: no grounded citation.]"
        update |= {"verdict": "unclear", "severity": "none", "explanation": f.explanation + note}
    return f.model_copy(update=update), dropped
