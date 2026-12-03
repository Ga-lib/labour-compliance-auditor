"""Split a policy document (Markdown or plain text) into clauses.

This is deliberately NOT done by the LLM: splitting is deterministic, cheap and must
be exactly reproducible, so clause ids stay stable across runs, checkpoints and
evaluation labels. The LLM is used for judgement, not for things code does reliably.
"""

from __future__ import annotations

import re

from auditor.models import Clause

HEADING = re.compile(r"^#{1,6}\s+(.*)$")
NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*[.)]|[-*])\s+")


def policy_scope(text: str) -> str | None:
    """The document title (first top-level heading), e.g. '... Handbook (Factory Staff)'.

    Workers need it: whether 1 weekly holiday is enough depends on whether the policy
    covers a factory or a shop, and that fact lives in the title, not in the clause.
    """
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def split_clauses(text: str) -> list[Clause]:
    """One clause per paragraph or list item; the latest heading travels with it."""
    clauses: list[Clause] = []
    heading: str | None = None
    buf: list[str] = []

    def flush() -> None:
        body = " ".join(" ".join(buf).split())
        if body:
            clauses.append(Clause(clause_id=f"C{len(clauses) + 1:02d}", heading=heading,
                                  text=body))  # fmt: skip
        buf.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if m := HEADING.match(stripped):
            flush()
            heading = None if stripped.startswith("# ") else m.group(1).strip()
        elif not stripped:
            flush()
        elif NUMBERED.match(stripped):  # a new list item starts a new clause
            flush()
            buf.append(NUMBERED.sub("", stripped))
        else:
            buf.append(stripped)
    flush()
    return clauses
