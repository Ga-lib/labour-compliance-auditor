"""SQLite checkpoint store: a long run can crash, time out or hit a quota and resume.

What is saved, and when:
- the plan, once the planner finishes  -> a resumed run never re-plans
- each finding, the moment its worker completes successfully
Workers that stopped early or failed are NOT saved, so a resumed run retries exactly
those clauses. The run id is a hash of the redacted policy text and the model names,
so re-running the same audit resumes it, and changing the policy or models starts fresh.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from auditor.models import Finding, Plan

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, policy_name TEXT, created_at TEXT, status TEXT, plan TEXT
);
CREATE TABLE IF NOT EXISTS findings (
    run_id TEXT, clause_id TEXT, finding TEXT, tokens INTEGER, steps INTEGER,
    tool_calls TEXT, created_at TEXT, PRIMARY KEY (run_id, clause_id)
);
"""


def make_run_id(policy_text: str, *models: str) -> str:
    h = hashlib.sha256("\x00".join([policy_text, *models]).encode())
    return h.hexdigest()[:12]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunStore:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.executescript(SCHEMA)

    def start(self, run_id: str, policy_name: str) -> bool:
        """Create the run if new. Returns True if an existing run is being resumed."""
        row = self.db.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if not row:
            self.db.execute("INSERT INTO runs VALUES (?,?,?,?,NULL)",
                            (run_id, policy_name, _now(), "running"))  # fmt: skip
            self.db.commit()
        return row is not None

    def reset(self, run_id: str) -> None:
        self.db.execute("DELETE FROM findings WHERE run_id=?", (run_id,))
        self.db.execute("DELETE FROM runs WHERE run_id=?", (run_id,))
        self.db.commit()

    def save_plan(self, run_id: str, plan: Plan) -> None:
        self.db.execute("UPDATE runs SET plan=? WHERE run_id=?", (plan.model_dump_json(), run_id))
        self.db.commit()

    def load_plan(self, run_id: str) -> Plan | None:
        row = self.db.execute("SELECT plan FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return Plan.model_validate_json(row[0]) if row and row[0] else None

    def save_finding(self, run_id: str, f: Finding, tokens: int, steps: int,
                     tool_calls: list[str]) -> None:  # fmt: skip
        self.db.execute(
            "INSERT OR REPLACE INTO findings VALUES (?,?,?,?,?,?,?)",
            (run_id, f.clause_id, f.model_dump_json(), tokens, steps, json.dumps(tool_calls),
             _now()),
        )  # fmt: skip
        self.db.commit()  # one commit per finding: a crash loses at most the clause in flight

    def load_findings(self, run_id: str) -> dict[str, Finding]:
        rows = self.db.execute("SELECT clause_id, finding FROM findings WHERE run_id=?",
                               (run_id,))  # fmt: skip
        return {cid: Finding.model_validate_json(js) for cid, js in rows}

    def finish(self, run_id: str, status: str) -> None:
        self.db.execute("UPDATE runs SET status=? WHERE run_id=?", (status, run_id))
        self.db.commit()
