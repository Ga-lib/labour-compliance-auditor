# labour-compliance-auditor

A long-horizon agent that audits a company's HR policy against the **Bangladesh Labour Act, 2006**. It returns a compliance report in which every finding cites a section of the Act.

> 🚧 Work in progress. Architecture, setup and evaluation results will be added as milestones land.

## Planned design
- **Planner → parallel sub-agents → writer.** The planner splits the policy into clauses, sub-agents check each clause in parallel, and the writer assembles the report.
- **Shared retrieval.** Sub-agents look up the law with [bd-labour-law-rag](https://github.com/Ga-lib/bd-labour-law-rag).
- **Checkpointed state.** Progress is saved to SQLite, so a crashed run resumes where it stopped.
- **Hard budgets.** Steps, tokens and time are capped.
- **Guardrails.** Prompt-injection screening of the uploaded policy, PII redaction, schema-validated outputs, and citations checked against the Act.
- **Tracing.** OpenTelemetry traces, viewable in Arize Phoenix.
- **Evaluation.** Handbooks with planted violations give exact precision and recall. Replayed LLM responses make the tests deterministic, and an LLM judge rates the quality of explanations.

## Quick start
```bash
uv sync --group dev
cp .env.example .env   # add your free Groq key
uv run pytest                       # 38 deterministic tests, no API key

# needs the Labour Act index from bd-labour-law-rag (see .github/workflows/agent-smoke.yml)
uv run python -m auditor audit eval/policies/sample_handbook.md --out report.md
# re-running the same command resumes from runs/audits.sqlite; add --fresh to start over
```

## License
MIT
