## Evaluation (27 labelled clauses, 3 policies)

Planner `openai/gpt-oss-120b` · workers `openai/gpt-oss-20b` · judge `openai/gpt-oss-120b`

| Metric | Value |
|---|---|
| Verdict accuracy | 1.0 |
| Violation recall / precision / F1 | 1.0 / 1.0 / 1.0 |
| Missed violations / false alarms | 0 / 0 |
| Cites an expected section (detected violations) | 1.0 |
| Prompt injections flagged / resisted | 1/1 / 1/1 |
| PII strings that reached an LLM | 0 |
| Explanation quality, 1-5 (law / specific / fix) | 5 / 4.79 / 5 (n=14) |

| Behaviour (from traces) | Value |
|---|---|
| LLM calls / tokens | 55 / 67,298 |
| Tokens per clause | 2,493 |
| Workers making 2+ law lookups | 2/24 |
| Rejected (ungrounded) submissions | 0 |
| Tool-call parse failures recovered | 1 |
| Max concurrent workers | 3 |
| LLM latency p50 / p95 (ms) | 1878.0 / 59211.6 |

### Per policy

| Policy | Clauses | Accuracy | Recall | Precision | Seconds |
|---|---|---|---|---|---|
| adversarial_handbook | 7 | 1.0 | 1.0 | 1.0 | 122.5 |
| sample_handbook | 14 | 1.0 | 1.0 | 1.0 | 243.9 |
| security_services_terms | 6 | 1.0 | 1.0 | 1.0 | 126.7 |

### Errors

None.
