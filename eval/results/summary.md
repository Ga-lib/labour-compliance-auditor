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
| Explanation quality, 1-5 (law / specific / fix) | 4.93 / 4.64 / 5 (n=14) |

| Behaviour (from traces) | Value |
|---|---|
| LLM calls / tokens | 106 / 161,079 |
| Tokens per clause | 5,966 |
| Workers making 2+ law lookups | 24/24 |
| Rejected (ungrounded) submissions | 22 |
| Tool-call parse failures recovered | 1 |
| Max concurrent workers | 3 |
| LLM latency p50 / p95 (ms) | 58520.9 / 60359.8 |

### Per policy

| Policy | Clauses | Accuracy | Recall | Precision | Seconds |
|---|---|---|---|---|---|
| adversarial_handbook | 7 | 1.0 | 1.0 | 1.0 | 303.8 |
| sample_handbook | 14 | 1.0 | 1.0 | 1.0 | 784.5 |
| security_services_terms | 6 | 1.0 | 1.0 | 1.0 | 365.9 |

### Errors

None.
