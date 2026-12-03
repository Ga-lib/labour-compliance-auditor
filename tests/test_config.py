import pytest

from auditor.config import Settings


def test_defaults(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    s = Settings(_env_file=None)
    assert s.planner_model != s.worker_model  # separate quotas by design
    assert s.max_parallel_workers == 3


def test_secret_is_masked(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_supersecret")
    s = Settings(_env_file=None)
    assert "gsk_supersecret" not in repr(s)
    assert s.require_groq_key() == "gsk_supersecret"


def test_missing_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        Settings(_env_file=None).require_groq_key()


@pytest.mark.parametrize("var,value", [("MAX_PARALLEL_WORKERS", "0"),
                                       ("MAX_STEPS_PER_WORKER", "100"),
                                       ("MAX_TOTAL_TOKENS", "10")])  # fmt: skip
def test_budgets_are_validated(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError):
        Settings(_env_file=None)
