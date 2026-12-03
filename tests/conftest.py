import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from auditor.tracing.otel import setup_tracing

# OpenTelemetry allows one global provider per process: install it once for the session.
_EXPORTER = InMemorySpanExporter()
setup_tracing(extra=[_EXPORTER])


@pytest.fixture
def spans():
    """Spans recorded during the test, as plain dicts."""
    from auditor.tracing.otel import span_to_dict

    _EXPORTER.clear()
    yield lambda: [span_to_dict(s) for s in _EXPORTER.get_finished_spans()]
    _EXPORTER.clear()
