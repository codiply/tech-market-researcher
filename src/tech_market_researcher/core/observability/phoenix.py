"""Phoenix trace export over OTLP gRPC."""

import logging

from arize.otel import Transport, register
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import context as otel_context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

from tech_market_researcher.core.configuration import PhoenixObservabilityConfig
from tech_market_researcher.core.constants import PACKAGE_VERSION
from tech_market_researcher.core.environment import get_required_environment_variable

PHOENIX_COLLECTOR_ENDPOINT_ENV = "PHOENIX_COLLECTOR_ENDPOINT"

# arize-otel's register() requires space_id and api_key even for a local
# collector. Phoenix runs with auth disabled and ignores them, so these are
# local placeholders.
PHOENIX_SPACE_ID = "local"
PHOENIX_API_KEY = "local"

# Phoenix's OTLP gRPC receiver rejects batches larger than 4 MiB and the exporter drops the
# whole batch, losing every span in it. A single span carrying a multi-MB attribute (e.g. a
# full tool result) can push a batch over the limit, so each string attribute is capped.
MAX_SPAN_ATTRIBUTE_CHARS = 200_000

logger = logging.getLogger(__name__)


class AgentAttributeSpanProcessor(SpanProcessor):
    """Stamp process-level agent attributes onto every span before export."""

    def __init__(self, attributes: dict[str, str]) -> None:
        self._attributes = attributes

    def on_start(
        self,
        span: Span,
        parent_context: otel_context.Context | None = None,
    ) -> None:
        for key, value in self._attributes.items():
            span.set_attribute(key, value)

    def on_end(self, span: ReadableSpan) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class TruncatingSpanProcessor(SpanProcessor):
    """Truncate oversized string attributes before export.

    Keeps OTLP export batches below the receiver's 4 MiB message limit so one
    large span cannot make the exporter drop the whole batch.
    """

    def __init__(self, max_attribute_chars: int) -> None:
        self._max_attribute_chars = max_attribute_chars

    def on_start(
        self,
        span: Span,
        parent_context: otel_context.Context | None = None,
    ) -> None:
        pass

    def on_end(self, span: ReadableSpan) -> None:
        # The SDK freezes the span's attribute container at end, so the container reference is
        # swapped (the public `attributes` property reads it at export time); the processors
        # registered via arize-otel's register() run before its batch exporter queues the span.
        attributes = dict(span.attributes or {})
        truncated_keys = [
            key
            for key, value in attributes.items()
            if isinstance(value, str) and len(value) > self._max_attribute_chars
        ]
        if not truncated_keys:
            return
        for key in truncated_keys:
            value = attributes[key]
            assert isinstance(value, str)
            attributes[key] = value[: self._max_attribute_chars] + "... [truncated]"
        # pylint: disable-next=protected-access
        span._attributes = attributes
        logger.warning(
            "Truncated %d oversized span attribute(s) (%s) to %d characters to keep OTLP batches "
            "under the receiver's 4 MiB limit.",
            len(truncated_keys),
            ", ".join(truncated_keys),
            self._max_attribute_chars,
        )

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def setup_phoenix(config: PhoenixObservabilityConfig, environment: str) -> None:
    """Export LangChain spans to the local Phoenix server over OTLP gRPC.

    The collector endpoint (Phoenix's gRPC port, default :4317) comes from
    PHOENIX_COLLECTOR_ENDPOINT, set in .env. OTLP HTTP is not used because
    arize-otel's HTTP exporter crashes in register()'s startup introspection.
    """
    tracer_provider = register(
        space_id=PHOENIX_SPACE_ID,
        api_key=PHOENIX_API_KEY,
        project_name=config.project_name,
        endpoint=get_required_environment_variable(PHOENIX_COLLECTOR_ENDPOINT_ENV),
        transport=Transport.GRPC,
        verbose=False,
        span_processors=[
            AgentAttributeSpanProcessor(
                {
                    "agent_version": PACKAGE_VERSION,
                    "agent_environment": environment,
                }
            ),
            TruncatingSpanProcessor(MAX_SPAN_ATTRIBUTE_CHARS),
        ],
    )
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
