"""Builds the judge LLM used by the Phoenix evaluators, reached via the MLflow AI Gateway."""

import json
import logging
import re
from typing import Any

from opentelemetry.trace import Tracer
from phoenix.evals.llm import LLM, PromptLike
from phoenix.evals.llm.types import ObjectGenerationMethod

from evaluations.phoenix.configuration import BaseEvaluatorConfig, PhoenixEvaluationConfig
from tech_market_researcher.core.environment import ai_gateway_base_url

logger = logging.getLogger(__name__)


class JudgeLLM(LLM):
    """Gateway judge LLM that generates objects via structured output, with a plain-JSON fallback.

    The MLflow AI Gateway enforces the strict json_schema response_format through vLLM guided
    decoding, so structured output reliably returns schema-compliant objects: every verdict field
    is an enum the decoding must satisfy, so no invalid or missing label comes back. The
    tool-calling path is mangled by the gateway instead -- the forced tool call returns invented
    argument fields (e.g. "reasoning" and "status") and no verdict -- so gateway-routed judges
    must not use it. A judge that ignores the response_format and answers with non-JSON text is
    handled by falling back to a plain-text answer parsed leniently.
    """

    def generate_object(
        self, prompt: PromptLike, schema: dict[str, Any], tracer: Tracer | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        kwargs.pop("method", None)
        return super().generate_object(
            prompt, schema, tracer=tracer, method=ObjectGenerationMethod.STRUCTURED_OUTPUT, **kwargs
        )

    async def async_generate_object(
        self, prompt: PromptLike, schema: dict[str, Any], tracer: Tracer | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        # The experiment client calls the async path. Use structured output, which the gateway
        # enforces via guided decoding; if the judge ignores the response_format and returns
        # non-JSON text, fall back to a plain-text answer parsed leniently.
        kwargs.pop("method", None)
        try:
            return await super().async_generate_object(
                prompt, schema, tracer=tracer, method=ObjectGenerationMethod.STRUCTURED_OUTPUT, **kwargs
            )
        except ValueError as exc:
            logger.warning("Judge LLM structured output failed (%s); falling back to a plain-text JSON answer.", exc)
            return await self._async_generate_object_via_text(prompt, schema)

    async def _async_generate_object_via_text(self, prompt: PromptLike, schema: dict[str, Any]) -> dict[str, Any]:
        """Ask the judge for the object as plain text and parse it leniently."""
        text_prompt = (
            f"{prompt}\n\nRespond with a single JSON object matching this schema, and nothing else:\n"
            f"{json.dumps(schema)}"
        )
        response = await self.async_generate_text(text_prompt)
        try:
            return _parse_json_object(response)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Judge LLM produced no parseable JSON object: {exc}") from exc


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in the judge's text, tolerating markdown fences and prose."""
    candidate = str(text).strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```[a-zA-Z]*\n?", "", candidate)
        candidate = re.sub(r"\n?```$", "", candidate)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("the text response contains no JSON object")
    return json.loads(candidate[start : end + 1])


def gateway_llm(model_name: str, timeout_seconds: int | None = None) -> LLM:
    """Return an LLM for the named AI Gateway model, reached with the gateway's dummy key.

    Used by the evaluators' judges and by the simulated user model (see evaluations/phoenix/simulator.py).
    ``timeout_seconds`` bounds a single call at the HTTP client level; ``None`` leaves the OpenAI
    client default (600 s), so a call hung on a dead gateway connection only ends when the
    experiment runner's task timeout cancels it.
    """
    client_kwargs: dict[str, Any] = {}
    if timeout_seconds:
        client_kwargs["timeout"] = float(timeout_seconds)
        logger.debug("Gateway LLM client for '%s' uses a %ss per-call timeout.", model_name, timeout_seconds)
    return JudgeLLM(
        provider="openai",
        model=model_name,
        base_url=ai_gateway_base_url(),
        api_key="dummy",
        **client_kwargs,
    )


def judge_llm(config: PhoenixEvaluationConfig, evaluator_config: BaseEvaluatorConfig) -> LLM:
    """Return the judge LLM for an evaluator, honoring any per-evaluator model override."""
    return gateway_llm(
        evaluator_config.model_name_override or config.judge_model_name,
        config.harness.llm_timeout_seconds,
    )
