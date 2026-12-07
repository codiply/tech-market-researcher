"""Builds the judge LLM used by the Phoenix evaluators, reached via the MLflow AI Gateway."""

import asyncio
import json
import logging
import os
import re
from typing import Any

from opentelemetry.trace import Tracer
from phoenix.evals.llm import LLM, PromptLike
from phoenix.evals.llm.types import ObjectGenerationMethod

from evaluations.phoenix.configuration import BaseEvaluatorConfig, PhoenixEvaluationConfig

logger = logging.getLogger(__name__)


# The judge talks to the OpenAI-compatible MLflow AI Gateway endpoint. Its base URL is derived
# from the tracking server URI (see the agent's model_providers in config/agent/_common.yaml).
GATEWAY_BASE_PATH = "/gateway/mlflow/v1"


# Tool-calling retries: gateway judges (e.g. Bedrock's Nova Pro) occasionally ignore a forced
# tool_choice and reply in plain text instead, which the adapter surfaces as "No tool calls in
# response". The failures come in sustained bursts of a few seconds, so the retries are spaced
# out to span a burst, and once they are exhausted the judge is asked for plain JSON text.
_TOOL_CALL_MAX_ATTEMPTS = 5
_TOOL_CALL_RETRY_DELAY_S = 2.0


def _no_tool_calls_error(exc: ValueError) -> bool:
    """Return True if the exception is the adapter's "No tool calls in response" failure."""
    return "No tool calls in response" in str(exc)


class JudgeLLM(LLM):
    """Gateway judge LLM that generates objects via tool calling, with a plain-JSON fallback.

    Gateway models such as Bedrock's Nova ignore the strict json_schema response_format and
    return JSON wrapped in markdown fences. The adapter's AUTO discovery only falls back to
    tool calling on a BadRequestError, which never happens, so its json.loads crashes; tool
    calling is the reliable path. The judge occasionally ignores the forced tool call in a
    sustained burst, so the retries are spaced out, and once they are exhausted the judge is
    asked for plain text and the JSON object is parsed leniently (markdown fences and
    surrounding prose tolerated), which works on the models whose structured-output path
    crashes the adapter.
    """

    def generate_object(
        self, prompt: PromptLike, schema: dict[str, Any], tracer: Tracer | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        kwargs.pop("method", None)
        return super().generate_object(
            prompt, schema, tracer=tracer, method=ObjectGenerationMethod.TOOL_CALLING, **kwargs
        )

    async def async_generate_object(
        self, prompt: PromptLike, schema: dict[str, Any], tracer: Tracer | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        # The experiment client calls the async path; it must force tool calling too. Retry the
        # stochastic "no tool calls" failure (see _no_tool_calls_error), then fall back to a
        # plain-text JSON answer parsed leniently: the structured-output path crashes the
        # adapter on the very gateway models that ignore json_schema.
        kwargs.pop("method", None)
        for attempt in range(_TOOL_CALL_MAX_ATTEMPTS):
            try:
                return await super().async_generate_object(
                    prompt, schema, tracer=tracer, method=ObjectGenerationMethod.TOOL_CALLING, **kwargs
                )
            except ValueError as exc:
                if not _no_tool_calls_error(exc):
                    raise
                if attempt == _TOOL_CALL_MAX_ATTEMPTS - 1:
                    break
                logger.warning(
                    "Judge LLM returned no tool calls; retrying (attempt %d of %d).",
                    attempt + 1,
                    _TOOL_CALL_MAX_ATTEMPTS,
                )
                await asyncio.sleep(_TOOL_CALL_RETRY_DELAY_S)
        logger.warning("Judge LLM kept returning no tool calls; falling back to a plain-text JSON answer.")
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
            raise ValueError(f"Judge LLM produced no tool calls and no parseable JSON object: {exc}") from exc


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


def _gateway_base_url() -> str:
    """Return the OpenAI-compatible gateway base URL as seen from this host."""
    return os.environ["MLFLOW_SERVER_URI"].rstrip("/") + GATEWAY_BASE_PATH


def judge_llm(config: PhoenixEvaluationConfig, evaluator_config: BaseEvaluatorConfig) -> LLM:
    """Return the judge LLM for an evaluator, honoring any per-evaluator model override."""
    return JudgeLLM(
        provider="openai",
        model=evaluator_config.model_name_override or config.judge_model_name,
        base_url=_gateway_base_url(),
        api_key="dummy",
    )
