"""Build chat model instances from resolved model connection details."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from tech_market_researcher.core.configuration import ModelConnectionDetails
from tech_market_researcher.core.constants import MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE
from tech_market_researcher.core.errors import ConfigurationError

logger = logging.getLogger(__name__)


def build_chat_model(model_connection: ModelConnectionDetails) -> BaseChatModel:
    """Build a chat model instance from resolved model connection details.

    Only OpenAI-compatible providers support chat; bedrock_aws_credentials providers are for embeddings
    models (a gateway fronting Bedrock is declared as an openai_compatible provider instead).

    The model's `max_input_tokens` goes into the model's profile, so deepagents' summarization
    middleware triggers proportionally to the context window instead of falling back to a fixed
    token count.
    """
    if model_connection.kind != MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE:
        raise ConfigurationError(
            f"Model provider '{model_connection.provider}' is of kind '{model_connection.kind}', "
            "which does not support chat models"
        )
    assert model_connection.base_url is not None  # Validated by ModelConnectionDetails
    logger.info(
        "Built chat model %s with max_input_tokens=%s",
        model_connection.qualified_model_name,
        model_connection.max_input_tokens,
    )
    return ChatOpenAI(
        model=model_connection.model_name,
        base_url=model_connection.base_url,
        api_key=model_connection.api_key,
        profile={"max_input_tokens": model_connection.max_input_tokens},
    )
