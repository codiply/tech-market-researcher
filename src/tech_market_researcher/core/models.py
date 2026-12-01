"""Build chat model instances from resolved model connection details."""

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from tech_market_researcher.core.configuration import ModelConnectionDetails


def build_chat_model(model_connection: ModelConnectionDetails) -> BaseChatModel:
    """Build a chat model instance from resolved model connection details.

    All current providers are OpenAI-compatible, so this always returns a ChatOpenAI; the
    resolved provider name is where a future non-ChatOpenAI provider would branch.
    """
    return ChatOpenAI(
        model=model_connection.model_name,
        base_url=model_connection.base_url,
        api_key=model_connection.api_key,
    )
