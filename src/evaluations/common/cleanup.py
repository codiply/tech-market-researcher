"""Post-evaluation cleanup of the evals vector store."""

import asyncio
import logging

from tech_market_researcher.core.arguments import AgentCommandLineArguments
from tech_market_researcher.core.configuration import load_config
from tech_market_researcher.integrations.chroma.collection import delete_collections_with_metadata
from tech_market_researcher.integrations.chroma.common import get_client

logger = logging.getLogger(__name__)


# The metadata key the evals agent config (evals mixin) uses to tag every collection the agent
# creates; the value names the evaluation platform, so the cleanup deletes exactly this
# platform's collections and leaves a concurrent run on the other platform alone.
EVALS_COLLECTION_TAG_KEY = "created_during_evals"


def cleanup_evals_collections(agent_args: AgentCommandLineArguments) -> None:
    """Delete every collection in the evals vector store tagged for this evals platform.

    The agent config (evals mixin) stamps every collection it creates with
    EVALS_COLLECTION_TAG_KEY, whose value names the platform, so only this platform's
    collections are deleted and any untagged collection is left untouched. When the config
    carries no such tag, nothing is deleted. Failures are logged, never raised: the cleanup
    runs after the evaluation, so it must not mask the evaluation's own outcome.
    """
    try:
        config = load_config(agent_args.config_name, agent_args.extra_mixins)
        tag_value = config.indexing.additional_collection_metadata.get(EVALS_COLLECTION_TAG_KEY)
        if tag_value is None:
            logger.warning("No %s tag in the agent config; nothing to clean up", EVALS_COLLECTION_TAG_KEY)
            return

        async def _delete_tagged_collections() -> None:
            client = await get_client(config.indexing.chroma_url_env_var)
            tag = {EVALS_COLLECTION_TAG_KEY: tag_value}
            deleted = await delete_collections_with_metadata(client, tag)
            logger.info("Deleted %d evals collection(s) tagged with %s", deleted, tag)

        asyncio.run(_delete_tagged_collections())
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Failed to clean up the evals vector store; the tagged collections may need manual deletion")
