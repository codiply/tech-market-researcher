"""Background processes an eval record runs around its evaluated conversation.

A record declares the agent's background processes to run for its eval user in the hooks around
the evaluated conversation: ``before_conversation`` runs after the record's previous-conversation
setup, so the conversation starts with the processes' effects (e.g. the consolidated memory);
``after_conversation`` runs after the evaluated conversation, so its effects (e.g. the memory the
conversation left behind) can be judged afterwards. Every declared process is waited for, so the
next step always sees its effects. Records that declare no processes run none.
"""

from collections.abc import Sequence

from bootstrapping.datasets.model import BackgroundProcessTrigger
from evaluations.common.constants import DISALLOWED_BACKGROUND_PROCESSES
from tech_market_researcher.agents.main import TechMarketResearcherAgent


async def run_background_processes(
    agent: TechMarketResearcherAgent,
    user_id: str,
    triggers: Sequence[BackgroundProcessTrigger],
) -> None:
    """Run the declared background processes for one eval user, in order.

    Each process runs for the record's eval user, so its writes land in that user's isolated
    memory. Every process is waited for, so its failures propagate to the caller, failing the
    record loudly. A trigger naming a process on the evals disallowed
    list fails the record before anything runs: those processes act on every user, beyond the
    record's own eval user.
    """
    for trigger in triggers:
        if trigger.name in DISALLOWED_BACKGROUND_PROCESSES:
            msg = (
                f"Background process '{trigger.name}' is disallowed in evals (eval user "
                f"{user_id}): it acts on every user, not just the record's eval user."
            )
            raise ValueError(msg)
    for trigger in triggers:
        await agent.run_background_process(trigger.name, {"user_id": user_id})
