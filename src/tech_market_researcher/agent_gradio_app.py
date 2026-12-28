"""Gradio app for chatting with the agent."""

import asyncio
import logging
import signal
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv

# Load .env from the current directory (real env vars take precedence)
load_dotenv()

# These imports must run after load_dotenv(): the agent talks to the MLflow
# AI Gateway, whose settings come from .env (real env vars take precedence).
# pylint: disable=wrong-import-position
import gradio as gr
from langchain_core.messages import BaseMessage

from tech_market_researcher.agents.main import TechMarketResearcherAgent, create_agent
from tech_market_researcher.core.arguments import AgentCommandLineArguments, get_args
from tech_market_researcher.core.common import AgentRuntimeContext, BasePydanticModel, is_rubric_grader_message
from tech_market_researcher.core.constants import (
    BACKGROUND_PROCESS_MEMORY_CONSOLIDATION,
    BACKGROUND_PROCESS_MEMORY_CONSOLIDATION_ALL_USERS,
    DEFAULT_TIME_ZONE,
    DEFAULT_USER_ID,
)

# pylint: enable=wrong-import-position

logger = logging.getLogger(__name__)

GRADIO_APP_PORT = 8899

# Mapping from LangChain message types to the roles Gradio chat items use.
_ROLES = {"human": "user", "ai": "assistant"}

# Button sizing; the apply button is small and understated, the submit button prominent.
CUSTOM_CSS = """
.apply-btn { font-size: 0.8em; padding: 4px 10px; }
.submit-btn { font-size: 1.3em; padding: 12px 28px; }
"""


class ChatBotContext(BasePydanticModel):
    """The user/session/time-zone selection shown in the chat bot UI."""

    user_id: str
    session_id: str
    time_zone: str

    def to_agent_runtime_context(self) -> AgentRuntimeContext:
        """Build the agent's runtime context from this UI selection."""
        return AgentRuntimeContext(
            user_id=self.user_id,
            session_id=self.session_id,
            time_zone=self.time_zone,
        )


def _plain_text(content: str | list[str | dict[str, Any]]) -> str:
    """Flatten a list of content blocks into plain text; plain strings pass through."""
    if isinstance(content, str):
        return content
    return "".join(block["text"] for block in content if isinstance(block, dict) and block.get("type") == "text")


def _to_chat_items(messages: list[BaseMessage]) -> list[dict[str, str]]:
    """Convert the agent's messages into Gradio chat items, keeping user/assistant turns and
    rubric grader feedback.

    Rubric grader feedback is synthetic, not a real user turn, so it is rendered as a system
    message instead.
    """
    return [
        {
            "role": "system" if is_rubric_grader_message(message) else _ROLES[message.type],
            "content": _plain_text(message.content),
        }
        for message in messages
        if message.type in _ROLES
    ]


theme = gr.themes.Default(
    text_size=gr.themes.sizes.text_lg,
)


def _build_ui(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    session_id: str,
    respond: Callable[[str], Awaitable[tuple[list[dict[str, str]], str, dict[str, Any]]]],
    update_submit_button: Callable[[str], dict[str, Any]],
    apply_context: Callable[[str, str, str], Awaitable[list[dict[str, str]]]],
    consolidate_memory: Callable[[str, list[dict[str, str]] | None], Awaitable[list[dict[str, str]]]],
    consolidate_all_memory: Callable[[list[dict[str, str]] | None], Awaitable[list[dict[str, str]]]],
    load_chatbot: Callable[[], Awaitable[tuple[list[dict[str, str]], str, str, str, dict[str, Any]]]],
) -> gr.Blocks:
    """Build the Gradio UI and wire up its events; callbacks close over the agent and context."""
    with gr.Blocks(title="Tech Market Researcher") as demo:
        gr.Markdown("# Tech Market Researcher")

        with gr.Row():
            user_id_box = gr.Textbox(label="User ID", value=DEFAULT_USER_ID)
            session_id_box = gr.Textbox(label="Session ID", value=session_id)
            time_zone_box = gr.Textbox(label="Time zone", value=DEFAULT_TIME_ZONE)
            # The buttons stack in one column beside the boxes instead of stretching the row.
            with gr.Column(scale=0):
                apply_btn = gr.Button("Apply", variant="secondary", elem_classes=["apply-btn"])
                consolidate_btn = gr.Button("Consolidate memory", variant="secondary", elem_classes=["apply-btn"])
                consolidate_all_btn = gr.Button(
                    "Consolidate all users' memory", variant="secondary", elem_classes=["apply-btn"]
                )

        chatbot = gr.Chatbot(height=500)
        textbox = gr.Textbox(show_label=False, placeholder="Ask the researcher...", autofocus=True)
        submit_btn = gr.Button("Submit", variant="primary", interactive=False, elem_classes=["submit-btn"])

        events = [textbox]
        results = [chatbot, textbox, submit_btn]
        # Gradio generates submit/click at class creation, so pylint can't see them
        # pylint: disable=no-member
        textbox.submit(respond, inputs=events, outputs=results)
        submit_btn.click(respond, inputs=events, outputs=results)
        textbox.change(update_submit_button, inputs=[textbox], outputs=[submit_btn])
        apply_btn.click(
            apply_context,
            inputs=[user_id_box, session_id_box, time_zone_box],
            outputs=[chatbot],
        )
        # Consolidation runs for the user in the User ID box and appends its outcome to the
        # transcript as a system message; the second button sweeps every user.
        consolidate_btn.click(consolidate_memory, inputs=[user_id_box, chatbot], outputs=[chatbot])
        consolidate_all_btn.click(consolidate_all_memory, inputs=[chatbot], outputs=[chatbot])

        demo.load(fn=load_chatbot, outputs=[chatbot, user_id_box, session_id_box, time_zone_box, submit_btn])

    return demo


def main() -> None:
    """Build and launch the web UI."""
    args = get_args(AgentCommandLineArguments)
    # A random session per server start, like the CLI: each conversation starts in a new thread.
    session_id = str(uuid4())
    context = ChatBotContext(user_id=DEFAULT_USER_ID, session_id=session_id, time_zone=DEFAULT_TIME_ZONE)
    agent: TechMarketResearcherAgent | None = None
    agent_loop: asyncio.AbstractEventLoop | None = None

    async def _get_agent() -> TechMarketResearcherAgent:
        """Create the agent lazily, on the event loop the handlers run on."""
        nonlocal agent, agent_loop
        if agent is None:
            agent = await create_agent(args)
            agent_loop = asyncio.get_running_loop()
        return agent

    def _shutdown(signum: int, _frame: object) -> None:
        """Release the agent (deleting its sandbox pod), then tear down the server.

        Runs in the main thread while the server is still up, so the handler loop the
        agent's async resources bind to is still alive and can run the close.
        """
        if agent is not None and agent_loop is not None and not agent_loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(agent.close(), agent_loop).result(timeout=60)
                logger.info("Agent released on shutdown")
            except Exception:  # pylint: disable=broad-exception-caught
                logger.warning("Failed to release the agent on shutdown", exc_info=True)
        # A second signal force-terminates instead of re-entering this handler mid-cleanup.
        signal.signal(signum, signal.SIG_DFL)
        raise KeyboardInterrupt

    async def load_chatbot() -> tuple[list[dict[str, str]], str, str, str, dict[str, Any]]:
        """Restore the conversation persisted in the checkpointer, if any.

        Also returns the server-side context values so every browser shows the
        session that is currently active on the server, and disables the submit
        button (the textbox starts empty).
        """
        agent = await _get_agent()
        return (
            _to_chat_items(await agent.get_messages(context.to_agent_runtime_context())),
            context.user_id,
            context.session_id,
            context.time_zone,
            gr.update(interactive=False),
        )

    async def apply_context(user_id: str, session_id: str, time_zone: str) -> list[dict[str, str]]:
        """Switch to the given conversation thread and load the messages stored for it."""
        nonlocal context
        agent = await _get_agent()
        context = ChatBotContext(user_id=user_id, session_id=session_id, time_zone=time_zone)
        return _to_chat_items(await agent.get_messages(context.to_agent_runtime_context()))

    def update_submit_button(message: str) -> dict[str, Any]:
        """Disable the submit button while the textbox is empty (or whitespace only)."""
        return gr.update(interactive=bool(message.strip()))

    async def _run_consolidation(
        process_name: str, params: dict[str, str], history: list[dict[str, str]] | None
    ) -> list[dict[str, str]]:
        """Run one memory consolidation process and append its outcome to the transcript."""
        agent = await _get_agent()
        try:
            result = await agent.run_background_process(process_name, params)
            summary = f"Memory consolidation: {result}"
        except Exception as error:  # pylint: disable=broad-exception-caught
            logger.warning("Memory consolidation failed", exc_info=True)
            summary = f"Memory consolidation failed: {error}"
        return [*(history or []), {"role": "system", "content": summary}]

    async def consolidate_memory(user_id: str, history: list[dict[str, str]] | None) -> list[dict[str, str]]:
        """Run memory consolidation for the user in the User ID box, appending the outcome to
        the transcript as a system message, like the rubric grader feedback.
        """
        user_id = user_id.strip()
        if not user_id:
            return [*(history or []), {"role": "system", "content": "Memory consolidation skipped: no user id."}]
        return await _run_consolidation(BACKGROUND_PROCESS_MEMORY_CONSOLIDATION, {"user_id": user_id}, history)

    async def consolidate_all_memory(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
        """Run the all-users memory consolidation sweep, appending the outcome to the transcript."""
        return await _run_consolidation(BACKGROUND_PROCESS_MEMORY_CONSOLIDATION_ALL_USERS, {}, history)

    async def respond(message: str) -> tuple[list[dict[str, str]], str, dict[str, Any]]:
        """Run one turn of the conversation; the checkpointer supplies the prior messages.

        Empties the textbox afterwards and keeps the submit button disabled for the
        empty state. A failing turn appends an error entry to the transcript so the
        failure is visible in the UI.
        """
        agent = await _get_agent()
        agent_runtime = context.to_agent_runtime_context()
        if not message.strip():
            return _to_chat_items(await agent.get_messages(agent_runtime)), "", gr.update(interactive=False)
        try:
            result = await agent.ainvoke([{"role": "user", "content": message}], context=agent_runtime)
        # Surface any failure in the transcript instead of leaving the turn unexplained.
        except Exception as error:  # pylint: disable=broad-exception-caught
            logger.warning("Agent turn failed", exc_info=True)
            items = _to_chat_items(await agent.get_messages(agent_runtime))
            items.append({"role": "assistant", "content": f"Error: {error}"})
            return items, "", gr.update(interactive=False)
        return _to_chat_items(result["messages"]), "", gr.update(interactive=False)

    demo = _build_ui(
        session_id,
        respond,
        update_submit_button,
        apply_context,
        consolidate_memory,
        consolidate_all_memory,
        load_chatbot,
    )

    # Release the agent when the process is interrupted; blocking launch() only returns
    # on shutdown, and there is no in-app hook to close from, so clean up on the signal.
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=GRADIO_APP_PORT,
        theme=theme,
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
