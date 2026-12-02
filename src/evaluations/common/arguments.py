"""Command-line argument parsing for evaluations."""

from argparse import ArgumentParser
from typing import Self

from pydantic import Field, ValidationInfo, field_validator

from evaluations.common.constants import (
    DEFAULT_AGENT_CONFIG_NAME,
    DEFAULT_EVALS_CONFIG_NAME,
    DEFAULT_EVALS_PLATFORM,
    EvalsPlatform,
)
from tech_market_researcher.core.arguments import (
    AgentCommandLineArguments,
    BaseCommandLineArguments,
    get_args,
)
from tech_market_researcher.core.collection_utils import find_duplicates


class EvalsCommandLineArguments(BaseCommandLineArguments):
    """Command-line arguments for running evaluations of the agent."""

    agent_config_name: str
    evals_config_name: str
    platform: EvalsPlatform
    record_filters: list[str] = Field(default_factory=list)
    evaluator_filters: list[str] = Field(default_factory=list)
    extra_mixins_evals: list[str] = Field(default_factory=list)
    extra_mixins_agent: list[str] = Field(default_factory=list)

    @field_validator("extra_mixins_evals", "extra_mixins_agent")
    @classmethod
    def _check_no_duplicate_extra_mixins(cls, value: list[str], info: ValidationInfo) -> list[str]:
        duplicates = find_duplicates(value)
        if duplicates:
            raise ValueError(f"{info.field_name} must not contain duplicates: {', '.join(duplicates)}.")
        return value

    @classmethod
    def add_arguments(cls: type[Self], parser: ArgumentParser) -> None:
        """Register the evaluations' command-line arguments on parser."""
        parser.add_argument(
            "--extra-mixin-evals",
            "--x-mx-ev",
            dest="extra_mixins_evals",
            action="append",
            default=[],
            help=(
                "Mixin from the evals config mixins folder applied on top of the evals config; "
                "can be repeated, in order."
            ),
        )
        parser.add_argument(
            "--extra-mixin-agent",
            "--x-mx-ag",
            dest="extra_mixins_agent",
            action="append",
            default=[],
            help=(
                "Mixin from the agent config mixins folder applied on top of the agent config; "
                "can be repeated, in order."
            ),
        )
        parser.add_argument(
            "--agent-config-name",
            default=DEFAULT_AGENT_CONFIG_NAME,
            help="Name of the agent config to load; its file <name>.yaml will be read.",
        )
        parser.add_argument(
            "--evals-config-name",
            default=DEFAULT_EVALS_CONFIG_NAME,
            help="Name of the evaluations config to load; its file <name>.yaml will be read.",
        )
        parser.add_argument(
            "--platform",
            choices=[p.value for p in EvalsPlatform],
            default=DEFAULT_EVALS_PLATFORM.value,
            help="Evaluation platform to use.",
        )
        parser.add_argument(
            "--record-filter",
            "--example-filter",
            dest="record_filters",
            action="append",
            default=[],
            help=(
                "Run only the dataset records whose unique id matches the glob pattern, e.g. "
                "'benchmark/records-002/1' or 'benchmark/records-002/*'; can be repeated, records matching "
                "any pattern run."
            ),
        )
        parser.add_argument(
            "--evaluator-filter",
            "--scorer-filter",
            dest="evaluator_filters",
            action="append",
            default=[],
            help=(
                "Run only the evaluators whose name matches the glob pattern, e.g. "
                "'faithfulness' or 'tool_call_*'; the names are the platform's evaluator/scorer "
                "names from the evals config; can be repeated, evaluators matching any pattern "
                "run."
            ),
        )

    def as_agent_args(self) -> AgentCommandLineArguments:
        """Map these arguments to the researcher's agent command-line arguments."""
        return AgentCommandLineArguments(
            config_name=self.agent_config_name,
            extra_mixins=self.extra_mixins_agent,
        )


__all__ = ["EvalsCommandLineArguments", "get_args"]
