from dataclasses import dataclass
from enum import Enum
from typing import Optional

from pydantic import ConfigDict, Field, model_validator

from models.schemas import BaseSchema


class ExecutionMode(str, Enum):
    LITE = "lite"
    BALANCED = "balanced"
    FULL = "full"


@dataclass(frozen=True)
class ExecutionModeProfile:
    mode: ExecutionMode
    max_specialists: Optional[int]
    specialist_concurrency_cap: Optional[int]
    repair_iterations: Optional[int]
    policy: "OrchestrationPolicy"


class ExecutionPolicy(BaseSchema):
    """Generic controls for scheduling and inter-agent input/output routing."""

    model_config = ConfigDict(frozen=True)

    honor_dependencies: bool = True
    inject_upstream_results: bool = True
    route_messages: bool = True

    @model_validator(mode="after")
    def validate_dependency_policy(self):
        if self.inject_upstream_results and not self.honor_dependencies:
            raise ValueError("Upstream results require dependency scheduling.")
        return self


class OrchestrationPolicy(BaseSchema):
    """Treatment-neutral controls for orchestration stages."""

    model_config = ConfigDict(frozen=True)

    execution: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    deliberation_enabled: bool = True
    verification_enabled: bool = True
    synthesis_enabled: bool = True

    @model_validator(mode="after")
    def validate_stage_policy(self):
        if self.deliberation_enabled and not (
            self.execution.honor_dependencies
            and self.execution.inject_upstream_results
            and self.execution.route_messages
            and self.synthesis_enabled
        ):
            raise ValueError(
                "Deliberation requires dependency execution, upstream context, message routing, "
                "and synthesis."
            )
        combination = (
            self.execution.honor_dependencies,
            self.execution.inject_upstream_results,
            self.execution.route_messages,
            self.deliberation_enabled,
            self.verification_enabled,
            self.synthesis_enabled,
        )
        supported_combinations = {
            (False, False, False, False, False, False),
            (False, False, False, False, True, True),
            (False, False, False, False, False, True),
            (True, True, True, False, True, True),
            (True, True, True, False, False, True),
            (True, True, True, True, True, True),
            (True, True, True, True, False, True),
        }
        if combination not in supported_combinations:
            raise ValueError("Orchestration policy does not match a supported treatment combination.")
        return self


def get_execution_mode_profile(mode: ExecutionMode | str) -> ExecutionModeProfile:
    selected = ExecutionMode(getattr(mode, "value", mode))
    if selected == ExecutionMode.LITE:
        return ExecutionModeProfile(
            mode=selected,
            max_specialists=2,
            specialist_concurrency_cap=2,
            repair_iterations=0,
            policy=OrchestrationPolicy(
                execution=ExecutionPolicy(
                    honor_dependencies=False,
                    inject_upstream_results=False,
                    route_messages=False,
                ),
                deliberation_enabled=False,
                verification_enabled=False,
                synthesis_enabled=True,
            ),
        )
    if selected == ExecutionMode.BALANCED:
        return ExecutionModeProfile(
            mode=selected,
            max_specialists=3,
            specialist_concurrency_cap=3,
            repair_iterations=0,
            policy=OrchestrationPolicy(
                execution=ExecutionPolicy(),
                deliberation_enabled=False,
                verification_enabled=False,
                synthesis_enabled=True,
            ),
        )
    return ExecutionModeProfile(
        mode=selected,
        max_specialists=None,
        specialist_concurrency_cap=None,
        repair_iterations=0,
        policy=OrchestrationPolicy(
            verification_enabled=False,
            synthesis_enabled=True,
        ),
    )