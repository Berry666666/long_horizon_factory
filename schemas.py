from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MCP_SERVER_PATTERN = re.compile(r"^(?:@[\w.-]+/[\w.-]+|[\w.-]+)$")


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(..., min_length=1, description="Seed topic or generated scenario label.")
    seed_query: str = Field(..., min_length=30, description="Long-horizon challenge query.")
    tool_domains: list[str] = Field(
        ...,
        min_length=3,
        description="At least three distinct tool domains used in this task.",
    )
    hidden_dependencies: list[str] = Field(
        ...,
        min_length=1,
        description="Implicit dependency chains that must be solved first.",
    )
    challenge_points: list[str] = Field(
        ...,
        min_length=3,
        max_length=8,
        description="Why this task is difficult for a planning agent.",
    )

    @field_validator("topic", "seed_query")
    @classmethod
    def strip_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Text fields must not be empty.")
        return stripped

    @field_validator("tool_domains")
    @classmethod
    def ensure_distinct_tool_domains(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values if item.strip()]
        if len(cleaned) < 3:
            raise ValueError("tool_domains must contain at least 3 items.")
        normalized = {item.lower() for item in cleaned}
        if len(normalized) < 3:
            raise ValueError("tool_domains must include at least 3 distinct domains.")
        return cleaned

    @field_validator("hidden_dependencies", "challenge_points")
    @classmethod
    def ensure_non_empty_items(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values if item.strip()]
        if len(cleaned) != len(values):
            raise ValueError("List items cannot be empty.")
        return cleaned


class TopicBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_topics: list[str] = Field(
        ...,
        min_length=10,
        max_length=200,
        description="Cross-domain scenario topics generated from seed domains.",
    )

    @field_validator("generated_topics")
    @classmethod
    def validate_topics(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values if value.strip()]
        if len(cleaned) != len(values):
            raise ValueError("generated_topics contains empty items.")

        normalized = {value.lower() for value in cleaned}
        if len(normalized) != len(cleaned):
            raise ValueError("generated_topics contains duplicates.")
        return cleaned


class Planning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_servers: list[str] = Field(
        ...,
        min_length=1,
        description="MCP servers required to complete the task.",
    )
    sub_goals: list[str] = Field(
        ...,
        min_length=5,
        max_length=10,
        description="Atomic executable steps.",
    )
    constraints: list[str] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="Hard constraints that cannot be violated.",
    )
    completion_definition: str = Field(
        ...,
        min_length=20,
        description="What concrete evidence indicates successful completion.",
    )
    risk_controls: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Risk mitigation and fallback controls.",
    )

    @field_validator("required_servers")
    @classmethod
    def validate_servers(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values if item.strip()]
        if len(cleaned) != len(values):
            raise ValueError("required_servers contains empty items.")
        if len({item.lower() for item in cleaned}) != len(cleaned):
            raise ValueError("required_servers contains duplicates.")

        bad_format = [server for server in cleaned if not MCP_SERVER_PATTERN.match(server)]
        if bad_format:
            raise ValueError(f"Invalid server name format: {bad_format}")
        return cleaned

    @field_validator("sub_goals", "constraints", "risk_controls")
    @classmethod
    def validate_list_items(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values if item.strip()]
        if len(cleaned) != len(values):
            raise ValueError("List items cannot be empty.")
        return cleaned

    @model_validator(mode="after")
    def check_uniqueness(self) -> "Planning":
        goal_set = {goal.lower() for goal in self.sub_goals}
        if len(goal_set) != len(self.sub_goals):
            raise ValueError("sub_goals contains duplicate items.")

        constraint_set = {item.lower() for item in self.constraints}
        if len(constraint_set) != len(self.constraints):
            raise ValueError("constraints contains duplicate items.")
        return self


class HardValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_valid_json: bool
    sub_goals_count_ok: bool
    hallucination_free: bool
    server_format_ok: bool
    no_duplicate_sub_goals: bool
    reasons: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.is_valid_json
            and self.sub_goals_count_ok
            and self.hallucination_free
            and self.server_format_ok
            and self.no_duplicate_sub_goals
        )


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["ACCEPT", "REJECT"]
    score: int = Field(..., ge=0, le=100)
    rationale: str = Field(..., min_length=10)
    critical_gaps: list[str] = Field(default_factory=list, max_length=5)


class QualityStatus(str, Enum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"


class InspectionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hard_validation: HardValidationReport
    judge: JudgeVerdict
    final_status: QualityStatus
    reject_reasons: list[str] = Field(default_factory=list)


class QAItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(..., min_length=8)
    topic: str = Field(..., min_length=1)
    question: str = Field(..., min_length=30)
    task: Task
    planning: Planning
    inspection: InspectionReport
    status: QualityStatus
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("topic", "question")
    @classmethod
    def strip_item_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("topic/question cannot be empty.")
        return stripped
