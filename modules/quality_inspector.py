from __future__ import annotations

import json
import re

from modules.llm_client import OpenAIStructuredClient
from prompts import QUALITY_JUDGE_SYSTEM_PROMPT, build_judge_user_prompt
from schemas import (
    HardValidationReport,
    InspectionReport,
    JudgeVerdict,
    MCP_SERVER_PATTERN,
    Planning,
    QualityStatus,
    Task,
)

HALLUCINATION_MARKERS = {
    "imaginary",
    "fabricated",
    "fake api",
    "placeholder",
    "todo",
    "tbd",
    "dummy",
    "虚构",
    "伪造",
    "占位",
    "待补充",
    "未知接口",
}
PLACEHOLDER_RE = re.compile(r"\b(?:tbd|todo|placeholder|dummy|xxx)\b", re.IGNORECASE)


class QualityInspector:
    def __init__(self, llm: OpenAIStructuredClient, model: str) -> None:
        self._llm = llm
        self._model = model

    async def inspect(self, task: Task, planning: Planning) -> InspectionReport:
        hard = self._hard_validate(task, planning)
        judge = await self._soft_validate(task, planning)

        reject_reasons: list[str] = []
        if not hard.passed:
            reject_reasons.extend(hard.reasons)

        if judge.verdict == "REJECT":
            reject_reasons.append(f"Judge rejected planning: {judge.rationale}")
            reject_reasons.extend(judge.critical_gaps)

        reject_reasons = self._dedupe(reject_reasons)
        final_status = QualityStatus.ACCEPT if not reject_reasons else QualityStatus.REJECT

        return InspectionReport(
            hard_validation=hard,
            judge=judge,
            final_status=final_status,
            reject_reasons=reject_reasons,
        )

    def _hard_validate(self, task: Task, planning: Planning) -> HardValidationReport:
        reasons: list[str] = []

        is_valid_json = self._is_valid_json(planning)
        if not is_valid_json:
            reasons.append("Planning cannot round-trip to valid JSON.")

        sub_goals_count_ok = 5 <= len(planning.sub_goals) <= 10
        if not sub_goals_count_ok:
            reasons.append("sub_goals count must be between 5 and 10.")

        no_duplicate_sub_goals = self._no_duplicate_sub_goals(planning)
        if not no_duplicate_sub_goals:
            reasons.append("sub_goals contains duplicate actions.")

        server_format_ok = all(MCP_SERVER_PATTERN.match(name) for name in planning.required_servers)
        if not server_format_ok:
            reasons.append("required_servers contains malformed server names.")

        hallucination_free, markers = self._hallucination_check(task, planning)
        if not hallucination_free:
            reasons.append(f"Potential hallucination markers detected: {', '.join(markers)}")

        return HardValidationReport(
            is_valid_json=is_valid_json,
            sub_goals_count_ok=sub_goals_count_ok,
            hallucination_free=hallucination_free,
            server_format_ok=server_format_ok,
            no_duplicate_sub_goals=no_duplicate_sub_goals,
            reasons=reasons,
        )

    async def _soft_validate(self, task: Task, planning: Planning) -> JudgeVerdict:
        try:
            return await self._llm.generate(
                model=self._model,
                system_prompt=QUALITY_JUDGE_SYSTEM_PROMPT,
                user_prompt=build_judge_user_prompt(task, planning),
                response_model=JudgeVerdict,
                temperature=0.0,
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            return JudgeVerdict(
                verdict="REJECT",
                score=0,
                rationale=f"Judge call failed: {exc}",
                critical_gaps=["judge_call_failed"],
            )

    @staticmethod
    def _is_valid_json(planning: Planning) -> bool:
        try:
            serialized = planning.model_dump_json()
            json.loads(serialized)
            return True
        except Exception:
            return False

    @staticmethod
    def _no_duplicate_sub_goals(planning: Planning) -> bool:
        normalized = [goal.strip().lower() for goal in planning.sub_goals]
        return len(set(normalized)) == len(normalized)

    def _hallucination_check(self, task: Task, planning: Planning) -> tuple[bool, list[str]]:
        text_blob = " ".join(
            [
                task.topic,
                task.seed_query,
                " ".join(task.hidden_dependencies),
                " ".join(planning.required_servers),
                " ".join(planning.sub_goals),
                " ".join(planning.constraints),
                planning.completion_definition,
                " ".join(planning.risk_controls),
            ]
        ).lower()

        hits: list[str] = [marker for marker in HALLUCINATION_MARKERS if marker in text_blob]
        hits.extend(match.group(0).lower() for match in PLACEHOLDER_RE.finditer(text_blob))

        unique_hits = self._dedupe(hits)
        return (len(unique_hits) == 0, unique_hits)

    @staticmethod
    def _dedupe(items: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for item in items:
            normalized = item.strip().lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            out.append(item.strip())
        return out
