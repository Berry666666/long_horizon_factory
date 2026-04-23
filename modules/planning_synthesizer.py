from __future__ import annotations

from modules.llm_client import OpenAIStructuredClient
from prompts import PLANNING_SYNTHESIZER_SYSTEM_PROMPT, build_planning_user_prompt
from schemas import Planning, Task


class PlanningSynthesizer:
    def __init__(self, llm: OpenAIStructuredClient, model: str) -> None:
        self._llm = llm
        self._model = model

    async def synthesize(self, task: Task) -> Planning:
        return await self._llm.generate(
            model=self._model,
            system_prompt=PLANNING_SYNTHESIZER_SYSTEM_PROMPT,
            user_prompt=build_planning_user_prompt(task),
            response_model=Planning,
            temperature=0.35,
        )
