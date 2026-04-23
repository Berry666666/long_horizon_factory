from __future__ import annotations

from modules.llm_client import OpenAIStructuredClient
from prompts import TASK_SYNTHESIZER_SYSTEM_PROMPT, build_task_user_prompt
from schemas import Task


class TaskSynthesizer:
    def __init__(self, llm: OpenAIStructuredClient, model: str) -> None:
        self._llm = llm
        self._model = model

    async def synthesize(self, topic: str) -> Task:
        task = await self._llm.generate(
            model=self._model,
            system_prompt=TASK_SYNTHESIZER_SYSTEM_PROMPT,
            user_prompt=build_task_user_prompt(topic),
            response_model=Task,
            temperature=0.8,
        )
        return task.model_copy(update={"topic": topic.strip()})
