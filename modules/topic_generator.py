from __future__ import annotations

from modules.llm_client import OpenAIStructuredClient
from prompts import TOPIC_GENERATOR_SYSTEM_PROMPT, build_topic_generator_user_prompt
from schemas import TopicBatch


class TopicGenerator:
    def __init__(self, llm: OpenAIStructuredClient, model: str) -> None:
        self._llm = llm
        self._model = model

    async def generate(self, seed_domains: list[str], target_count: int = 50) -> list[str]:
        if len(seed_domains) < 2:
            raise ValueError("Topic Generator needs at least 2 seed domains.")
        if target_count < 1:
            raise ValueError("target_count must be >= 1.")

        topics: list[str] = []
        seen: set[str] = set()
        max_rounds = 3

        for round_index in range(max_rounds):
            remaining = target_count - len(topics)
            if remaining <= 0:
                break

            request_count = max(remaining, 10)
            batch = await self._llm.generate(
                model=self._model,
                system_prompt=TOPIC_GENERATOR_SYSTEM_PROMPT,
                user_prompt=build_topic_generator_user_prompt(
                    seed_domains=seed_domains,
                    target_count=request_count,
                    existing_topics=topics,
                ),
                response_model=TopicBatch,
                temperature=0.9,
            )

            for raw_topic in batch.generated_topics:
                normalized = self._normalize_topic(raw_topic)
                if not normalized:
                    continue

                key = normalized.lower()
                if key in seen:
                    continue

                seen.add(key)
                topics.append(normalized)
                if len(topics) >= target_count:
                    break

            if len(topics) >= target_count:
                break

            if round_index == max_rounds - 1:
                raise ValueError(
                    f"Topic generation returned only {len(topics)} unique topics, expected {target_count}."
                )

        return topics[:target_count]

    @staticmethod
    def _normalize_topic(topic: str) -> str:
        normalized = " ".join(topic.strip().split())
        if len(normalized) < 8:
            return ""
        return normalized
