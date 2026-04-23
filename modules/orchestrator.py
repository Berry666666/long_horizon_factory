from __future__ import annotations

import asyncio
from dataclasses import dataclass
import re
import uuid

from modules.dataset_writer import JsonlDatasetWriter
from modules.planning_synthesizer import PlanningSynthesizer
from modules.quality_inspector import QualityInspector
from modules.task_synthesizer import TaskSynthesizer
from schemas import QAItem


@dataclass(slots=True)
class PipelineConfig:
    samples_per_topic: int = 1
    concurrency: int = 4


class LongHorizonFactory:
    def __init__(
        self,
        *,
        task_synthesizer: TaskSynthesizer,
        planning_synthesizer: PlanningSynthesizer,
        quality_inspector: QualityInspector,
        writer: JsonlDatasetWriter,
        config: PipelineConfig,
    ) -> None:
        self._task_synthesizer = task_synthesizer
        self._planning_synthesizer = planning_synthesizer
        self._quality_inspector = quality_inspector
        self._writer = writer
        self._config = config
        self._semaphore = asyncio.Semaphore(max(1, config.concurrency))

    async def run(self, topics: list[str]) -> dict[str, int]:
        jobs = [
            asyncio.create_task(self._run_single(topic=topic, sample_index=index))
            for topic in topics
            for index in range(self._config.samples_per_topic)
        ]

        results = await asyncio.gather(*jobs)

        stats = {"total": len(results), "accept": 0, "reject": 0, "failed": 0}
        for item in results:
            if item is None:
                stats["failed"] += 1
                continue
            if item.status.value == "ACCEPT":
                stats["accept"] += 1
            else:
                stats["reject"] += 1
        return stats

    async def _run_single(self, *, topic: str, sample_index: int) -> QAItem | None:
        async with self._semaphore:
            try:
                task = await self._task_synthesizer.synthesize(topic)
                planning = await self._planning_synthesizer.synthesize(task)
                inspection = await self._quality_inspector.inspect(task, planning)

                item = QAItem(
                    item_id=self._make_item_id(topic, sample_index),
                    topic=topic,
                    question=task.seed_query,
                    task=task,
                    planning=planning,
                    inspection=inspection,
                    status=inspection.final_status,
                )
                await self._writer.append(item)
                return item
            except Exception as exc:
                print(f"[ERROR] topic='{topic}' sample={sample_index + 1}: {exc}")
                return None

    @staticmethod
    def _make_item_id(topic: str, sample_index: int) -> str:
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", topic.lower()).strip("-")
        slug = slug[:24] if slug else "topic"
        unique = uuid.uuid4().hex[:10]
        return f"{slug}-{sample_index + 1}-{unique}"
