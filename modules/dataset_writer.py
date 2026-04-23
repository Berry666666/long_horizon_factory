from __future__ import annotations

import asyncio
from pathlib import Path

from schemas import QAItem


class JsonlDatasetWriter:
    """Thread-safe async JSONL appender."""

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def append(self, item: QAItem) -> None:
        line = item.model_dump_json(ensure_ascii=False)
        async with self._lock:
            await asyncio.to_thread(self._append_sync, line)

    def _append_sync(self, line: str) -> None:
        with self.output_path.open("a", encoding="utf-8") as file:
            file.write(line)
            file.write("\n")
