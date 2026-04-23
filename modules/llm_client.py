from __future__ import annotations

from typing import TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

T = TypeVar("T", bound=BaseModel)


class OpenAIStructuredClient:
    """Async wrapper for structured OpenAI calls with retry."""

    def __init__(self, api_key: str | None = None) -> None:
        self._client = AsyncOpenAI(api_key=api_key)

    @retry(
        reraise=True,
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception_type(Exception),
    )
    async def generate(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.2,
    ) -> T:
        completion = await self._client.beta.chat.completions.parse(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=response_model,
        )

        message = completion.choices[0].message
        if getattr(message, "refusal", None):
            raise RuntimeError(f"Model refusal: {message.refusal}")

        parsed = getattr(message, "parsed", None)
        if parsed is None:
            raise ValueError("Structured output parsing failed.")

        return parsed
