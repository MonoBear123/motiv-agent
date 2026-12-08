"""Parent-Document KB chunk augmentation adapter using OpenAI Structured Outputs."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Protocol

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONObject
from pydantic import BaseModel, Field

from motiv_agent.config import Settings
from motiv_agent.domain.schemas import RetrievedChunk

_SYSTEM_PROMPT = """Ты ассистент подготовки базы знаний техподдержки мобильного оператора «Мотив».
Для каждого фрагмента базы знаний сгенерируй:
1) contextual_prefix: короткую строку контекста (оператор, раздел, тариф/регион, если есть);
2) synthetic_questions: 3-5 естественных разговорных вопросов абонентов простыми словами.

Строгое правило: НЕ меняй цифры, тарифы, USSD-коды и не выдумывай отсутствующие условия."""

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", re.IGNORECASE)


def strip_markdown_json_fence(raw: str) -> str:
    """Remove surrounding ```json ... ``` markdown fences if an LLM includes them."""
    stripped = raw.strip()
    match = _FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


class ChunkAugmentation(BaseModel):
    """Structured LLM output for offline Parent-Document chunk augmentation."""

    contextual_prefix: str
    synthetic_questions: list[str] = Field(default_factory=list, min_length=1, max_length=6)


class AugmentationGenerator(Protocol):
    """Protocol abstracting LLM generation for KB chunk augmentation."""

    async def generate(self, chunk: RetrievedChunk) -> ChunkAugmentation:
        """Generate contextual_prefix and synthetic_questions for a chunk."""
        ...


class LlmChunkAugmentor:
    """OpenAI-compatible Structured Outputs generator using Settings.llm_* credentials."""

    def __init__(self, settings: Settings, *, client: AsyncOpenAI | None = None) -> None:
        self._model = settings.llm_model
        self._timeout = settings.llm_timeout_sec
        self._client = client or AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_sec,
        )

    async def generate(self, chunk: RetrievedChunk) -> ChunkAugmentation:
        """Generate contextual_prefix and 3-5 colloquial questions via Structured Outputs."""
        user_payload = {
            "chunk_id": chunk.chunk_id,
            "title": chunk.title,
            "text": chunk.text,
            "metadata": chunk.metadata.model_dump(),
        }
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        try:
            completion = await self._client.beta.chat.completions.parse(
                model=self._model,
                messages=messages,
                response_format=ChunkAugmentation,
                temperature=0.2,
                timeout=self._timeout,
            )
            parsed = completion.choices[0].message.parsed
            if isinstance(parsed, ChunkAugmentation):
                return parsed
        except Exception:
            pass

        raw_completion = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            response_format=ResponseFormatJSONObject(type="json_object"),
            temperature=0.2,
            timeout=self._timeout,
        )
        raw = strip_markdown_json_fence(raw_completion.choices[0].message.content or "{}")
        return ChunkAugmentation.model_validate_json(raw)


async def augment_chunks(
    chunks: Sequence[RetrievedChunk],
    generator: AugmentationGenerator,
    *,
    overwrite: bool = False,
) -> list[RetrievedChunk]:
    """Augment chunks missing synthetic_questions without mutating original text or metadata."""
    augmented: list[RetrievedChunk] = []
    for chunk in chunks:
        if chunk.synthetic_questions and not overwrite:
            augmented.append(chunk)
            continue

        result = await generator.generate(chunk)
        cleaned_questions = [q.strip() for q in result.synthetic_questions if q.strip()][:5]
        prefix = result.contextual_prefix.strip() or chunk.contextual_prefix
        augmented.append(
            chunk.model_copy(
                update={
                    "contextual_prefix": prefix,
                    "synthetic_questions": cleaned_questions,
                }
            )
        )
    return augmented
