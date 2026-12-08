"""Grounded response generation adapters (Template and LLM with strict post-checks)."""

from __future__ import annotations

import json
import logging
import re

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from motiv_agent.config import Settings
from motiv_agent.domain.schemas import GroundingResult, OperationType

logger = logging.getLogger(__name__)

_GENERATOR_SYSTEM_PROMPT = """Ты виртуальный помощник техподдержки мобильного оператора «Мотив».
Отвечай вежливо, кратко и понятно на русском языке, СТРОГО на основе переданных проверенных фактов.

Жёсткие правила:
1. Используй ТОЛЬКО факты из catalog_records, chunks и footnotes. Ничего не выдумывай.
2. НИКОГДА не изменяй цены, суммы в рублях, USSD-коды, названия тарифов/опций и даты.
3. Если переданы footnotes (примечания/ограничения), ОБЯЗАТЕЛЬНО включи их смысл в ответ.
4. Учитывай контекст диалога (recent_messages) для естественного и связного ответа."""


def _price_present_in_text(price_rub: float, text: str) -> bool:
    if float(price_rub).is_integer():
        candidates = {str(int(price_rub)), f"{price_rub:.2f}"}
    else:
        candidates = {f"{price_rub:g}", f"{price_rub:.2f}", f"{price_rub:.2f}".replace(".", ",")}
    return any(cand in text for cand in candidates)


def _footnote_covered(note: str, text: str) -> bool:
    note_cf = note.strip().rstrip(".").casefold()
    text_cf = text.casefold()
    if note_cf and note_cf in text_cf:
        return True
    tokens = [t for t in re.findall(r"[а-яёa-z0-9*#]+", note_cf) if len(t) >= 4]
    if not tokens:
        return True
    hits = sum(1 for tok in tokens if tok in text_cf)
    return hits / len(tokens) >= 0.6


class TemplateResponseGeneratorAdapter:
    """Deterministic grounded responder preserving exact summary_text + complementary chunk."""

    async def generate_grounded_reply(
        self,
        *,
        query: str,
        operation: OperationType,
        grounding: GroundingResult,
        recent_messages: list[dict[str, str]],
    ) -> str:
        del query, operation, recent_messages
        summary = grounding.summary_text
        if len(grounding.chunks) <= 1:
            return summary

        first = grounding.chunks[0]
        second = grounding.chunks[1]
        if (
            second.chunk_id != first.chunk_id
            and first.score > 0
            and second.score >= 0.8 * first.score
            and second.text not in summary
        ):
            extra_line = f"{second.title}: {second.text}"
            if "\nПримечание: " in summary:
                head, tail = summary.split("\nПримечание: ", 1)
                return f"{head}\n{extra_line}\nПримечание: {tail}"
            if summary.startswith("Примечание: "):
                return f"{extra_line}\n{summary}"
            return f"{summary}\n{extra_line}" if summary else extra_line
        return summary


class LlmResponseGeneratorAdapter:
    """LLM responder strictly bounded to GroundingResult with deterministic post-checks."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._model = settings.llm_model
        self._timeout = settings.llm_timeout_sec
        self._client = client or AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_sec,
        )

    async def generate_grounded_reply(
        self,
        *,
        query: str,
        operation: OperationType,
        grounding: GroundingResult,
        recent_messages: list[dict[str, str]],
    ) -> str:
        """Synthesize reply from validated facts with price & footnote post-validation."""
        payload = {
            "operation": operation.value,
            "query": query,
            "recent_messages": [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                for m in recent_messages[-4:]
            ],
            "catalog_records": [r.model_dump() for r in grounding.catalog_records],
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "title": c.title,
                    "text": c.text,
                    "metadata": c.metadata.model_dump(),
                }
                for c in grounding.chunks[:3]
            ],
            "footnotes": list(grounding.footnotes),
        }
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": _GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

        try:
            completion = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0.1,
                timeout=self._timeout,
            )
            generated = (completion.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.warning("LLM response generator failed, falling back to template: %s", exc)
            return grounding.summary_text

        if not generated:
            return grounding.summary_text

        # Post-check 1: every numeric catalog price must remain present verbatim
        for rec in grounding.catalog_records:
            if rec.price_rub is not None and not _price_present_in_text(rec.price_rub, generated):
                logger.warning(
                    "LLM response dropped catalog price %.2f for %s; falling back to summary.",
                    rec.price_rub,
                    rec.record_id,
                )
                return grounding.summary_text

        # Post-check 2: preserve all footnotes
        if grounding.footnotes:
            missing_notes = [
                note for note in grounding.footnotes if not _footnote_covered(note, generated)
            ]
            if missing_notes:
                generated = f"{generated}\nПримечание: {' '.join(missing_notes)}"

        return generated
