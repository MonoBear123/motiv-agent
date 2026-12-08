"""Receipt parsing adapters (OpenAI Vision Structured Outputs and deterministic stub)."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONObject

from motiv_agent.adapters.kb_augmentor import strip_markdown_json_fence
from motiv_agent.config import Settings
from motiv_agent.domain.schemas import ReceiptAttachment, ReceiptData
from motiv_agent.ports import ReceiptParserPort

logger = logging.getLogger(__name__)

_VISION_PROMPT = """Извлеки реквизиты чека об оплате мобильной связи в структуру ReceiptData.
Поля:
- amount_rub: сумма в рублях (float или null, если нечитаемо)
- payment_date: дата в формате YYYY-MM-DD (или null)
- payment_time: время в формате HH:MM (или null)
- recipient_name: наименование получателя платежа (например, Мотив / Екатеринбург-2000)
- recipient_msisdn: номер телефона зачисления из чека (если указан)
- transaction_id: идентификатор/номер операции из чека (если читаем)
- unreadable_fields: список нечитаемых полей
- confidence: оценка уверенности 0.0..1.0
Если поле размыто или отсутствует — верни null и добавь имя поля в unreadable_fields."""


class VisionReceiptParserAdapter:
    """OpenAI-compatible Vision parser returning ReceiptData with safe fallback."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._settings = settings
        self._model = settings.vision_model
        self._timeout = settings.vision_timeout_sec
        self._client = client or AsyncOpenAI(
            base_url=settings.vision_base_url,
            api_key=settings.vision_api_key or "no-key",
            timeout=settings.vision_timeout_sec,
        )

    async def parse(self, attachment: ReceiptAttachment) -> ReceiptData:
        """Send image to Vision API with Structured Outputs; delegate PDF without image_url."""
        is_pdf = (
            attachment.mime_type.strip().casefold() == "application/pdf"
            or Path(attachment.filename).suffix.casefold() == ".pdf"
        )
        if is_pdf:
            from motiv_agent.adapters.document_extractor import UniversalDocumentExtractor

            extractor = UniversalDocumentExtractor(
                self._settings,
                vision_client=self._client,
            )
            extracted = await extractor.extract(attachment)
            if extracted.receipt is not None:
                return extracted.receipt
            return ReceiptData(unreadable_fields=["all"], confidence=extracted.confidence)

        image_url = f"data:{attachment.mime_type};base64,{attachment.content_base64}"
        messages: list[ChatCompletionMessageParam] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ]

        try:
            completion = await self._client.beta.chat.completions.parse(
                model=self._model,
                messages=messages,
                response_format=ReceiptData,
                temperature=0.0,
                timeout=self._timeout,
            )
            parsed = completion.choices[0].message.parsed
            if isinstance(parsed, ReceiptData):
                return parsed
        except Exception as exc:
            logger.warning("Vision parse failed, trying JSON fallback: %s", exc)

        try:
            completion_raw = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                response_format=ResponseFormatJSONObject(type="json_object"),
                temperature=0.0,
                timeout=self._timeout,
            )
            raw_content = strip_markdown_json_fence(
                completion_raw.choices[0].message.content or ""
            )
            return ReceiptData.model_validate_json(raw_content)
        except Exception as exc:
            logger.warning("Vision receipt parser fallback failed: %s", exc)
            return ReceiptData(unreadable_fields=["all"], confidence=0.0)


class StubReceiptParserAdapter:
    """Deterministic receipt parser for offline tests using presets, base64 JSON, or ID tags."""

    def __init__(self, presets: dict[str, ReceiptData] | None = None) -> None:
        self._presets: dict[str, ReceiptData] = dict(presets or {})

    def register(self, attachment_id: str, receipt: ReceiptData) -> None:
        """Register a deterministic ReceiptData outcome for a given attachment_id."""
        self._presets[attachment_id] = receipt

    async def parse(self, attachment: ReceiptAttachment) -> ReceiptData:
        """Return deterministic ReceiptData without reading external Vision APIs."""
        if attachment.attachment_id in self._presets:
            return self._presets[attachment.attachment_id].model_copy(deep=True)

        # Support embedding test ReceiptData JSON inside base64 payload
        try:
            decoded = base64.b64decode(attachment.content_base64, validate=True).decode("utf-8")
            if decoded.lstrip().startswith("{"):
                return ReceiptData.model_validate_json(decoded)
        except Exception:
            pass

        aid = attachment.attachment_id.lower()
        if "unreadable" in aid or "blur" in aid:
            return ReceiptData(
                amount_rub=None,
                payment_date=None,
                recipient_name="Мотив",
                unreadable_fields=["amount_rub", "payment_date"],
                confidence=0.2,
            )
        if "wrong_msisdn" in aid or "foreign" in aid:
            return ReceiptData(
                amount_rub=500.0,
                payment_date="2026-12-01",
                payment_time="12:00",
                recipient_name="Мотив",
                recipient_msisdn="+79998887766",
                transaction_id="TXN-FOREIGN-1",
                confidence=0.95,
            )
        if "wrong_recipient" in aid or "other_op" in aid:
            return ReceiptData(
                amount_rub=500.0,
                payment_date="2026-12-01",
                payment_time="12:00",
                recipient_name="Другой оператор",
                recipient_msisdn="+79990001122",
                transaction_id="TXN-OTHER-1",
                confidence=0.95,
            )
        if "ambiguous" in aid or "dup" in aid:
            return ReceiptData(
                amount_rub=500.0,
                payment_date="2026-12-01",
                payment_time=None,
                recipient_name="Мотив",
                recipient_msisdn="+79990001122",
                transaction_id=None,
                unreadable_fields=["transaction_id", "payment_time"],
                confidence=0.85,
            )
        if "not_found" in aid or "missing" in aid:
            return ReceiptData(
                amount_rub=777.0,
                payment_date="2026-12-01",
                payment_time="18:10",
                recipient_name="Екатеринбург-2000",
                recipient_msisdn="+79990001122",
                transaction_id="TXN-MISSING-777",
                confidence=0.95,
            )
        if "pending" in aid:
            return ReceiptData(
                amount_rub=300.0,
                payment_date="2026-12-01",
                payment_time="11:05",
                recipient_name="Мотив",
                recipient_msisdn="+79990001122",
                transaction_id="TXN-PEND-300",
                confidence=0.95,
            )

        return ReceiptData(
            amount_rub=500.0,
            payment_date="2026-12-01",
            payment_time="14:30",
            recipient_name="Мотив",
            recipient_msisdn="+79990001122",
            transaction_id="TXN-500-B",
            confidence=0.98,
        )


def create_receipt_parser_adapter(settings: Settings) -> ReceiptParserPort:
    """Instantiate ReceiptParserPort strictly from the vision config block."""
    if settings.vision_provider == "openai_compat":
        return VisionReceiptParserAdapter(settings)
    if settings.vision_provider == "stub":
        return StubReceiptParserAdapter()
    raise ValueError(f"Unsupported vision_provider: {settings.vision_provider!r}")


def _unused(_x: Any) -> None:
    del _x
