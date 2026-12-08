"""Multi-format attachment extractor (images, PDF, TXT, CSV, JSON, DOCX, XLSX)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import csv
import importlib
import io
import json
import logging
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONObject
from pydantic import BaseModel

from motiv_agent.adapters.kb_augmentor import strip_markdown_json_fence
from motiv_agent.adapters.receipt_parser import StubReceiptParserAdapter, VisionReceiptParserAdapter
from motiv_agent.config import Settings
from motiv_agent.domain.date_parsing import parse_russian_date
from motiv_agent.domain.schemas import (
    AttachmentKind,
    ExtractedAttachment,
    ReceiptAttachment,
    ReceiptData,
)

logger = logging.getLogger(__name__)

_PHONE_RE = re.compile(r"(?:\+7|8|7)[\s\-()]*(?:\d[\s\-()]*){10}")
_USSD_RE = re.compile(r"\*[0-9*#]+#")
_ICCID_RE = re.compile(r"\b89\d{16,18}\b")
_AMOUNT_RE = re.compile(
    r"(?:сумма|итого|оплата|оплачено|плат[её]ж|списано|всего)?\s*[:\-]?\s*"
    r"(\d+(?:[.,]\d{1,2})?)\s*(?:руб\.?|р\.?|₽)",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_TXN_LABEL_RE = re.compile(
    r"(?:transaction[_\s]?id|id[ \t]*(?:операции|транзакции|платежа)|"
    r"номер[ \t]*(?:операции|транзакции|чека)|код[ \t]*операции)[ \t]*[:#№\-]?[ \t]*"
    r"([A-Za-z0-9][A-Za-z0-9_-]{2,})",
    re.IGNORECASE,
)
_TXN_TOKEN_RE = re.compile(r"\b(?:TXN|PAY|OP|REC|ORD)[-_][A-Za-z0-9_-]+\b", re.IGNORECASE)
_ERROR_CODE_RE = re.compile(
    r"(?:error|err|ошибка|код\s*ошибки)\s*[:#№\-]?\s*([A-Z0-9_-]{3,20}|\d{3,5})",
    re.IGNORECASE,
)
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_PDF_BT_RE = re.compile(rb"BT\b(.*?)\bET", re.DOTALL)
_PDF_LIT_RE = re.compile(rb"\((?:\\.|[^\\()])*\)")
_PDF_HEX_RE = re.compile(rb"<([0-9A-Fa-f\s]{4,})>")

_RECEIPT_KEYWORDS = (
    "чек",
    "квитанц",
    "оплата",
    "оплачен",
    "платёж",
    "платеж",
    "получатель",
    "итого",
    "сбп",
    "транзакц",
    "банк",
    "сбер",
    "тинькофф",
    "т-банк",
)

_VISION_ATTACHMENT_PROMPT = """Проанализируй вложение от абонента мобильного оператора «Мотив».
Классифицируй тип (kind):
- PAYMENT_RECEIPT — банковский чек или квитанция об оплате связи
- NETWORK_SCREENSHOT — скриншот настроек сети/передачи данных/роуминга/индикатора сигнала
- ERROR_SCREENSHOT — скриншот ошибки приложения, USSD или SMS
- DOCUMENT — иной текстовый документ или выписка
- UNKNOWN — нечитаемое изображение

Если это чек (PAYMENT_RECEIPT), заполни объект receipt (amount_rub, payment_date YYYY-MM-DD,
payment_time HH:MM, recipient_name, recipient_msisdn, transaction_id, unreadable_fields,
confidence).
Если это скриншот сети/ошибки, заполни error_code, error_summary,
network_indicator (LTE/3G/E/NO_SERVICE/AIRPLANE или null), roaming_enabled (bool или null),
и extracted_text (краткий видимый текст).
Верни строго JSON по схеме ExtractedAttachment."""

_TEXT_RECEIPT_PROMPT = """Извлеки реквизиты платежа и структурированные поля из текста документа.
Верни JSON со схемой:
{
  "kind": "PAYMENT_RECEIPT | DOCUMENT | UNKNOWN",
  "receipt": {
    "amount_rub": number | null,
    "payment_date": "YYYY-MM-DD" | null,
    "payment_time": "HH:MM" | null,
    "recipient_name": string | null,
    "recipient_msisdn": string | null,
    "transaction_id": string | null,
    "unreadable_fields": [string],
    "confidence": number
  } | null,
  "error_code": string | null,
  "error_summary": string | null
}"""


class _TextExtractionLLMResult(BaseModel):
    kind: AttachmentKind = AttachmentKind.DOCUMENT
    receipt: ReceiptData | None = None
    error_code: str | None = None
    error_summary: str | None = None


def _decode_bytes_text(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _unescape_pdf_literal(token: bytes) -> bytes:
    inner = token[1:-1]
    out = bytearray()
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == 92 and i + 1 < len(inner):  # backslash
            nxt = inner[i + 1]
            mapping = {110: 10, 114: 13, 116: 9, 98: 8, 102: 12, 40: 40, 41: 41, 92: 92}
            if nxt in mapping:
                out.append(mapping[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:  # octal \ddd
                oct_digits = inner[i + 1 : i + 4]
                oct_str = "".join(chr(b) for b in oct_digits if 48 <= b <= 55)
                if oct_str:
                    out.append(int(oct_str, 8) & 0xFF)
                    i += 1 + len(oct_str)
                    continue
        out.append(ch)
        i += 1
    return bytes(out)


def _decode_pdf_text_bytes(raw: bytes) -> str:
    if raw.startswith(b"\xfe\xff"):
        try:
            return raw[2:].decode("utf-16-be")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8", "cp1251", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_pdf_text_pure_python(raw_bytes: bytes) -> str:
    if b"%PDF" not in raw_bytes[:1024]:
        return ""
    segments: list[str] = []

    def _scan_stream(stream_bytes: bytes) -> None:
        bt_blocks = _PDF_BT_RE.findall(stream_bytes)
        targets = bt_blocks if bt_blocks else [stream_bytes]
        for block in targets:
            for lit in _PDF_LIT_RE.findall(block):
                txt = _decode_pdf_text_bytes(_unescape_pdf_literal(lit)).strip()
                if txt:
                    segments.append(txt)
            for hex_match in _PDF_HEX_RE.findall(block):
                hex_clean = re.sub(rb"\s+", b"", hex_match)
                if len(hex_clean) % 2 == 0:
                    try:
                        decoded_hex = bytes.fromhex(hex_clean.decode("ascii"))
                        txt = _decode_pdf_text_bytes(decoded_hex).strip()
                        if txt and any(ch.isalnum() for ch in txt):
                            segments.append(txt)
                    except Exception:
                        pass

    stream_matches = _PDF_STREAM_RE.findall(raw_bytes)
    if stream_matches:
        for raw_stream in stream_matches:
            candidate = raw_stream
            with contextlib.suppress(Exception):
                candidate = zlib.decompress(raw_stream)
            _scan_stream(candidate)
    else:
        _scan_stream(raw_bytes)

    return "\n".join(segments).strip()


def extract_pdf_text_sync(raw_bytes: bytes) -> str:
    """Extract text/tables from PDF bytes using pymupdf4llm, fitz, or pure-Python fallback."""
    fitz: Any = None
    with contextlib.suppress(ImportError):
        fitz = importlib.import_module("fitz")

    if fitz is not None:
        try:
            with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
                try:
                    pymupdf4llm = importlib.import_module("pymupdf4llm")
                    md_text = str(pymupdf4llm.to_markdown(doc))
                    if md_text.strip():
                        return md_text.strip()
                except Exception:
                    pass
                pages_text = [str(page.get_text("text")) for page in doc]
                joined = "\n".join(t.strip() for t in pages_text if t.strip()).strip()
                if joined:
                    return joined
        except Exception as exc:
            logger.debug("PyMuPDF failed extracting PDF text, trying pure-Python fallback: %s", exc)

    return _extract_pdf_text_pure_python(raw_bytes)


def _render_pdf_first_page_png_b64_sync(raw_bytes: bytes) -> str | None:
    try:
        fitz = importlib.import_module("fitz")
    except ImportError:
        return None
    try:
        with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
            if len(doc) == 0:
                return None
            pix = doc[0].get_pixmap(dpi=150)
            png_bytes = pix.tobytes("png")
            return base64.b64encode(png_bytes).decode("ascii")
    except Exception as exc:
        logger.warning("Failed rendering scanned PDF page to PNG: %s", exc)
        return None


def extract_docx_text_sync(raw_bytes: bytes) -> str:
    """Extract paragraph and table text from a .docx archive via Python stdlib."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)

    def _local_name(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    def _collect_paragraph(p_elem: ET.Element) -> str:
        parts = [
            el.text
            for el in p_elem.iter()
            if _local_name(el.tag) == "t" and el.text
        ]
        return "".join(parts).strip()

    lines: list[str] = []
    body = next((el for el in root.iter() if _local_name(el.tag) == "body"), root)
    for child in body:
        cname = _local_name(child.tag)
        if cname == "p":
            txt = _collect_paragraph(child)
            if txt:
                lines.append(txt)
        elif cname == "tbl":
            for tr in child:
                if _local_name(tr.tag) != "tr":
                    continue
                cells: list[str] = []
                for tc in tr:
                    if _local_name(tc.tag) != "tc":
                        continue
                    cell_lines = [
                        _collect_paragraph(p)
                        for p in tc
                        if _local_name(p.tag) == "p"
                    ]
                    cell_text = " ".join(c for c in cell_lines if c).strip()
                    if cell_text:
                        cells.append(cell_text)
                if cells:
                    lines.append(" | ".join(cells))
    return "\n".join(lines).strip()


def extract_xlsx_text_sync(raw_bytes: bytes) -> str:
    """Extract sheet headers, row counts, and cell contents from an .xlsx archive."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root:
                if si.tag.rsplit("}", 1)[-1] == "si":
                    text_parts = [
                        el.text
                        for el in si.iter()
                        if el.tag.rsplit("}", 1)[-1] == "t" and el.text
                    ]
                    shared_strings.append("".join(text_parts))

        sheet_names = sorted(
            n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_names:
            return ""

        lines: list[str] = []
        for s_name in sheet_names[:3]:
            s_root = ET.fromstring(zf.read(s_name))
            sheet_rows: list[list[str]] = []
            for row_el in s_root.iter():
                if row_el.tag.rsplit("}", 1)[-1] != "row":
                    continue
                row_vals: list[str] = []
                for cell in row_el:
                    if cell.tag.rsplit("}", 1)[-1] != "c":
                        continue
                    ctype = cell.attrib.get("t", "")
                    val_str = ""
                    if ctype == "inlineStr":
                        val_str = "".join(
                            el.text
                            for el in cell.iter()
                            if el.tag.rsplit("}", 1)[-1] == "t" and el.text
                        )
                    else:
                        v_el = next(
                            (el for el in cell if el.tag.rsplit("}", 1)[-1] == "v"),
                            None,
                        )
                        if v_el is not None and v_el.text is not None:
                            if ctype == "s":
                                try:
                                    idx = int(v_el.text)
                                    val_str = shared_strings[idx]
                                except Exception:
                                    val_str = v_el.text
                            else:
                                val_str = v_el.text
                    if val_str.strip():
                        row_vals.append(val_str.strip())
                if row_vals:
                    sheet_rows.append(row_vals)

            if sheet_rows:
                headers = sheet_rows[0]
                lines.append(
                    f"Лист {Path(s_name).stem}: строк {len(sheet_rows)}, "
                    f"колонки: {', '.join(headers)}"
                )
                for row_vals in sheet_rows[:25]:
                    lines.append(" | ".join(row_vals))

        return "\n".join(lines).strip()


def _extract_entities_from_text(text: str) -> dict[str, Any]:
    phones: list[str] = []
    for match in _PHONE_RE.findall(text):
        digits = "".join(ch for ch in match if ch.isdigit())
        if len(digits) == 11 and digits[0] in ("7", "8"):
            norm = f"+7{digits[1:]}"
            if norm not in phones:
                phones.append(norm)

    amounts = [float(m.replace(",", ".")) for m in _AMOUNT_RE.findall(text)]
    ussd_codes = list(dict.fromkeys(_USSD_RE.findall(text)))
    iccids = list(dict.fromkeys(_ICCID_RE.findall(text)))
    parsed_date = parse_russian_date(text)
    time_match = _TIME_RE.search(text)
    payment_time = f"{int(time_match.group(1)):02d}:{time_match.group(2)}" if time_match else None

    txn_id: str | None = None
    tok = _TXN_TOKEN_RE.search(text)
    if tok:
        txn_id = tok.group(0).strip()
    else:
        lbl = _TXN_LABEL_RE.search(text)
        if lbl and any(ch.isdigit() for ch in lbl.group(1)):
            txn_id = lbl.group(1).strip()

    err_match = _ERROR_CODE_RE.search(text)
    error_code = err_match.group(1).strip() if err_match else None

    entities: dict[str, Any] = {}
    if phones:
        entities["phones"] = phones
    if amounts:
        entities["amounts_rub"] = amounts
    if parsed_date:
        entities["dates"] = [parsed_date]
    if payment_time:
        entities["time"] = payment_time
    if txn_id:
        entities["transaction_id"] = txn_id
    if ussd_codes:
        entities["ussd_codes"] = ussd_codes
    if iccids:
        entities["iccid"] = iccids
    if error_code:
        entities["error_code"] = error_code
    return entities


def _infer_receipt_from_text(text: str, entities: dict[str, Any]) -> ReceiptData | None:
    low = text.casefold()
    is_receipt_like = any(kw in low for kw in _RECEIPT_KEYWORDS)
    amounts: list[float] = entities.get("amounts_rub") or []
    dates: list[str] = entities.get("dates") or []
    txn_id: str | None = entities.get("transaction_id")
    phones: list[str] = entities.get("phones") or []
    payment_time: str | None = entities.get("time")

    if not is_receipt_like and not (amounts and (dates or txn_id)):
        return None

    recipient_name: str | None = None
    if any(tok in low for tok in ("мотив", "motiv", "екатеринбург-2000")):
        recipient_name = "Мотив"
    else:
        rec_match = re.search(r"получатель\s*[:\-]\s*([^\n;]+)", text, re.IGNORECASE)
        if rec_match:
            recipient_name = rec_match.group(1).strip()

    amount_rub = amounts[-1] if amounts else None
    payment_date = dates[0] if dates else None

    unreadable: list[str] = []
    if amount_rub is None:
        unreadable.append("amount_rub")
    if payment_date is None:
        unreadable.append("payment_date")

    return ReceiptData(
        amount_rub=amount_rub,
        payment_date=payment_date,
        payment_time=payment_time,
        recipient_name=recipient_name,
        recipient_msisdn=phones[0] if phones else None,
        transaction_id=txn_id,
        unreadable_fields=unreadable,
        confidence=0.92 if (amount_rub is not None and payment_date is not None) else 0.7,
    )


def _infer_diagnostic_from_text(text: str, attachment_id: str) -> dict[str, Any]:
    combined = f"{attachment_id} {text}".casefold()
    network_indicator: str | None = None
    if any(tok in combined for tok in ("airplane", "авиарежим", "режим полёта", "режим полета")):
        network_indicator = "AIRPLANE"
    elif any(tok in combined for tok in ("no_service", "нет сети", "no service", "поиск сети")):
        network_indicator = "NO_SERVICE"
    elif "lte" in combined or "4g" in combined:
        network_indicator = "LTE"
    elif "3g" in combined:
        network_indicator = "3G"
    elif re.search(r"\b2g\b|\bedge\b", combined):
        network_indicator = "E"

    roaming_enabled: bool | None = None
    if any(t in combined for t in ("роуминг данных выкл", "roaming_off", "roaming=false")):
        roaming_enabled = False
    elif any(t in combined for t in ("роуминг данных вкл", "roaming_on", "roaming=true")):
        roaming_enabled = True

    return {
        "network_indicator": network_indicator,
        "roaming_enabled": roaming_enabled,
    }


def _detect_format(attachment: ReceiptAttachment) -> str:
    mime = attachment.mime_type.strip().casefold()
    ext = Path(attachment.filename).suffix.casefold()
    if mime == "application/pdf" or ext == ".pdf":
        return "pdf"
    if mime.startswith("image/") or ext in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        return "image"
    if mime == "text/csv" or ext == ".csv":
        return "csv"
    if mime == "application/json" or ext == ".json":
        return "json"
    if (
        mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        or ext == ".docx"
    ):
        return "docx"
    if (
        mime == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        or ext == ".xlsx"
    ):
        return "xlsx"
    if mime.startswith("text/") or ext in {".txt", ".md", ".log"}:
        return "text"
    return "unknown"


class UniversalDocumentExtractor:
    """Universal attachment extractor implementing DocumentExtractorPort & ReceiptParserPort."""

    def __init__(
        self,
        settings: Settings,
        *,
        vision_client: AsyncOpenAI | None = None,
        llm_client: AsyncOpenAI | None = None,
        stub_receipt_parser: StubReceiptParserAdapter | None = None,
    ) -> None:
        self._settings = settings
        self._stub_parser = stub_receipt_parser or StubReceiptParserAdapter()
        self._vision_client = vision_client
        self._llm_client = llm_client
        self._vision_parser = (
            VisionReceiptParserAdapter(settings, client=vision_client)
            if settings.vision_provider == "openai_compat"
            else None
        )

    def _get_llm_client(self) -> AsyncOpenAI | None:
        if self._llm_client is not None:
            return self._llm_client
        if (
            self._settings.router_mode == "llm"
            and self._settings.llm_base_url.strip()
            and self._settings.llm_api_key.strip()
        ):
            self._llm_client = AsyncOpenAI(
                base_url=self._settings.llm_base_url,
                api_key=self._settings.llm_api_key,
                timeout=self._settings.llm_timeout_sec,
            )
            return self._llm_client
        return None

    async def parse(self, attachment: ReceiptAttachment) -> ReceiptData:
        """Backward-compatible ReceiptParserPort entrypoint returning ReceiptData."""
        extracted = await self.extract(attachment)
        if extracted.receipt is not None:
            return extracted.receipt
        if extracted.kind in (AttachmentKind.ERROR_SCREENSHOT, AttachmentKind.NETWORK_SCREENSHOT):
            return ReceiptData(
                unreadable_fields=["not_a_receipt"],
                confidence=extracted.confidence,
            )
        return ReceiptData(unreadable_fields=["all"], confidence=0.0)

    async def extract(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        """Route extraction by MIME/extension without leaking raw bytes into graph state."""
        fmt = _detect_format(attachment)
        if fmt == "image":
            return await self._extract_image(attachment)
        if fmt == "pdf":
            return await self._extract_pdf(attachment)
        if fmt == "csv":
            return await self._extract_csv(attachment)
        if fmt == "json":
            return await self._extract_json(attachment)
        if fmt == "docx":
            return await self._extract_docx(attachment)
        if fmt == "xlsx":
            return await self._extract_xlsx(attachment)
        if fmt == "text":
            return await self._extract_plain_text(attachment)
        return ExtractedAttachment(
            kind=AttachmentKind.UNKNOWN,
            receipt=ReceiptData(unreadable_fields=["all"], confidence=0.0),
            confidence=0.0,
        )

    async def _extract_image(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        if self._settings.vision_provider == "openai_compat":
            return await self._extract_image_vision(attachment)
        return await self._extract_image_stub(attachment)

    async def _extract_image_stub(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        # 1. JSON payload inside base64 for deterministic tests
        try:
            decoded = base64.b64decode(attachment.content_base64, validate=True).decode("utf-8")
            if decoded.lstrip().startswith("{"):
                data = json.loads(decoded)
                if isinstance(data, dict) and (
                    "kind" in data
                    or "network_indicator" in data
                    or "error_summary" in data
                    or "error_code" in data
                ):
                    return ExtractedAttachment.model_validate(data)
        except Exception:
            pass

        aid = attachment.attachment_id.lower()
        if aid.startswith(("network_", "screenshot_network")) or (
            aid.startswith("screenshot_")
            and any(k in aid for k in ("network", "airplane", "no_service", "lte", "3g", "roaming"))
        ):
            diag = _infer_diagnostic_from_text(attachment.filename, aid)
            indicator = diag["network_indicator"] or "NO_SERVICE"
            roaming = diag["roaming_enabled"]
            summary = f"Скриншот состояния сети ({indicator})"
            if roaming is False:
                summary += "; роуминг данных отключён"
            return ExtractedAttachment(
                kind=AttachmentKind.NETWORK_SCREENSHOT,
                extracted_text=summary,
                network_indicator=indicator,
                roaming_enabled=roaming,
                error_summary=summary,
                confidence=0.95,
            )

        if aid.startswith(("error_", "screenshot_error")) or (
            aid.startswith("screenshot_") and any(k in aid for k in ("err", "fail"))
        ):
            err_match = _ERROR_CODE_RE.search(attachment.attachment_id)
            code = err_match.group(1) if err_match else "ERR_MOBILE_APP"
            return ExtractedAttachment(
                kind=AttachmentKind.ERROR_SCREENSHOT,
                extracted_text=f"Скриншот ошибки {code}",
                error_code=code,
                error_summary=f"Ошибка на экране: {code}",
                confidence=0.95,
            )

        receipt = await self._stub_parser.parse(attachment)
        return ExtractedAttachment(
            kind=AttachmentKind.PAYMENT_RECEIPT,
            receipt=receipt,
            confidence=receipt.confidence,
        )

    async def _extract_image_vision(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        client = self._vision_client or (
            self._vision_parser._client if self._vision_parser is not None else None
        )
        if client is None:
            return ExtractedAttachment(
                kind=AttachmentKind.UNKNOWN,
                receipt=ReceiptData(unreadable_fields=["all"], confidence=0.0),
                confidence=0.0,
            )

        image_url = f"data:{attachment.mime_type};base64,{attachment.content_base64}"
        messages: list[ChatCompletionMessageParam] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _VISION_ATTACHMENT_PROMPT},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ]
        try:
            completion = await client.beta.chat.completions.parse(
                model=self._settings.vision_model,
                messages=messages,
                response_format=ExtractedAttachment,
                temperature=0.0,
                timeout=self._settings.vision_timeout_sec,
            )
            parsed = completion.choices[0].message.parsed
            if isinstance(parsed, ExtractedAttachment):
                return parsed
        except Exception as exc:
            logger.warning("Vision ExtractedAttachment parse failed, trying JSON mode: %s", exc)

        try:
            raw_comp = await client.chat.completions.create(
                model=self._settings.vision_model,
                messages=messages,
                response_format=ResponseFormatJSONObject(type="json_object"),
                temperature=0.0,
                timeout=self._settings.vision_timeout_sec,
            )
            raw = strip_markdown_json_fence(raw_comp.choices[0].message.content or "")
            return ExtractedAttachment.model_validate_json(raw)
        except Exception as exc:
            logger.warning("Vision ExtractedAttachment fallback failed: %s", exc)
            return ExtractedAttachment(
                kind=AttachmentKind.UNKNOWN,
                receipt=ReceiptData(unreadable_fields=["all"], confidence=0.0),
                confidence=0.0,
            )

    async def _extract_pdf(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        try:
            raw_bytes = base64.b64decode(attachment.content_base64, validate=True)
        except Exception:
            return ExtractedAttachment(
                kind=AttachmentKind.UNKNOWN,
                receipt=ReceiptData(unreadable_fields=["all"], confidence=0.0),
                confidence=0.0,
            )

        text = await asyncio.to_thread(extract_pdf_text_sync, raw_bytes)
        if len(text.strip()) >= 20:
            return await self._analyze_extracted_text(text)

        # Scanned PDF fallback: only render first page to PNG when fitz + openai_compat Vision
        if self._settings.vision_provider == "openai_compat":
            png_b64 = await asyncio.to_thread(_render_pdf_first_page_png_b64_sync, raw_bytes)
            if png_b64:
                img_att = ReceiptAttachment(
                    attachment_id=attachment.attachment_id,
                    filename=f"{Path(attachment.filename).stem}.png",
                    mime_type="image/png",
                    content_base64=png_b64,
                )
                return await self._extract_image_vision(img_att)

        return ExtractedAttachment(
            kind=AttachmentKind.UNKNOWN,
            extracted_text=text.strip(),
            receipt=ReceiptData(unreadable_fields=["all"], confidence=0.0),
            confidence=0.0,
        )

    async def _extract_csv(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        try:
            raw_bytes = base64.b64decode(attachment.content_base64, validate=True)
        except Exception:
            return ExtractedAttachment(kind=AttachmentKind.UNKNOWN, confidence=0.0)

        text = _decode_bytes_text(raw_bytes)
        sample = text[:2048]
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
        non_empty = [r for r in rows if any(c.strip() for c in r)]
        if not non_empty:
            return ExtractedAttachment(
                kind=AttachmentKind.DOCUMENT,
                extracted_text="",
                confidence=0.5,
            )

        headers = [h.strip() for h in non_empty[0]]
        summary_lines = [
            f"CSV таблица: строк {len(non_empty)}, колонки: {', '.join(headers)}",
        ]
        for row in non_empty[1:25]:
            paired = [
                f"{headers[idx] if idx < len(headers) else f'col{idx + 1}'}: {col.strip()}"
                for idx, col in enumerate(row)
                if col.strip()
            ]
            if paired:
                summary_lines.append("; ".join(paired))
        summary = "\n".join(summary_lines)
        return await self._analyze_extracted_text(summary)

    async def _extract_json(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        try:
            raw_bytes = base64.b64decode(attachment.content_base64, validate=True)
            text = _decode_bytes_text(raw_bytes)
            data = json.loads(text)
        except Exception:
            return ExtractedAttachment(kind=AttachmentKind.UNKNOWN, confidence=0.0)

        if isinstance(data, dict):
            if "kind" in data or "network_indicator" in data or "error_summary" in data:
                try:
                    return ExtractedAttachment.model_validate(data)
                except Exception:
                    pass
            if any(k in data for k in ("amount_rub", "payment_date", "transaction_id")):
                try:
                    receipt = ReceiptData.model_validate(data)
                    return ExtractedAttachment(
                        kind=AttachmentKind.PAYMENT_RECEIPT,
                        receipt=receipt,
                        extracted_text=text[:2000],
                        confidence=receipt.confidence,
                    )
                except Exception:
                    pass

        pretty = json.dumps(data, ensure_ascii=False, indent=2)
        return await self._analyze_extracted_text(pretty)

    async def _extract_docx(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        try:
            raw_bytes = base64.b64decode(attachment.content_base64, validate=True)
            text = await asyncio.to_thread(extract_docx_text_sync, raw_bytes)
        except Exception as exc:
            logger.warning("DOCX extraction failed: %s", exc)
            return ExtractedAttachment(
                kind=AttachmentKind.UNKNOWN,
                receipt=ReceiptData(unreadable_fields=["all"], confidence=0.0),
                confidence=0.0,
            )
        if not text.strip():
            return ExtractedAttachment(
                kind=AttachmentKind.DOCUMENT,
                extracted_text="",
                confidence=0.3,
            )
        return await self._analyze_extracted_text(text)

    async def _extract_xlsx(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        try:
            raw_bytes = base64.b64decode(attachment.content_base64, validate=True)
            text = await asyncio.to_thread(extract_xlsx_text_sync, raw_bytes)
        except Exception as exc:
            logger.warning("XLSX extraction failed: %s", exc)
            return ExtractedAttachment(
                kind=AttachmentKind.UNKNOWN,
                receipt=ReceiptData(unreadable_fields=["all"], confidence=0.0),
                confidence=0.0,
            )
        if not text.strip():
            return ExtractedAttachment(
                kind=AttachmentKind.DOCUMENT,
                extracted_text="",
                confidence=0.3,
            )
        return await self._analyze_extracted_text(text)

    async def _extract_plain_text(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        try:
            raw_bytes = base64.b64decode(attachment.content_base64, validate=True)
        except Exception:
            return ExtractedAttachment(kind=AttachmentKind.UNKNOWN, confidence=0.0)
        text = _decode_bytes_text(raw_bytes).strip()
        return await self._analyze_extracted_text(text)

    async def _analyze_extracted_text(self, text: str) -> ExtractedAttachment:
        entities = _extract_entities_from_text(text)
        receipt = _infer_receipt_from_text(text, entities)
        error_code = entities.get("error_code")

        llm_client = self._get_llm_client()
        if llm_client is not None and len(text.strip()) >= 20:
            llm_res = await self._refine_with_text_llm(llm_client, text[:4000])
            if llm_res is not None:
                if llm_res.receipt is not None and receipt is not None:
                    # Merge LLM structured fields with regex-detected ones
                    merged = receipt.model_copy(
                        update={
                            "amount_rub": (
                                llm_res.receipt.amount_rub
                                if llm_res.receipt.amount_rub is not None
                                else receipt.amount_rub
                            ),
                            "payment_date": llm_res.receipt.payment_date or receipt.payment_date,
                            "payment_time": llm_res.receipt.payment_time or receipt.payment_time,
                            "recipient_name": (
                                llm_res.receipt.recipient_name or receipt.recipient_name
                            ),
                            "recipient_msisdn": (
                                llm_res.receipt.recipient_msisdn or receipt.recipient_msisdn
                            ),
                            "transaction_id": (
                                llm_res.receipt.transaction_id or receipt.transaction_id
                            ),
                        }
                    )
                    receipt = merged
                elif llm_res.receipt is not None:
                    receipt = llm_res.receipt
                if llm_res.error_code and not error_code:
                    error_code = llm_res.error_code

        kind = AttachmentKind.PAYMENT_RECEIPT if receipt is not None else AttachmentKind.DOCUMENT
        return ExtractedAttachment(
            kind=kind,
            receipt=receipt,
            extracted_text=text[:2000],
            error_code=error_code,
            error_summary=f"Код ошибки: {error_code}" if error_code else None,
            detected_entities=entities,
            confidence=receipt.confidence if receipt is not None else 0.9,
        )

    async def _refine_with_text_llm(
        self,
        client: AsyncOpenAI,
        text: str,
    ) -> _TextExtractionLLMResult | None:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": _TEXT_RECEIPT_PROMPT},
            {"role": "user", "content": text},
        ]
        try:
            comp = await client.beta.chat.completions.parse(
                model=self._settings.llm_model,
                messages=messages,
                response_format=_TextExtractionLLMResult,
                temperature=0.0,
                timeout=self._settings.llm_timeout_sec,
            )
            parsed = comp.choices[0].message.parsed
            if isinstance(parsed, _TextExtractionLLMResult):
                return parsed
        except Exception:
            pass
        try:
            raw_comp = await client.chat.completions.create(
                model=self._settings.llm_model,
                messages=messages,
                response_format=ResponseFormatJSONObject(type="json_object"),
                temperature=0.0,
                timeout=self._settings.llm_timeout_sec,
            )
            raw = strip_markdown_json_fence(raw_comp.choices[0].message.content or "")
            return _TextExtractionLLMResult.model_validate_json(raw)
        except Exception as exc:
            logger.debug("Text LLM extraction fallback ignored: %s", exc)
            return None


def create_document_extractor_adapter(settings: Settings) -> UniversalDocumentExtractor:
    """Instantiate UniversalDocumentExtractor from application settings."""
    return UniversalDocumentExtractor(settings)
