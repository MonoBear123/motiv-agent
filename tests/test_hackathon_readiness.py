"""Comprehensive readiness tests covering P0 fixes, multi-format docs, diagnostics, and actions."""

from __future__ import annotations

import base64
import io
import json
import sqlite3
import zipfile
import zlib
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from motiv_agent.adapters.document_extractor import UniversalDocumentExtractor
from motiv_agent.adapters.llm_router import LlmRouterAdapter
from motiv_agent.adapters.mock_api import DEFAULT_SUBSCRIBER_MSISDN, MockBillingAdapter
from motiv_agent.adapters.receipt_parser import VisionReceiptParserAdapter
from motiv_agent.adapters.response_generator import (
    LlmResponseGeneratorAdapter,
    TemplateResponseGeneratorAdapter,
)
from motiv_agent.api.app import create_app
from motiv_agent.bootstrap import open_runtime
from motiv_agent.cli import main as cli_main
from motiv_agent.config import Settings
from motiv_agent.domain.date_parsing import parse_russian_date
from motiv_agent.domain.schemas import (
    ActionStatus,
    AttachmentKind,
    CatalogRecord,
    ChunkMetadata,
    DialogPhase,
    GroundingResult,
    GroundingStatus,
    NetworkIncident,
    OperationType,
    PaymentMatchStatus,
    PaymentRecord,
    PolicyDecision,
    ReceiptAttachment,
    RetrievedChunk,
)


def _make_minimal_pdf_bytes(text_lines: list[str], *, compress: bool = True) -> bytes:
    """Build a valid single-page PDF with ASCII/UTF-16BE text stream in pure Python."""
    stream_parts = ["BT", "/F1 12 Tf", "50 750 Td"]
    for idx, line in enumerate(text_lines):
        if idx > 0:
            stream_parts.append("0 -16 Td")
        hex_payload = (b"\xfe\xff" + line.encode("utf-16-be")).hex().upper()
        stream_parts.append(f"<{hex_payload}> Tj")
    stream_parts.append("ET")
    raw_stream = "\n".join(stream_parts).encode("ascii")
    if compress:
        stream_data = zlib.compress(raw_stream)
        stream_dict = f"<< /Length {len(stream_data)} /Filter /FlateDecode >>"
    else:
        stream_data = raw_stream
        stream_dict = f"<< /Length {len(stream_data)} >>"

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R "
            b"/MediaBox [0 0 595 842] /Contents 4 0 R >>\nendobj\n"
        ),
        (
            b"4 0 obj\n"
            + stream_dict.encode("ascii")
            + b"\nstream\n"
            + stream_data
            + b"\nendstream\nendobj\n"
        ),
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    )
    buf.extend(trailer.encode("ascii"))
    return bytes(buf)


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    """Build a minimal valid .docx ZIP archive in pure Python."""
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        zf.writestr("word/document.xml", doc_xml)
    return out.getvalue()


def _make_xlsx_bytes(rows: list[list[str]]) -> bytes:
    """Build a minimal valid .xlsx ZIP archive in pure Python."""
    shared: list[str] = []
    sheet_rows: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        cells: list[str] = []
        for c_idx, val in enumerate(row):
            col_letter = chr(ord("A") + c_idx)
            s_idx = len(shared)
            shared.append(val)
            cells.append(f'<c r="{col_letter}{r_idx}" t="s"><v>{s_idx}</v></c>')
        sheet_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        + "".join(f"<si><t>{s}</t></si>" for s in shared)
        + "</sst>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(sheet_rows)}</sheetData></worksheet>"
    )
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return out.getvalue()


def _assert_absent_in_sqlite(db_path: Path, secret: str) -> None:
    secret_bytes = secret.encode("utf-8")
    with sqlite3.connect(db_path) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        for tbl in tables:
            for row in conn.execute(f'SELECT * FROM "{tbl}"').fetchall():
                for col in row:
                    if isinstance(col, bytes):
                        assert secret_bytes not in col, f"Found secret bytes in {tbl}"
                    elif col is not None:
                        assert secret not in str(col), f"Found secret text in {tbl}"


# ---------------------------------------------------------------------------
# 1. Bug fixes
# ---------------------------------------------------------------------------


async def test_bugfix_llm_router_json_fallback_markdown_fences() -> None:
    """LlmRouterAdapter strips ```json ... ``` fences on JSON fallback and parses RouterOutput."""
    settings = Settings(
        llm_base_url="https://api.example.test/v1",
        llm_api_key="sk-test",
        router_mode="llm",
        embedding_provider="disabled",
    )

    fenced_json = (
        "```json\n"
        '{"intent":"current_tariff","requested_operation":"CHECK_CURRENT_TARIFF",'
        '"slots":{"short_reply_intent":null},"confidence":0.94,"missing_slots":[]}\n'
        "```"
    )

    class FakeCompletions:
        async def parse(self, **kwargs: Any) -> Any:
            del kwargs
            raise RuntimeError("beta.parse unsupported on DeepSeek endpoint")

        async def create(self, **kwargs: Any) -> Any:
            del kwargs
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=fenced_json))]
            )

    fake_client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
        chat=SimpleNamespace(completions=FakeCompletions()),
    )
    adapter = LlmRouterAdapter(settings, client=fake_client)  # type: ignore[arg-type]
    out = await adapter.route(
        message="Какой у меня тариф?",
        dialog_phase=DialogPhase.IDLE,
        pending_question=None,
        known_slots={},
        recent_messages=[],
    )
    assert out.requested_operation == OperationType.CHECK_CURRENT_TARIFF
    assert out.slots.short_reply_intent == "NONE"
    assert out.confidence == pytest.approx(0.94)


async def test_bugfix_geo_context_home_region_does_not_clobber_roaming(tmp_path: Path) -> None:
    """Passing home_region on later turns preserves existing geo_context.roaming_country."""
    db_path = tmp_path / "geo_preserve.db"
    async with open_runtime(db_path, settings=Settings.for_test(db_path=db_path)) as rt:
        tid = "thr-geo-merge"
        r1 = await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько стоит интернет в Турции?",
            home_region="Свердловская область",
        )
        assert "390" in r1.reply

        # Turn 2 passes home_region again without mentioning roaming_country
        await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Какой у меня баланс?",
            home_region="Свердловская область",
        )
        state = await rt.chat_service.get_state(tid)
        assert state["geo_context"].home_region == "Свердловская область"
        assert state["geo_context"].roaming_country == "Турция"


async def test_bugfix_current_tariff_packages_and_threads_api(tmp_path: Path) -> None:
    """CHECK_CURRENT_TARIFF, CHECK_PACKAGES, and GET /api/v1/threads/{id} work with owner auth."""
    db_path = tmp_path / "threads_api.db"
    app = create_app(db_path=db_path, settings=Settings.for_test(db_path=db_path))
    owner_hdrs = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}
    other_hdrs = {"X-Authenticated-MSISDN": "+79990002233"}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_tariff = await client.post(
                "/api/v1/chat",
                headers=owner_hdrs,
                json={"thread_id": "thr-read-new", "message": "Какой у меня тариф?"},
            )
            assert r_tariff.status_code == 200
            assert "Тариф Свой" in r_tariff.json()["reply"]

            r_pkg = await client.post(
                "/api/v1/chat",
                headers=owner_hdrs,
                json={"thread_id": "thr-read-new", "message": "Сколько осталось гигабайт?"},
            )
            assert r_pkg.status_code == 200
            assert "12.5" in r_pkg.json()["reply"]
            assert "30.0" in r_pkg.json()["reply"]

            r_hist = await client.get("/api/v1/threads/thr-read-new", headers=owner_hdrs)
            assert r_hist.status_code == 200
            body = r_hist.json()
            assert body["thread_id"] == "thr-read-new"
            assert body["message_count"] == 4
            assert len(body["messages"]) == 4
            assert body["messages"][0]["role"] == "user"
            assert body["messages"][0]["content"] == "Какой у меня тариф?"
            # MSISDN in stored messages is masked on output
            assert DEFAULT_SUBSCRIBER_MSISDN not in json.dumps(body["messages"], ensure_ascii=False)

            r_forbidden = await client.get("/api/v1/threads/thr-read-new", headers=other_hdrs)
            assert r_forbidden.status_code == 403


# ---------------------------------------------------------------------------
# 2. Multi-format data extraction & KB ingest
# ---------------------------------------------------------------------------


async def test_multiformat_pdf_receipt_reconciles_without_image_url_or_raw_bytes(
    tmp_path: Path,
) -> None:
    """PDF receipt extracts cleanly without image_url, matches billing, leaves 0 raw bytes in DB."""
    pdf_bytes = _make_minimal_pdf_bytes(
        [
            "Чек оплаты связи Мотив",
            "Получатель: Мотив",
            "Сумма: 500.00 руб",
            "Дата: 01.12.2026 14:30",
            "Номер операции: TXN-500-B",
        ]
    )
    pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")

    # VisionReceiptParserAdapter with application/pdf must NOT call image_url
    called_urls: list[str] = []

    class SpyCompletions:
        async def parse(self, **kwargs: Any) -> Any:
            called_urls.append(str(kwargs))
            raise AssertionError("Vision image_url must not be called for text PDF!")

        async def create(self, **kwargs: Any) -> Any:
            called_urls.append(str(kwargs))
            raise AssertionError("Vision create must not be called for text PDF!")

    spy_client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=SpyCompletions())),
        chat=SimpleNamespace(completions=SpyCompletions()),
    )
    vision_cfg = Settings(
        app_mode="test",
        router_mode="stub",
        embedding_provider="disabled",
        vision_provider="openai_compat",
        vision_base_url="https://vision.example.test/v1",
    )
    vision_parser = VisionReceiptParserAdapter(vision_cfg, client=spy_client)  # type: ignore[arg-type]
    parsed_pdf = await vision_parser.parse(
        ReceiptAttachment(
            attachment_id="pdf-vision-guard",
            filename="receipt.pdf",
            mime_type="application/pdf",
            content_base64=pdf_b64,
        )
    )
    assert called_urls == []
    assert parsed_pdf.amount_rub == pytest.approx(500.0)
    assert parsed_pdf.payment_date == "2026-12-01"
    assert parsed_pdf.transaction_id == "TXN-500-B"

    # End-to-end reconciliation + zero raw PDF bytes in SQLite
    db_path = tmp_path / "pdf_e2e.db"
    billing = MockBillingAdapter()
    billing.set_payments(
        DEFAULT_SUBSCRIBER_MSISDN,
        [
            PaymentRecord(
                payment_id="pay_pdf_1",
                msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                amount_rub=500.0,
                paid_at=datetime(2026, 12, 1, 14, 30, tzinfo=UTC),
                status="CREDITED",
                transaction_id="TXN-500-B",
            )
        ],
    )
    async with open_runtime(
        db_path, settings=Settings.for_test(db_path=db_path), billing=billing
    ) as rt:
        res = await rt.chat_service.invoke_turn(
            thread_id="thr-pdf-rcpt",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Приложил банковский чек в PDF",
            attachment=ReceiptAttachment(
                attachment_id="rcpt-pdf-1",
                filename="sber_check.pdf",
                mime_type="application/pdf",
                content_base64=pdf_b64,
            ),
        )
        assert res.reconciliation_result is not None
        assert res.reconciliation_result.status == PaymentMatchStatus.MATCHED
        assert res.reconciliation_result.matched_payment_id == "pay_pdf_1"

    _assert_absent_in_sqlite(db_path, pdf_b64)


async def test_multiformat_screenshot_routes_to_diagnostics_and_fills_slots(tmp_path: Path) -> None:
    """NETWORK_SCREENSHOT / ERROR_SCREENSHOT routes to diagnostics and populates DiagnosticSlots."""
    db_path = tmp_path / "screenshot_diag.db"
    async with open_runtime(db_path, settings=Settings.for_test(db_path=db_path)) as rt:
        payload_airplane = json.dumps(
            {
                "kind": AttachmentKind.NETWORK_SCREENSHOT.value,
                "network_indicator": "AIRPLANE",
                "error_summary": "Включён режим полёта",
                "extracted_text": "Авиарежим включён",
                "confidence": 0.96,
            }
        )
        res_air = await rt.chat_service.invoke_turn(
            thread_id="thr-scr-air",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Вот скриншот телефона",
            attachment=ReceiptAttachment(
                attachment_id="network_airplane_1",
                filename="screen.png",
                mime_type="image/png",
                content_base64=base64.b64encode(payload_airplane.encode("utf-8")).decode("ascii"),
            ),
        )
        assert res_air.policy_decision == PolicyDecision.DIAGNOSE
        assert "авиарежим" in res_air.reply.lower()
        st_air = await rt.chat_service.get_state("thr-scr-air")
        assert st_air["diagnostic_slots"].network_mode == "AIRPLANE"

        # ERROR_SCREENSHOT starts diagnostics with screenshot_summary stored
        res_err = await rt.chat_service.invoke_turn(
            thread_id="thr-scr-err",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Вылезла ошибка на экране",
            attachment=ReceiptAttachment(
                attachment_id="error_403_app",
                filename="err.jpg",
                mime_type="image/jpeg",
                content_base64=base64.b64encode(b"fake-img").decode("ascii"),
            ),
        )
        assert res_err.policy_decision == PolicyDecision.DIAGNOSE
        assert res_err.dialog_phase == DialogPhase.DIAGNOSING
        st_err = await rt.chat_service.get_state("thr-scr-err")
        assert st_err["diagnostic_slots"].screenshot_summary is not None
        assert "403" in st_err["diagnostic_slots"].screenshot_summary


async def test_multiformat_csv_docx_xlsx_and_cli_ingest_kb(tmp_path: Path) -> None:
    """CSV/DOCX/XLSX parse via UniversalDocumentExtractor and CLI ingest-kb produces chunks."""
    extractor = UniversalDocumentExtractor(Settings.for_test())

    csv_text = "Дата;Сумма;Получатель;ID операции\n01.12.2026;500 руб;Мотив;TXN-CSV-1\n"
    csv_att = ReceiptAttachment(
        attachment_id="csv-1",
        filename="statement.csv",
        mime_type="text/csv",
        content_base64=base64.b64encode(csv_text.encode("utf-8")).decode("ascii"),
    )
    csv_out = await extractor.extract(csv_att)
    assert csv_out.kind == AttachmentKind.PAYMENT_RECEIPT
    assert csv_out.receipt is not None
    assert csv_out.receipt.amount_rub == pytest.approx(500.0)
    assert csv_out.receipt.transaction_id == "TXN-CSV-1"

    docx_bytes = _make_docx_bytes(
        ["Выписка абонента Мотив", "Списание 308 руб по тарифу Свой, код ошибки ERR-77"]
    )
    docx_out = await extractor.extract(
        ReceiptAttachment(
            attachment_id="docx-1",
            filename="info.docx",
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            content_base64=base64.b64encode(docx_bytes).decode("ascii"),
        )
    )
    assert docx_out.kind == AttachmentKind.DOCUMENT
    assert "Списание 308 руб" in docx_out.extracted_text
    assert docx_out.error_code == "ERR-77"

    xlsx_bytes = _make_xlsx_bytes([["Услуга", "Сумма"], ["Тариф Свой", "450 руб"]])
    xlsx_out = await extractor.extract(
        ReceiptAttachment(
            attachment_id="xlsx-1",
            filename="table.xlsx",
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            content_base64=base64.b64encode(xlsx_bytes).decode("ascii"),
        )
    )
    assert xlsx_out.kind == AttachmentKind.DOCUMENT
    assert "Тариф Свой" in xlsx_out.extracted_text

    # CLI ingest-kb on Markdown/DOCX -> valid JSON chunks
    md_src = tmp_path / "faq_guide.md"
    md_src.write_text(
        "# Настройка VoLTE\nВключите VoLTE в настройках SIM.\n\n"
        "## Настройка Wi-Fi Calling\nАктивируйте звонки по Wi-Fi в меню сети.\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "ingested.json"
    exit_code = cli_main(
        [
            "ingest-kb",
            "--input",
            str(md_src),
            "--output",
            str(out_json),
            "--category",
            "instructions",
            "--effective-from",
            "2026-12-01",
        ]
    )
    assert exit_code == 0
    raw_chunks = json.loads(out_json.read_text(encoding="utf-8"))
    chunks = [RetrievedChunk.model_validate(c) for c in raw_chunks]
    assert len(chunks) == 2
    assert chunks[0].title == "Настройка VoLTE"
    assert chunks[0].metadata.category == "instructions"
    assert chunks[0].metadata.effective_from == "2026-12-01"


def test_russian_and_relative_dates_normalization() -> None:
    """Relative ('сегодня', 'вчера') and Russian dates ('01.12.2026', '1 декабря 2026') parse."""
    ref = date(2026, 12, 3)
    assert parse_russian_date("оплатил сегодня 500 руб", reference_date=ref) == "2026-12-03"
    assert parse_russian_date("вчера 500 руб", reference_date=ref) == "2026-12-02"
    assert parse_russian_date("позавчера", reference_date=ref) == "2026-12-01"
    assert parse_russian_date("чек от 01.12.2026", reference_date=ref) == "2026-12-01"
    assert parse_russian_date("платёж 1 декабря 2026 г.", reference_date=ref) == "2026-12-01"
    assert parse_russian_date("3 дек", reference_date=ref) == "2026-12-03"


# ---------------------------------------------------------------------------
# 3. Grounded LLM generation & SMALL_TALK
# ---------------------------------------------------------------------------


async def test_grounded_llm_response_generator_postchecks_and_no_call_on_no_data(
    tmp_path: Path,
) -> None:
    """LlmResponseGeneratorAdapter enforces price & footnote post-checks; skipped on NO_DATA."""
    cfg = Settings(
        app_mode="test",
        router_mode="llm",
        llm_base_url="https://api.example.test/v1",
        llm_api_key="sk-test",
        embedding_provider="disabled",
    )
    rec = CatalogRecord(
        record_id="tariff_svoy_ekb",
        entity_type="tariff",
        name="Свой",
        region="Свердловская область",
        price_rub=450.0,
        billing_period="30 дней",
        effective_date="2025-01-01",
        is_active=True,
        footnotes=["Раздача до 5 ГБ включена."],
    )
    chunk1 = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        title="Тариф Свой",
        text="Включает 30 ГБ и 600 минут.",
        score=0.95,
        metadata=ChunkMetadata(category="tariffs", effective_from="2025-01-01"),
    )
    chunk2 = RetrievedChunk(
        chunk_id="c2",
        doc_id="d1",
        title="Мессенджеры",
        text="Безлимит на мессенджеры.",
        score=0.82,
        metadata=ChunkMetadata(category="tariffs", effective_from="2025-01-01"),
    )
    grounding = GroundingResult(
        status=GroundingStatus.GROUNDED,
        catalog_records=[rec],
        chunks=[chunk1, chunk2],
        footnotes=["Раздача до 5 ГБ включена."],
        summary_text="Тариф «Свой» (Свердловская область): 450 ₽ за 30 дней.",
    )

    # 1. Valid reply missing footnote -> post-check appends footnote
    class FootnoteOmittedCompletions:
        async def create(self, **kwargs: Any) -> Any:
            del kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Тариф «Свой» в Свердловской области стоит 450 руб. за 30 дней."
                        )
                    )
                ]
            )

    gen1 = LlmResponseGeneratorAdapter(
        cfg,
        client=SimpleNamespace(chat=SimpleNamespace(completions=FootnoteOmittedCompletions())),  # type: ignore[arg-type]
    )
    out1 = await gen1.generate_grounded_reply(
        query="Сколько стоит тариф Свой?",
        operation=OperationType.CHECK_TARIFF_PRICE,
        grounding=grounding,
        recent_messages=[],
    )
    assert "450" in out1
    assert "Примечание: Раздача до 5 ГБ включена." in out1

    # 2. Reply drops catalog price 450 -> falls back to summary_text
    class WrongPriceCompletions:
        async def create(self, **kwargs: Any) -> Any:
            del kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Тариф «Свой» стоит 999 рублей.")
                    )
                ]
            )

    gen2 = LlmResponseGeneratorAdapter(
        cfg,
        client=SimpleNamespace(chat=SimpleNamespace(completions=WrongPriceCompletions())),  # type: ignore[arg-type]
    )
    out2 = await gen2.generate_grounded_reply(
        query="Сколько стоит тариф Свой?",
        operation=OperationType.CHECK_TARIFF_PRICE,
        grounding=grounding,
        recent_messages=[],
    )
    assert out2 == grounding.summary_text

    # 3. LLM error -> falls back to summary_text
    class ErrorCompletions:
        async def create(self, **kwargs: Any) -> Any:
            del kwargs
            raise TimeoutError("LLM timeout")

    gen3 = LlmResponseGeneratorAdapter(
        cfg,
        client=SimpleNamespace(chat=SimpleNamespace(completions=ErrorCompletions())),  # type: ignore[arg-type]
    )
    out3 = await gen3.generate_grounded_reply(
        query="Сколько стоит тариф Свой?",
        operation=OperationType.CHECK_TARIFF_PRICE,
        grounding=grounding,
        recent_messages=[],
    )
    assert out3 == grounding.summary_text

    # 4. TemplateResponseGeneratorAdapter appends second complementary chunk when score >= 0.8*top
    tmpl_out = await TemplateResponseGeneratorAdapter().generate_grounded_reply(
        query="Тариф Свой",
        operation=OperationType.CHECK_TARIFF_PRICE,
        grounding=grounding,
        recent_messages=[],
    )
    assert "Безлимит на мессенджеры." in tmpl_out

    # 5. Spy generator is NEVER called when grounding == NO_GROUNDED_DATA
    class SpyGenerator:
        def __init__(self) -> None:
            self.call_count = 0

        async def generate_grounded_reply(self, **kwargs: Any) -> str:
            del kwargs
            self.call_count += 1
            return "unused"

    spy_gen = SpyGenerator()
    db_path = tmp_path / "no_gen_call.db"
    async with open_runtime(
        db_path,
        settings=Settings.for_test(db_path=db_path),
        response_generator=spy_gen,
    ) as rt:
        r_unknown = await rt.chat_service.invoke_turn(
            thread_id="thr-no-gen",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько стоит тариф Несуществующий-777?",
        )
        assert r_unknown.grounding_result is not None
        assert r_unknown.grounding_result.status == GroundingStatus.NO_GROUNDED_DATA
        assert spy_gen.call_count == 0


async def test_small_talk_skips_billing_and_handoff(tmp_path: Path) -> None:
    """SMALL_TALK ('Привет!') responds naturally without calling billing or confirm_handoff."""
    class SpyBilling(MockBillingAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.profile_calls = 0

        async def get_subscriber_profile(self, msisdn: str) -> Any:
            self.profile_calls += 1
            return await super().get_subscriber_profile(msisdn)

    spy_billing = SpyBilling()
    db_path = tmp_path / "small_talk.db"
    async with open_runtime(
        db_path,
        settings=Settings.for_test(db_path=db_path),
        billing=spy_billing,
    ) as rt:
        res = await rt.chat_service.invoke_turn(
            thread_id="thr-hi",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Привет!",
        )
        assert res.policy_decision == PolicyDecision.READ
        assert res.pending_question is None
        assert "здравствуйте" in res.reply.lower()
        assert spy_billing.profile_calls == 0


# ---------------------------------------------------------------------------
# 4. Multi-scenario diagnostics
# ---------------------------------------------------------------------------


async def test_diagnostics_blocked_debt_throttled_subscriptions_and_incident(
    tmp_path: Path,
) -> None:
    """Verify diagnostics for BLOCKED_DEBT, gb_left=0, paid subscription, and network incident."""
    db_path = tmp_path / "diag_multi.db"
    billing = MockBillingAdapter(default_otp="4829")

    async with open_runtime(
        db_path, settings=Settings.for_test(db_path=db_path), billing=billing
    ) as rt:
        # 1. +79990002233 (BLOCKED_DEBT, -45 RUB) -> exact block reason, NEVER "SIM активна"
        r_debt = await rt.chat_service.invoke_turn(
            thread_id="thr-diag-debt",
            authenticated_msisdn="+79990002233",
            text="Не работает интернет",
        )
        assert "sim активна" not in r_debt.reply.lower()
        assert "-45.00" in r_debt.reply
        assert "BLOCKED_DEBT" in r_debt.reply
        assert r_debt.pending_question == "offer_promised_payment"

        # 2. +79990003344 (gb_left=0, speed_throttled=True) -> package exhaustion + offer
        r_throt = await rt.chat_service.invoke_turn(
            thread_id="thr-diag-throt",
            authenticated_msisdn="+79990003344",
            text="Не работает интернет",
        )
        assert "исчерпан" in r_throt.reply.lower()
        assert "5 гб" in r_throt.reply.lower()
        st_throt = await rt.chat_service.get_state("thr-diag-throt")
        assert st_throt["diagnostic_slots"].speed_throttled is True
        assert st_throt["diagnostic_slots"].gb_left == 0.0

        # 3. +79990004455 (paid subscription) -> charges diagnostics -> deactivate + content block
        r_chg = await rt.chat_service.invoke_turn(
            thread_id="thr-diag-sub",
            authenticated_msisdn="+79990004455",
            text="Куда уходят деньги со счёта?",
        )
        assert "Гороскоп Про" in r_chg.reply
        assert "15.00" in r_chg.reply
        st_chg = await rt.chat_service.get_state("thr-diag-sub")
        assert st_chg["diagnostic_slots"].active_subscriptions_count == 1

        # Disable subscription via DEACTIVATE_OPTION (PROPOSED -> AWAITING_SMS -> COMPLETED)
        r_deact_p = await rt.chat_service.invoke_turn(
            thread_id="thr-diag-sub",
            authenticated_msisdn="+79990004455",
            text="Отключи подписку Гороскоп Про",
        )
        assert r_deact_p.action_status == ActionStatus.PROPOSED
        assert r_deact_p.pending_action is not None
        assert r_deact_p.pending_action.action_type == "DEACTIVATE_OPTION"

        r_deact_y = await rt.chat_service.invoke_turn(
            thread_id="thr-diag-sub",
            authenticated_msisdn="+79990004455",
            text="да",
        )
        assert r_deact_y.action_status == ActionStatus.AWAITING_SMS

        r_deact_ok = await rt.chat_service.invoke_turn(
            thread_id="thr-diag-sub",
            authenticated_msisdn="+79990004455",
            otp_code="4829",
        )
        assert r_deact_ok.action_status == ActionStatus.COMPLETED
        assert await billing.get_active_subscriptions("+79990004455") == []

        # Enable free content block (ENABLE_CONTENT_BLOCK)
        r_blk_p = await rt.chat_service.invoke_turn(
            thread_id="thr-diag-sub",
            authenticated_msisdn="+79990004455",
            text="Подключи запрет платного контента",
        )
        assert r_blk_p.action_status == ActionStatus.PROPOSED
        await rt.chat_service.invoke_turn(
            thread_id="thr-diag-sub",
            authenticated_msisdn="+79990004455",
            text="да",
        )
        r_blk_ok = await rt.chat_service.invoke_turn(
            thread_id="thr-diag-sub",
            authenticated_msisdn="+79990004455",
            otp_code="4829",
        )
        assert r_blk_ok.action_status == ActionStatus.COMPLETED
        prof_sub = await billing.get_subscriber_profile("+79990004455")
        assert "opt_content_block" in prof_sub.active_options

        # 4. Network incident recognized at step 1 with ETA
        billing.set_network_incidents(
            "Свердловская область",
            [
                NetworkIncident(
                    incident_id="INC-2026-9",
                    region="Свердловская область",
                    affected_services=["internet"],
                    description="Плановые работы на базовой станции в Екатеринбурге",
                    eta="до 19:00",
                )
            ],
        )
        r_inc = await rt.chat_service.invoke_turn(
            thread_id="thr-diag-inc",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Не работает интернет",
        )
        assert "авария" in r_inc.reply.lower()
        assert "до 19:00" in r_inc.reply
        st_inc = await rt.chat_service.get_state("thr-diag-inc")
        assert st_inc["diagnostic_slots"].has_active_incident is True


# ---------------------------------------------------------------------------
# 5. Catalog-linked actions, promised payment, idempotency, and /demo UI
# ---------------------------------------------------------------------------


async def test_catalog_created_option_and_promised_payment_lifecycle(tmp_path: Path) -> None:
    """POST /admin/api/catalog option activates via OTP; promised payment survives timeout."""
    db_path = tmp_path / "catalog_action.db"
    otp_secret = "OTP_CATALOG_8841"
    billing = MockBillingAdapter(simulate_lost_response=False, default_otp=otp_secret)
    cfg = Settings.for_test(
        db_path=db_path,
        admin_panel_enabled=True,
        admin_api_token="adm-tok-secret",
        demo_ui_enabled=True,
    )
    app = create_app(db_path=db_path, settings=cfg, billing=billing)
    adm_hdrs = {"X-Admin-Token": "adm-tok-secret"}
    sub_hdrs = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Admin creates a brand-new option in catalog
            created = await client.post(
                "/admin/api/catalog",
                headers=adm_hdrs,
                json={
                    "record_id": "opt_night_unlim",
                    "entity_type": "option",
                    "name": "Ночной безлимит",
                    "price_rub": 75.0,
                    "billing_period": "30 дней",
                    "effective_date": "2026-01-01",
                    "is_active": True,
                    "footnotes": ["Действует с 00:00 до 07:00."],
                },
            )
            assert created.status_code == 201

            # 2. Subscriber proposes & activates "Ночной безлимит" via OTP
            p1 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={
                    "thread_id": "thr-cat-opt",
                    "message": "Подключи опцию «Ночной безлимит»",
                },
            )
            assert p1.status_code == 200
            assert p1.json()["pending_action_status"] == ActionStatus.PROPOSED.value
            assert "75" in p1.json()["reply"]

            p2 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-cat-opt", "message": "да"},
            )
            assert p2.json()["pending_action_status"] == ActionStatus.AWAITING_SMS.value

            p3 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-cat-opt", "otp_code": otp_secret},
            )
            assert p3.status_code == 200
            assert p3.json()["pending_action_status"] == ActionStatus.COMPLETED.value
            assert "75" in p3.json()["reply"]
            prof = await billing.get_subscriber_profile(DEFAULT_SUBSCRIBER_MSISDN)
            assert "opt_night_unlim" in prof.active_options
            assert prof.balance_rub == pytest.approx(425.0)

            # 3. Demo UI sanity check (enabled + multipart send + OTP field on enter_otp)
            demo_get = await client.get("/demo")
            assert demo_get.status_code == 200
            assert "Мотив" in demo_get.text
            demo_send = await client.post(
                "/demo/send",
                data={
                    "thread_id": "thr-demo-ui-1",
                    "msisdn": DEFAULT_SUBSCRIBER_MSISDN,
                    "message": "Привет!",
                },
            )
            assert demo_send.status_code == 200
            assert "Здравствуйте" in demo_send.text

            # 4. Catalog price drift between PROPOSED and OTP execution blocks debit
            drift_1 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={
                    "thread_id": "thr-cat-drift",
                    "message": "Подключи опцию «Ночной безлимит»",
                },
            )
            assert drift_1.json()["pending_action_status"] == ActionStatus.PROPOSED.value
            await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-cat-drift", "message": "да"},
            )
            patch_res = await client.patch(
                "/admin/api/catalog/opt_night_unlim",
                headers=adm_hdrs,
                json={"price_rub": 99.0},
            )
            assert patch_res.status_code == 200
            drift_otp = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-cat-drift", "otp_code": otp_secret},
            )
            assert drift_otp.json()["pending_action_status"] == ActionStatus.CANCELLED.value
            assert "изменилась" in drift_otp.json()["reply"].lower()

    _assert_absent_in_sqlite(db_path, otp_secret)

    # 4. ACTIVATE_PROMISED_PAYMENT full cycle with lost response timeout & EXECUTING cancel guard
    db_pp = tmp_path / "promised_timeout.db"
    billing_pp = MockBillingAdapter(simulate_lost_response=True, default_otp="5511")
    async with open_runtime(
        db_pp, settings=Settings.for_test(db_path=db_pp), billing=billing_pp
    ) as rt_pp:
        tid_pp = "thr-pp-debt"
        r1 = await rt_pp.chat_service.invoke_turn(
            thread_id=tid_pp,
            authenticated_msisdn="+79990002233",
            text="Подключи обещанный платёж",
        )
        assert r1.action_status == ActionStatus.PROPOSED
        assert r1.pending_action is not None
        assert r1.pending_action.action_type == "ACTIVATE_PROMISED_PAYMENT"

        r2 = await rt_pp.chat_service.invoke_turn(
            thread_id=tid_pp,
            authenticated_msisdn="+79990002233",
            text="да",
        )
        assert r2.action_status == ActionStatus.AWAITING_SMS

        r3 = await rt_pp.chat_service.invoke_turn(
            thread_id=tid_pp,
            authenticated_msisdn="+79990002233",
            otp_code="5511",
        )
        assert r3.action_status == ActionStatus.EXECUTING

        # Cancel in EXECUTING must NOT cancel locally; reconciles via get_operation_status
        r4 = await rt_pp.chat_service.invoke_turn(
            thread_id=tid_pp,
            authenticated_msisdn="+79990002233",
            text="отмена",
        )
        assert r4.action_status == ActionStatus.COMPLETED
        assert billing_pp.activation_count == 1
        assert billing_pp.charge_count == 1
        prof_pp = await billing_pp.get_subscriber_profile("+79990002233")
        assert prof_pp.sim_status == "ACTIVE"
        assert prof_pp.balance_rub == pytest.approx(225.0)  # -45 + 300 - 30


async def test_domain_purity_roaming_diagnostics_and_demo_disabled(tmp_path: Path) -> None:
    """Verify all domain/*.py & policy.py purity, roaming diagnostics, and /demo disabled=404."""
    import ast

    forbidden = (
        "sqlite3",
        "aiosqlite",
        "httpx",
        "fastapi",
        "openai",
        "langchain",
        "langgraph",
        "numpy",
        "qdrant_client",
        "pymupdf4llm",
        "fitz",
    )
    src_root = Path(__file__).resolve().parents[1] / "src" / "motiv_agent"
    core_files = [*sorted((src_root / "domain").glob("*.py")), src_root / "policy.py"]
    for file_path in core_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), f"{alias.name} in {file_path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), f"{node.module} in {file_path}"

    db_path = tmp_path / "roaming_diag.db"
    app = create_app(db_path=db_path, settings=Settings.for_test(db_path=db_path))
    sub_hdrs = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # /demo is disabled by default in Settings.for_test()
            demo_404 = await client.get("/demo")
            assert demo_404.status_code == 404

            # Roaming diagnostics: missing country -> clarify_roaming_country -> is_roaming_data_on
            r1 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-roam-diag", "message": "Не работает интернет в роуминге"},
            )
            assert r1.json()["dialog_phase"] == DialogPhase.DIAGNOSING.value
            assert r1.json()["pending_question"] == "clarify_roaming_country"

            r2 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-roam-diag", "message": "Турция"},
            )
            assert r2.json()["dialog_phase"] == DialogPhase.DIAGNOSING.value
            assert r2.json()["pending_question"] == "is_roaming_data_on"

            r3 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-roam-diag", "message": "нет"},
            )
            assert r3.json()["dialog_phase"] == DialogPhase.INFO_PROVIDED.value
            assert "роуминг данных" in r3.json()["reply"].lower()

