"""Stage 3 tests: receipt pipeline (m008), AMBIGUOUS handling, and 3+1 FastAPI E2E demos."""

from __future__ import annotations

import base64
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from motiv_agent.adapters.mock_api import (
    DEFAULT_SUBSCRIBER_MSISDN,
    MockBillingAdapter,
    MockTicketAdapter,
)
from motiv_agent.adapters.receipt_parser import VisionReceiptParserAdapter
from motiv_agent.api.app import create_app
from motiv_agent.bootstrap import open_runtime
from motiv_agent.config import Settings
from motiv_agent.domain.schemas import (
    ActionStatus,
    DialogPhase,
    PaymentMatchStatus,
    PaymentRecord,
    ReceiptAttachment,
)


def _make_duplicate_payments(msisdn: str) -> list[PaymentRecord]:
    return [
        PaymentRecord(
            payment_id="pay_dup_1",
            msisdn=msisdn,
            amount_rub=500.0,
            paid_at=datetime(2026, 12, 1, 10, 15, tzinfo=UTC),
            status="CREDITED",
            transaction_id="TXN-500-A",
        ),
        PaymentRecord(
            payment_id="pay_dup_2",
            msisdn=msisdn,
            amount_rub=500.0,
            paid_at=datetime(2026, 12, 1, 14, 30, tzinfo=UTC),
            status="CREDITED",
            transaction_id="TXN-500-B",
        ),
    ]


def test_vision_config_validation_and_adapter_fallback() -> None:
    """vision_provider='openai_compat' without vision_base_url fails without fallback."""
    with pytest.raises(ValidationError):
        Settings(
            app_mode="test",
            router_mode="stub",
            embedding_provider="disabled",
            llm_base_url="https://api.deepseek.com/v1",
            llm_api_key="sk-test",
            vision_provider="openai_compat",
            vision_base_url=None,
        )


async def test_vision_adapter_timeout_falls_back_safely() -> None:
    """VisionReceiptParserAdapter returns unreadable_fields=['all'] on API errors."""
    cfg = Settings(
        app_mode="test",
        router_mode="stub",
        embedding_provider="disabled",
        vision_provider="openai_compat",
        vision_base_url="https://vision.example.test/v1",
    )

    class FailingCompletions:
        async def parse(self, **kwargs: Any) -> Any:
            del kwargs
            raise TimeoutError("Vision parse timed out")

        async def create(self, **kwargs: Any) -> Any:
            del kwargs
            raise TimeoutError("Vision create timed out")

    fake_client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions())),
        chat=SimpleNamespace(completions=FailingCompletions()),
    )
    parser = VisionReceiptParserAdapter(cfg, client=fake_client)  # type: ignore[arg-type]
    res = await parser.parse(
        ReceiptAttachment(
            attachment_id="v-fail",
            filename="receipt.jpg",
            mime_type="image/jpeg",
            content_base64=base64.b64encode(b"fake-img").decode("ascii"),
        )
    )
    assert res.unreadable_fields == ["all"]
    assert res.confidence == 0.0


async def test_m008_ambiguous_clarifies_transaction_id_then_matches(tmp_path: Path) -> None:
    """Duplicate 500 RUB payments trigger AMBIGUOUS -> ask transaction_id -> MATCHED."""
    db_path = tmp_path / "m008_ambiguous.db"
    mock_billing = MockBillingAdapter()
    mock_billing.set_payments(
        DEFAULT_SUBSCRIBER_MSISDN,
        _make_duplicate_payments(DEFAULT_SUBSCRIBER_MSISDN),
    )

    raw_b64 = base64.b64encode(b"SENSITIVE-RECEIPT-IMAGE-PAYLOAD-XYZ").decode("ascii")
    attachment = ReceiptAttachment(
        attachment_id="rcpt-ambiguous-1",
        filename="receipt.png",
        mime_type="image/png",
        content_base64=raw_b64,
    )

    async with open_runtime(
        db_path, settings=Settings.for_test(db_path=db_path), billing=mock_billing
    ) as runtime:
        tid = "thr-m008-ambig"
        r1 = await runtime.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="пополнила через терминал, чек есть, денег нет",
            attachment=attachment,
        )
        assert r1.dialog_phase == DialogPhase.CLARIFYING
        assert r1.pending_question == "clarify_receipt_transaction_id"
        assert r1.reconciliation_result is not None
        assert r1.reconciliation_result.status == PaymentMatchStatus.AMBIGUOUS
        assert r1.reconciliation_result.candidate_count == 2

        r2 = await runtime.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="TXN-500-B",
        )
        assert r2.dialog_phase == DialogPhase.INFO_PROVIDED
        assert r2.pending_question is None
        assert r2.reconciliation_result is not None
        assert r2.reconciliation_result.status == PaymentMatchStatus.MATCHED
        assert r2.reconciliation_result.matched_payment_id == "pay_dup_2"

        # State cleanliness: raw content_base64 must NEVER exist in AsyncSqliteSaver checkpoints
        state = await runtime.chat_service.get_state(tid)
        assert raw_b64 not in repr(state)

    with sqlite3.connect(db_path) as conn:
        blobs = conn.execute("SELECT checkpoint, metadata FROM checkpoints").fetchall()
        write_blobs = conn.execute("SELECT value FROM writes").fetchall()
        all_bytes = b"".join(
            (b or b"") for row in (*blobs, *write_blobs) for b in row if isinstance(b, bytes)
        )
        assert raw_b64.encode("ascii") not in all_bytes


async def test_m008_wrong_recipient_unreadable_and_not_found_handoff(tmp_path: Path) -> None:
    """Verify foreign MSISDN isolation, unreadable field clarification, and NOT_FOUND handoff."""
    db_path = tmp_path / "m008_edges.db"
    mock_billing = MockBillingAdapter()
    mock_tickets = MockTicketAdapter()
    mock_billing.set_payments(
        DEFAULT_SUBSCRIBER_MSISDN,
        _make_duplicate_payments(DEFAULT_SUBSCRIBER_MSISDN),
    )

    async with open_runtime(
        db_path,
        settings=Settings.for_test(db_path=db_path),
        billing=mock_billing,
        tickets=mock_tickets,
    ) as runtime:
        # 1. Foreign MSISDN in receipt -> WRONG_RECIPIENT without querying billing for that MSISDN
        r_wrong = await runtime.chat_service.invoke_turn(
            thread_id="thr-wrong-msisdn",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="чек на оплату",
            attachment=ReceiptAttachment(
                attachment_id="rcpt-wrong_msisdn-1",
                filename="other.jpg",
                mime_type="image/jpeg",
                content_base64=base64.b64encode(b"img1").decode("ascii"),
            ),
        )
        assert r_wrong.dialog_phase == DialogPhase.CLARIFYING
        assert r_wrong.pending_question == "confirm_handoff"
        assert r_wrong.reconciliation_result is not None
        assert r_wrong.reconciliation_result.status == PaymentMatchStatus.WRONG_RECIPIENT
        assert mock_billing.reconcile_call_count == 0
        assert "+79998887766" not in mock_billing.reconcile_queried_msisdns

        # 2. Unreadable amount/date -> clarify_receipt_fields -> follow-up resolves with billing
        r_blur = await runtime.chat_service.invoke_turn(
            thread_id="thr-unreadable",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="вот фото чека",
            attachment=ReceiptAttachment(
                attachment_id="rcpt-unreadable-1",
                filename="blur.jpg",
                mime_type="image/jpeg",
                content_base64=base64.b64encode(b"img2").decode("ascii"),
            ),
        )
        assert r_blur.dialog_phase == DialogPhase.CLARIFYING
        assert r_blur.pending_question == "clarify_receipt_fields"

        r_clarified = await runtime.chat_service.invoke_turn(
            thread_id="thr-unreadable",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="500 руб 2026-12-01",
        )
        assert r_clarified.pending_question == "clarify_receipt_transaction_id"
        assert r_clarified.reconciliation_result is not None
        assert r_clarified.reconciliation_result.status == PaymentMatchStatus.AMBIGUOUS

        # 3. NOT_FOUND receipt -> immediate HANDOFF with ReceiptData in HandoffPayload
        r_missing = await runtime.chat_service.invoke_turn(
            thread_id="thr-not-found",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="оплатила 777 руб, чек прикрепляю",
            attachment=ReceiptAttachment(
                attachment_id="rcpt-not_found-1",
                filename="missing.jpg",
                mime_type="image/jpeg",
                content_base64=base64.b64encode(b"img3").decode("ascii"),
            ),
        )
        assert r_missing.dialog_phase == DialogPhase.HANDOFF_DONE
        assert r_missing.ticket_id == "MOTIV-00001"
        assert r_missing.handoff_payload is not None
        assert r_missing.handoff_payload.handoff_reason == "PAYMENT_NOT_CREDITED"
        assert "receipt_data" in r_missing.handoff_payload.collected_facts
        assert mock_billing.reconcile_queried_msisdns == [
            DEFAULT_SUBSCRIBER_MSISDN,
            DEFAULT_SUBSCRIBER_MSISDN,
        ]

        # 4. Follow-up after AMBIGUOUS with unknown transaction_id -> escalates to HANDOFF
        await runtime.chat_service.invoke_turn(
            thread_id="thr-ambig-escalate",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="чек",
            attachment=ReceiptAttachment(
                attachment_id="rcpt-ambiguous-esc",
                filename="ambig.jpg",
                mime_type="image/jpeg",
                content_base64=base64.b64encode(b"img4").decode("ascii"),
            ),
        )
        r_esc = await runtime.chat_service.invoke_turn(
            thread_id="thr-ambig-escalate",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="TXN-UNKNOWN-999",
        )
        assert r_esc.dialog_phase == DialogPhase.HANDOFF_DONE
        assert r_esc.handoff_payload is not None
        assert r_esc.handoff_payload.handoff_reason == "PAYMENT_NOT_CREDITED"
        assert "receipt_data" in r_esc.handoff_payload.collected_facts


async def test_e2e_fastapi_3_plus_1_demo_scenarios(tmp_path: Path) -> None:
    """Run all 3+1 demo scenarios end-to-end through FastAPI /api/v1/chat + real lifespan."""
    db_path = tmp_path / "e2e_demos.db"
    otp_code = "4829"
    mock_billing = MockBillingAdapter(simulate_lost_response=True, default_otp=otp_code)
    mock_billing.set_payments(
        DEFAULT_SUBSCRIBER_MSISDN,
        _make_duplicate_payments(DEFAULT_SUBSCRIBER_MSISDN),
    )
    mock_tickets = MockTicketAdapter()
    headers = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    cfg = Settings.for_test(db_path=db_path)
    app1 = create_app(db_path=db_path, settings=cfg, billing=mock_billing, tickets=mock_tickets)
    async with app1.router.lifespan_context(app1):
        transport = httpx.ASGITransport(app=app1)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {
                "status": "ok",
                "graph_ready": True,
                "retriever_backend": "qdrant",
                "search_mode": "hybrid",
                "kb_collection": "motiv_kb_active",
                "kb_last_sync_at": None,
            }

            # Auth guard check: missing X-Authenticated-MSISDN header returns 401
            unauth = await client.post("/api/v1/chat", json={"thread_id": "t0", "message": "hi"})
            assert unauth.status_code == 401

            # Demo 1: Tariff price (region + footnote) + roaming clarification -> Turkey + footnote
            d1_tariff = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={
                    "thread_id": "demo-1",
                    "message": "Сколько стоит тариф Свой в Свердловской области?",
                },
            )
            assert d1_tariff.status_code == 200
            assert "450" in d1_tariff.json()["reply"]
            assert "раздача" in d1_tariff.json()["reply"].lower()

            d1_roaming_ask = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={
                    "thread_id": "demo-1",
                    "message": "Сколько стоит интернет в роуминге?",
                },
            )
            assert d1_roaming_ask.status_code == 200
            assert d1_roaming_ask.json()["dialog_phase"] == DialogPhase.CLARIFYING.value
            assert d1_roaming_ask.json()["pending_question"] == "clarify_roaming_country"

            d1_roaming_turkey = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "demo-1", "message": "Турция"},
            )
            assert d1_roaming_turkey.status_code == 200
            assert d1_roaming_turkey.json()["dialog_phase"] == DialogPhase.INFO_PROVIDED.value
            assert "390" in d1_roaming_turkey.json()["reply"]
            assert "продлевается автоматически" in d1_roaming_turkey.json()["reply"].lower()

            # Demo 2: m117 READ (no ticket) vs m007 HANDOFF (real ticket_id + HandoffPayload)
            d2_read = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "demo-2", "message": "За что списали деньги?"},
            )
            assert d2_read.status_code == 200
            assert d2_read.json()["dialog_phase"] == DialogPhase.INFO_PROVIDED.value
            assert "308.00" in d2_read.json()["reply"]
            assert d2_read.json()["handoff"] is None
            assert mock_tickets.create_call_count == 0

            d2_handoff = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "demo-2", "message": "Верните деньги за списание"},
            )
            assert d2_handoff.status_code == 200
            body_h = d2_handoff.json()
            assert body_h["dialog_phase"] == DialogPhase.HANDOFF_DONE.value
            assert body_h["handoff"] is not None
            assert body_h["handoff"]["handoff_reason"] == "POLICY_RESTRICTED_REFUND"
            assert body_h["handoff"]["ticket_confirmation"] == "MOTIV-00001"
            assert "MOTIV-00001" in body_h["reply"]

            # Demo +1: m008 receipt with AMBIGUOUS -> transaction_id -> MATCHED via HTTP
            raw_b64 = base64.b64encode(b"DEMO-HTTP-RECEIPT-RAW-BYTES").decode("ascii")
            d4_upload = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={
                    "thread_id": "demo-plus-1",
                    "message": "пополнила счёт, чек есть, денег нет",
                    "attachment": {
                        "attachment_id": "demo-ambiguous",
                        "filename": "check.png",
                        "mime_type": "image/png",
                        "content_base64": raw_b64,
                    },
                },
            )
            assert d4_upload.status_code == 200
            assert d4_upload.json()["dialog_phase"] == DialogPhase.CLARIFYING.value
            assert d4_upload.json()["pending_question"] == "clarify_receipt_transaction_id"
            assert d4_upload.json()["reconciliation_status"] == PaymentMatchStatus.AMBIGUOUS.value

            d4_txn = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "demo-plus-1", "message": "TXN-500-B"},
            )
            assert d4_txn.status_code == 200
            assert d4_txn.json()["dialog_phase"] == DialogPhase.INFO_PROVIDED.value
            assert d4_txn.json()["reconciliation_status"] == PaymentMatchStatus.MATCHED.value

            # Demo 3 part 1: Activate option -> confirm -> out-of-band OTP -> TimeoutError
            d3_prop = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "demo-3", "message": "Подключи пакет интернета 10 ГБ"},
            )
            assert d3_prop.status_code == 200
            assert d3_prop.json()["pending_action_status"] == ActionStatus.PROPOSED.value

            d3_yes = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "demo-3", "message": "да"},
            )
            assert d3_yes.status_code == 200
            assert d3_yes.json()["pending_action_status"] == ActionStatus.AWAITING_SMS.value

            d3_otp = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "demo-3", "otp_code": otp_code},
            )
            assert d3_otp.status_code == 200
            assert d3_otp.json()["pending_action_status"] == ActionStatus.EXECUTING.value
            assert "Проверяем результат подключения" in d3_otp.json()["reply"]

    # Demo 3 part 2: Recreate FastAPI app (full lifespan restart) over same SQLite DB
    app2 = create_app(db_path=db_path, settings=cfg, billing=mock_billing, tickets=mock_tickets)
    async with app2.router.lifespan_context(app2):
        transport2 = httpx.ASGITransport(app=app2)
        async with httpx.AsyncClient(transport=transport2, base_url="http://test") as client2:
            d3_retry = await client2.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "demo-3", "otp_code": otp_code},
            )
            assert d3_retry.status_code == 200
            body_retry = d3_retry.json()
            assert body_retry["pending_action_status"] == ActionStatus.COMPLETED.value
            assert "подключена" in body_retry["reply"].lower()

            state = await app2.state.runtime.chat_service.get_state("demo-3")
            assert mock_billing.activation_count == 1
            assert mock_billing.charge_count == 1
            assert mock_billing.activate_call_count == 1
            assert mock_billing.status_check_count == 1
            assert all(otp_code not in m.content for m in state["messages"])
