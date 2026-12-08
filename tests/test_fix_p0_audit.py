"""Regression tests covering all 5 P0 audit findings."""

from __future__ import annotations

import base64
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx

from motiv_agent.adapters.mock_api import (
    DEFAULT_SUBSCRIBER_MSISDN,
    MockBillingAdapter,
    MockTicketAdapter,
)
from motiv_agent.api.app import create_app
from motiv_agent.bootstrap import open_runtime
from motiv_agent.config import Settings
from motiv_agent.domain.schemas import (
    ActionStatus,
    AgentState,
    CatalogRecord,
    DialogPhase,
    GroundingStatus,
    OperationStatusEnum,
    PaymentMatchStatus,
    PaymentRecord,
    PolicyDecision,
    ReceiptAttachment,
)
from motiv_agent.repositories.catalog_repo import SqliteCatalogRepository, seed_demo_catalog


def _assert_secret_absent_everywhere_in_sqlite(db_path: Path, secret: str) -> None:
    secret_bytes = secret.encode("utf-8")
    with sqlite3.connect(db_path) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        assert tables
        for tbl in tables:
            rows = conn.execute(f'SELECT * FROM "{tbl}"').fetchall()
            for row in rows:
                for col in row:
                    if isinstance(col, bytes):
                        assert secret_bytes not in col, f"Secret leaked in bytes of {tbl}"
                    elif col is not None:
                        assert secret not in str(col), f"Secret leaked in text of {tbl}"


async def test_p0_1_thread_ownership_and_legacy_route_closed(tmp_path: Path) -> None:
    """Thread belongs strictly to owner MSISDN; foreign reads/writes -> 403; /chat removed."""
    db_path = tmp_path / "p0_ownership.db"
    app = create_app(db_path=db_path, settings=Settings.for_test(db_path=db_path))
    owner_headers = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}
    attacker_headers = {"X-Authenticated-MSISDN": "+79990002233"}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Legacy route accepting MSISDN in request body is closed
            legacy = await client.post(
                "/chat",
                json={
                    "thread_id": "thr-leg",
                    "authenticated_msisdn": DEFAULT_SUBSCRIBER_MSISDN,
                    "message": "Какой у меня баланс?",
                },
            )
            assert legacy.status_code in (404, 405)

            # 2. Invalid header rejected
            bad_hdr = await client.post(
                "/api/v1/chat",
                headers={"X-Authenticated-MSISDN": "not-a-phone"},
                json={"thread_id": "thr-bad", "message": "Привет"},
            )
            assert bad_hdr.status_code == 403

            # 3. Owner creates thread and checks balance
            r_owner = await client.post(
                "/api/v1/chat",
                headers=owner_headers,
                json={"thread_id": "thr-owned-1", "message": "Какой у меня баланс?"},
            )
            assert r_owner.status_code == 200
            assert "500.00" in r_owner.json()["reply"]

            # 4. Attacker attempting to continue or read foreign thread_id gets 403
            r_hijack_post = await client.post(
                "/api/v1/chat",
                headers=attacker_headers,
                json={"thread_id": "thr-owned-1", "message": "Какой у меня баланс?"},
            )
            assert r_hijack_post.status_code == 403

            r_hijack_get = await client.get(
                "/api/v1/threads/thr-owned-1",
                headers=attacker_headers,
            )
            assert r_hijack_get.status_code == 403

            # Owner can still read own thread
            r_owner_get = await client.get(
                "/api/v1/threads/thr-owned-1",
                headers=owner_headers,
            )
            assert r_owner_get.status_code == 200


async def test_p0_2_zero_otp_traces_in_sqlite_checkpoints_and_writes(tmp_path: Path) -> None:
    """otp_code is absent from AgentState and from every SQLite row after success or timeout."""
    assert "otp_code" not in AgentState.model_fields

    otp_secret = "OTP_SECRET_994821"
    db_ok = tmp_path / "p0_otp_ok.db"
    billing_ok = MockBillingAdapter(simulate_lost_response=False, default_otp=otp_secret)

    async with open_runtime(
        db_ok, settings=Settings.for_test(db_path=db_ok), billing=billing_ok
    ) as rt:
        await rt.chat_service.invoke_turn(
            thread_id="thr-otp-ok",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 5 ГБ",
        )
        await rt.chat_service.invoke_turn(
            thread_id="thr-otp-ok",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        res_ok = await rt.chat_service.invoke_turn(
            thread_id="thr-otp-ok",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code=otp_secret,
        )
        assert res_ok.action_status == ActionStatus.COMPLETED

    _assert_secret_absent_everywhere_in_sqlite(db_ok, otp_secret)

    # Timeout case too: zero traces in checkpoints / writes / metadata
    db_to = tmp_path / "p0_otp_timeout.db"
    billing_to = MockBillingAdapter(simulate_lost_response=True, default_otp=otp_secret)

    async with open_runtime(
        db_to, settings=Settings.for_test(db_path=db_to), billing=billing_to
    ) as rt2:
        await rt2.chat_service.invoke_turn(
            thread_id="thr-otp-to",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 10 ГБ",
        )
        await rt2.chat_service.invoke_turn(
            thread_id="thr-otp-to",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        res_to = await rt2.chat_service.invoke_turn(
            thread_id="thr-otp-to",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code=otp_secret,
        )
        assert res_to.action_status == ActionStatus.EXECUTING

    _assert_secret_absent_everywhere_in_sqlite(db_to, otp_secret)


async def test_p0_3_pending_status_and_price_drift_protection(tmp_path: Path) -> None:
    """Billing PENDING stays EXECUTING; price drift (90 -> 110) blocks debit via PRICE_CHANGED."""
    # 1. PENDING response from activate_option leaves status EXECUTING (never COMPLETED)
    otp = "1357"
    billing_pending = MockBillingAdapter(simulate_pending_activation=True, default_otp=otp)
    pending_db = tmp_path / "p0_pending.db"
    async with open_runtime(
        pending_db, settings=Settings.for_test(db_path=pending_db), billing=billing_pending
    ) as rt:
        tid = "thr-pend"
        await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 5 ГБ",
        )
        await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        res_p = await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code=otp,
        )
        assert res_p.action_status == ActionStatus.EXECUTING
        assert "обрабатывается" in res_p.reply.lower()
        assert billing_pending.activation_count == 0
        assert billing_pending.charge_count == 0

        # Retry while billing is still PENDING keeps EXECUTING using same idempotency_key
        res_p2 = await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code=otp,
        )
        assert res_p2.action_status == ActionStatus.EXECUTING

        action = await rt.deps.action_service.get_latest_action(
            tid,
            msisdn=DEFAULT_SUBSCRIBER_MSISDN,
        )
        assert action is not None
        billing_pending.set_operation_status(action.idempotency_key, OperationStatusEnum.COMPLETED)
        res_done = await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code=otp,
        )
        assert res_done.action_status == ActionStatus.COMPLETED

    # 2. Price drift (90 -> 110) after PROPOSED blocks debit and cancels with notice
    billing_drift = MockBillingAdapter(default_otp=otp)
    drift_db = tmp_path / "p0_drift.db"
    async with open_runtime(
        drift_db, settings=Settings.for_test(db_path=drift_db), billing=billing_drift
    ) as rt2:
        tid2 = "thr-drift"
        res_prop = await rt2.chat_service.invoke_turn(
            thread_id=tid2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 5 ГБ",
        )
        assert res_prop.pending_action is not None
        assert res_prop.pending_action.expected_price_rub == 90.0
        assert res_prop.pending_action.offer_id != ""

        await rt2.chat_service.invoke_turn(
            thread_id=tid2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )

        # Price changes in billing before OTP confirmation completes
        billing_drift.set_option_price("pkg_internet_5gb", 110.0)
        res_drift = await rt2.chat_service.invoke_turn(
            thread_id=tid2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code=otp,
        )
        assert res_drift.action_status == ActionStatus.CANCELLED
        assert "изменилась" in res_drift.reply.lower()
        assert "90" in res_drift.reply
        assert "110" in res_drift.reply
        assert billing_drift.charge_count == 0
        assert billing_drift.activation_count == 0


async def test_p0_4_strict_grounding_exact_names_no_faq_fallback_and_future_date(
    tmp_path: Path,
) -> None:
    """Reject partial tariff match, reject FAQ fallback for roaming, and exclude future dates."""
    db_path = tmp_path / "p0_grounded.db"
    catalog = SqliteCatalogRepository(db_path)
    await catalog.connect()
    try:
        await seed_demo_catalog(catalog)
        future_date = (date.today() + timedelta(days=30)).isoformat()
        await catalog.upsert_record(
            CatalogRecord(
                record_id="tariff_future_2099",
                entity_type="tariff",
                name="Будущий",
                region="Свердловская область",
                price_rub=199.0,
                billing_period="30 дней",
                effective_date=future_date,
                is_active=True,
                footnotes=["Не должен попадать до даты вступления в силу."],
            )
        )

        async with open_runtime(
            db_path, settings=Settings.for_test(db_path=db_path), catalog=catalog
        ) as rt:
            # 1. "Свой Плюс" in ХМАО must NOT return "Свой" (520 RUB)
            r_plus = await rt.chat_service.invoke_turn(
                thread_id="thr-svoy-plus",
                authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                text="Сколько стоит тариф Свой Плюс в ХМАО?",
            )
            assert r_plus.grounding_result is not None
            assert r_plus.grounding_result.status == GroundingStatus.NO_GROUNDED_DATA
            assert "520" not in r_plus.reply
            assert r_plus.pending_question == "confirm_handoff"

            # 2. Roaming in Georgia must NOT fall back to paid-subscription/APN FAQ chunks
            r_georgia = await rt.chat_service.invoke_turn(
                thread_id="thr-georgia",
                authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                text="Сколько стоит роуминг в Грузии?",
            )
            assert r_georgia.grounding_result is not None
            assert r_georgia.grounding_result.status == GroundingStatus.NO_GROUNDED_DATA
            assert r_georgia.retrieved_docs == []
            assert "подписк" not in r_georgia.reply.lower()
            assert r_georgia.pending_question == "confirm_handoff"

            # 3. Record with future effective_date must NOT enter response
            r_future = await rt.chat_service.invoke_turn(
                thread_id="thr-future",
                authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                text="Сколько стоит тариф Будущий в Свердловской области?",
            )
            assert r_future.grounding_result is not None
            assert r_future.grounding_result.status == GroundingStatus.NO_GROUNDED_DATA
            assert "199" not in r_future.reply
    finally:
        await catalog.close()


async def test_p0_5_all_five_dialog_bugs_fixed(tmp_path: Path) -> None:
    """Verify all 5 dialog transition and per-turn state isolation bugs are resolved."""
    db_path = tmp_path / "p0_dialog_5.db"
    billing = MockBillingAdapter()
    billing.set_payments(
        DEFAULT_SUBSCRIBER_MSISDN,
        [
            PaymentRecord(
                payment_id="pay_dup_1",
                msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                amount_rub=500.0,
                paid_at=datetime(2026, 12, 1, 10, 15, tzinfo=UTC),
                status="CREDITED",
                transaction_id="TXN-500-A",
            ),
            PaymentRecord(
                payment_id="pay_dup_2",
                msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                amount_rub=500.0,
                paid_at=datetime(2026, 12, 1, 14, 30, tzinfo=UTC),
                status="CREDITED",
                transaction_id="TXN-500-B",
            ),
        ],
    )
    tickets = MockTicketAdapter()

    async with open_runtime(
        db_path,
        settings=Settings.for_test(db_path=db_path),
        billing=billing,
        tickets=tickets,
    ) as rt:
        # 5.1 Per-turn isolation: receipt handoff -> balance query -> unrelated refund handoff
        t1 = "thr-p05-1"
        r_rcpt_nf = await rt.chat_service.invoke_turn(
            thread_id=t1,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="оплатила 777 руб, чек прикрепляю",
            attachment=ReceiptAttachment(
                attachment_id="rcpt-not_found-p0",
                filename="nf.jpg",
                mime_type="image/jpeg",
                content_base64=base64.b64encode(b"img-nf").decode("ascii"),
            ),
        )
        assert r_rcpt_nf.ticket_id == "MOTIV-00001"
        assert r_rcpt_nf.handoff_payload is not None
        assert "receipt_data" in r_rcpt_nf.handoff_payload.collected_facts

        r_bal = await rt.chat_service.invoke_turn(
            thread_id=t1,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Какой у меня баланс?",
        )
        assert r_bal.ticket_id is None
        assert r_bal.handoff_payload is None
        assert "MOTIV-00001" not in r_bal.reply
        assert "500.00" in r_bal.reply

        r_refund = await rt.chat_service.invoke_turn(
            thread_id=t1,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Верните деньги за списание",
        )
        assert r_refund.ticket_id == "MOTIV-00002"
        assert r_refund.handoff_payload is not None
        assert r_refund.handoff_payload.handoff_reason == "POLICY_RESTRICTED_REFUND"
        assert "receipt_data" not in r_refund.handoff_payload.collected_facts

        # 5.2 Step 2 of internet diagnostics never loops back to voice calls
        t2 = "thr-p05-2"
        d1 = await rt.chat_service.invoke_turn(
            thread_id=t2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Пропал интернет",
        )
        assert d1.dialog_phase == DialogPhase.DIAGNOSING
        assert d1.pending_question == "are_voice_calls_working"

        d2 = await rt.chat_service.invoke_turn(
            thread_id=t2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        assert d2.dialog_phase == DialogPhase.DIAGNOSING
        assert d2.pending_question == "is_mobile_data_on"

        d3 = await rt.chat_service.invoke_turn(
            thread_id=t2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="нет",
        )
        assert d3.dialog_phase == DialogPhase.INFO_PROVIDED
        assert d3.pending_question is None
        assert "мобильные данные" in d3.reply.lower()
        assert "звонки" not in d3.reply.lower()
        diag_state = await rt.chat_service.get_state(t2)
        assert diag_state["diagnostic_slots"].calls_working is True
        assert diag_state["diagnostic_slots"].mobile_data_on is False

        # 5.3 Topic change during pending_question="clarify_roaming_country"
        t3 = "thr-p05-3"
        r_ask_country = await rt.chat_service.invoke_turn(
            thread_id=t3,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько стоит интернет в роуминге?",
        )
        assert r_ask_country.pending_question == "clarify_roaming_country"

        r_switch_bal = await rt.chat_service.invoke_turn(
            thread_id=t3,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Какой у меня баланс?",
        )
        assert r_switch_bal.policy_decision == PolicyDecision.READ
        assert r_switch_bal.pending_question is None
        assert "500.00" in r_switch_bal.reply
        s3 = await rt.chat_service.get_state(t3)
        assert s3["geo_context"].roaming_country is None

        # 5.4 Text-only payment reconciliation (amount + date without ReceiptAttachment)
        t4 = "thr-p05-4"
        r_txt_init = await rt.chat_service.invoke_turn(
            thread_id=t4,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="пополнила счёт, деньги не пришли",
        )
        assert r_txt_init.pending_question == "clarify_receipt_fields"

        r_txt_details = await rt.chat_service.invoke_turn(
            thread_id=t4,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="500 руб 2026-12-01",
        )
        assert r_txt_details.reconciliation_result is not None
        assert r_txt_details.reconciliation_result.status == PaymentMatchStatus.AMBIGUOUS
        assert r_txt_details.pending_question == "clarify_receipt_transaction_id"

        r_txt_txn = await rt.chat_service.invoke_turn(
            thread_id=t4,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="TXN-500-B",
        )
        assert r_txt_txn.reconciliation_result is not None
        assert r_txt_txn.reconciliation_result.status == PaymentMatchStatus.MATCHED
        assert r_txt_txn.reconciliation_result.matched_payment_id == "pay_dup_2"

        # 5.5 WRONG_RECIPIENT -> "да" preserves original reason & goal (not "да")
        t5 = "thr-p05-5"
        r_wrong = await rt.chat_service.invoke_turn(
            thread_id=t5,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Проверьте оплату по чеку на чужой номер",
            attachment=ReceiptAttachment(
                attachment_id="rcpt-wrong_msisdn-p05",
                filename="wrong.jpg",
                mime_type="image/jpeg",
                content_base64=base64.b64encode(b"img-w").decode("ascii"),
            ),
        )
        assert r_wrong.pending_question == "confirm_handoff"
        assert r_wrong.reconciliation_result is not None
        assert r_wrong.reconciliation_result.status == PaymentMatchStatus.WRONG_RECIPIENT

        r_wrong_yes = await rt.chat_service.invoke_turn(
            thread_id=t5,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        assert r_wrong_yes.dialog_phase == DialogPhase.HANDOFF_DONE
        assert r_wrong_yes.handoff_payload is not None
        assert r_wrong_yes.handoff_payload.handoff_reason == "RECEIPT_WRONG_RECIPIENT_MSISDN"
        assert r_wrong_yes.handoff_payload.user_goal == "Проверьте оплату по чеку на чужой номер"
        assert r_wrong_yes.handoff_payload.user_goal != "да"
        assert "receipt_data" in r_wrong_yes.handoff_payload.collected_facts
