"""End-to-end Stage 1 acceptance and architectural invariant tests."""

from __future__ import annotations

import ast
from pathlib import Path

import httpx
from fastapi import FastAPI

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
    DialogPhase,
    OperationStatusEnum,
    PolicyDecision,
)


async def test_stage1_timeout_restart_reconciliation_and_otp_isolation(tmp_path: Path) -> None:
    """Verify full PROPOSED -> AWAITING_SMS -> EXECUTING(timeout) -> restart -> COMPLETED flow."""
    db_path = tmp_path / "motiv_stage1.db"
    thread_id = "thr-timeout-001"
    otp = "4829"
    mock_billing = MockBillingAdapter(simulate_lost_response=True, default_otp=otp)
    cfg = Settings.for_test(db_path=db_path)

    async with open_runtime(db_path, settings=cfg, billing=mock_billing) as runtime:
        # 1. Subscriber requests internet package -> PROPOSED + confirm_offer
        res1 = await runtime.chat_service.invoke_turn(
            thread_id=thread_id,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 10 ГБ",
        )
        assert res1.pending_question == "confirm_offer"
        assert res1.dialog_phase == DialogPhase.INFO_PROVIDED
        action1 = await runtime.deps.action_service.get_latest_action(thread_id)
        assert action1 is not None
        assert action1.status == ActionStatus.PROPOSED
        assert action1.option_id == "pkg_internet_10gb"
        assert mock_billing.send_otp_count == 0

        # 2. Subscriber replies "да" -> AWAITING_SMS and OTP sent
        res2 = await runtime.chat_service.invoke_turn(
            thread_id=thread_id,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        assert res2.dialog_phase == DialogPhase.AWAITING_SMS
        assert res2.pending_question == "enter_otp"
        action2 = await runtime.deps.action_service.get_latest_action(thread_id)
        assert action2 is not None
        assert action2.status == ActionStatus.AWAITING_SMS
        assert mock_billing.send_otp_count == 1

        # 3. Valid otp_code sent out-of-band -> mock commits once & raises TimeoutError
        res3 = await runtime.chat_service.invoke_turn(
            thread_id=thread_id,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code=otp,
        )
        assert "Проверяем результат подключения" in res3.reply
        action3 = await runtime.deps.action_service.get_latest_action(thread_id)
        assert action3 is not None
        assert action3.status == ActionStatus.EXECUTING
        assert mock_billing.activation_count == 1
        assert mock_billing.charge_count == 1
        assert mock_billing.activate_call_count == 1

    # 4. Simulate process restart: new open_runtime on the same SQLite DB & thread_id
    async with open_runtime(db_path, settings=cfg, billing=mock_billing) as restarted_runtime:
        # 5. Re-delivery -> ActionService sees EXECUTING and reconciles via get_operation_status
        res4 = await restarted_runtime.chat_service.invoke_turn(
            thread_id=thread_id,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code=otp,
        )
        assert res4.dialog_phase == DialogPhase.INFO_PROVIDED
        assert res4.pending_question is None
        assert "подключена" in res4.reply.lower()

        action4 = await restarted_runtime.deps.action_service.get_latest_action(thread_id)
        assert action4 is not None
        assert action4.status == ActionStatus.COMPLETED

        state = await restarted_runtime.chat_service.get_state(thread_id)
        messages = state["messages"]

        # 6. Final invariants: 1 activation, 1 charge, 1 activate call, no OTP in messages
        assert mock_billing.activation_count == 1
        assert mock_billing.charge_count == 1
        assert mock_billing.activate_call_count == 1
        assert mock_billing.status_check_count == 1
        assert state.get("otp_code") is None
        assert all(otp not in msg.content and otp not in repr(msg) for msg in messages)


async def test_false_yes_in_idle_and_info_provided(tmp_path: Path) -> None:
    """Single 'да' in IDLE or INFO_PROVIDED (without confirm_offer) must not mutate or send SMS."""
    db_path = tmp_path / "motiv_false_yes.db"
    mock_billing = MockBillingAdapter()

    async with open_runtime(
        db_path, settings=Settings.for_test(db_path=db_path), billing=mock_billing
    ) as runtime:
        # Case A: "да" in IDLE
        res_idle = await runtime.chat_service.invoke_turn(
            thread_id="thr-false-yes-idle",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        assert res_idle.pending_action is None
        assert res_idle.dialog_phase == DialogPhase.CLARIFYING
        assert (
            await runtime.deps.action_service.get_latest_action("thr-false-yes-idle")
        ) is None
        assert mock_billing.send_otp_count == 0
        assert mock_billing.activation_count == 0

        # Case B: READ query -> INFO_PROVIDED (pending_question is None), followed by "да"
        res_info = await runtime.chat_service.invoke_turn(
            thread_id="thr-false-yes-info",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько у меня на счету?",
        )
        assert res_info.dialog_phase == DialogPhase.INFO_PROVIDED
        assert res_info.pending_question is None

        res_after = await runtime.chat_service.invoke_turn(
            thread_id="thr-false-yes-info",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        assert res_after.pending_action is None
        assert res_after.dialog_phase == DialogPhase.CLARIFYING
        assert (
            await runtime.deps.action_service.get_latest_action("thr-false-yes-info")
        ) is None
        assert mock_billing.send_otp_count == 0
        assert mock_billing.activation_count == 0


async def test_cancel_in_awaiting_sms_vs_executing(tmp_path: Path) -> None:
    """Cancel in AWAITING_SMS cancels locally without billing; cancel in EXECUTING reconciles."""
    db_path = tmp_path / "motiv_cancel.db"
    mock_billing = MockBillingAdapter(simulate_lost_response=True, default_otp="4829")

    async with open_runtime(
        db_path, settings=Settings.for_test(db_path=db_path), billing=mock_billing
    ) as runtime:
        # Thread 1: cancel in AWAITING_SMS
        t1 = "thr-cancel-sms"
        await runtime.chat_service.invoke_turn(
            thread_id=t1,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 5 ГБ",
        )
        await runtime.chat_service.invoke_turn(
            thread_id=t1,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        res_cancel = await runtime.chat_service.invoke_turn(
            thread_id=t1,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="отмена",
        )
        assert res_cancel.dialog_phase == DialogPhase.IDLE
        action_t1 = await runtime.deps.action_service.get_latest_action(t1)
        assert action_t1 is not None
        assert action_t1.status == ActionStatus.CANCELLED
        assert mock_billing.activate_call_count == 0
        assert mock_billing.status_check_count == 0

        # Thread 2: reach EXECUTING via TimeoutError, then send "отмена"
        t2 = "thr-cancel-exec"
        await runtime.chat_service.invoke_turn(
            thread_id=t2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 10 ГБ",
        )
        await runtime.chat_service.invoke_turn(
            thread_id=t2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        await runtime.chat_service.invoke_turn(
            thread_id=t2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code="4829",
        )
        action_before = await runtime.deps.action_service.get_latest_action(t2)
        assert action_before is not None
        assert action_before.status == ActionStatus.EXECUTING

        # Even if user asks "отмена", EXECUTING must NOT become CANCELLED — must check status
        mock_billing.set_operation_status(
            action_before.idempotency_key,
            OperationStatusEnum.PENDING,
        )
        res_pending_cancel = await runtime.chat_service.invoke_turn(
            thread_id=t2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="отмена",
        )
        action_still_exec = await runtime.deps.action_service.get_latest_action(t2)
        assert action_still_exec is not None
        assert action_still_exec.status == ActionStatus.EXECUTING
        assert "обрабатывается" in res_pending_cancel.reply.lower()

        mock_billing.set_operation_status(
            action_before.idempotency_key,
            OperationStatusEnum.COMPLETED,
        )
        res_exec_cancel = await runtime.chat_service.invoke_turn(
            thread_id=t2,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="отмена",
        )
        action_after = await runtime.deps.action_service.get_latest_action(t2)
        assert action_after is not None
        assert action_after.status == ActionStatus.COMPLETED
        assert action_after.status != ActionStatus.CANCELLED
        assert mock_billing.status_check_count == 2
        assert "подключена" in res_exec_cancel.reply.lower()


async def test_offer_ttl_expiry_and_topic_change_and_wrong_otp(tmp_path: Path) -> None:
    """Verify EXPIRED TTL handling, topic-change cancellation, and wrong OTP isolation."""
    # 1. Expired offer TTL
    mock_billing = MockBillingAdapter(default_otp="9191")
    exp_db = tmp_path / "motiv_expiry.db"
    async with open_runtime(
        exp_db,
        settings=Settings.for_test(db_path=exp_db, offer_ttl_seconds=0),
        billing=mock_billing,
        offer_ttl_seconds=0,
    ) as runtime:
        await runtime.chat_service.invoke_turn(
            thread_id="thr-exp",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 10 ГБ",
        )
        res_yes = await runtime.chat_service.invoke_turn(
            thread_id="thr-exp",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        action_exp = await runtime.deps.action_service.get_latest_action("thr-exp")
        assert action_exp is not None
        assert action_exp.status == ActionStatus.EXPIRED
        assert res_yes.dialog_phase == DialogPhase.CLARIFYING
        assert mock_billing.send_otp_count == 0
        assert mock_billing.activation_count == 0

    # 2. Topic change during AWAITING_SMS cancels action locally, plus wrong OTP keeps AWAITING_SMS
    mock_billing2 = MockBillingAdapter(default_otp="9191")
    topic_db = tmp_path / "motiv_topic.db"
    async with open_runtime(
        topic_db, settings=Settings.for_test(db_path=topic_db), billing=mock_billing2
    ) as runtime:
        t_wrong = "thr-wrong-otp"
        await runtime.chat_service.invoke_turn(
            thread_id=t_wrong,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 5 ГБ",
        )
        await runtime.chat_service.invoke_turn(
            thread_id=t_wrong,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        res_wrong = await runtime.chat_service.invoke_turn(
            thread_id=t_wrong,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code="0000",
        )
        assert res_wrong.dialog_phase == DialogPhase.AWAITING_SMS
        assert "Неверный код" in res_wrong.reply
        state = await runtime.chat_service.get_state(t_wrong)
        assert all("0000" not in m.content for m in state["messages"])
        assert mock_billing2.activation_count == 0

        # Switching topic to balance check cancels AWAITING_SMS locally
        res_balance = await runtime.chat_service.invoke_turn(
            thread_id=t_wrong,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько у меня на счету?",
        )
        assert res_balance.policy_decision == PolicyDecision.READ
        assert "500.00" in res_balance.reply
        action_cancelled = await runtime.deps.action_service.get_latest_action(t_wrong)
        assert action_cancelled is not None
        assert action_cancelled.status == ActionStatus.CANCELLED
        assert mock_billing2.activation_count == 0


async def test_policy_pairs_m117_m007_and_sim_block(tmp_path: Path) -> None:
    """Verify m117 vs m007 and SIM lock READ vs HANDOFF pairs."""
    db_path = tmp_path / "motiv_policy_pairs.db"
    mock_billing = MockBillingAdapter()
    mock_tickets = MockTicketAdapter()

    async with open_runtime(
        db_path,
        settings=Settings.for_test(db_path=db_path),
        billing=mock_billing,
        tickets=mock_tickets,
    ) as runtime:
        # m117: check charge -> READ
        res_m117 = await runtime.chat_service.invoke_turn(
            thread_id="thr-m117",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text=(
                "Подскажите пож сегодня ночью уже было списание 308 руб "
                "почему опять пишут что снимут? Проверьте пож"
            ),
        )
        assert res_m117.policy_decision == PolicyDecision.READ
        assert res_m117.dialog_phase == DialogPhase.INFO_PROVIDED
        assert "308.00" in res_m117.reply
        assert mock_tickets.create_call_count == 0

        # m007: refund request -> HANDOFF + real ticket_id
        res_m007 = await runtime.chat_service.invoke_turn(
            thread_id="thr-m007",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text=(
                "Только что обновляли тариф и прошло списание два раза, "
                "можно как то второй раз отменить и вернуть деньги"
            ),
        )
        assert res_m007.policy_decision == PolicyDecision.HANDOFF
        assert res_m007.dialog_phase == DialogPhase.HANDOFF_DONE
        assert res_m007.handoff_payload is not None
        assert res_m007.handoff_payload.handoff_reason == "POLICY_RESTRICTED_REFUND"
        assert res_m007.handoff_payload.ticket_confirmation == "MOTIV-00001"
        assert "Обращение принято" in res_m007.reply
        assert "MOTIV-00001" in res_m007.reply

        # SIM block READ: why is my number blocked?
        res_sim_read = await runtime.chat_service.invoke_turn(
            thread_id="thr-sim-read",
            authenticated_msisdn="+79990002233",
            text="Почему заблокирован мой номер?",
        )
        assert res_sim_read.policy_decision == PolicyDecision.READ
        assert "BLOCKED_DEBT" in res_sim_read.reply

        # SIM block HANDOFF: stolen phone
        res_sim_stolen = await runtime.chat_service.invoke_turn(
            thread_id="thr-sim-stolen",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Украли телефон, срочно заблокируйте SIM",
        )
        assert res_sim_stolen.policy_decision == PolicyDecision.HANDOFF
        assert res_sim_stolen.dialog_phase == DialogPhase.HANDOFF_DONE
        assert res_sim_stolen.handoff_payload is not None
        assert (
            res_sim_stolen.handoff_payload.handoff_reason
            == "POLICY_RESTRICTED_BLOCK_STOLEN_SIM"
        )
        assert "MOTIV-00002" in res_sim_stolen.reply


async def test_session_msisdn_boundary_and_ticket_error_guard(tmp_path: Path) -> None:
    """Extracted MSISDN cannot read another subscriber; ticket failure suppresses confirmation."""
    db_path = tmp_path / "motiv_security.db"
    failing_tickets = MockTicketAdapter(simulate_error=True)

    async with open_runtime(
        db_path, settings=Settings.for_test(db_path=db_path), tickets=failing_tickets
    ) as runtime:
        # Foreign phone number in text must NOT read that account
        res_foreign = await runtime.chat_service.invoke_turn(
            thread_id="thr-foreign",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Проверь баланс номера +79990002233",
        )
        assert res_foreign.policy_decision == PolicyDecision.CLARIFY
        assert "-45.00" not in res_foreign.reply

        # Failed ticket creation must NOT emit "Обращение принято"
        res_fail_handoff = await runtime.chat_service.invoke_turn(
            thread_id="thr-ticket-fail",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Верните деньги за списание",
        )
        assert res_fail_handoff.dialog_phase != DialogPhase.HANDOFF_DONE
        assert "Обращение принято" not in res_fail_handoff.reply


async def test_fastapi_lifespan_and_out_of_band_otp(tmp_path: Path) -> None:
    """FastAPI lifespan initializes AppRuntime and routes chat with X-Authenticated-MSISDN."""
    db_path = tmp_path / "motiv_api.db"
    mock_billing = MockBillingAdapter(default_otp="7711")
    app: FastAPI = create_app(
        db_path=db_path,
        settings=Settings.for_test(db_path=db_path),
        billing=mock_billing,
    )
    headers = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            r1 = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={
                    "thread_id": "api-thr-1",
                    "message": "Подключи пакет интернета 5 ГБ",
                },
            )
            assert r1.status_code == 200
            assert r1.json()["pending_action_status"] == ActionStatus.PROPOSED.value

            r2 = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={
                    "thread_id": "api-thr-1",
                    "message": "да",
                },
            )
            assert r2.status_code == 200
            assert r2.json()["pending_action_status"] == ActionStatus.AWAITING_SMS.value

            r3 = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={
                    "thread_id": "api-thr-1",
                    "otp_code": "7711",
                },
            )
            assert r3.status_code == 200
            body3 = r3.json()
            assert body3["pending_action_status"] == ActionStatus.COMPLETED.value
            assert "7711" not in body3["reply"]

            latest = await app.state.runtime.deps.action_service.get_latest_action("api-thr-1")
            assert latest is not None
            status = await mock_billing.get_operation_status(latest.idempotency_key)
            assert status.status == OperationStatusEnum.COMPLETED


def test_core_domain_and_policy_have_no_infra_imports() -> None:
    """Ensure domain/ and policy.py stay pure Python + Pydantic with zero infra/LangChain."""
    forbidden_prefixes = (
        "sqlite3",
        "aiosqlite",
        "httpx",
        "fastapi",
        "openai",
        "langchain",
        "langgraph",
        "numpy",
    )
    src_root = Path(__file__).resolve().parents[1] / "src" / "motiv_agent"
    core_files = [
        src_root / "domain" / "__init__.py",
        src_root / "domain" / "schemas.py",
        src_root / "policy.py",
    ]
    for file_path in core_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"Forbidden import {alias.name!r} in {file_path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"Forbidden import {node.module!r} in {file_path}"
                )
