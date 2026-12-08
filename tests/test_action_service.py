"""Fast unit tests for ActionService and HandoffService without LangGraph."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from motiv_agent.adapters.mock_api import (
    DEFAULT_SUBSCRIBER_MSISDN,
    MockBillingAdapter,
    MockTicketAdapter,
)
from motiv_agent.domain.schemas import (
    ActionStatus,
    DiagnosticSlots,
    DialogPhase,
    GeoContext,
    OperationStatusEnum,
)
from motiv_agent.repositories.action_repo import SqliteActionRepository
from motiv_agent.services.action_service import ActionService
from motiv_agent.services.handoff_service import HandoffService


async def test_action_service_happy_path_transitions(tmp_path: Path) -> None:
    """ActionService transitions PROPOSED -> AWAITING_SMS -> EXECUTING -> COMPLETED cleanly."""
    repo = SqliteActionRepository(tmp_path / "unit_happy.db")
    billing = MockBillingAdapter(default_otp="1122")
    await repo.connect()
    try:
        svc = ActionService(repo=repo, billing=billing)
        t_id = "unit-thr-1"

        res_prop = await svc.propose_offer(
            thread_id=t_id,
            msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            option_id="pkg_internet_10gb",
        )
        assert res_prop.pending_action is not None
        assert res_prop.pending_action.status == ActionStatus.PROPOSED
        assert res_prop.pending_question == "confirm_offer"
        assert res_prop.dialog_phase == DialogPhase.INFO_PROVIDED

        res_sms = await svc.confirm_and_request_sms(thread_id=t_id)
        assert res_sms.pending_action is not None
        assert res_sms.pending_action.status == ActionStatus.AWAITING_SMS
        assert res_sms.dialog_phase == DialogPhase.AWAITING_SMS
        assert billing.send_otp_count == 1

        res_done = await svc.submit_otp(thread_id=t_id, otp_code="1122")
        assert res_done.pending_action is not None
        assert res_done.pending_action.status == ActionStatus.COMPLETED
        assert res_done.dialog_phase == DialogPhase.INFO_PROVIDED
        assert billing.activation_count == 1
        assert billing.charge_count == 1
    finally:
        await repo.close()


async def test_action_service_expired_ttl_blocks_confirm_and_otp(tmp_path: Path) -> None:
    """Expired PROPOSED and AWAITING_SMS transition to EXPIRED; EXECUTING never expires."""
    repo = SqliteActionRepository(tmp_path / "unit_ttl.db")
    billing = MockBillingAdapter(simulate_lost_response=True, default_otp="3344")
    await repo.connect()
    try:
        svc = ActionService(repo=repo, billing=billing, offer_ttl_seconds=60)
        t0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)

        # Case 1: PROPOSED expires before confirmation
        await svc.propose_offer(
            thread_id="thr-exp-prop",
            msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            option_id="pkg_internet_5gb",
            now=t0,
        )
        res_exp_prop = await svc.confirm_and_request_sms(
            thread_id="thr-exp-prop",
            now=t0 + timedelta(seconds=61),
        )
        assert res_exp_prop.pending_action is None
        latest_prop = await repo.get_latest_action_for_thread("thr-exp-prop")
        assert latest_prop is not None
        assert latest_prop.status == ActionStatus.EXPIRED
        assert billing.send_otp_count == 0

        # Case 2: AWAITING_SMS expires before OTP submission
        await svc.propose_offer(
            thread_id="thr-exp-sms",
            msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            option_id="pkg_internet_5gb",
            now=t0,
        )
        await svc.confirm_and_request_sms(thread_id="thr-exp-sms", now=t0 + timedelta(seconds=10))
        res_exp_otp = await svc.submit_otp(
            thread_id="thr-exp-sms",
            otp_code="3344",
            now=t0 + timedelta(seconds=61),
        )
        assert res_exp_otp.pending_action is None
        latest_sms = await repo.get_latest_action_for_thread("thr-exp-sms")
        assert latest_sms is not None
        assert latest_sms.status == ActionStatus.EXPIRED
        assert billing.activate_call_count == 0

        # Case 3: EXECUTING is never expired even far past expires_at
        await svc.propose_offer(
            thread_id="thr-exec-noexp",
            msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            option_id="pkg_internet_5gb",
            now=t0,
        )
        await svc.confirm_and_request_sms(thread_id="thr-exec-noexp", now=t0 + timedelta(seconds=5))
        res_timeout = await svc.submit_otp(
            thread_id="thr-exec-noexp",
            otp_code="3344",
            now=t0 + timedelta(seconds=10),
        )
        assert res_timeout.pending_action is not None
        assert res_timeout.pending_action.status == ActionStatus.EXECUTING
        still_active = await svc.expire_if_needed(
            res_timeout.pending_action,
            now=t0 + timedelta(hours=2),
        )
        assert still_active is not None
        assert still_active.status == ActionStatus.EXECUTING
    finally:
        await repo.close()


async def test_action_service_cancel_awaiting_sms_vs_executing(tmp_path: Path) -> None:
    """Cancel in AWAITING_SMS updates locally; cancel in EXECUTING queries billing status."""
    repo = SqliteActionRepository(tmp_path / "unit_cancel.db")
    billing = MockBillingAdapter(simulate_lost_response=True, default_otp="5566")
    await repo.connect()
    try:
        svc = ActionService(repo=repo, billing=billing)

        # Cancel in AWAITING_SMS without touching billing activate/status
        await svc.propose_offer(
            thread_id="thr-c-sms",
            msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            option_id="pkg_internet_5gb",
        )
        await svc.confirm_and_request_sms(thread_id="thr-c-sms")
        res_c1 = await svc.cancel_pending(thread_id="thr-c-sms")
        assert res_c1.pending_action is not None
        assert res_c1.pending_action.status == ActionStatus.CANCELLED
        assert billing.activate_call_count == 0
        assert billing.status_check_count == 0

        # Cancel in EXECUTING is forbidden locally and reconciles with billing
        await svc.propose_offer(
            thread_id="thr-c-exec",
            msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            option_id="pkg_internet_10gb",
        )
        await svc.confirm_and_request_sms(thread_id="thr-c-exec")
        res_to = await svc.submit_otp(thread_id="thr-c-exec", otp_code="5566")
        assert res_to.pending_action is not None
        assert res_to.pending_action.status == ActionStatus.EXECUTING

        billing.set_operation_status(
            res_to.pending_action.idempotency_key,
            OperationStatusEnum.PENDING,
        )
        res_pending = await svc.cancel_pending(thread_id="thr-c-exec")
        assert res_pending.pending_action is not None
        assert res_pending.pending_action.status == ActionStatus.EXECUTING

        billing.set_operation_status(
            res_to.pending_action.idempotency_key,
            OperationStatusEnum.COMPLETED,
        )
        res_done = await svc.cancel_pending(thread_id="thr-c-exec")
        assert res_done.pending_action is not None
        assert res_done.pending_action.status == ActionStatus.COMPLETED
        assert billing.activation_count == 1
        assert billing.charge_count == 1
        assert billing.status_check_count == 2
    finally:
        await repo.close()


async def test_handoff_service_idempotency_and_error_handling(tmp_path: Path) -> None:
    """HandoffService deduplicates tickets by idempotency_key and guards error replies."""
    repo = SqliteActionRepository(tmp_path / "unit_handoff.db")
    tickets = MockTicketAdapter()
    await repo.connect()
    try:
        svc = HandoffService(tickets=tickets, repo=repo)
        out1 = await svc.escalate(
            thread_id="thr-h1",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            handoff_reason="POLICY_RESTRICTED_REFUND",
            user_goal="Верните деньги за списание",
            geo_context=GeoContext(home_region="Екатеринбург"),
            diagnostic_slots=DiagnosticSlots(),
            completed_checks=["get_subscriber_profile"],
            idempotency_key="ticket:thr-h1:1",
        )
        assert out1.success is True
        assert out1.dialog_phase == DialogPhase.HANDOFF_DONE
        assert out1.handoff_payload is not None
        assert out1.handoff_payload.ticket_confirmation == "MOTIV-00001"
        assert "Обращение принято" in out1.reply

        # Duplicate call with same idempotency_key reuses existing ticket without creating another
        out2 = await svc.escalate(
            thread_id="thr-h1",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            handoff_reason="POLICY_RESTRICTED_REFUND",
            user_goal="Верните деньги за списание",
            geo_context=GeoContext(home_region="Екатеринбург"),
            diagnostic_slots=DiagnosticSlots(),
            completed_checks=["get_subscriber_profile"],
            idempotency_key="ticket:thr-h1:1",
        )
        assert out2.success is True
        assert out2.handoff_payload is not None
        assert out2.handoff_payload.ticket_confirmation == "MOTIV-00001"
        assert tickets.create_call_count == 1

        # Ticket creation failure must never emit "Обращение принято"
        failing = HandoffService(tickets=MockTicketAdapter(simulate_error=True))
        out_err = await failing.escalate(
            thread_id="thr-h2",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            handoff_reason="POLICY_RESTRICTED_REFUND",
            user_goal="Верните деньги",
            geo_context=GeoContext(),
            diagnostic_slots=DiagnosticSlots(),
            completed_checks=[],
            idempotency_key="ticket:thr-h2:1",
        )
        assert out_err.success is False
        assert out_err.dialog_phase != DialogPhase.HANDOFF_DONE
        assert "Обращение принято" not in out_err.reply
    finally:
        await repo.close()
