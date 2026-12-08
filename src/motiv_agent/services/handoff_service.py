"""Business service for assembling HandoffPayload and idempotent ticket registration."""

from __future__ import annotations

import hashlib
from typing import Any

from motiv_agent.domain.schemas import (
    DiagnosticSlots,
    DialogPhase,
    GeoContext,
    HandoffOutcome,
    HandoffPayload,
    PaymentReconciliationResult,
    ReceiptData,
)
from motiv_agent.ports import ActionRepositoryPort, TicketPort


class HandoffService:
    """Builds HandoffPayload and idempotently registers tickets with duplicate checking."""

    def __init__(
        self,
        tickets: TicketPort,
        repo: ActionRepositoryPort | None = None,
    ) -> None:
        self._tickets = tickets
        self._repo = repo

    @staticmethod
    def build_idempotency_key(
        *,
        thread_id: str,
        authenticated_msisdn: str,
        handoff_reason: str,
        user_goal: str,
        client_message_id: str | None = None,
    ) -> str:
        """Build deterministic idempotency_key independent of conversation length."""
        if client_message_id and client_message_id.strip():
            return f"ticket:{thread_id}:{client_message_id.strip()}"
        normalized_goal = " ".join(user_goal.strip().casefold().split())
        raw = f"{thread_id}|{authenticated_msisdn}|{handoff_reason}|{normalized_goal}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"ticket:{thread_id}:{digest}"

    async def escalate(
        self,
        *,
        thread_id: str,
        authenticated_msisdn: str,
        handoff_reason: str,
        user_goal: str,
        geo_context: GeoContext,
        diagnostic_slots: DiagnosticSlots,
        completed_checks: list[str],
        idempotency_key: str | None = None,
        client_message_id: str | None = None,
        extracted_msisdn: str | None = None,
        receipt_data: ReceiptData | None = None,
        reconciliation_result: PaymentReconciliationResult | None = None,
    ) -> HandoffOutcome:
        """Register an operator handoff ticket idempotently; confirm only with real ticket_id."""
        effective_key = idempotency_key or self.build_idempotency_key(
            thread_id=thread_id,
            authenticated_msisdn=authenticated_msisdn,
            handoff_reason=handoff_reason,
            user_goal=user_goal,
            client_message_id=client_message_id,
        )

        collected_facts: dict[str, Any] = {
            "authenticated_msisdn": authenticated_msisdn,
            "home_region": geo_context.home_region,
            "current_location": geo_context.current_location,
            "roaming_country": geo_context.roaming_country,
            "diagnostic_slots": diagnostic_slots.model_dump(exclude_none=True),
        }
        if extracted_msisdn:
            collected_facts["mentioned_msisdn"] = extracted_msisdn
        if receipt_data is not None:
            collected_facts["receipt_data"] = receipt_data.model_dump(exclude_none=True)
        if reconciliation_result is not None:
            collected_facts["reconciliation"] = reconciliation_result.model_dump(exclude_none=True)

        payload = HandoffPayload(
            handoff_reason=handoff_reason,
            user_goal=user_goal,
            collected_facts=collected_facts,
            completed_checks=list(completed_checks),
            open_question=user_goal,
        )

        # Duplicate check across repository log and TicketPort before creating
        existing_ticket_id: str | None = None
        if self._repo is not None:
            existing_ticket_id = await self._repo.get_ticket_by_idempotency_key(effective_key)
        if not existing_ticket_id:
            existing_remote = await self._tickets.get_ticket(effective_key)
            if existing_remote is not None and existing_remote.ticket_id:
                existing_ticket_id = existing_remote.ticket_id

        if existing_ticket_id:
            confirmed = payload.model_copy(update={"ticket_confirmation": existing_ticket_id})
            return HandoffOutcome(
                success=True,
                dialog_phase=DialogPhase.HANDOFF_DONE,
                pending_question=None,
                handoff_payload=confirmed,
                reply=(
                    f"Обращение принято и передано специалисту поддержки. "
                    f"Номер заявки: {existing_ticket_id}."
                ),
            )

        try:
            ticket_res = await self._tickets.create_ticket(effective_key, payload)
        except Exception:
            return HandoffOutcome(
                success=False,
                dialog_phase=DialogPhase.CLARIFYING,
                pending_question=None,
                reply=(
                    "Не удалось зарегистрировать обращение в системе поддержки. "
                    "Пожалуйста, повторите попытку чуть позже."
                ),
            )

        if not ticket_res.ticket_id:
            return HandoffOutcome(
                success=False,
                dialog_phase=DialogPhase.CLARIFYING,
                pending_question=None,
                reply="Не удалось получить номер обращения. Попробуйте повторить запрос.",
            )

        confirmed = payload.model_copy(update={"ticket_confirmation": ticket_res.ticket_id})
        if self._repo is not None:
            await self._repo.record_ticket(
                idempotency_key=effective_key,
                thread_id=thread_id,
                msisdn=authenticated_msisdn,
                ticket_id=ticket_res.ticket_id,
                payload=confirmed,
            )

        return HandoffOutcome(
            success=True,
            dialog_phase=DialogPhase.HANDOFF_DONE,
            pending_question=None,
            handoff_payload=confirmed,
            reply=(
                f"Обращение принято и передано специалисту поддержки. "
                f"Номер заявки: {ticket_res.ticket_id}."
            ),
        )
