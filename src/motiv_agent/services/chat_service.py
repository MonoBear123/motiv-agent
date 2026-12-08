"""Facade service invoking the compiled LangGraph with owner checks and idempotency."""

from __future__ import annotations

from typing import Any

from langgraph.graph.state import CompiledStateGraph

from motiv_agent.domain.schemas import (
    AttachmentKind,
    ChatTurnRequest,
    ChatTurnResponse,
    DialogMessage,
    DialogPhase,
    ExtractedAttachment,
    GeoContext,
    GroundingResult,
    HandoffPayload,
    PaymentReconciliationResult,
    PendingAction,
    ReceiptAttachment,
    ReceiptData,
    RetrievedChunk,
)
from motiv_agent.policy import normalize_msisdn
from motiv_agent.ports import ActionRepositoryPort
from motiv_agent.services.receipt_service import ReceiptService


class ChatService:
    """Application facade running LangGraph turns with owner checks, cache, and OTP config."""

    def __init__(
        self,
        graph: CompiledStateGraph[Any, Any, Any, Any],
        receipt_service: ReceiptService | None = None,
        action_repo: ActionRepositoryPort | None = None,
    ) -> None:
        self._graph = graph
        self._receipt_service = receipt_service
        self._action_repo = action_repo

    async def handle_turn(self, request: ChatTurnRequest) -> ChatTurnResponse:
        """Enforce thread ownership, HTTP idempotency cache, attachment parse, and OTP config."""
        normalized_msisdn = normalize_msisdn(request.authenticated_msisdn)
        if self._action_repo is not None:
            await self._action_repo.ensure_thread_owner(request.thread_id, normalized_msisdn)

        if request.client_message_id and self._action_repo is not None:
            cached_json = await self._action_repo.get_processed_response(
                request.thread_id,
                request.client_message_id,
            )
            if cached_json is not None:
                return ChatTurnResponse.model_validate_json(cached_json)

        payload: dict[str, Any] = {
            "authenticated_msisdn": normalized_msisdn,
            "thread_id": request.thread_id,
        }
        if request.message is not None and request.message.strip():
            payload["messages"] = [DialogMessage(role="user", content=request.message)]
        if request.home_region is not None:
            payload["geo_context"] = GeoContext(home_region=request.home_region)

        # Parse attachment before entering LangGraph so raw content_base64 never enters AgentState.
        if request.attachment is not None:
            if self._receipt_service is None:
                raise RuntimeError("ReceiptService is required when handling attachments.")
            meta, extracted = await self._receipt_service.extract_attachment(request.attachment)
            payload["attachment_meta"] = meta
            payload["extracted_attachment"] = extracted
            payload["attachment_data"] = extracted.receipt
            payload["has_new_attachment"] = True
            payload["receipt_flow_active"] = extracted.kind == AttachmentKind.PAYMENT_RECEIPT
            payload["receipt_id"] = meta.attachment_id

        configurable: dict[str, Any] = {"thread_id": request.thread_id}
        if request.otp_code is not None:
            configurable["otp_code"] = request.otp_code
        if request.client_message_id is not None:
            configurable["client_message_id"] = request.client_message_id

        state: dict[str, Any] = await self._graph.ainvoke(
            payload,
            config={"configurable": configurable},
        )
        pending_action = state.get("pending_action")
        turn_handoff = state.get("turn_handoff")
        grounding = state.get("grounding_result")
        reconcile = state.get("reconciliation_result")
        attachment_data = state.get("attachment_data")
        extracted_att = state.get("extracted_attachment")
        raw_docs = state.get("retrieved_docs") or []
        docs = [d for d in raw_docs if isinstance(d, RetrievedChunk)]

        reply = str(state.get("turn_reply") or state.get("last_response") or "")
        response = ChatTurnResponse(
            thread_id=request.thread_id,
            reply=reply,
            dialog_phase=DialogPhase(state.get("dialog_phase", DialogPhase.IDLE)),
            pending_question=state.get("pending_question"),
            policy_decision=state.get("policy_decision"),
            action_status=(
                pending_action.status if isinstance(pending_action, PendingAction) else None
            ),
            ticket_id=(
                turn_handoff.ticket_confirmation
                if isinstance(turn_handoff, HandoffPayload)
                else None
            ),
            handoff_payload=(
                turn_handoff if isinstance(turn_handoff, HandoffPayload) else None
            ),
            pending_action=(
                pending_action if isinstance(pending_action, PendingAction) else None
            ),
            retrieved_docs=docs,
            grounding_result=grounding if isinstance(grounding, GroundingResult) else None,
            reconciliation_result=(
                reconcile if isinstance(reconcile, PaymentReconciliationResult) else None
            ),
            attachment_data=attachment_data if isinstance(attachment_data, ReceiptData) else None,
            extracted_attachment=(
                extracted_att if isinstance(extracted_att, ExtractedAttachment) else None
            ),
        )

        if request.client_message_id and self._action_repo is not None:
            await self._action_repo.save_processed_response(
                request.thread_id,
                request.client_message_id,
                response.model_dump_json(),
            )

        return response

    async def invoke_turn(
        self,
        *,
        thread_id: str,
        authenticated_msisdn: str,
        text: str | None = None,
        otp_code: str | None = None,
        home_region: str | None = None,
        attachment: ReceiptAttachment | None = None,
        client_message_id: str | None = None,
    ) -> ChatTurnResponse:
        """Convenience wrapper around handle_turn for Python callers and tests."""
        return await self.handle_turn(
            ChatTurnRequest(
                thread_id=thread_id,
                authenticated_msisdn=authenticated_msisdn,
                message=text,
                otp_code=otp_code,
                home_region=home_region,
                attachment=attachment,
                client_message_id=client_message_id,
            )
        )

    async def get_state(
        self,
        thread_id: str,
        *,
        authenticated_msisdn: str | None = None,
    ) -> dict[str, Any]:
        """Return checkpointed state values after verifying thread ownership when provided."""
        if authenticated_msisdn is not None and self._action_repo is not None:
            await self._action_repo.check_thread_owner(thread_id, authenticated_msisdn)
        snapshot = await self._graph.aget_state({"configurable": {"thread_id": thread_id}})
        return dict(snapshot.values)
