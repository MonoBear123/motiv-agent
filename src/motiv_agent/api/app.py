"""FastAPI application with strict header auth, thread ownership checks, and lifespan."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from motiv_agent.api.admin_api import router as admin_api_router
from motiv_agent.api.admin_auth import AdminUiAuthRedirectError
from motiv_agent.api.admin_ui import router as admin_ui_router
from motiv_agent.api.demo_ui import router as demo_ui_router
from motiv_agent.api.dependencies import ChatServiceDep, RuntimeDep
from motiv_agent.bootstrap import open_runtime
from motiv_agent.config import Settings
from motiv_agent.domain.masking import sanitize_dialog_payload
from motiv_agent.domain.schemas import (
    ActionStatus,
    ChatTurnRequest,
    DialogPhase,
    HandoffPayload,
    PaymentMatchStatus,
    ReceiptAttachment,
    ThreadOwnershipError,
)
from motiv_agent.policy import normalize_msisdn
from motiv_agent.ports import (
    BillingPort,
    DocumentExtractorPort,
    EmbeddingPort,
    ReceiptParserPort,
    ResponseGeneratorPort,
    RetrieverPort,
    RouterPort,
    TicketPort,
)

_VALID_MSISDN_RE = re.compile(r"^\+\d{10,15}$")


class ChatRequest(BaseModel):
    """HTTP request payload for POST /api/v1/chat (MSISDN comes strictly from header)."""

    thread_id: str = Field(min_length=1)
    client_message_id: str | None = None
    message: str | None = None
    otp_code: str | None = None
    attachment: ReceiptAttachment | None = None
    home_region: str | None = None


class ChatResponse(BaseModel):
    """HTTP response payload returned by POST /api/v1/chat."""

    thread_id: str
    reply: str
    dialog_phase: DialogPhase
    pending_question: str | None = None
    pending_action_status: ActionStatus | None = None
    handoff: HandoffPayload | None = None
    reconciliation_status: PaymentMatchStatus | None = None


def get_authenticated_msisdn(
    x_authenticated_msisdn: Annotated[str | None, Header(alias="X-Authenticated-MSISDN")] = None,
) -> str:
    """Extract and validate authenticated MSISDN strictly from trusted gateway header."""
    if not x_authenticated_msisdn or not x_authenticated_msisdn.strip():
        raise HTTPException(status_code=401, detail="Missing X-Authenticated-MSISDN header.")
    normalized = normalize_msisdn(x_authenticated_msisdn)
    if not _VALID_MSISDN_RE.match(normalized):
        raise HTTPException(status_code=403, detail="Invalid X-Authenticated-MSISDN format.")
    return normalized


AuthenticatedMsisdnDep = Annotated[str, Depends(get_authenticated_msisdn)]


def create_app(
    *,
    db_path: str | Path | None = None,
    settings: Settings | None = None,
    billing: BillingPort | None = None,
    tickets: TicketPort | None = None,
    router: RouterPort | None = None,
    embedder: EmbeddingPort | None = None,
    retriever: RetrieverPort | None = None,
    receipt_parser: ReceiptParserPort | DocumentExtractorPort | None = None,
    response_generator: ResponseGeneratorPort | None = None,
    offer_ttl_seconds: int | None = None,
) -> FastAPI:
    """Create FastAPI application wired with open_runtime lifespan."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        resolved_settings = settings if settings is not None else Settings()
        resolved_db: str | Path = db_path if db_path is not None else resolved_settings.db_path
        async with open_runtime(
            resolved_db,
            settings=resolved_settings,
            billing=billing,
            tickets=tickets,
            router=router,
            embedder=embedder,
            retriever=retriever,
            receipt_parser=receipt_parser,
            response_generator=response_generator,
            offer_ttl_seconds=offer_ttl_seconds,
        ) as runtime:
            fastapi_app.state.runtime = runtime
            yield

    application = FastAPI(
        title="Motiv AI Support Agent",
        version="0.4.0",
        lifespan=lifespan,
    )

    @application.exception_handler(AdminUiAuthRedirectError)
    async def _admin_ui_redirect_handler(
        _request: Request,
        _exc: AdminUiAuthRedirectError,
    ) -> RedirectResponse:
        return RedirectResponse(url="/admin/login", status_code=302)

    application.include_router(admin_api_router)
    application.include_router(admin_ui_router)
    application.include_router(demo_ui_router)

    @application.get("/health")
    async def health(runtime: RuntimeDep) -> dict[str, Any]:
        kb_collection = getattr(
            runtime.deps.retriever,
            "active_collection_name",
            runtime.settings.qdrant_alias,
        )
        kb_last_sync_at = await runtime.kb_sync_repo.get_last_sync_at()
        return {
            "status": "ok",
            "graph_ready": runtime.graph is not None,
            "retriever_backend": runtime.settings.retriever_backend,
            "search_mode": getattr(runtime.deps.retriever, "index_mode", "disabled"),
            "kb_collection": kb_collection,
            "kb_last_sync_at": kb_last_sync_at,
        }

    @application.post("/api/v1/chat", response_model=ChatResponse)
    async def chat_v1(
        payload: ChatRequest,
        chat_service: ChatServiceDep,
        authenticated_msisdn: AuthenticatedMsisdnDep,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> ChatResponse:
        raw_client_message_id = payload.client_message_id or idempotency_key
        client_message_id = (
            raw_client_message_id.strip()
            if raw_client_message_id and raw_client_message_id.strip()
            else None
        )
        try:
            turn_res = await chat_service.handle_turn(
                ChatTurnRequest(
                    thread_id=payload.thread_id,
                    authenticated_msisdn=authenticated_msisdn,
                    client_message_id=client_message_id,
                    message=payload.message,
                    otp_code=payload.otp_code,
                    home_region=payload.home_region,
                    attachment=payload.attachment,
                )
            )
        except ThreadOwnershipError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        return ChatResponse(
            thread_id=turn_res.thread_id,
            reply=turn_res.reply,
            dialog_phase=turn_res.dialog_phase,
            pending_question=turn_res.pending_question,
            pending_action_status=turn_res.action_status,
            handoff=turn_res.handoff_payload,
            reconciliation_status=(
                turn_res.reconciliation_result.status
                if turn_res.reconciliation_result is not None
                else None
            ),
        )

    @application.get("/api/v1/threads/{thread_id}")
    async def get_thread(
        thread_id: str,
        chat_service: ChatServiceDep,
        authenticated_msisdn: AuthenticatedMsisdnDep,
    ) -> dict[str, Any]:
        try:
            state = await chat_service.get_state(
                thread_id,
                authenticated_msisdn=authenticated_msisdn,
            )
        except ThreadOwnershipError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        raw_messages = state.get("messages") or []
        safe_raw = sanitize_dialog_payload(raw_messages) or []
        messages_out = [
            {
                "role": str(m.get("role", "user")),
                "content": str(m.get("content", "")),
            }
            for m in safe_raw
            if isinstance(m, dict)
        ]
        return {
            "thread_id": thread_id,
            "dialog_phase": state.get("dialog_phase"),
            "pending_question": state.get("pending_question"),
            "message_count": len(messages_out),
            "messages": messages_out,
        }

    return application


app = create_app()
