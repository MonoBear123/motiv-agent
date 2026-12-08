"""Interactive subscriber demo chat UI router under /demo."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates

from motiv_agent.api.dependencies import RuntimeDep
from motiv_agent.domain.schemas import (
    ChatTurnRequest,
    ChatTurnResponse,
    DialogMessage,
    ReceiptAttachment,
    ThreadOwnershipError,
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_TEMPLATES_DIR = _PACKAGE_ROOT / "templates"
_STATIC_DIR = _PACKAGE_ROOT / "static"

templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

router = APIRouter(prefix="/demo", tags=["demo-ui"])

DEMO_SUBSCRIBERS: tuple[tuple[str, str], ...] = (
    ("+79990001122", "+79990001122 — Активный абонент (Тариф Свой, 500 ₽)"),
    ("+79990002233", "+79990002233 — Блокировка за долг (BLOCKED_DEBT, -45 ₽)"),
    ("+79990003344", "+79990003344 — Трафик исчерпан (0 ГБ, speed_throttled)"),
    ("+79990004455", "+79990004455 — Платная подписка («Гороскоп Про», 15 ₽/сут.)"),
)


def require_demo_enabled(runtime: RuntimeDep) -> None:
    """Return 404 when demo_ui_enabled=False so test/prod surface stays closed."""
    if not runtime.settings.demo_ui_enabled:
        raise HTTPException(status_code=404, detail="Demo UI is disabled.")


def _guess_mime(filename: str, content_type: str | None) -> str:
    if content_type and content_type != "application/octet-stream":
        return content_type
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or content_type or "application/octet-stream"


def _extract_messages(state: dict[str, Any]) -> list[dict[str, str]]:
    raw = state.get("messages") or []
    out: list[dict[str, str]] = []
    for item in raw:
        if isinstance(item, DialogMessage):
            out.append({"role": item.role, "content": item.content})
        elif isinstance(item, dict):
            out.append(
                {
                    "role": str(item.get("role", "user")),
                    "content": str(item.get("content", "")),
                }
            )
    return out


@router.get("/static/htmx.min.js", dependencies=[Depends(require_demo_enabled)])
async def serve_demo_htmx() -> FileResponse:
    """Serve local htmx.min.js bundle with zero CDN dependency."""
    js_path = _STATIC_DIR / "htmx.min.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="htmx.min.js not found.")
    return FileResponse(path=js_path, media_type="application/javascript")


@router.get("", dependencies=[Depends(require_demo_enabled)], response_class=HTMLResponse)
async def demo_chat_page(
    request: Request,
    runtime: RuntimeDep,
    msisdn: str = "+79990001122",
    thread_id: str | None = None,
    new: bool = False,
) -> HTMLResponse:
    """Render subscriber demo chat page with selectable personas and thread state."""
    active_thread = f"demo-{uuid4().hex[:8]}" if (new or not thread_id) else thread_id.strip()
    messages: list[dict[str, str]] = []
    dialog_phase = "IDLE"
    pending_question: str | None = None
    error: str | None = None

    if not new and thread_id:
        try:
            state = await runtime.chat_service.get_state(
                active_thread,
                authenticated_msisdn=msisdn,
            )
            messages = _extract_messages(state)
            raw_phase = state.get("dialog_phase")
            if raw_phase is not None:
                dialog_phase = str(raw_phase.value if hasattr(raw_phase, "value") else raw_phase)
            pending_question = state.get("pending_question")
        except ThreadOwnershipError:
            active_thread = f"demo-{uuid4().hex[:8]}"
            error = "Выбран другой абонент — создан новый thread_id."

    return templates.TemplateResponse(
        request,
        "demo/chat.html",
        {
            "subscribers": DEMO_SUBSCRIBERS,
            "selected_msisdn": msisdn,
            "thread_id": active_thread,
            "messages": messages,
            "dialog_phase": dialog_phase,
            "pending_question": pending_question,
            "pending_action_status": None,
            "reconciliation_status": None,
            "ticket_id": None,
            "error": error,
            "admin_enabled": runtime.settings.admin_panel_enabled,
        },
    )


@router.post("/send", dependencies=[Depends(require_demo_enabled)], response_class=HTMLResponse)
async def demo_send_turn(
    request: Request,
    runtime: RuntimeDep,
    thread_id: Annotated[str, Form(...)],
    msisdn: Annotated[str, Form(...)],
    message: Annotated[str | None, Form()] = None,
    otp_code: Annotated[str | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
) -> HTMLResponse:
    """Handle subscriber turn from /demo form (supports file upload + out-of-band OTP)."""
    clean_thread = thread_id.strip() or f"demo-{uuid4().hex[:8]}"
    clean_msg = message.strip() if message and message.strip() else None
    clean_otp = otp_code.strip() if otp_code and otp_code.strip() else None

    attachment: ReceiptAttachment | None = None
    if file is not None and file.filename:
        raw_bytes = await file.read()
        if raw_bytes:
            mime_type = _guess_mime(file.filename, file.content_type)
            attachment = ReceiptAttachment(
                attachment_id=f"demo-{uuid4().hex[:8]}-{Path(file.filename).stem}",
                filename=file.filename,
                mime_type=mime_type,
                content_base64=base64.b64encode(raw_bytes).decode("ascii"),
            )

    turn_res: ChatTurnResponse | None = None
    error: str | None = None
    try:
        turn_res = await runtime.chat_service.handle_turn(
            ChatTurnRequest(
                thread_id=clean_thread,
                authenticated_msisdn=msisdn,
                message=clean_msg,
                otp_code=clean_otp,
                attachment=attachment,
            )
        )
    except ThreadOwnershipError as exc:
        error = f"{exc} Нажмите «Новый диалог» для выбранного номера."

    messages: list[dict[str, str]] = []
    try:
        state = await runtime.chat_service.get_state(clean_thread, authenticated_msisdn=msisdn)
        messages = _extract_messages(state)
    except ThreadOwnershipError:
        messages = []

    context = {
        "subscribers": DEMO_SUBSCRIBERS,
        "selected_msisdn": msisdn,
        "thread_id": clean_thread,
        "messages": messages,
        "dialog_phase": turn_res.dialog_phase.value if turn_res else "IDLE",
        "pending_question": turn_res.pending_question if turn_res else None,
        "pending_action_status": (
            turn_res.action_status.value
            if turn_res and turn_res.action_status is not None
            else None
        ),
        "reconciliation_status": (
            turn_res.reconciliation_result.status.value
            if turn_res and turn_res.reconciliation_result is not None
            else None
        ),
        "ticket_id": (
            turn_res.handoff_payload.ticket_confirmation
            if turn_res and turn_res.handoff_payload is not None
            else None
        ),
        "error": error,
        "admin_enabled": runtime.settings.admin_panel_enabled,
    }
    is_htmx = request.headers.get("HX-Request", "").lower() == "true"
    template_name = "demo/_chat_panel.html" if is_htmx else "demo/chat.html"
    return templates.TemplateResponse(request, template_name, context)
