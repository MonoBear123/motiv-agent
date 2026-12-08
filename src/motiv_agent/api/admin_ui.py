"""HTMX + Jinja2 operational admin UI router under /admin."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from motiv_agent.api.admin_auth import (
    ADMIN_SESSION_COOKIE_NAME,
    AdminUiActionDep,
    AdminUiPageDep,
    create_session_cookie_value,
    require_admin_enabled,
    verify_admin_token,
)
from motiv_agent.api.dependencies import AdminServiceDep, RuntimeDep
from motiv_agent.domain.admin_models import (
    AliasSwitchRequest,
    CatalogRecordCreate,
    CatalogRecordUpdate,
    FlagChunkRequest,
    HandoffStatusUpdate,
    KbChunkUpsertRequest,
    KbSyncRequest,
)
from motiv_agent.services.admin_service import AdminConflictError, AdminNotFoundError

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_TEMPLATES_DIR = _PACKAGE_ROOT / "templates"
_STATIC_DIR = _PACKAGE_ROOT / "static"

templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

router = APIRouter(prefix="/admin", tags=["admin-ui"])


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None or not raw.strip():
        return None
    norm = raw.strip().lower()
    if norm in ("true", "1", "yes", "on"):
        return True
    if norm in ("false", "0", "no", "off"):
        return False
    return None


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    return float(raw.strip())


def _parse_optional_date(raw: str | None) -> date | None:
    if raw is None or not raw.strip():
        return None
    return date.fromisoformat(raw.strip())


def _split_pipe_list(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    return [part.strip() for part in raw.split("|") if part.strip()]


def _split_lines(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    return [line.strip() for line in raw.splitlines() if line.strip()]


@router.get("/static/htmx.min.js", dependencies=[Depends(require_admin_enabled)])
async def serve_htmx_js() -> FileResponse:
    """Serve local htmx.min.js bundle with zero CDN dependency."""
    js_path = _STATIC_DIR / "htmx.min.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="htmx.min.js not found.")
    return FileResponse(path=js_path, media_type="application/javascript")


@router.get("/login", dependencies=[Depends(require_admin_enabled)], response_class=HTMLResponse)
async def login_page(request: Request) -> HTMLResponse:
    """Render admin login form."""
    return templates.TemplateResponse(
        request,
        "admin/login.html",
        {"actor": None, "active_tab": None, "error": None},
    )


@router.post("/login", dependencies=[Depends(require_admin_enabled)], response_model=None)
async def login_submit(
    request: Request,
    runtime: RuntimeDep,
    token: Annotated[str, Form(...)],
    actor: Annotated[str, Form()] = "admin",
) -> Response:
    """Validate admin token and issue signed HttpOnly session cookie."""
    if not verify_admin_token(token, runtime.settings):
        return templates.TemplateResponse(
            request,
            "admin/login.html",
            {"actor": None, "active_tab": None, "error": "Неверный токен администратора."},
            status_code=401,
        )

    clean_actor = actor.strip() or "admin"
    cookie_val = create_session_cookie_value(runtime.settings, actor=clean_actor)
    resp = RedirectResponse(url="/admin/catalog", status_code=303)
    resp.set_cookie(
        key=ADMIN_SESSION_COOKIE_NAME,
        value=cookie_val,
        httponly=True,
        samesite="strict",
        path="/admin",
    )
    return resp


@router.post("/logout", dependencies=[Depends(require_admin_enabled)])
async def logout_submit() -> RedirectResponse:
    """Clear admin session cookie and redirect to login."""
    resp = RedirectResponse(url="/admin/login", status_code=303)
    resp.delete_cookie(key=ADMIN_SESSION_COOKIE_NAME, path="/admin")
    return resp


@router.get("")
@router.get("/")
async def admin_index(_admin_ctx: AdminUiPageDep) -> RedirectResponse:
    """Redirect authenticated /admin root to catalog tab."""
    return RedirectResponse(url="/admin/catalog", status_code=302)


# --- Tab 1: Catalog ---
@router.get("/catalog", response_class=HTMLResponse)
async def catalog_page(
    request: Request,
    admin_ctx: AdminUiPageDep,
    admin_service: AdminServiceDep,
) -> HTMLResponse:
    """Render catalog management tab."""
    records = await admin_service.list_catalog()
    return templates.TemplateResponse(
        request,
        "admin/catalog.html",
        {"actor": admin_ctx.actor, "active_tab": "catalog", "records": records, "flash": None},
    )


@router.get("/catalog/rows", response_class=HTMLResponse)
async def catalog_rows_partial(
    request: Request,
    _admin_ctx: AdminUiPageDep,
    admin_service: AdminServiceDep,
    entity_type: str | None = None,
    region: str | None = None,
    is_active: str | None = None,
    q: str | None = None,
) -> HTMLResponse:
    """Return filtered catalog table rows fragment for HTMX."""
    records = await admin_service.list_catalog(
        entity_type=entity_type or None,
        region=region or None,
        is_active=_parse_optional_bool(is_active),
        q=q or None,
    )
    return templates.TemplateResponse(
        request,
        "admin/_catalog_rows.html",
        {"records": records, "flash": None},
    )


@router.post("/catalog", response_class=HTMLResponse)
async def catalog_create_ui(
    request: Request,
    admin_ctx: AdminUiActionDep,
    admin_service: AdminServiceDep,
    record_id: Annotated[str, Form(...)],
    entity_type: Annotated[Literal["tariff", "option", "roaming", "ussd"], Form(...)],
    name: Annotated[str, Form(...)],
    effective_date: Annotated[date, Form(...)],
    region: Annotated[str | None, Form()] = None,
    roaming_country: Annotated[str | None, Form()] = None,
    price_rub: Annotated[str | None, Form()] = None,
    billing_period: Annotated[str | None, Form()] = None,
    ussd_code: Annotated[str | None, Form()] = None,
    is_active: Annotated[str, Form()] = "true",
    footnotes: Annotated[str | None, Form()] = None,
) -> HTMLResponse:
    """Create catalog record from HTMX form and re-render table rows."""
    try:
        payload = CatalogRecordCreate(
            record_id=record_id.strip(),
            entity_type=entity_type,
            name=name.strip(),
            region=region.strip() if region and region.strip() else None,
            roaming_country=(
                roaming_country.strip() if roaming_country and roaming_country.strip() else None
            ),
            price_rub=_parse_optional_float(price_rub),
            billing_period=(
                billing_period.strip() if billing_period and billing_period.strip() else None
            ),
            ussd_code=ussd_code.strip() if ussd_code and ussd_code.strip() else None,
            effective_date=effective_date,
            is_active=_parse_optional_bool(is_active) is not False,
            footnotes=_split_pipe_list(footnotes),
        )
        await admin_service.create_catalog_record(
            payload,
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
    except AdminConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    records = await admin_service.list_catalog()
    return templates.TemplateResponse(
        request,
        "admin/_catalog_rows.html",
        {"records": records, "flash": None},
    )


@router.patch("/catalog/{record_id}", response_class=HTMLResponse)
async def catalog_update_row_ui(
    request: Request,
    record_id: str,
    admin_ctx: AdminUiActionDep,
    admin_service: AdminServiceDep,
    price_rub: Annotated[str | None, Form()] = None,
    effective_date: Annotated[str | None, Form()] = None,
    is_active: Annotated[str | None, Form()] = None,
    footnotes: Annotated[str | None, Form()] = None,
) -> HTMLResponse:
    """Inline-update a catalog row via hx-patch and return updated <tr>."""
    try:
        payload = CatalogRecordUpdate(
            price_rub=_parse_optional_float(price_rub),
            effective_date=_parse_optional_date(effective_date),
            is_active=_parse_optional_bool(is_active),
            footnotes=_split_pipe_list(footnotes),
        )
        updated = await admin_service.update_catalog_record(
            record_id,
            payload,
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return templates.TemplateResponse(
        request,
        "admin/_catalog_row.html",
        {"rec": updated, "flash": "Сохранено"},
    )


# --- Tab 2: KB & Qdrant ---
async def _kb_panel_context(
    admin_service: AdminServiceDep,
    *,
    category: str | None = None,
    region: str | None = None,
    tariff: str | None = None,
    needs_review: str | None = None,
    flash: str | None = None,
    error: str | None = None,
) -> dict[str, object]:
    chunks = await admin_service.list_kb_chunks(
        category=category or None,
        region=region or None,
        tariff=tariff or None,
        needs_review=_parse_optional_bool(needs_review),
    )
    aliases = await admin_service.get_kb_aliases()
    return {
        "chunks": chunks,
        "aliases": aliases,
        "filters": {
            "category": category or "",
            "region": region or "",
            "tariff": tariff or "",
            "needs_review": needs_review or "",
        },
        "flash": flash,
        "error": error,
    }


@router.get("/kb", response_class=HTMLResponse)
async def kb_page(
    request: Request,
    admin_ctx: AdminUiPageDep,
    admin_service: AdminServiceDep,
    category: str | None = None,
    region: str | None = None,
    tariff: str | None = None,
    needs_review: str | None = None,
) -> HTMLResponse:
    """Render KB management tab."""
    ctx = await _kb_panel_context(
        admin_service,
        category=category,
        region=region,
        tariff=tariff,
        needs_review=needs_review,
    )
    return templates.TemplateResponse(
        request,
        "admin/kb.html",
        {"actor": admin_ctx.actor, "active_tab": "kb", **ctx},
    )


@router.put("/kb/chunks", response_class=HTMLResponse)
async def kb_upsert_chunk_ui(
    request: Request,
    admin_ctx: AdminUiActionDep,
    admin_service: AdminServiceDep,
    parent_chunk_id: Annotated[str, Form(...)],
    title: Annotated[str, Form(...)],
    text: Annotated[str, Form(...)],
    category: Annotated[str, Form(...)],
    effective_from: Annotated[date, Form(...)],
    tariff: Annotated[str | None, Form()] = None,
    region: Annotated[str | None, Form()] = None,
    valid_until: Annotated[str | None, Form()] = None,
    is_active: Annotated[str, Form()] = "true",
    sync_now: Annotated[str, Form()] = "true",
    synthetic_questions: Annotated[str | None, Form()] = None,
    footnotes: Annotated[str | None, Form()] = None,
) -> HTMLResponse:
    """Create or update a KB chunk from UI and render updated KB panel."""
    try:
        payload = KbChunkUpsertRequest(
            title=title.strip(),
            text=text.strip(),
            category=category.strip(),
            tariff=tariff.strip() if tariff and tariff.strip() else None,
            region=region.strip() if region and region.strip() else None,
            effective_from=effective_from,
            valid_until=_parse_optional_date(valid_until),
            is_active=_parse_optional_bool(is_active) is not False,
            sync_now=_parse_optional_bool(sync_now) is not False,
            synthetic_questions=_split_lines(synthetic_questions),
            footnotes=_split_pipe_list(footnotes),
        )
        saved = await admin_service.upsert_kb_chunk(
            parent_chunk_id.strip(),
            payload,
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
        ctx = await _kb_panel_context(
            admin_service,
            flash=f"Чанк {saved.parent_chunk_id} сохранён.",
        )
    except ValueError as exc:
        ctx = await _kb_panel_context(admin_service, error=str(exc))

    return templates.TemplateResponse(request, "admin/_kb_panel.html", ctx)


@router.post("/kb/sync", response_class=HTMLResponse)
async def kb_sync_ui(
    request: Request,
    admin_ctx: AdminUiActionDep,
    admin_service: AdminServiceDep,
    mode: Annotated[Literal["incremental", "full_rebuild_alias"], Form()] = "incremental",
) -> HTMLResponse:
    """Trigger incremental SHA-256 sync or blue-green rebuild from UI."""
    rep = await admin_service.sync_kb(
        KbSyncRequest(mode=mode),
        actor=admin_ctx.actor,
        request_id=admin_ctx.request_id,
    )
    msg = (
        f"Синк ({rep.mode}) завершён за {rep.duration_ms} мс: "
        f"+{rep.added} / ~{rep.updated} / -{rep.deleted}, коллекция {rep.collection_name}"
    )
    ctx = await _kb_panel_context(admin_service, flash=msg)
    return templates.TemplateResponse(request, "admin/_kb_panel.html", ctx)


@router.post("/kb/aliases/switch", response_class=HTMLResponse)
async def kb_switch_alias_ui(
    request: Request,
    admin_ctx: AdminUiActionDep,
    admin_service: AdminServiceDep,
    target_collection: Annotated[str, Form(...)],
    reason: Annotated[str, Form(...)] = "Переключение алиаса из UI",
) -> HTMLResponse:
    """Switch active Qdrant alias from UI dropdown."""
    try:
        info = await admin_service.switch_kb_alias(
            AliasSwitchRequest(target_collection=target_collection.strip(), reason=reason.strip()),
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
        ctx = await _kb_panel_context(
            admin_service,
            flash=f"Алиас {info.alias_name} переключён на {info.active_collection}.",
        )
    except (AdminNotFoundError, ValueError) as exc:
        ctx = await _kb_panel_context(admin_service, error=str(exc))

    return templates.TemplateResponse(request, "admin/_kb_panel.html", ctx)


# --- Tab 3: Handoffs ---
@router.get("/handoffs", response_class=HTMLResponse)
async def handoffs_page(
    request: Request,
    admin_ctx: AdminUiPageDep,
    admin_service: AdminServiceDep,
) -> HTMLResponse:
    """Render escalation queue tab."""
    tickets = await admin_service.list_handoffs()
    chunks = await admin_service.list_kb_chunks()
    return templates.TemplateResponse(
        request,
        "admin/handoffs.html",
        {
            "actor": admin_ctx.actor,
            "active_tab": "handoffs",
            "tickets": tickets,
            "chunk_ids": [c.parent_chunk_id for c in chunks],
            "flash": None,
        },
    )


@router.get("/handoffs/rows", response_class=HTMLResponse)
async def handoffs_rows_partial(
    request: Request,
    _admin_ctx: AdminUiPageDep,
    admin_service: AdminServiceDep,
    status: str | None = None,
    reason: str | None = None,
    priority: str | None = None,
) -> HTMLResponse:
    """Render filtered handoff table rows for HTMX."""
    tickets = await admin_service.list_handoffs(
        status=status or None,
        reason=reason or None,
        priority=priority or None,
    )
    chunks = await admin_service.list_kb_chunks()
    return templates.TemplateResponse(
        request,
        "admin/_handoffs_rows.html",
        {
            "tickets": tickets,
            "chunk_ids": [c.parent_chunk_id for c in chunks],
            "flash": None,
        },
    )


@router.patch("/handoffs/{ticket_id}/status", response_class=HTMLResponse)
async def handoff_status_ui(
    request: Request,
    ticket_id: str,
    admin_ctx: AdminUiActionDep,
    admin_service: AdminServiceDep,
    status: Annotated[str, Form(...)],
) -> HTMLResponse:
    """Update ticket status via hx-patch and return updated <tr>."""
    typed_status = cast(Literal["OPEN", "IN_PROGRESS", "RESOLVED"], status)
    try:
        updated = await admin_service.update_handoff_status(
            ticket_id,
            HandoffStatusUpdate(status=typed_status),
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    chunks = await admin_service.list_kb_chunks()
    return templates.TemplateResponse(
        request,
        "admin/_handoff_row.html",
        {
            "t": updated,
            "chunk_ids": [c.parent_chunk_id for c in chunks],
            "flash": "Статус обновлён",
        },
    )


@router.post("/handoffs/{ticket_id}/flag-chunk", response_class=HTMLResponse)
async def handoff_flag_chunk_ui(
    request: Request,
    ticket_id: str,
    admin_ctx: AdminUiActionDep,
    admin_service: AdminServiceDep,
    parent_chunk_id: Annotated[str, Form(...)],
    comment: Annotated[str, Form(...)],
) -> HTMLResponse:
    """Flag a KB chunk as needs_review from a ticket via hx-post."""
    try:
        updated = await admin_service.flag_handoff_chunk(
            ticket_id,
            FlagChunkRequest(parent_chunk_id=parent_chunk_id.strip(), comment=comment.strip()),
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    chunks = await admin_service.list_kb_chunks()
    return templates.TemplateResponse(
        request,
        "admin/_handoff_row.html",
        {
            "t": updated,
            "chunk_ids": [c.parent_chunk_id for c in chunks],
            "flash": f"Чанк {parent_chunk_id} помечен",
        },
    )


# --- Tab 4: Dialogs ---
@router.get("/dialogs", response_class=HTMLResponse)
async def dialogs_page(
    request: Request,
    admin_ctx: AdminUiPageDep,
    admin_service: AdminServiceDep,
) -> HTMLResponse:
    """Render read-only dialog inspector list."""
    dialogs = await admin_service.list_dialogs()
    return templates.TemplateResponse(
        request,
        "admin/dialogs.html",
        {"actor": admin_ctx.actor, "active_tab": "dialogs", "dialogs": dialogs},
    )


@router.get("/dialogs/{thread_id}", response_class=HTMLResponse)
async def dialog_detail_page(
    request: Request,
    thread_id: str,
    admin_ctx: AdminUiPageDep,
    admin_service: AdminServiceDep,
) -> HTMLResponse:
    """Render sanitized detail page for a single conversation thread."""
    try:
        detail = await admin_service.get_dialog_detail(thread_id)
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return templates.TemplateResponse(
        request,
        "admin/dialog_detail.html",
        {"actor": admin_ctx.actor, "active_tab": "dialogs", "detail": detail},
    )


@router.get("/dialogs/{thread_id}/panel", response_class=HTMLResponse)
async def dialog_detail_partial(
    request: Request,
    thread_id: str,
    _admin_ctx: AdminUiPageDep,
    admin_service: AdminServiceDep,
) -> HTMLResponse:
    """Return HTMX preview card for a dialog thread."""
    try:
        detail = await admin_service.get_dialog_detail(thread_id)
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return templates.TemplateResponse(
        request,
        "admin/_dialog_detail_card.html",
        {"detail": detail},
    )


# --- Tab 5: System & Audit ---
@router.get("/system", response_class=HTMLResponse)
async def system_page(
    request: Request,
    admin_ctx: AdminUiPageDep,
    admin_service: AdminServiceDep,
) -> HTMLResponse:
    """Render system telemetry and last 50 audit entries."""
    status = await admin_service.get_system_status()
    audit_entries = await admin_service.list_audit_entries(limit=50)
    return templates.TemplateResponse(
        request,
        "admin/system.html",
        {
            "actor": admin_ctx.actor,
            "active_tab": "system",
            "status": status,
            "audit_entries": audit_entries,
            "flash": None,
        },
    )


@router.post("/system/embeddings/warmup", response_class=HTMLResponse)
async def system_warmup_ui(
    request: Request,
    admin_ctx: AdminUiActionDep,
    admin_service: AdminServiceDep,
) -> HTMLResponse:
    """Force embeddings/Qdrant warmup from UI and refresh status + audit panel."""
    status = await admin_service.warmup_embeddings(
        actor=admin_ctx.actor,
        request_id=admin_ctx.request_id,
    )
    audit_entries = await admin_service.list_audit_entries(limit=50)
    return templates.TemplateResponse(
        request,
        "admin/_system_panel.html",
        {
            "status": status,
            "audit_entries": audit_entries,
            "flash": f"Прогрев выполнен. Текущий режим поиска: {status.retrieval_mode}.",
        },
    )
