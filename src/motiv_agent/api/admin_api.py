"""REST router for /admin/api/* protected by isolated admin auth and full audit logging."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from motiv_agent.api.admin_auth import AdminDep, require_admin
from motiv_agent.api.dependencies import AdminServiceDep
from motiv_agent.domain.admin_models import (
    AdminAuditEntryOut,
    AliasInfoOut,
    AliasSwitchRequest,
    CatalogRecordCreate,
    CatalogRecordOut,
    CatalogRecordUpdate,
    DialogDetailOut,
    DialogSummaryOut,
    FlagChunkRequest,
    HandoffAdminOut,
    HandoffStatusUpdate,
    KbChunkAdminOut,
    KbChunkUpsertRequest,
    KbSyncReportOut,
    KbSyncRequest,
    SystemStatusOut,
)
from motiv_agent.services.admin_service import AdminConflictError, AdminNotFoundError

router = APIRouter(
    prefix="/admin/api",
    tags=["admin-api"],
    dependencies=[Depends(require_admin)],
)


# --- 1. Catalog (Zero-RAG SQLite) ---
@router.get("/catalog", response_model=list[CatalogRecordOut])
async def list_catalog(
    admin_service: AdminServiceDep,
    entity_type: str | None = None,
    region: str | None = None,
    is_active: bool | None = None,
    q: str | None = None,
) -> list[CatalogRecordOut]:
    """List structured catalog records with optional filters."""
    return await admin_service.list_catalog(
        entity_type=entity_type,
        region=region,
        is_active=is_active,
        q=q,
    )


@router.post("/catalog", response_model=CatalogRecordOut, status_code=201)
async def create_catalog_record(
    payload: CatalogRecordCreate,
    admin_service: AdminServiceDep,
    admin_ctx: AdminDep,
) -> CatalogRecordOut:
    """Create a new catalog record in SQLite and record audit."""
    try:
        return await admin_service.create_catalog_record(
            payload,
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
    except AdminConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.patch("/catalog/{record_id}", response_model=CatalogRecordOut)
async def update_catalog_record(
    record_id: str,
    payload: CatalogRecordUpdate,
    admin_service: AdminServiceDep,
    admin_ctx: AdminDep,
) -> CatalogRecordOut:
    """Update catalog price, effective date, status, or footnotes without touching Qdrant."""
    try:
        return await admin_service.update_catalog_record(
            record_id,
            payload,
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- 2. Knowledge Base & Qdrant ---
@router.get("/kb/chunks", response_model=list[KbChunkAdminOut])
async def list_kb_chunks(
    admin_service: AdminServiceDep,
    category: str | None = None,
    region: str | None = None,
    tariff: str | None = None,
    is_active: bool | None = None,
    needs_review: bool | None = None,
) -> list[KbChunkAdminOut]:
    """List parent KB chunks with metadata and review filters."""
    return await admin_service.list_kb_chunks(
        category=category,
        region=region,
        tariff=tariff,
        is_active=is_active,
        needs_review=needs_review,
    )


@router.put("/kb/chunks/{parent_chunk_id}", response_model=KbChunkAdminOut)
async def upsert_kb_chunk(
    parent_chunk_id: str,
    payload: KbChunkUpsertRequest,
    admin_service: AdminServiceDep,
    admin_ctx: AdminDep,
) -> KbChunkAdminOut:
    """Create or edit a KB parent chunk and optionally trigger incremental Qdrant sync."""
    return await admin_service.upsert_kb_chunk(
        parent_chunk_id,
        payload,
        actor=admin_ctx.actor,
        request_id=admin_ctx.request_id,
    )


@router.post("/kb/sync", response_model=KbSyncReportOut)
async def sync_kb(
    payload: KbSyncRequest,
    admin_service: AdminServiceDep,
    admin_ctx: AdminDep,
) -> KbSyncReportOut:
    """Run incremental SHA-256 sync or blue-green full rebuild with alias switch."""
    return await admin_service.sync_kb(
        payload,
        actor=admin_ctx.actor,
        request_id=admin_ctx.request_id,
    )


@router.get("/kb/aliases", response_model=AliasInfoOut)
async def get_kb_aliases(admin_service: AdminServiceDep) -> AliasInfoOut:
    """Return active KB alias target and all versioned Qdrant collections."""
    return await admin_service.get_kb_aliases()


@router.post("/kb/aliases/switch", response_model=AliasInfoOut)
async def switch_kb_alias(
    payload: AliasSwitchRequest,
    admin_service: AdminServiceDep,
    admin_ctx: AdminDep,
) -> AliasInfoOut:
    """Atomically switch or roll back active KB alias to an existing collection."""
    try:
        return await admin_service.switch_kb_alias(
            payload,
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- 3. Handoff Escalations ---
@router.get("/handoffs", response_model=list[HandoffAdminOut])
async def list_handoffs(
    admin_service: AdminServiceDep,
    status: Literal["OPEN", "IN_PROGRESS", "RESOLVED"] | None = None,
    reason: str | None = None,
    priority: Literal["LOW", "MEDIUM", "HIGH"] | None = None,
) -> list[HandoffAdminOut]:
    """List escalation queue tickets with masked subscriber MSISDNs."""
    return await admin_service.list_handoffs(
        status=status,
        reason=reason,
        priority=priority,
    )


@router.patch("/handoffs/{ticket_id}/status", response_model=HandoffAdminOut)
async def update_handoff_status(
    ticket_id: str,
    payload: HandoffStatusUpdate,
    admin_service: AdminServiceDep,
    admin_ctx: AdminDep,
) -> HandoffAdminOut:
    """Update operator status for a handoff ticket."""
    try:
        return await admin_service.update_handoff_status(
            ticket_id,
            payload,
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/handoffs/{ticket_id}/flag-chunk", response_model=HandoffAdminOut)
async def flag_handoff_chunk(
    ticket_id: str,
    payload: FlagChunkRequest,
    admin_service: AdminServiceDep,
    admin_ctx: AdminDep,
) -> HandoffAdminOut:
    """Flag a KB parent chunk as needs_review=True from an escalation ticket."""
    try:
        return await admin_service.flag_handoff_chunk(
            ticket_id,
            payload,
            actor=admin_ctx.actor,
            request_id=admin_ctx.request_id,
        )
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- 4. Read-only Dialog Inspector ---
@router.get("/dialogs", response_model=list[DialogSummaryOut])
async def list_dialogs(admin_service: AdminServiceDep) -> list[DialogSummaryOut]:
    """List conversation threads (read-only) with masked MSISDNs."""
    return await admin_service.list_dialogs()


@router.get("/dialogs/{thread_id}", response_model=DialogDetailOut)
async def get_dialog_detail(
    thread_id: str,
    admin_service: AdminServiceDep,
) -> DialogDetailOut:
    """Inspect sanitized conversation state, ActionService statuses, and grounding trace."""
    try:
        return await admin_service.get_dialog_detail(thread_id)
    except AdminNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- 5. System Status & Audit ---
@router.get("/system/status", response_model=SystemStatusOut)
async def get_system_status(admin_service: AdminServiceDep) -> SystemStatusOut:
    """Return extended Qdrant, alias, retrieval_mode, model, and error telemetry."""
    return await admin_service.get_system_status()


@router.post("/system/embeddings/warmup", response_model=SystemStatusOut)
async def warmup_embeddings(
    admin_service: AdminServiceDep,
    admin_ctx: AdminDep,
) -> SystemStatusOut:
    """Force immediate embedding/Qdrant warmup outside retry cooldown."""
    return await admin_service.warmup_embeddings(
        actor=admin_ctx.actor,
        request_id=admin_ctx.request_id,
    )


@router.get("/audit", response_model=list[AdminAuditEntryOut])
async def list_audit_entries(
    admin_service: AdminServiceDep,
    action: str | None = None,
    target_type: str | None = None,
    limit: int = Query(default=50, ge=1, le=500),
) -> list[AdminAuditEntryOut]:
    """Read admin audit log entries newest first."""
    return await admin_service.list_audit_entries(
        action=action,
        target_type=target_type,
        limit=limit,
    )
