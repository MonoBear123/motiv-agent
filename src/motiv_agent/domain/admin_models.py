"""Strict Pydantic request/response contracts for Admin REST API and AdminService."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from motiv_agent.domain.schemas import ChunkMetadata, RetrievedChunk


# --- 1. Catalog (SQLite, Zero-RAG) ---
class CatalogRecordCreate(BaseModel):
    """Request contract for creating a catalog record."""

    record_id: str = Field(min_length=2, max_length=128)
    entity_type: Literal["tariff", "option", "roaming", "ussd"]
    name: str = Field(min_length=1, max_length=200)
    region: str | None = None
    roaming_country: str | None = None
    price_rub: float | None = Field(default=None, ge=0.0)
    billing_period: str | None = None
    ussd_code: str | None = None
    effective_date: date
    is_active: bool = True
    footnotes: list[str] = Field(default_factory=list)


class CatalogRecordUpdate(BaseModel):
    """Partial update contract for catalog price, effective date, status, and footnotes."""

    name: str | None = None
    price_rub: float | None = Field(default=None, ge=0.0)
    billing_period: str | None = None
    ussd_code: str | None = None
    effective_date: date | None = None
    is_active: bool | None = None
    footnotes: list[str] | None = None


class CatalogRecordOut(CatalogRecordCreate):
    """Response contract for a catalog record."""


# --- 2. Knowledge Base and Qdrant ---
class KbChunkUpsertRequest(BaseModel):
    """Request contract for creating or editing a KB parent chunk."""

    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=10)
    category: str
    tariff: str | None = None
    region: str | None = None
    roaming_country: str | None = None
    effective_from: date
    valid_until: date | None = None
    is_active: bool = True
    footnotes: list[str] = Field(default_factory=list)
    synthetic_questions: list[str] = Field(default_factory=list)
    needs_review: bool = False
    sync_now: bool = True

    @model_validator(mode="after")
    def validate_dates(self) -> KbChunkUpsertRequest:
        """Ensure valid_until is not earlier than effective_from."""
        if self.valid_until is not None and self.valid_until < self.effective_from:
            raise ValueError("valid_until must be >= effective_from")
        return self


class KbChunkAdminOut(BaseModel):
    """Response contract for a KB parent chunk in admin endpoints."""

    parent_chunk_id: str
    doc_id: str
    title: str
    text: str
    category: str
    tariff: str | None = None
    region: str | None = None
    roaming_country: str | None = None
    effective_from: date
    valid_until: date | None = None
    is_active: bool
    footnotes: list[str]
    synthetic_questions: list[str]
    content_hash: str
    needs_review: bool = False


class StoredKbChunk(BaseModel):
    """Internal KB store representation preserving contextual_prefix and review metadata."""

    parent_chunk_id: str
    doc_id: str
    title: str
    text: str
    category: str
    tariff: str | None = None
    region: str | None = None
    roaming_country: str | None = None
    effective_from: date
    valid_until: date | None = None
    is_active: bool = True
    footnotes: list[str] = Field(default_factory=list)
    contextual_prefix: str | None = None
    synthetic_questions: list[str] = Field(default_factory=list)
    content_hash: str
    needs_review: bool = False
    review_comment: str | None = None
    updated_at: datetime

    def to_retrieved_chunk(self) -> RetrievedChunk:
        """Convert stored record to RetrievedChunk for RAG indexing and sync."""
        eff_iso = self.effective_from.isoformat()
        return RetrievedChunk(
            chunk_id=self.parent_chunk_id,
            doc_id=self.doc_id,
            title=self.title,
            text=self.text,
            contextual_prefix=self.contextual_prefix,
            synthetic_questions=list(self.synthetic_questions),
            metadata=ChunkMetadata(
                category=self.category,
                tariff=self.tariff,
                region=self.region,
                roaming_country=self.roaming_country,
                effective_date=eff_iso,
                effective_from=eff_iso,
                valid_until=self.valid_until.isoformat() if self.valid_until else None,
                is_active=self.is_active,
                footnotes=list(self.footnotes),
            ),
        )

    def to_admin_out(self) -> KbChunkAdminOut:
        """Project stored chunk into public KbChunkAdminOut response."""
        return KbChunkAdminOut(
            parent_chunk_id=self.parent_chunk_id,
            doc_id=self.doc_id,
            title=self.title,
            text=self.text,
            category=self.category,
            tariff=self.tariff,
            region=self.region,
            roaming_country=self.roaming_country,
            effective_from=self.effective_from,
            valid_until=self.valid_until,
            is_active=self.is_active,
            footnotes=list(self.footnotes),
            synthetic_questions=list(self.synthetic_questions),
            content_hash=self.content_hash,
            needs_review=self.needs_review,
        )


class KbSyncRequest(BaseModel):
    """Request contract for triggering KB sync or blue-green rebuild."""

    mode: Literal["incremental", "full_rebuild_alias"] = "incremental"
    dry_run: bool = False
    auto_augment: bool = False


class KbSyncReportOut(BaseModel):
    """Response contract reporting KB sync counts, target alias/collection, and timing."""

    mode: str
    dry_run: bool
    added: int
    updated: int
    deleted: int
    skipped: int
    collection_name: str
    alias_target: str
    duration_ms: int


class AliasInfoOut(BaseModel):
    """Current active Qdrant alias target and available versioned collections."""

    alias_name: str
    active_collection: str | None
    available_collections: list[str]


class AliasSwitchRequest(BaseModel):
    """Request contract for atomic alias switching or rollback."""

    target_collection: str = Field(min_length=1)
    reason: str = Field(min_length=3, max_length=300)


# --- 3. Handoff Escalation Queue ---
class HandoffAdminOut(BaseModel):
    """Response contract for an operator escalation ticket with masked MSISDN."""

    ticket_id: str
    thread_id: str
    masked_msisdn: str | None
    reason: str
    priority: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    status: Literal["OPEN", "IN_PROGRESS", "RESOLVED"] = "OPEN"
    user_goal: str
    has_receipt: bool = False
    receipt_status: str | None = None  # e.g. 'AMBIGUOUS', 'WRONG_RECIPIENT'
    flagged_chunk_ids: list[str] = Field(default_factory=list)
    created_at: datetime


class HandoffStatusUpdate(BaseModel):
    """Request contract for updating handoff ticket workflow status."""

    status: Literal["OPEN", "IN_PROGRESS", "RESOLVED"]
    resolution_note: str | None = None


class FlagChunkRequest(BaseModel):
    """Request contract for flagging a KB chunk as needing review from a handoff ticket."""

    parent_chunk_id: str = Field(min_length=1)
    comment: str = Field(min_length=3, max_length=500)


# --- 4. Read-only Dialog Inspector ---
class DialogSummaryOut(BaseModel):
    """Summary row for read-only conversation list."""

    thread_id: str
    masked_msisdn: str | None
    dialog_phase: str | None
    last_intent: str | None
    grounding_status: str | None
    active_action_status: str | None
    updated_at: datetime | None


class DialogDetailOut(BaseModel):
    """Sanitized detailed trace for a single conversation thread."""

    thread_id: str
    masked_msisdn: str | None
    dialog_phase: str | None
    pending_question: str | None
    known_slots: dict[str, Any]
    messages: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    last_grounding: dict[str, Any] | None


# --- 5. System Status and Audit Log ---
class SystemStatusOut(BaseModel):
    """Extended operational status of Qdrant, retriever mode, models, and error counters."""

    qdrant_mode: str
    qdrant_healthy: bool
    active_alias: str | None
    active_collection: str | None
    retrieval_mode: Literal["hybrid", "bm25_fallback", "disabled"]
    embedding_provider: str
    embedding_model: str
    llm_model: str
    last_sync_at: datetime | None
    external_error_counts: dict[str, int]


class AdminAuditEntryOut(BaseModel):
    """Audit log entry persisted for every mutating admin action."""

    audit_id: str
    created_at: datetime
    actor: str
    request_id: str
    action: str
    target_type: str
    target_id: str
    before_json: dict[str, Any] | None
    after_json: dict[str, Any] | None
