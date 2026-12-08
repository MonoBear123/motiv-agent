"""Pure Python + Pydantic domain schemas, enums, and state definitions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ThreadOwnershipError(PermissionError):
    """Raised when authenticated_msisdn does not own the requested thread_id."""


class ActionStatusConflictError(RuntimeError):
    """Raised when an atomic status update conflicts with concurrent/current DB state."""

    def __init__(
        self,
        *,
        action_id: str,
        expected_status: ActionStatus | None,
        current_status: ActionStatus | None,
        message: str | None = None,
    ) -> None:
        self.action_id = action_id
        self.expected_status = expected_status
        self.current_status = current_status
        detail = message or (
            f"Status conflict for action {action_id!r}: expected={expected_status}, "
            f"actual={current_status}."
        )
        super().__init__(detail)


class DuplicateActiveActionError(RuntimeError):
    """Raised when attempting to insert a second active PendingAction for a thread."""

    def __init__(
        self,
        *,
        thread_id: str,
        existing_action: PendingAction | None = None,
    ) -> None:
        self.thread_id = thread_id
        self.existing_action = existing_action
        super().__init__(f"Active pending action already exists for thread {thread_id!r}.")


class DialogPhase(StrEnum):
    """Canonical conversation phase for routing and short-reply interpretation."""

    IDLE = "IDLE"
    CLARIFYING = "CLARIFYING"
    DIAGNOSING = "DIAGNOSING"
    INFO_PROVIDED = "INFO_PROVIDED"
    AWAITING_SMS = "AWAITING_SMS"
    HANDOFF_DONE = "HANDOFF_DONE"


class ActionStatus(StrEnum):
    """Lifecycle states for a pending mutating subscriber action."""

    PROPOSED = "PROPOSED"
    AWAITING_SMS = "AWAITING_SMS"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"
    CANCELLED = "CANCELLED"


class PolicyDecision(StrEnum):
    """Deterministic routing outcome produced by PolicyEngine."""

    READ = "READ"
    CLARIFY = "CLARIFY"
    DIAGNOSE = "DIAGNOSE"
    CONFIRM_AND_ACT = "CONFIRM_AND_ACT"
    HANDOFF = "HANDOFF"


class OperationType(StrEnum):
    """Normalized operation requested by subscriber, extracted by RouterPort."""

    CHECK_TARIFF_PRICE = "CHECK_TARIFF_PRICE"
    CHECK_ROAMING_PRICE = "CHECK_ROAMING_PRICE"
    GET_FAQ_INSTRUCTION = "GET_FAQ_INSTRUCTION"
    RECONCILE_PAYMENT = "RECONCILE_PAYMENT"
    CHECK_CHARGES = "CHECK_CHARGES"
    REQUEST_REFUND = "REQUEST_REFUND"
    CHECK_BLOCK_REASON = "CHECK_BLOCK_REASON"
    BLOCK_SIM = "BLOCK_SIM"
    ACTIVATE_OPTION = "ACTIVATE_OPTION"
    DEACTIVATE_OPTION = "DEACTIVATE_OPTION"
    ENABLE_CONTENT_BLOCK = "ENABLE_CONTENT_BLOCK"
    ACTIVATE_PROMISED_PAYMENT = "ACTIVATE_PROMISED_PAYMENT"
    CHECK_BALANCE = "CHECK_BALANCE"
    CHECK_CURRENT_TARIFF = "CHECK_CURRENT_TARIFF"
    CHECK_PACKAGES = "CHECK_PACKAGES"
    CHECK_ACTIVE_OPTIONS = "CHECK_ACTIVE_OPTIONS"
    SMALL_TALK = "SMALL_TALK"
    REQUEST_OPERATOR = "REQUEST_OPERATOR"
    DIAGNOSE_ISSUE = "DIAGNOSE_ISSUE"
    CANCEL_ACTION = "CANCEL_ACTION"
    UNKNOWN = "UNKNOWN"


class AttachmentKind(StrEnum):
    """Classified category of a subscriber-supplied attachment."""

    PAYMENT_RECEIPT = "PAYMENT_RECEIPT"
    ERROR_SCREENSHOT = "ERROR_SCREENSHOT"
    NETWORK_SCREENSHOT = "NETWORK_SCREENSHOT"
    DOCUMENT = "DOCUMENT"
    UNKNOWN = "UNKNOWN"


class PaymentMatchStatus(StrEnum):
    """Deterministic billing payment reconciliation outcomes."""

    MATCHED = "MATCHED"
    PENDING = "PENDING"
    AMBIGUOUS = "AMBIGUOUS"
    NOT_FOUND = "NOT_FOUND"
    WRONG_RECIPIENT = "WRONG_RECIPIENT"


class OperationStatusEnum(StrEnum):
    """Status returned by operator billing operation-status reconciliation."""

    COMPLETED = "COMPLETED"
    PENDING = "PENDING"
    FAILED = "FAILED"
    NOT_FOUND = "NOT_FOUND"
    PRICE_CHANGED = "PRICE_CHANGED"


class GroundingStatus(StrEnum):
    """Outcome of deterministic metadata validation over catalog/KB results."""

    GROUNDED = "GROUNDED"
    MISSING_SLOT = "MISSING_SLOT"
    NO_GROUNDED_DATA = "NO_GROUNDED_DATA"


class DialogMessage(BaseModel):
    """Serializable chat message stored in AgentState."""

    role: Literal["user", "assistant", "system"]
    content: str


def _coerce_message(item: DialogMessage | dict[str, Any] | Any) -> DialogMessage:
    if isinstance(item, DialogMessage):
        return item
    if isinstance(item, dict):
        role = item.get("role") or item.get("type") or "user"
        if role == "human":
            role = "user"
        elif role == "ai":
            role = "assistant"
        return DialogMessage(role=role, content=str(item.get("content", "")))
    role_attr = getattr(item, "role", None) or getattr(item, "type", "user")
    if role_attr == "human":
        role_attr = "user"
    elif role_attr == "ai":
        role_attr = "assistant"
    return DialogMessage(role=role_attr, content=str(getattr(item, "content", item)))


def merge_messages(
    existing: list[DialogMessage],
    updates: Sequence[DialogMessage | dict[str, Any] | Any],
) -> list[DialogMessage]:
    """LangGraph reducer that appends coerced messages cleanly."""
    result = list(existing)
    for item in updates:
        result.append(_coerce_message(item))
    return result


class GeoContext(BaseModel):
    """Separated home region and current travel/roaming geography slots."""

    home_region: str | None = None
    current_location: str | None = None
    roaming_country: str | None = None


def merge_geo_context(existing: GeoContext, update: GeoContext | None) -> GeoContext:
    """LangGraph reducer merging GeoContext fields without clobbering existing values."""
    if update is None:
        return existing
    return GeoContext(
        home_region=update.home_region if update.home_region is not None else existing.home_region,
        current_location=(
            update.current_location
            if update.current_location is not None
            else existing.current_location
        ),
        roaming_country=(
            update.roaming_country
            if update.roaming_country is not None
            else existing.roaming_country
        ),
    )


class DiagnosticSlots(BaseModel):
    """Typed troubleshooting facts collected during diagnostics."""

    calls_working: bool | None = None
    mobile_data_on: bool | None = None
    balance_ok: bool | None = None
    network_mode: str | None = None
    after_trip: bool | None = None
    sim_status: str | None = None
    issue_category: Literal["internet", "charges", "voice_sms", "roaming", "general"] | None = None
    gb_left: float | None = None
    speed_throttled: bool | None = None
    has_active_incident: bool | None = None
    active_subscriptions_count: int | None = None
    roaming_data_on: bool | None = None
    screenshot_summary: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ExtractedSlots(BaseModel):
    """Structured slots extracted by RouterPort from user utterance and dialog context."""

    tariff_name: str | None = None
    option_name: str | None = None
    option_id: str | None = None
    home_region: str | None = None
    current_location: str | None = None
    roaming_country: str | None = None
    ussd_query: str | None = None
    diagnostic_fact: str | None = None
    extracted_msisdn: str | None = None
    transaction_id: str | None = None
    payment_time: str | None = None
    payment_date: str | None = None
    amount_rub: float | None = None
    short_reply_intent: Literal["AFFIRM", "DENY", "NONE"] = "NONE"

    @field_validator("short_reply_intent", mode="before")
    @classmethod
    def _coerce_short_reply_intent(cls, value: Any) -> str:
        if value is None or str(value).strip() == "":
            return "NONE"
        return str(value)


class RouterOutput(BaseModel):
    """Structured Output contract for LLM/Stub router (never makes policy decisions)."""

    intent: str
    requested_operation: OperationType
    slots: ExtractedSlots = Field(default_factory=ExtractedSlots)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    missing_slots: list[str] = Field(default_factory=list)


class CatalogRecord(BaseModel):
    """Structured tariff, option, roaming, or USSD entry from SQLite catalog."""

    record_id: str
    entity_type: Literal["tariff", "option", "roaming", "ussd"]
    name: str
    region: str | None = None
    roaming_country: str | None = None
    price_rub: float | None = None
    billing_period: str | None = None
    ussd_code: str | None = None
    effective_date: str
    is_active: bool = True
    footnotes: list[str] = Field(default_factory=list)


class ChunkMetadata(BaseModel):
    """Metadata attached to a knowledge base chunk for deterministic grounding checks."""

    category: str
    tariff: str | None = None
    region: str | None = None
    roaming_country: str | None = None
    effective_date: str = ""
    effective_from: str = ""
    valid_until: str | None = None
    is_active: bool = True
    footnotes: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _sync_effective_dates(cls, data: Any) -> Any:
        if isinstance(data, dict):
            eff_from = data.get("effective_from")
            eff_date = data.get("effective_date")
            if eff_from and not eff_date:
                return {**data, "effective_date": eff_from}
            if eff_date and not eff_from:
                return {**data, "effective_from": eff_date}
        return data

    @model_validator(mode="after")
    def _require_effective_date(self) -> ChunkMetadata:
        if not (self.effective_from or self.effective_date):
            raise ValueError("Either effective_from or effective_date must be provided.")
        if not self.effective_from:
            self.effective_from = self.effective_date
        if not self.effective_date:
            self.effective_date = self.effective_from
        return self


class RetrievedChunk(BaseModel):
    """Knowledge base chunk returned by RetrieverPort (supports Parent-Document fields)."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float = 0.0
    bm25_score: float = 0.0
    semantic_score: float = 0.0
    metadata: ChunkMetadata
    contextual_prefix: str | None = None
    synthetic_questions: list[str] = Field(default_factory=list)

    @property
    def effective_from(self) -> str:
        """ISO start date of chunk validity."""
        return self.metadata.effective_from

    @property
    def valid_until(self) -> str | None:
        """Optional ISO end date of chunk validity (None means open-ended)."""
        return self.metadata.valid_until


KBChunk = RetrievedChunk


def compute_chunk_hash(chunk: RetrievedChunk) -> str:
    """Compute canonical SHA-256 content hash over all significant fields of a KBChunk."""
    meta = chunk.metadata
    payload = {
        "text": chunk.text,
        "title": chunk.title,
        "contextual_prefix": chunk.contextual_prefix,
        "synthetic_questions": list(chunk.synthetic_questions),
        "category": meta.category,
        "tariff": meta.tariff,
        "region": meta.region,
        "roaming_country": meta.roaming_country,
        "effective_from": meta.effective_from,
        "valid_until": meta.valid_until,
        "is_active": meta.is_active,
        "footnotes": list(meta.footnotes),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class KbSyncRecord(BaseModel):
    """Persisted KB chunk hash entry in SQLite kb_sync_state table."""

    parent_chunk_id: str
    content_hash: str
    updated_at: str


class SyncReport(BaseModel):
    """Summary returned by KbSyncService.sync_incremental."""

    added: int = 0
    updated: int = 0
    deleted: int = 0
    unchanged: int = 0
    total_points_upserted: int = 0


class RebuildReport(BaseModel):
    """Summary returned by KbSyncService.rebuild_blue_green."""

    collection_name: str
    alias_name: str
    total_chunks: int
    total_points_upserted: int
    version_tag: str
    switched_at: str


class RetrievalFilters(BaseModel):
    """Pre-filter criteria applied before ranking KB chunks."""

    category: str | None = None
    tariff: str | None = None
    region: str | None = None
    roaming_country: str | None = None
    active_only: bool = True


class GroundingResult(BaseModel):
    """Validated knowledge lookup outcome passed into response generation."""

    status: GroundingStatus
    missing_slot: str | None = None
    catalog_records: list[CatalogRecord] = Field(default_factory=list)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    footnotes: list[str] = Field(default_factory=list)
    summary_text: str = ""
    reason: str = ""


class ReceiptAttachment(BaseModel):
    """Transient attachment payload accepted at API/service boundary; never stored in AgentState."""

    attachment_id: str
    filename: str
    mime_type: str
    content_base64: str


class AttachmentMetadata(BaseModel):
    """Safe attachment metadata stored in AgentState without raw binary/base64 bytes."""

    attachment_id: str
    filename: str
    mime_type: str


class ReceiptData(BaseModel):
    """Structured fields extracted from a payment receipt attachment."""

    amount_rub: float | None = None
    payment_date: str | None = None
    payment_time: str | None = None
    recipient_name: str | None = None
    recipient_msisdn: str | None = None
    transaction_id: str | None = None
    unreadable_fields: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractedAttachment(BaseModel):
    """Unified extracted payload from image/PDF/document/CSV/DOCX/XLSX attachments."""

    kind: AttachmentKind = AttachmentKind.UNKNOWN
    receipt: ReceiptData | None = None
    extracted_text: str = ""
    error_code: str | None = None
    error_summary: str | None = None
    network_indicator: str | None = None
    roaming_enabled: bool | None = None
    detected_entities: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("extracted_text", mode="before")
    @classmethod
    def _cap_extracted_text(cls, value: Any) -> str:
        if value is None:
            return ""
        text = str(value)
        return text[:2000]


class PaymentReconciliationResult(BaseModel):
    """Outcome of reconciling a receipt against authenticated_msisdn payments."""

    status: PaymentMatchStatus
    matched_payment_id: str | None = None
    candidate_count: int = 0
    reason: str


class ReceiptOutcome(BaseModel):
    """Service-layer decision returned by ReceiptService."""

    status: PaymentMatchStatus | None = None
    needs_clarify: bool = False
    needs_handoff: bool = False
    pending_question: str | None = None
    handoff_reason: str | None = None
    receipt_data: ReceiptData | None = None
    reconciliation: PaymentReconciliationResult | None = None
    reply: str


class PendingAction(BaseModel):
    """Immutable-terms offer and idempotent execution state persisted in SQLite."""

    action_id: str
    thread_id: str
    msisdn: str
    option_id: str
    action_type: Literal[
        "ACTIVATE_OPTION",
        "DEACTIVATE_OPTION",
        "ENABLE_CONTENT_BLOCK",
        "ACTIVATE_PROMISED_PAYMENT",
    ] = "ACTIVATE_OPTION"
    offer_id: str = ""
    expected_price_rub: float = 0.0
    terms_snapshot: dict[str, Any]
    terms_hash: str
    idempotency_key: str
    status: ActionStatus = ActionStatus.PROPOSED
    requires_sms: bool = True
    expires_at: datetime
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    result_summary: str | None = None


def compute_terms_hash(
    *,
    msisdn: str,
    option_id: str,
    offer_id: str = "",
    expected_price_rub: float = 0.0,
    terms_snapshot: dict[str, Any],
) -> str:
    """Compute deterministic SHA-256 digest of offer terms bound to MSISDN and price."""
    canonical = json.dumps(
        {
            "msisdn": msisdn,
            "option_id": option_id,
            "offer_id": offer_id,
            "expected_price_rub": expected_price_rub,
            "terms_snapshot": terms_snapshot,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class HandoffPayload(BaseModel):
    """Structured escalation card passed to human support and ticket log."""

    handoff_reason: str
    user_goal: str
    collected_facts: dict[str, Any] = Field(default_factory=dict)
    completed_checks: list[str] = Field(default_factory=list)
    open_question: str | None = None
    ticket_confirmation: str | None = None


class DocChunk(BaseModel):
    """Legacy knowledge fragment model kept for compatibility."""

    chunk_id: str
    title: str = ""
    content: str
    tariff: str | None = None
    home_region: str | None = None
    roaming_country: str | None = None
    is_active: bool = True
    effective_date: str | None = None
    footnotes: list[str] = Field(default_factory=list)
    score: float = 0.0


class NLUOutput(BaseModel):
    """Legacy NLU classification output kept compatible alongside RouterOutput."""

    intent: str
    requested_operation: str
    option_id: str | None = None
    extracted_msisdn: str | None = None
    short_reply: Literal["yes", "no", "cancel"] | None = None
    is_topic_change: bool = False
    geo_updates: GeoContext | None = None
    diagnostic_updates: DiagnosticSlots | None = None
    confidence: float = 1.0
    clarify_hint: str | None = None


class PolicyEvaluation(BaseModel):
    """Deterministic output produced by PolicyEngine."""

    decision: PolicyDecision
    action_kind: Literal[
        "none",
        "propose",
        "request_sms",
        "execute_otp",
        "reconcile_executing",
        "cancel",
    ] = "none"
    handoff_reason: str | None = None
    clarify_question: str | None = None
    pending_question: str | None = None
    cancel_stale_action: bool = False
    reason_note: str = ""


class SubscriberProfile(BaseModel):
    """Live subscriber account snapshot fetched by authenticated_msisdn."""

    msisdn: str
    home_region: str
    tariff_id: str
    tariff_name: str
    balance_rub: float
    sim_status: Literal["ACTIVE", "BLOCKED_DEBT", "BLOCKED_USER", "BLOCKED_LOST"]
    block_reason: str | None = None
    active_options: list[str] = Field(default_factory=list)
    fetched_at: datetime


class PackageRemainders(BaseModel):
    """Remaining data/voice/SMS allowances for a subscriber."""

    gb_left: float
    gb_total: float
    minutes_left: int
    sms_left: int
    speed_throttled: bool = False
    renews_at: str | None = None


class ActiveSubscription(BaseModel):
    """Paid third-party content or partner subscription linked to subscriber."""

    subscription_id: str
    title: str
    price_rub_per_day: float
    provider: str
    activated_at: datetime


class NetworkIncident(BaseModel):
    """Active regional network incident / maintenance record."""

    incident_id: str
    region: str
    affected_services: list[str]
    description: str
    eta: str | None = None


class BillingCharge(BaseModel):
    """Single billing debit record for live charge verification."""

    charge_id: str
    amount_rub: float
    description: str
    charged_at: datetime
    status: str


class OptionOffer(BaseModel):
    """Structured option/package terms returned from billing/catalog."""

    option_id: str
    offer_id: str = ""
    title: str
    price_rub: float
    billing_period: str
    description: str = ""


class ActivateOptionResult(BaseModel):
    """Response from activating a subscriber option."""

    idempotency_key: str
    option_id: str
    offer_id: str = ""
    status: OperationStatusEnum
    charged_rub: float = 0.0
    new_balance_rub: float = 0.0
    current_price_rub: float | None = None
    detail: str | None = None


class OperationStatusResult(BaseModel):
    """Idempotent reconciliation result for an operation key."""

    idempotency_key: str
    status: OperationStatusEnum
    option_id: str | None = None
    charged_rub: float | None = None
    detail: str | None = None


class PaymentRecord(BaseModel):
    """Live payment gateway record used for receipt reconciliation."""

    payment_id: str
    msisdn: str
    amount_rub: float
    paid_at: datetime
    status: Literal["CREDITED", "PENDING"]
    transaction_id: str | None = None


class TicketResult(BaseModel):
    """Result from idempotent support ticket creation."""

    ticket_id: str
    idempotency_key: str
    created: bool


class AgentState(BaseModel):
    """LangGraph serializable state; contains zero dependencies or DB connections."""

    authenticated_msisdn: str = ""
    thread_id: str = ""
    messages: Annotated[list[DialogMessage], merge_messages] = Field(default_factory=list)
    summary: str | None = None
    dialog_phase: DialogPhase = DialogPhase.IDLE
    pending_question: str | None = None
    intent: str = ""
    requested_operation: str = ""
    policy_decision: PolicyDecision | None = None
    policy_evaluation: PolicyEvaluation | None = None
    geo_context: Annotated[GeoContext, merge_geo_context] = Field(default_factory=GeoContext)
    diagnostic_slots: DiagnosticSlots = Field(default_factory=DiagnosticSlots)
    known_tariff: str | None = None
    attachment_meta: AttachmentMetadata | None = None
    attachment_data: ReceiptData | None = None
    extracted_attachment: ExtractedAttachment | None = None
    has_new_attachment: bool = False
    receipt_flow_active: bool = False
    receipt_id: str | None = None
    reconciliation_result: PaymentReconciliationResult | None = None
    retrieved_docs: list[RetrievedChunk] = Field(default_factory=list)
    grounding_result: GroundingResult | None = None
    pending_action: PendingAction | None = None
    handoff_payload: HandoffPayload | None = None
    turn_handoff: HandoffPayload | None = None
    turn_reply: str = ""
    pending_handoff_reason: str | None = None
    pending_handoff_goal: str | None = None
    router_output: RouterOutput | None = None
    nlu_output: NLUOutput | None = None
    draft_reply: str = ""
    last_response: str = ""
    completed_checks: list[str] = Field(default_factory=list)
    processed_message_count: int = 0
    input_rejected: bool = False


class ActionOutcome(BaseModel):
    """Domain result returned by ActionService for graph and unit-test consumption."""

    pending_action: PendingAction | None = None
    dialog_phase: DialogPhase
    pending_question: str | None = None
    reply: str
    completed_check: str | None = None


class HandoffOutcome(BaseModel):
    """Domain result returned by HandoffService after idempotent ticket handling."""

    success: bool
    dialog_phase: DialogPhase
    pending_question: str | None = None
    handoff_payload: HandoffPayload | None = None
    reply: str


class ChatTurnRequest(BaseModel):
    """Shared chat turn request model used by ChatService and FastAPI routes."""

    thread_id: str = Field(min_length=1)
    authenticated_msisdn: str = Field(min_length=1)
    message: str | None = None
    otp_code: str | None = None
    home_region: str | None = None
    attachment: ReceiptAttachment | None = None
    client_message_id: str | None = None


class ChatTurnResponse(BaseModel):
    """Shared chat turn response model returned by ChatService and FastAPI routes."""

    thread_id: str
    reply: str
    dialog_phase: DialogPhase
    pending_question: str | None = None
    policy_decision: PolicyDecision | None = None
    action_status: ActionStatus | None = None
    ticket_id: str | None = None
    handoff_payload: HandoffPayload | None = None
    pending_action: PendingAction | None = None
    retrieved_docs: list[RetrievedChunk] = Field(default_factory=list)
    grounding_result: GroundingResult | None = None
    reconciliation_result: PaymentReconciliationResult | None = None
    attachment_data: ReceiptData | None = None
    extracted_attachment: ExtractedAttachment | None = None
