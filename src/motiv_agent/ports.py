"""Hexagonal port interfaces (typing.Protocol) for Motiv AI agent."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, Protocol, runtime_checkable

from motiv_agent.domain.admin_models import (
    AdminAuditEntryOut,
    HandoffAdminOut,
    StoredKbChunk,
)
from motiv_agent.domain.schemas import (
    ActionStatus,
    ActivateOptionResult,
    ActiveSubscription,
    BillingCharge,
    CatalogRecord,
    DialogPhase,
    ExtractedAttachment,
    GeoContext,
    GroundingResult,
    HandoffPayload,
    KbSyncRecord,
    NetworkIncident,
    NLUOutput,
    OperationStatusResult,
    OperationType,
    OptionOffer,
    PackageRemainders,
    PaymentReconciliationResult,
    PaymentRecord,
    PendingAction,
    ReceiptAttachment,
    ReceiptData,
    RetrievalFilters,
    RetrievedChunk,
    RouterOutput,
    SubscriberProfile,
    TicketResult,
)


@runtime_checkable
class BillingPort(Protocol):
    """Operator billing / subscriber live-data and option activation contract."""

    async def get_subscriber_profile(self, msisdn: str) -> SubscriberProfile:
        """Fetch live subscriber profile strictly by authenticated MSISDN."""
        ...

    async def get_recent_charges(self, msisdn: str, limit: int = 10) -> list[BillingCharge]:
        """Fetch recent billing debits strictly by authenticated MSISDN."""
        ...

    async def get_option_offer(self, option_id: str) -> OptionOffer | None:
        """Return exact option offer pricing and period from operator catalog."""
        ...

    async def send_otp(self, msisdn: str, action_id: str) -> str:
        """Initiate SMS OTP delivery for an action; returns delivery reference."""
        ...

    async def verify_otp(self, msisdn: str, action_id: str, otp_code: str) -> bool:
        """Verify an out-of-band OTP code against an action challenge."""
        ...

    async def activate_option(
        self,
        msisdn: str,
        option_id: str,
        idempotency_key: str,
        offer_id: str,
        expected_price_rub: float,
    ) -> ActivateOptionResult:
        """Apply option and debit subscriber idempotently, verifying expected_price_rub."""
        ...

    async def get_operation_status(self, idempotency_key: str) -> OperationStatusResult:
        """Check actual billing operation outcome for an idempotency_key."""
        ...

    async def find_payments(
        self,
        msisdn: str,
        amount_rub: float | None = None,
    ) -> list[PaymentRecord]:
        """Look up payment gateway records strictly by authenticated MSISDN."""
        ...

    async def reconcile_payment(
        self,
        authenticated_msisdn: str,
        amount_rub: float,
        payment_date: str,
        transaction_id: str | None = None,
        payment_time: str | None = None,
    ) -> PaymentReconciliationResult:
        """Reconcile receipt fields against payments strictly for authenticated_msisdn."""
        ...

    async def get_package_remainders(self, msisdn: str) -> PackageRemainders:
        """Fetch remaining GB, minutes, SMS and speed throttling flag by authenticated MSISDN."""
        ...

    async def get_active_subscriptions(self, msisdn: str) -> list[ActiveSubscription]:
        """Fetch active paid content/partner subscriptions strictly by authenticated MSISDN."""
        ...

    async def get_network_incidents(self, region: str) -> list[NetworkIncident]:
        """Fetch active network incidents/outages affecting the given region."""
        ...

    async def deactivate_option(
        self,
        msisdn: str,
        option_id: str,
        idempotency_key: str,
    ) -> ActivateOptionResult:
        """Idempotently deactivate an option or paid subscription for subscriber."""
        ...

    async def enable_content_block(
        self,
        msisdn: str,
        idempotency_key: str,
    ) -> ActivateOptionResult:
        """Idempotently enable free paid-content block for subscriber."""
        ...

    async def activate_promised_payment(
        self,
        msisdn: str,
        idempotency_key: str,
        offer_id: str,
        expected_price_rub: float,
    ) -> ActivateOptionResult:
        """Idempotently activate promised payment with fee price lock."""
        ...


@runtime_checkable
class TicketPort(Protocol):
    """Idempotent operator handoff ticket registration contract."""

    async def create_ticket(
        self,
        idempotency_key: str,
        payload: HandoffPayload,
    ) -> TicketResult:
        """Create or retrieve a support ticket idempotently."""
        ...

    async def get_ticket(self, idempotency_key: str) -> TicketResult | None:
        """Look up an existing ticket by idempotency_key."""
        ...


@runtime_checkable
class ActionRepositoryPort(Protocol):
    """Persistence contract for pending_actions and tickets_log tables."""

    async def init_schema(self) -> None:
        """Ensure required SQLite tables and indexes exist."""
        ...

    async def ensure_thread_owner(self, thread_id: str, owner_msisdn: str) -> None:
        """Bind a new thread_id to owner_msisdn or raise ThreadOwnershipError on mismatch."""
        ...

    async def check_thread_owner(self, thread_id: str, owner_msisdn: str) -> None:
        """Verify existing thread_id belongs to owner_msisdn without creating ownership."""
        ...

    async def create_pending_action(self, action: PendingAction) -> PendingAction:
        """Persist a newly proposed PendingAction."""
        ...

    async def get_pending_action(self, action_id: str) -> PendingAction | None:
        """Retrieve a PendingAction by action_id."""
        ...

    async def get_active_action_for_thread(
        self,
        thread_id: str,
        msisdn: str | None = None,
    ) -> PendingAction | None:
        """Return latest non-terminal action for thread (scoped to msisdn when provided)."""
        ...

    async def get_latest_action_for_thread(
        self,
        thread_id: str,
        msisdn: str | None = None,
    ) -> PendingAction | None:
        """Return most recent action of any status for thread (scoped to msisdn when provided)."""
        ...

    async def list_actions_for_thread(self, thread_id: str) -> list[PendingAction]:
        """Return all persisted actions for a thread ordered newest first."""
        ...

    async def update_action_status(
        self,
        action_id: str,
        new_status: ActionStatus,
        *,
        expected_status: ActionStatus | None = None,
        msisdn: str | None = None,
        result_summary: str | None = None,
    ) -> PendingAction:
        """Transition action status atomically, validating expected_status and msisdn."""
        ...

    async def cancel_active_non_executing_actions(
        self,
        thread_id: str,
        msisdn: str | None = None,
    ) -> int:
        """Cancel PROPOSED/AWAITING_SMS actions for (thread_id, msisdn); never EXECUTING."""
        ...

    async def record_ticket(
        self,
        idempotency_key: str,
        thread_id: str,
        msisdn: str,
        ticket_id: str,
        payload: HandoffPayload,
    ) -> None:
        """Record confirmed ticket creation in tickets_log."""
        ...

    async def get_ticket_by_idempotency_key(self, idempotency_key: str) -> str | None:
        """Fetch previously recorded ticket_id for an idempotency_key."""
        ...

    async def get_processed_response(
        self,
        thread_id: str,
        client_message_id: str,
    ) -> str | None:
        """Fetch cached serialized ChatTurnResponse for (thread_id, client_message_id)."""
        ...

    async def save_processed_response(
        self,
        thread_id: str,
        client_message_id: str,
        response_json: str,
    ) -> None:
        """Persist serialized ChatTurnResponse idempotently for HTTP retries."""
        ...


@runtime_checkable
class CatalogPort(Protocol):
    """Structured SQLite catalog port for deterministic tariff/roaming/USSD lookups."""

    async def find_tariff_price(
        self,
        tariff_name: str,
        region: str | None = None,
        *,
        active_only: bool = True,
    ) -> list[CatalogRecord]:
        """Find tariff records matching tariff_name and optional region."""
        ...

    async def find_roaming_rate(
        self,
        roaming_country: str | None = None,
        *,
        active_only: bool = True,
    ) -> list[CatalogRecord]:
        """Find roaming rate records matching optional roaming_country."""
        ...

    async def find_ussd(
        self,
        query: str,
        *,
        active_only: bool = True,
    ) -> list[CatalogRecord]:
        """Find USSD command records matching query text or USSD code."""
        ...

    async def list_records(
        self,
        *,
        entity_type: str | None = None,
        region: str | None = None,
        is_active: bool | None = None,
        query: str | None = None,
    ) -> list[CatalogRecord]:
        """List catalog records matching optional admin filters."""
        ...

    async def get_record(self, record_id: str) -> CatalogRecord | None:
        """Fetch a single catalog record by record_id."""
        ...

    async def create_record(self, record: CatalogRecord) -> CatalogRecord:
        """Insert a new catalog record strictly (fails if record_id already exists)."""
        ...

    async def upsert_record(self, record: CatalogRecord) -> None:
        """Insert or update a catalog record idempotently by record_id."""
        ...


@runtime_checkable
class EmbeddingPort(Protocol):
    """Async embedding provider port decoupled from LLM router config."""

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts for indexing."""
        ...

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        ...


@runtime_checkable
class RetrieverPort(Protocol):
    """Knowledge base retrieval contract for Qdrant/BM25 hybrid search."""

    async def retrieve(
        self,
        query: str,
        filters: RetrievalFilters | None = None,
        top_k: int = 5,
        as_of_date: date | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant knowledge base chunks matching query and metadata filters."""
        ...


@runtime_checkable
class KbSyncRepositoryPort(Protocol):
    """Persistence contract for SQLite kb_sync_state table."""

    async def init_schema(self) -> None:
        """Create kb_sync_state table if missing."""
        ...

    async def get_all_states(self) -> dict[str, str]:
        """Return mapping of parent_chunk_id -> content_hash."""
        ...

    async def get_last_sync_at(self) -> str | None:
        """Return latest ISO timestamp from kb_sync_state or None."""
        ...

    async def upsert_states(self, records: Sequence[KbSyncRecord]) -> None:
        """Insert or update content hashes for synced parent_chunk_ids."""
        ...

    async def delete_states(self, parent_chunk_ids: Sequence[str]) -> None:
        """Remove rows for deleted parent_chunk_ids."""
        ...

    async def replace_all_states(self, records: Sequence[KbSyncRecord]) -> None:
        """Replace all kb_sync_state rows atomically after blue-green rebuild."""
        ...


@runtime_checkable
class RouterPort(Protocol):
    """Context-aware NLU router port using Structured Outputs or deterministic stub."""

    async def route(
        self,
        message: str,
        dialog_phase: DialogPhase,
        pending_question: str | None,
        known_slots: dict[str, Any],
        recent_messages: list[dict[str, str]],
    ) -> RouterOutput:
        """Classify message intent, requested_operation, and extract slots."""
        ...


@runtime_checkable
class ReceiptParserPort(Protocol):
    """Multimodal/OCR parser extracting ReceiptData from a ReceiptAttachment."""

    async def parse(self, attachment: ReceiptAttachment) -> ReceiptData:
        """Extract structured payment fields from an uploaded receipt attachment."""
        ...


@runtime_checkable
class DocumentExtractorPort(Protocol):
    """Universal attachment extractor supporting images, PDF, CSV, JSON, TXT, DOCX, XLSX."""

    async def extract(self, attachment: ReceiptAttachment) -> ExtractedAttachment:
        """Extract structured receipt, diagnostic, or document payload from attachment."""
        ...

    async def parse(self, attachment: ReceiptAttachment) -> ReceiptData:
        """Backward-compatible ReceiptParserPort entrypoint returning ReceiptData."""
        ...


@runtime_checkable
class ResponseGeneratorPort(Protocol):
    """Synthesize a concise, grounded Russian reply strictly from validated facts."""

    async def generate_grounded_reply(
        self,
        *,
        query: str,
        operation: OperationType,
        grounding: GroundingResult,
        recent_messages: list[dict[str, str]],
    ) -> str:
        """Synthesize a concise, grounded Russian reply strictly from validated facts."""
        ...


@runtime_checkable
class NLUPort(Protocol):
    """Legacy NLU port kept for Stage 1 compatibility."""

    async def parse(
        self,
        text: str,
        *,
        dialog_phase: DialogPhase,
        pending_question: str | None,
        geo_context: GeoContext,
        has_active_action: bool,
    ) -> NLUOutput:
        """Classify message intent, requested_operation, and extract typed slots."""
        ...


@runtime_checkable
class AuditLogPort(Protocol):
    """Persistence contract for admin_audit_log table."""

    async def init_schema(self) -> None:
        """Ensure admin_audit_log table and indexes exist."""
        ...

    async def record(
        self,
        *,
        actor: str,
        request_id: str,
        action: str,
        target_type: str,
        target_id: str,
        before: dict[str, Any] | None = None,
        after: dict[str, Any] | None = None,
    ) -> AdminAuditEntryOut:
        """Persist a single audit log entry atomically."""
        ...

    async def list_entries(
        self,
        *,
        action: str | None = None,
        target_type: str | None = None,
        limit: int = 50,
    ) -> list[AdminAuditEntryOut]:
        """List audit log entries newest first with optional action/target_type filters."""
        ...


@runtime_checkable
class KbStorePort(Protocol):
    """Persistence contract for editable parent KB chunks and review flags."""

    async def init_schema(self) -> None:
        """Ensure kb_chunks table exists."""
        ...

    async def seed_if_empty(self, chunks: Sequence[RetrievedChunk]) -> None:
        """Populate initial chunks only when kb_chunks table is empty."""
        ...

    async def list_chunks(
        self,
        *,
        category: str | None = None,
        region: str | None = None,
        tariff: str | None = None,
        is_active: bool | None = None,
        needs_review: bool | None = None,
    ) -> list[StoredKbChunk]:
        """Return stored KB parent chunks matching optional filters."""
        ...

    async def get_chunk(self, parent_chunk_id: str) -> StoredKbChunk | None:
        """Fetch a single stored KB chunk by parent_chunk_id."""
        ...

    async def upsert_chunk(self, chunk: StoredKbChunk) -> StoredKbChunk:
        """Create or update a stored KB parent chunk atomically."""
        ...

    async def set_needs_review(
        self,
        parent_chunk_id: str,
        *,
        needs_review: bool,
        comment: str | None = None,
    ) -> StoredKbChunk | None:
        """Update needs_review flag and review_comment for an existing KB chunk."""
        ...


@runtime_checkable
class HandoffRepositoryPort(Protocol):
    """Admin persistence contract for handoff queue inspection, status updates, and flags."""

    async def init_schema(self) -> None:
        """Ensure handoff metadata and chunk-flagging tables exist."""
        ...

    async def list_handoffs(
        self,
        *,
        status: str | None = None,
        reason: str | None = None,
        priority: str | None = None,
    ) -> list[HandoffAdminOut]:
        """List handoff tickets with masked MSISDNs and flagged chunk references."""
        ...

    async def get_handoff(self, ticket_id: str) -> HandoffAdminOut | None:
        """Fetch a single handoff ticket by ticket_id."""
        ...

    async def update_status(
        self,
        ticket_id: str,
        *,
        status: str,
        resolution_note: str | None = None,
    ) -> HandoffAdminOut | None:
        """Update operator status and optional resolution note for a handoff ticket."""
        ...

    async def flag_chunk(
        self,
        ticket_id: str,
        *,
        parent_chunk_id: str,
        comment: str,
    ) -> HandoffAdminOut | None:
        """Associate a flagged KB chunk_id and comment with a handoff ticket."""
        ...


@runtime_checkable
class ThreadOwnerPort(Protocol):
    """Read-only thread ownership listing contract for admin dialog inspection."""

    async def list_thread_owners(self) -> list[tuple[str, str, datetime]]:
        """Return (thread_id, owner_msisdn, created_at) tuples ordered newest first."""
        ...

    async def get_thread_owner(self, thread_id: str) -> str | None:
        """Return owner_msisdn for thread_id or None if unregistered."""
        ...


@runtime_checkable
class CheckpointerReaderPort(Protocol):
    """Read-only checkpoint state reader for admin dialog inspection."""

    async def list_thread_ids(self) -> list[str]:
        """List distinct thread_ids persisted in checkpointer storage."""
        ...

    async def get_thread_snapshot(
        self,
        thread_id: str,
    ) -> tuple[dict[str, Any], datetime | None] | None:
        """Return (state_values, updated_at) for thread_id, or None if no checkpoint."""
        ...
