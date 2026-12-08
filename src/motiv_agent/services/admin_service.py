"""Application service orchestrating Admin API & UI over domain ports."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from motiv_agent.config import Settings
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
    StoredKbChunk,
    SystemStatusOut,
)
from motiv_agent.domain.masking import mask_msisdn, sanitize_dialog_payload
from motiv_agent.domain.schemas import CatalogRecord, GroundingResult, compute_chunk_hash
from motiv_agent.ports import (
    ActionRepositoryPort,
    AuditLogPort,
    CatalogPort,
    CheckpointerReaderPort,
    HandoffRepositoryPort,
    KbStorePort,
    RetrieverPort,
    ThreadOwnerPort,
)
from motiv_agent.repositories.catalog_repo import DuplicateCatalogRecordError
from motiv_agent.services.kb_sync_service import CollectionNotFoundError, KbSyncService


class AdminNotFoundError(LookupError):
    """Raised when a requested admin resource does not exist."""


class AdminConflictError(RuntimeError):
    """Raised when an admin create/update violates uniqueness or state constraints."""


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


class AdminService:
    """Thin operational facade delegating strictly through domain ports and KbSyncService."""

    def __init__(
        self,
        *,
        catalog: CatalogPort,
        kb_sync: KbSyncService | None,
        kb_store: KbStorePort,
        retriever: RetrieverPort,
        handoffs: HandoffRepositoryPort,
        actions: ActionRepositoryPort,
        thread_owners: ThreadOwnerPort,
        checkpointer_reader: CheckpointerReaderPort,
        audit_log: AuditLogPort,
        settings: Settings,
    ) -> None:
        self._catalog = catalog
        self._kb_sync = kb_sync
        self._kb_store = kb_store
        self._retriever = retriever
        self._handoffs = handoffs
        self._actions = actions
        self._thread_owners = thread_owners
        self._checkpointer_reader = checkpointer_reader
        self._audit_log = audit_log
        self._settings = settings

    # --- 1. Catalog (Zero-RAG SQLite) ---
    async def list_catalog(
        self,
        *,
        entity_type: str | None = None,
        region: str | None = None,
        is_active: bool | None = None,
        q: str | None = None,
    ) -> list[CatalogRecordOut]:
        """List structured catalog records matching optional filters."""
        records = await self._catalog.list_records(
            entity_type=entity_type,
            region=region,
            is_active=is_active,
            query=q,
        )
        return [self._catalog_to_out(rec) for rec in records]

    async def create_catalog_record(
        self,
        req: CatalogRecordCreate,
        *,
        actor: str = "admin",
        request_id: str | None = None,
    ) -> CatalogRecordOut:
        """Create a catalog record in SQLite and write CATALOG_CREATE audit."""
        domain_rec = CatalogRecord(
            record_id=req.record_id,
            entity_type=req.entity_type,
            name=req.name,
            region=req.region,
            roaming_country=req.roaming_country,
            price_rub=req.price_rub,
            billing_period=req.billing_period,
            ussd_code=req.ussd_code,
            effective_date=req.effective_date.isoformat(),
            is_active=req.is_active,
            footnotes=list(req.footnotes),
        )
        try:
            created = await self._catalog.create_record(domain_rec)
        except DuplicateCatalogRecordError as exc:
            raise AdminConflictError(str(exc)) from exc

        out = self._catalog_to_out(created)
        await self._audit_log.record(
            actor=actor,
            request_id=request_id or uuid4().hex,
            action="CATALOG_CREATE",
            target_type="catalog",
            target_id=req.record_id,
            before=None,
            after=out.model_dump(mode="json"),
        )
        return out

    async def update_catalog_record(
        self,
        record_id: str,
        req: CatalogRecordUpdate,
        *,
        actor: str = "admin",
        request_id: str | None = None,
    ) -> CatalogRecordOut:
        """Update catalog fields in SQLite (Zero-RAG) and record before/after audit."""
        existing = await self._catalog.get_record(record_id)
        if existing is None:
            raise AdminNotFoundError(f"Catalog record {record_id!r} not found.")

        before_out = self._catalog_to_out(existing)
        fields_set = req.model_fields_set

        updated_domain = CatalogRecord(
            record_id=existing.record_id,
            entity_type=existing.entity_type,
            name=req.name if req.name is not None else existing.name,
            region=existing.region,
            roaming_country=existing.roaming_country,
            price_rub=(
                req.price_rub if "price_rub" in fields_set else existing.price_rub
            ),
            billing_period=(
                req.billing_period if "billing_period" in fields_set else existing.billing_period
            ),
            ussd_code=(req.ussd_code if "ussd_code" in fields_set else existing.ussd_code),
            effective_date=(
                req.effective_date.isoformat()
                if req.effective_date is not None
                else existing.effective_date
            ),
            is_active=req.is_active if req.is_active is not None else existing.is_active,
            footnotes=(
                list(req.footnotes) if req.footnotes is not None else list(existing.footnotes)
            ),
        )
        await self._catalog.upsert_record(updated_domain)
        after_out = self._catalog_to_out(updated_domain)

        await self._audit_log.record(
            actor=actor,
            request_id=request_id or uuid4().hex,
            action="CATALOG_UPDATE",
            target_type="catalog",
            target_id=record_id,
            before=before_out.model_dump(mode="json"),
            after=after_out.model_dump(mode="json"),
        )
        return after_out

    @staticmethod
    def _catalog_to_out(rec: CatalogRecord) -> CatalogRecordOut:
        return CatalogRecordOut(
            record_id=rec.record_id,
            entity_type=rec.entity_type,
            name=rec.name,
            region=rec.region,
            roaming_country=rec.roaming_country,
            price_rub=rec.price_rub,
            billing_period=rec.billing_period,
            ussd_code=rec.ussd_code,
            effective_date=datetime.fromisoformat(rec.effective_date).date(),
            is_active=rec.is_active,
            footnotes=list(rec.footnotes),
        )

    # --- 2. Knowledge Base & Qdrant ---
    async def list_kb_chunks(
        self,
        *,
        category: str | None = None,
        region: str | None = None,
        tariff: str | None = None,
        is_active: bool | None = None,
        needs_review: bool | None = None,
    ) -> list[KbChunkAdminOut]:
        """List editable KB parent chunks matching optional filters."""
        stored = await self._kb_store.list_chunks(
            category=category,
            region=region,
            tariff=tariff,
            is_active=is_active,
            needs_review=needs_review,
        )
        return [chunk.to_admin_out() for chunk in stored]

    async def upsert_kb_chunk(
        self,
        parent_chunk_id: str,
        req: KbChunkUpsertRequest,
        *,
        actor: str = "admin",
        request_id: str | None = None,
    ) -> KbChunkAdminOut:
        """Create or edit a KB parent chunk, optionally running incremental Qdrant sync."""
        existing = await self._kb_store.get_chunk(parent_chunk_id)
        before_json = existing.to_admin_out().model_dump(mode="json") if existing else None

        doc_id = existing.doc_id if existing is not None else f"doc_{req.category}"
        contextual_prefix = (
            existing.contextual_prefix
            if existing is not None and existing.contextual_prefix
            else f"Мобильный оператор Мотив | Раздел: {req.title}"
        )
        review_comment = existing.review_comment if existing is not None else None

        candidate = StoredKbChunk(
            parent_chunk_id=parent_chunk_id,
            doc_id=doc_id,
            title=req.title,
            text=req.text,
            category=req.category,
            tariff=req.tariff,
            region=req.region,
            roaming_country=req.roaming_country,
            effective_from=req.effective_from,
            valid_until=req.valid_until,
            is_active=req.is_active,
            footnotes=list(req.footnotes),
            contextual_prefix=contextual_prefix,
            synthetic_questions=[q.strip() for q in req.synthetic_questions if q.strip()],
            content_hash="",
            needs_review=req.needs_review,
            review_comment=review_comment,
            updated_at=existing.updated_at if existing is not None else datetime.now(UTC),
        )
        candidate = candidate.model_copy(
            update={"content_hash": compute_chunk_hash(candidate.to_retrieved_chunk())}
        )
        saved = await self._kb_store.upsert_chunk(candidate)

        if req.sync_now:
            await self._sync_store_to_index()

        after_out = saved.to_admin_out()
        await self._audit_log.record(
            actor=actor,
            request_id=request_id or uuid4().hex,
            action="KB_CHUNK_UPSERT",
            target_type="kb_chunk",
            target_id=parent_chunk_id,
            before=before_json,
            after=after_out.model_dump(mode="json"),
        )
        return after_out

    async def _sync_store_to_index(self) -> None:
        all_stored = await self._kb_store.list_chunks()
        retrieved = [c.to_retrieved_chunk() for c in all_stored]
        if hasattr(self._retriever, "update_chunks"):
            self._retriever.update_chunks(retrieved)
        if self._kb_sync is not None:
            await self._kb_sync.sync_incremental(retrieved)
        elif hasattr(self._retriever, "force_warmup"):
            await self._retriever.force_warmup()

    async def _augment_missing_chunks(self) -> None:
        all_stored = await self._kb_store.list_chunks()
        needs_aug = [c for c in all_stored if not c.synthetic_questions or not c.contextual_prefix]
        if not needs_aug:
            return

        augmentor: Any = None
        if (
            self._settings.router_mode == "llm"
            and self._settings.llm_base_url.strip()
            and self._settings.llm_api_key.strip()
        ):
            from motiv_agent.adapters.kb_augmentor import LlmChunkAugmentor

            augmentor = LlmChunkAugmentor(self._settings)

        for chunk in needs_aug:
            prefix = chunk.contextual_prefix
            questions = list(chunk.synthetic_questions)
            if augmentor is not None:
                try:
                    res = await augmentor.generate(chunk.to_retrieved_chunk())
                    if not prefix and res.contextual_prefix.strip():
                        prefix = res.contextual_prefix.strip()
                    if not questions:
                        questions = [q.strip() for q in res.synthetic_questions if q.strip()][:5]
                except Exception:
                    pass
            if not prefix:
                scope = chunk.region or chunk.roaming_country or "Все регионы"
                prefix = f"Мобильный оператор Мотив | Раздел: {chunk.title} | {scope}"
            if not questions:
                questions = [chunk.title.strip().lower()]

            updated = chunk.model_copy(
                update={
                    "contextual_prefix": prefix,
                    "synthetic_questions": questions,
                }
            )
            await self._kb_store.upsert_chunk(updated)

    async def sync_kb(
        self,
        req: KbSyncRequest,
        *,
        actor: str = "admin",
        request_id: str | None = None,
    ) -> KbSyncReportOut:
        """Run incremental SHA-256 sync or full blue-green alias rebuild."""
        started = time.monotonic()

        if req.auto_augment and not req.dry_run:
            await self._augment_missing_chunks()

        all_stored = await self._kb_store.list_chunks()
        retrieved = [c.to_retrieved_chunk() for c in all_stored]

        prev_collection: str | None = None
        alias_target = self._settings.qdrant_alias
        collection_name = self._settings.qdrant_collection
        added = updated = deleted = skipped = 0

        if self._kb_sync is not None:
            alias_target, prev_collection, _ = await self._kb_sync.get_alias_info()
            added, updated, deleted, skipped = await self._kb_sync.preview_diff(retrieved)

            if req.dry_run:
                collection_name = prev_collection or self._kb_sync.collection_base_name
            elif req.mode == "incremental":
                sync_rep = await self._kb_sync.sync_incremental(retrieved)
                if hasattr(self._retriever, "update_chunks"):
                    self._retriever.update_chunks(retrieved)
                _, cur_col, _ = await self._kb_sync.get_alias_info()
                added = sync_rep.added
                updated = sync_rep.updated
                deleted = sync_rep.deleted
                skipped = sync_rep.unchanged
                collection_name = cur_col or self._kb_sync.collection_base_name
            else:
                reb = await self._kb_sync.rebuild_blue_green(retrieved)
                if hasattr(self._retriever, "update_chunks"):
                    self._retriever.update_chunks(retrieved)
                collection_name = reb.collection_name
                alias_target = reb.alias_name
        else:
            added = len(retrieved)
            if not req.dry_run:
                if hasattr(self._retriever, "update_chunks"):
                    self._retriever.update_chunks(retrieved)
                if hasattr(self._retriever, "force_warmup"):
                    await self._retriever.force_warmup()

        duration_ms = max(0, int((time.monotonic() - started) * 1000))
        report = KbSyncReportOut(
            mode=req.mode,
            dry_run=req.dry_run,
            added=added,
            updated=updated,
            deleted=deleted,
            skipped=skipped,
            collection_name=collection_name,
            alias_target=alias_target,
            duration_ms=duration_ms,
        )
        await self._audit_log.record(
            actor=actor,
            request_id=request_id or uuid4().hex,
            action="KB_SYNC",
            target_type="kb_alias",
            target_id=alias_target,
            before={"active_collection": prev_collection},
            after=report.model_dump(mode="json"),
        )
        return report

    async def get_kb_aliases(self) -> AliasInfoOut:
        """Return active alias target and all available versioned Qdrant collections."""
        if self._kb_sync is None:
            return AliasInfoOut(
                alias_name=self._settings.qdrant_alias,
                active_collection=None,
                available_collections=[],
            )
        alias_name, active_col, available = await self._kb_sync.get_alias_info()
        return AliasInfoOut(
            alias_name=alias_name,
            active_collection=active_col,
            available_collections=available,
        )

    async def switch_kb_alias(
        self,
        req: AliasSwitchRequest,
        *,
        actor: str = "admin",
        request_id: str | None = None,
    ) -> AliasInfoOut:
        """Atomically switch/rollback active KB alias after verifying collection exists."""
        if self._kb_sync is None:
            raise AdminNotFoundError("Qdrant alias switching is unavailable.")
        try:
            prev_col = await self._kb_sync.switch_alias(req.target_collection)
        except CollectionNotFoundError as exc:
            raise AdminNotFoundError(str(exc)) from exc

        info = await self.get_kb_aliases()
        await self._audit_log.record(
            actor=actor,
            request_id=request_id or uuid4().hex,
            action="KB_ALIAS_SWITCH",
            target_type="kb_alias",
            target_id=info.alias_name,
            before={"active_collection": prev_col},
            after={
                "active_collection": info.active_collection,
                "reason": req.reason,
            },
        )
        return info

    # --- 3. Handoff Escalations ---
    async def list_handoffs(
        self,
        *,
        status: str | None = None,
        reason: str | None = None,
        priority: str | None = None,
    ) -> list[HandoffAdminOut]:
        """List escalation queue tickets with masked MSISDNs and optional filters."""
        return await self._handoffs.list_handoffs(
            status=status,
            reason=reason,
            priority=priority,
        )

    async def update_handoff_status(
        self,
        ticket_id: str,
        req: HandoffStatusUpdate,
        *,
        actor: str = "admin",
        request_id: str | None = None,
    ) -> HandoffAdminOut:
        """Update ticket status (OPEN / IN_PROGRESS / RESOLVED) and record audit."""
        before_obj = await self._handoffs.get_handoff(ticket_id)
        if before_obj is None:
            raise AdminNotFoundError(f"Handoff ticket {ticket_id!r} not found.")

        updated = await self._handoffs.update_status(
            ticket_id,
            status=req.status,
            resolution_note=req.resolution_note,
        )
        if updated is None:
            raise AdminNotFoundError(f"Handoff ticket {ticket_id!r} not found.")

        after_payload = updated.model_dump(mode="json")
        if req.resolution_note is not None:
            after_payload["resolution_note"] = req.resolution_note

        await self._audit_log.record(
            actor=actor,
            request_id=request_id or uuid4().hex,
            action="HANDOFF_STATUS_UPDATE",
            target_type="handoff",
            target_id=ticket_id,
            before=before_obj.model_dump(mode="json"),
            after=after_payload,
        )
        return updated

    async def flag_handoff_chunk(
        self,
        ticket_id: str,
        req: FlagChunkRequest,
        *,
        actor: str = "admin",
        request_id: str | None = None,
    ) -> HandoffAdminOut:
        """Mark a KB chunk as needs_review=True from an escalation ticket and audit it."""
        before_ticket = await self._handoffs.get_handoff(ticket_id)
        if before_ticket is None:
            raise AdminNotFoundError(f"Handoff ticket {ticket_id!r} not found.")

        before_chunk = await self._kb_store.get_chunk(req.parent_chunk_id)
        if before_chunk is None:
            raise AdminNotFoundError(f"KB chunk {req.parent_chunk_id!r} not found.")

        updated_chunk = await self._kb_store.set_needs_review(
            req.parent_chunk_id,
            needs_review=True,
            comment=req.comment,
        )
        updated_ticket = await self._handoffs.flag_chunk(
            ticket_id,
            parent_chunk_id=req.parent_chunk_id,
            comment=req.comment,
        )
        if updated_ticket is None:
            raise AdminNotFoundError(f"Handoff ticket {ticket_id!r} not found.")

        await self._audit_log.record(
            actor=actor,
            request_id=request_id or uuid4().hex,
            action="HANDOFF_FLAG_CHUNK",
            target_type="handoff",
            target_id=ticket_id,
            before={
                "ticket": before_ticket.model_dump(mode="json"),
                "chunk_needs_review": before_chunk.needs_review,
            },
            after={
                "ticket": updated_ticket.model_dump(mode="json"),
                "parent_chunk_id": req.parent_chunk_id,
                "needs_review": updated_chunk.needs_review if updated_chunk else True,
                "comment": req.comment,
            },
        )
        return updated_ticket

    # --- 4. Read-only Dialog Inspector ---
    async def list_dialogs(self) -> list[DialogSummaryOut]:
        """List conversation threads (read-only) with masked owner MSISDNs."""
        owners = await self._thread_owners.list_thread_owners()
        owner_map: dict[str, tuple[str, datetime]] = {
            tid: (msisdn, created_at) for tid, msisdn, created_at in owners
        }
        cp_threads = await self._checkpointer_reader.list_thread_ids()
        ordered_ids: list[str] = [tid for tid, _, _ in owners]
        for tid in cp_threads:
            if tid not in owner_map:
                ordered_ids.append(tid)

        summaries: list[DialogSummaryOut] = []
        for tid in ordered_ids:
            snap = await self._checkpointer_reader.get_thread_snapshot(tid)
            values = snap[0] if snap is not None else {}
            cp_updated_at = snap[1] if snap is not None else None
            owner_info = owner_map.get(tid)
            owner_msisdn = owner_info[0] if owner_info is not None else None
            fallback_ts = owner_info[1] if owner_info is not None else None

            raw_msisdn = owner_msisdn or (
                str(values["authenticated_msisdn"])
                if values.get("authenticated_msisdn")
                else None
            )
            dialog_phase_raw = values.get("dialog_phase")
            dialog_phase = (
                str(
                    dialog_phase_raw.value
                    if hasattr(dialog_phase_raw, "value")
                    else dialog_phase_raw
                )
                if dialog_phase_raw is not None
                else None
            )
            last_intent = str(values["intent"]) if values.get("intent") else None

            grounding_raw = values.get("grounding_result")
            grounding_status: str | None = None
            if isinstance(grounding_raw, GroundingResult):
                grounding_status = grounding_raw.status.value
            elif isinstance(grounding_raw, dict) and grounding_raw.get("status") is not None:
                grounding_status = str(grounding_raw["status"])

            actions = await self._actions.list_actions_for_thread(tid)
            active_action_status: str | None = None
            if actions:
                non_terminal = next(
                    (
                        a
                        for a in actions
                        if a.status.value in ("PROPOSED", "AWAITING_SMS", "EXECUTING")
                    ),
                    None,
                )
                active_action_status = (
                    non_terminal.status.value
                    if non_terminal is not None
                    else actions[0].status.value
                )

            summaries.append(
                DialogSummaryOut(
                    thread_id=tid,
                    masked_msisdn=mask_msisdn(raw_msisdn),
                    dialog_phase=dialog_phase,
                    last_intent=last_intent,
                    grounding_status=grounding_status,
                    active_action_status=active_action_status,
                    updated_at=cp_updated_at or fallback_ts,
                )
            )
        return summaries

    async def get_dialog_detail(self, thread_id: str) -> DialogDetailOut:
        """Return strictly sanitized conversation trace, slots, actions, and grounding."""
        owner_msisdn = await self._thread_owners.get_thread_owner(thread_id)
        snap = await self._checkpointer_reader.get_thread_snapshot(thread_id)
        actions = await self._actions.list_actions_for_thread(thread_id)
        if owner_msisdn is None and snap is None and not actions:
            raise AdminNotFoundError(f"Dialog thread {thread_id!r} not found.")

        values = snap[0] if snap is not None else {}
        raw_msisdn = owner_msisdn or (
            str(values["authenticated_msisdn"]) if values.get("authenticated_msisdn") else None
        )
        masked_msisdn = mask_msisdn(raw_msisdn)

        dialog_phase_raw = values.get("dialog_phase")
        dialog_phase = (
            str(
                dialog_phase_raw.value
                if hasattr(dialog_phase_raw, "value")
                else dialog_phase_raw
            )
            if dialog_phase_raw is not None
            else None
        )

        pending_q_raw = values.get("pending_question")
        pending_question = (
            str(sanitize_dialog_payload(pending_q_raw)) if pending_q_raw is not None else None
        )

        raw_slots = {
            "geo_context": values.get("geo_context"),
            "known_tariff": values.get("known_tariff"),
            "diagnostic_slots": values.get("diagnostic_slots"),
        }
        known_slots: dict[str, Any] = sanitize_dialog_payload(raw_slots) or {}

        raw_messages = values.get("messages") or []
        sanitized_messages: list[dict[str, Any]] = sanitize_dialog_payload(raw_messages) or []

        sanitized_actions: list[dict[str, Any]] = [
            sanitize_dialog_payload(act.model_dump(mode="json")) for act in actions
        ]

        grounding_raw = values.get("grounding_result")
        last_grounding: dict[str, Any] | None = (
            sanitize_dialog_payload(grounding_raw) if grounding_raw is not None else None
        )

        return DialogDetailOut(
            thread_id=thread_id,
            masked_msisdn=masked_msisdn,
            dialog_phase=dialog_phase,
            pending_question=pending_question,
            known_slots=known_slots,
            messages=sanitized_messages,
            actions=sanitized_actions,
            last_grounding=last_grounding,
        )

    # --- 5. System Status, Warmup, and Audit ---
    async def get_system_status(self) -> SystemStatusOut:
        """Collect Qdrant health, active alias, retrieval mode, models, and error counters."""
        qdrant_healthy = False
        active_alias: str | None = self._settings.qdrant_alias
        active_collection: str | None = None
        last_sync_raw: str | None = None

        if self._kb_sync is not None:
            qdrant_healthy = await self._kb_sync.is_healthy()
            if qdrant_healthy:
                active_alias, active_collection, _ = await self._kb_sync.get_alias_info()
            last_sync_raw = await self._kb_sync.get_last_sync_at()

        raw_mode = getattr(self._retriever, "index_mode", "disabled")
        has_embedder = getattr(self._retriever, "_embedder", None) is not None
        retrieval_mode: Literal["hybrid", "bm25_fallback", "disabled"]
        if raw_mode == "hybrid":
            retrieval_mode = "hybrid"
        elif raw_mode == "disabled" or (
            not has_embedder and self._settings.embedding_provider == "disabled"
        ):
            retrieval_mode = "disabled"
        else:
            retrieval_mode = "bm25_fallback"

        error_counts: dict[str, int] = {
            "embeddings": 0,
            "qdrant": 0 if (qdrant_healthy or self._settings.retriever_backend != "qdrant") else 1,
            "llm": 0,
            "billing": 0,
        }
        retriever_errors = getattr(self._retriever, "error_counts", None)
        if isinstance(retriever_errors, dict):
            for key, count in retriever_errors.items():
                error_counts[str(key)] = error_counts.get(str(key), 0) + int(count)

        return SystemStatusOut(
            qdrant_mode=self._settings.qdrant_mode,
            qdrant_healthy=qdrant_healthy,
            active_alias=active_alias,
            active_collection=active_collection,
            retrieval_mode=retrieval_mode,
            embedding_provider=self._settings.embedding_provider,
            embedding_model=self._settings.embedding_model,
            llm_model=self._settings.llm_model,
            last_sync_at=_parse_iso_dt(last_sync_raw),
            external_error_counts=error_counts,
        )

    async def warmup_embeddings(
        self,
        *,
        actor: str = "admin",
        request_id: str | None = None,
    ) -> SystemStatusOut:
        """Force immediate embedding/Qdrant warmup bypassing cooldown and record audit."""
        before_status = await self.get_system_status()
        if hasattr(self._retriever, "force_warmup"):
            await self._retriever.force_warmup()
        elif hasattr(self._retriever, "warmup"):
            await self._retriever.warmup()
        after_status = await self.get_system_status()

        await self._audit_log.record(
            actor=actor,
            request_id=request_id or uuid4().hex,
            action="SYSTEM_WARMUP",
            target_type="system",
            target_id="embeddings",
            before={
                "retrieval_mode": before_status.retrieval_mode,
                "qdrant_healthy": before_status.qdrant_healthy,
            },
            after={
                "retrieval_mode": after_status.retrieval_mode,
                "qdrant_healthy": after_status.qdrant_healthy,
            },
        )
        return after_status

    async def list_audit_entries(
        self,
        *,
        action: str | None = None,
        target_type: str | None = None,
        limit: int = 50,
    ) -> list[AdminAuditEntryOut]:
        """List admin audit log entries newest first."""
        return await self._audit_log.list_entries(
            action=action,
            target_type=target_type,
            limit=limit,
        )
