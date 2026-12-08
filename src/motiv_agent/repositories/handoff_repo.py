"""SQLite repository implementing HandoffRepositoryPort over tickets_log and admin meta."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import aiosqlite

from motiv_agent.domain.admin_models import HandoffAdminOut
from motiv_agent.domain.masking import mask_msisdn, sanitize_dialog_payload
from motiv_agent.domain.schemas import HandoffPayload

_HIGH_PRIORITY_REASONS = frozenset(
    {
        "POLICY_RESTRICTED_BLOCK_STOLEN_SIM",
        "PAYMENT_NOT_CREDITED",
        "PAYMENT_AMBIGUOUS_ESCALATED",
    }
)
_LOW_PRIORITY_REASONS = frozenset({"NO_GROUNDED_DATA_ESCALATED"})


def _derive_priority(reason: str) -> Literal["LOW", "MEDIUM", "HIGH"]:
    if reason in _HIGH_PRIORITY_REASONS:
        return "HIGH"
    if reason in _LOW_PRIORITY_REASONS:
        return "LOW"
    return "MEDIUM"


class SqliteHandoffRepository:
    """Async SQLite repository reading tickets_log and persisting admin workflow metadata."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        """Open SQLite connection with WAL/busy_timeout and ensure handoff tables exist."""
        if self._conn is not None:
            return
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self._db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA busy_timeout = 5000;")
        if self._db_path != ":memory:":
            await conn.execute("PRAGMA journal_mode = WAL;")
        self._conn = conn
        await self.init_schema()

    async def close(self) -> None:
        """Close SQLite connection if open."""
        if self._conn is not None:
            if self._conn.in_transaction:
                await self._conn.rollback()
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SqliteHandoffRepository is not connected; call connect() first.")
        return self._conn

    async def init_schema(self) -> None:
        """Ensure tickets_log and handoff admin metadata/flag tables exist."""
        conn = self._require_conn()
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tickets_log (
                idempotency_key TEXT PRIMARY KEY,
                ticket_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                msisdn TEXT NOT NULL,
                handoff_reason TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS handoff_admin_state (
                ticket_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'OPEN',
                resolution_note TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS handoff_flagged_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                parent_chunk_id TEXT NOT NULL,
                comment TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_handoff_flags_ticket
                ON handoff_flagged_chunks(ticket_id);
            """
        )
        await conn.commit()

    async def list_handoffs(
        self,
        *,
        status: str | None = None,
        reason: str | None = None,
        priority: str | None = None,
    ) -> list[HandoffAdminOut]:
        """List escalation tickets newest first with masked MSISDNs and optional filters."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT
                t.ticket_id,
                t.thread_id,
                t.msisdn,
                t.handoff_reason,
                t.payload_json,
                t.created_at,
                COALESCE(m.status, 'OPEN') AS status
            FROM tickets_log AS t
            LEFT JOIN handoff_admin_state AS m ON m.ticket_id = t.ticket_id
            ORDER BY t.created_at DESC, t.rowid DESC
            """
        )
        rows = await cursor.fetchall()
        flags_map = await self._load_flags_map()

        status_norm = status.strip().upper() if status and status.strip() else None
        reason_norm = reason.strip().casefold() if reason and reason.strip() else None
        priority_norm = priority.strip().upper() if priority and priority.strip() else None

        results: list[HandoffAdminOut] = []
        seen_tickets: set[str] = set()
        for row in rows:
            ticket_id = str(row["ticket_id"])
            if ticket_id in seen_tickets:
                continue
            seen_tickets.add(ticket_id)

            item = self._row_to_out(row, flags_map.get(ticket_id, []))
            if status_norm is not None and item.status != status_norm:
                continue
            if reason_norm is not None and reason_norm not in item.reason.casefold():
                continue
            if priority_norm is not None and item.priority != priority_norm:
                continue
            results.append(item)
        return results

    async def get_handoff(self, ticket_id: str) -> HandoffAdminOut | None:
        """Fetch a single escalation ticket by ticket_id."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT
                t.ticket_id,
                t.thread_id,
                t.msisdn,
                t.handoff_reason,
                t.payload_json,
                t.created_at,
                COALESCE(m.status, 'OPEN') AS status
            FROM tickets_log AS t
            LEFT JOIN handoff_admin_state AS m ON m.ticket_id = t.ticket_id
            WHERE t.ticket_id = ?
            ORDER BY t.created_at DESC, t.rowid DESC
            LIMIT 1
            """,
            (ticket_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        flags_map = await self._load_flags_map(ticket_id=ticket_id)
        return self._row_to_out(row, flags_map.get(ticket_id, []))

    async def update_status(
        self,
        ticket_id: str,
        *,
        status: str,
        resolution_note: str | None = None,
    ) -> HandoffAdminOut | None:
        """Update ticket workflow status and optional resolution note atomically."""
        existing = await self.get_handoff(ticket_id)
        if existing is None:
            return None

        conn = self._require_conn()
        now_iso = datetime.now(UTC).isoformat()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                """
                INSERT INTO handoff_admin_state (ticket_id, status, resolution_note, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(ticket_id) DO UPDATE SET
                    status = excluded.status,
                    resolution_note = COALESCE(excluded.resolution_note, resolution_note),
                    updated_at = excluded.updated_at
                """,
                (ticket_id, status, resolution_note, now_iso),
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise
        return await self.get_handoff(ticket_id)

    async def flag_chunk(
        self,
        ticket_id: str,
        *,
        parent_chunk_id: str,
        comment: str,
    ) -> HandoffAdminOut | None:
        """Link a flagged KB parent_chunk_id and operator comment to a handoff ticket."""
        existing = await self.get_handoff(ticket_id)
        if existing is None:
            return None

        conn = self._require_conn()
        now_iso = datetime.now(UTC).isoformat()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                """
                INSERT INTO handoff_flagged_chunks (ticket_id, parent_chunk_id, comment, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (ticket_id, parent_chunk_id, comment, now_iso),
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise
        return await self.get_handoff(ticket_id)

    async def _load_flags_map(self, *, ticket_id: str | None = None) -> dict[str, list[str]]:
        conn = self._require_conn()
        if ticket_id is not None:
            cursor = await conn.execute(
                """
                SELECT ticket_id, parent_chunk_id FROM handoff_flagged_chunks
                WHERE ticket_id = ?
                ORDER BY id ASC
                """,
                (ticket_id,),
            )
        else:
            cursor = await conn.execute(
                "SELECT ticket_id, parent_chunk_id FROM handoff_flagged_chunks ORDER BY id ASC"
            )
        rows = await cursor.fetchall()
        flags: dict[str, list[str]] = {}
        for row in rows:
            tid = str(row["ticket_id"])
            cid = str(row["parent_chunk_id"])
            bucket = flags.setdefault(tid, [])
            if cid not in bucket:
                bucket.append(cid)
        return flags

    @staticmethod
    def _row_to_out(row: aiosqlite.Row, flagged_chunk_ids: list[str]) -> HandoffAdminOut:
        payload = HandoffPayload.model_validate_json(str(row["payload_json"]))
        facts = payload.collected_facts
        reconcile_raw = facts.get("reconciliation")
        receipt_status: str | None = None
        if isinstance(reconcile_raw, dict) and reconcile_raw.get("status") is not None:
            receipt_status = str(reconcile_raw["status"])
        has_receipt = "receipt_data" in facts or "reconciliation" in facts
        reason = str(row["handoff_reason"])
        raw_status = str(row["status"])
        typed_status = cast(
            Literal["OPEN", "IN_PROGRESS", "RESOLVED"],
            raw_status if raw_status in ("OPEN", "IN_PROGRESS", "RESOLVED") else "OPEN",
        )
        return HandoffAdminOut(
            ticket_id=str(row["ticket_id"]),
            thread_id=str(row["thread_id"]),
            masked_msisdn=mask_msisdn(str(row["msisdn"])),
            reason=reason,
            priority=_derive_priority(reason),
            status=typed_status,
            user_goal=str(sanitize_dialog_payload(payload.user_goal)),
            has_receipt=has_receipt,
            receipt_status=receipt_status,
            flagged_chunk_ids=flagged_chunk_ids,
            created_at=datetime.fromisoformat(str(row["created_at"])),
        )
