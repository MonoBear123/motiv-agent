"""SQLite repository adapter implementing ActionRepositoryPort with safe transactions."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import aiosqlite

from motiv_agent.domain.schemas import (
    ActionStatus,
    ActionStatusConflictError,
    DuplicateActiveActionError,
    HandoffPayload,
    PendingAction,
    ThreadOwnershipError,
)
from motiv_agent.policy import normalize_msisdn

InvalidActionTransitionError = ActionStatusConflictError


class SqliteActionRepository:
    """Async SQLite repository implementing ActionRepositoryPort."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        """Open the SQLite connection with WAL/busy_timeout and ensure tables exist."""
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
        """Close the SQLite connection if open."""
        if self._conn is not None:
            if self._conn.in_transaction:
                await self._conn.rollback()
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SqliteActionRepository is not connected; call connect() first.")
        return self._conn

    async def init_schema(self) -> None:
        """Create tables and partial unique index enforcing one active action per thread."""
        conn = self._require_conn()
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS thread_owners (
                thread_id TEXT PRIMARY KEY,
                owner_msisdn TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pending_actions (
                action_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                msisdn TEXT NOT NULL,
                option_id TEXT NOT NULL,
                action_type TEXT NOT NULL DEFAULT 'ACTIVATE_OPTION',
                offer_id TEXT NOT NULL DEFAULT '',
                expected_price_rub REAL NOT NULL DEFAULT 0.0,
                terms_snapshot TEXT NOT NULL,
                terms_hash TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL,
                requires_sms INTEGER NOT NULL DEFAULT 1,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                result_summary TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_pending_actions_thread_status
                ON pending_actions(thread_id, status, created_at);
            CREATE UNIQUE INDEX IF NOT EXISTS uq_pending_actions_active_thread
                ON pending_actions (thread_id)
                WHERE status IN ('PROPOSED', 'AWAITING_SMS', 'EXECUTING');

            CREATE TABLE IF NOT EXISTS tickets_log (
                idempotency_key TEXT PRIMARY KEY,
                ticket_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                msisdn TEXT NOT NULL,
                handoff_reason TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS processed_requests (
                thread_id TEXT NOT NULL,
                client_message_id TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (thread_id, client_message_id)
            );
            """
        )
        for alter_sql in (
            "ALTER TABLE pending_actions ADD COLUMN offer_id TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE pending_actions ADD COLUMN expected_price_rub REAL NOT NULL DEFAULT 0.0",
            (
                "ALTER TABLE pending_actions "
                "ADD COLUMN action_type TEXT NOT NULL DEFAULT 'ACTIVATE_OPTION'"
            ),
        ):
            try:
                await conn.execute(alter_sql)
            except aiosqlite.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
        await conn.commit()

    async def ensure_thread_owner(self, thread_id: str, owner_msisdn: str) -> None:
        """Atomically bind a new thread_id to owner_msisdn or raise ThreadOwnershipError."""
        conn = self._require_conn()
        norm_msisdn = normalize_msisdn(owner_msisdn)
        now_iso = datetime.now(UTC).isoformat()

        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                """
                INSERT OR IGNORE INTO thread_owners (thread_id, owner_msisdn, created_at)
                VALUES (?, ?, ?)
                """,
                (thread_id, norm_msisdn, now_iso),
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

        cursor = await conn.execute(
            "SELECT owner_msisdn FROM thread_owners WHERE thread_id = ?",
            (thread_id,),
        )
        row = await cursor.fetchone()
        if row is None or normalize_msisdn(str(row["owner_msisdn"])) != norm_msisdn:
            raise ThreadOwnershipError(
                f"Access denied: thread {thread_id!r} belongs to another subscriber."
            )

    async def check_thread_owner(self, thread_id: str, owner_msisdn: str) -> None:
        """Verify existing thread_id belongs to owner_msisdn without creating ownership."""
        conn = self._require_conn()
        norm_msisdn = normalize_msisdn(owner_msisdn)
        cursor = await conn.execute(
            "SELECT owner_msisdn FROM thread_owners WHERE thread_id = ?",
            (thread_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            raise ThreadOwnershipError(f"Thread {thread_id!r} has no registered owner.")
        if normalize_msisdn(str(row["owner_msisdn"])) != norm_msisdn:
            raise ThreadOwnershipError(
                f"Access denied: thread {thread_id!r} belongs to another subscriber."
            )

    async def create_pending_action(self, action: PendingAction) -> PendingAction:
        """Persist a newly created PendingAction, enforcing one active action per thread."""
        conn = self._require_conn()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                """
                INSERT INTO pending_actions (
                    action_id,
                    thread_id,
                    msisdn,
                    option_id,
                    action_type,
                    offer_id,
                    expected_price_rub,
                    terms_snapshot,
                    terms_hash,
                    idempotency_key,
                    status,
                    requires_sms,
                    expires_at,
                    created_at,
                    updated_at,
                    result_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    action.action_id,
                    action.thread_id,
                    normalize_msisdn(action.msisdn),
                    action.option_id,
                    action.action_type,
                    action.offer_id,
                    action.expected_price_rub,
                    json.dumps(action.terms_snapshot, ensure_ascii=False),
                    action.terms_hash,
                    action.idempotency_key,
                    action.status.value,
                    1 if action.requires_sms else 0,
                    action.expires_at.isoformat(),
                    action.created_at.isoformat(),
                    action.updated_at.isoformat(),
                    action.result_summary,
                ),
            )
            await conn.commit()
            return action
        except sqlite3.IntegrityError as exc:
            if conn.in_transaction:
                await conn.rollback()
            existing = await self.get_active_action_for_thread(action.thread_id)
            raise DuplicateActiveActionError(
                thread_id=action.thread_id,
                existing_action=existing,
            ) from exc
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

    async def get_pending_action(self, action_id: str) -> PendingAction | None:
        """Fetch a PendingAction by action_id."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT * FROM pending_actions WHERE action_id = ?",
            (action_id,),
        )
        row = await cursor.fetchone()
        return self._row_to_action(row) if row is not None else None

    async def get_active_action_for_thread(
        self,
        thread_id: str,
        msisdn: str | None = None,
    ) -> PendingAction | None:
        """Return latest non-terminal action for thread (scoped to msisdn when provided)."""
        conn = self._require_conn()
        if msisdn is not None:
            cursor = await conn.execute(
                """
                SELECT * FROM pending_actions
                WHERE thread_id = ?
                  AND msisdn = ?
                  AND status IN (?, ?, ?)
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (
                    thread_id,
                    normalize_msisdn(msisdn),
                    ActionStatus.PROPOSED.value,
                    ActionStatus.AWAITING_SMS.value,
                    ActionStatus.EXECUTING.value,
                ),
            )
        else:
            cursor = await conn.execute(
                """
                SELECT * FROM pending_actions
                WHERE thread_id = ?
                  AND status IN (?, ?, ?)
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (
                    thread_id,
                    ActionStatus.PROPOSED.value,
                    ActionStatus.AWAITING_SMS.value,
                    ActionStatus.EXECUTING.value,
                ),
            )
        row = await cursor.fetchone()
        return self._row_to_action(row) if row is not None else None

    async def get_latest_action_for_thread(
        self,
        thread_id: str,
        msisdn: str | None = None,
    ) -> PendingAction | None:
        """Return the latest action of any status for thread (scoped to msisdn when provided)."""
        conn = self._require_conn()
        if msisdn is not None:
            cursor = await conn.execute(
                """
                SELECT * FROM pending_actions
                WHERE thread_id = ? AND msisdn = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (thread_id, normalize_msisdn(msisdn)),
            )
        else:
            cursor = await conn.execute(
                """
                SELECT * FROM pending_actions
                WHERE thread_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (thread_id,),
            )
        row = await cursor.fetchone()
        return self._row_to_action(row) if row is not None else None

    async def list_actions_for_thread(self, thread_id: str) -> list[PendingAction]:
        """Return all actions for thread_id ordered newest first."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT * FROM pending_actions
            WHERE thread_id = ?
            ORDER BY created_at DESC, rowid DESC
            """,
            (thread_id,),
        )
        rows = await cursor.fetchall()
        return [self._row_to_action(row) for row in rows]

    async def list_thread_owners(self) -> list[tuple[str, str, datetime]]:
        """Return (thread_id, owner_msisdn, created_at) tuples ordered newest first."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT thread_id, owner_msisdn, created_at
            FROM thread_owners
            ORDER BY created_at DESC, rowid DESC
            """
        )
        rows = await cursor.fetchall()
        return [
            (
                str(row["thread_id"]),
                str(row["owner_msisdn"]),
                datetime.fromisoformat(str(row["created_at"])),
            )
            for row in rows
        ]

    async def get_thread_owner(self, thread_id: str) -> str | None:
        """Return owner_msisdn for thread_id or None if unregistered."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT owner_msisdn FROM thread_owners WHERE thread_id = ?",
            (thread_id,),
        )
        row = await cursor.fetchone()
        return str(row["owner_msisdn"]) if row is not None else None

    async def update_action_status(
        self,
        action_id: str,
        new_status: ActionStatus,
        *,
        expected_status: ActionStatus | None = None,
        msisdn: str | None = None,
        result_summary: str | None = None,
    ) -> PendingAction:
        """Atomically transition status; roll back and re-read before raising on conflict."""
        conn = self._require_conn()
        now_iso = datetime.now(UTC).isoformat()

        clauses = ["action_id = ?"]
        params: list[object] = [
            new_status.value,
            now_iso,
            result_summary,
            action_id,
        ]
        if expected_status is not None:
            clauses.append("status = ?")
            params.append(expected_status.value)
        if msisdn is not None:
            clauses.append("msisdn = ?")
            params.append(normalize_msisdn(msisdn))

        where_sql = " AND ".join(clauses)
        try:
            await conn.execute("BEGIN IMMEDIATE")
            cursor = await conn.execute(
                f"""
                UPDATE pending_actions
                SET status = ?, updated_at = ?, result_summary = COALESCE(?, result_summary)
                WHERE {where_sql}
                """,
                params,
            )
            if cursor.rowcount == 0:
                await conn.rollback()
                current = await self.get_pending_action(action_id)
                raise ActionStatusConflictError(
                    action_id=action_id,
                    expected_status=expected_status,
                    current_status=current.status if current is not None else None,
                )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

        updated = await self.get_pending_action(action_id)
        if updated is None:
            raise ActionStatusConflictError(
                action_id=action_id,
                expected_status=expected_status,
                current_status=None,
                message=f"Action {action_id!r} disappeared after update.",
            )
        return updated

    async def cancel_active_non_executing_actions(
        self,
        thread_id: str,
        msisdn: str | None = None,
    ) -> int:
        """Cancel PROPOSED or AWAITING_SMS actions on (thread_id, msisdn); never EXECUTING."""
        conn = self._require_conn()
        now_iso = datetime.now(UTC).isoformat()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            if msisdn is not None:
                cursor = await conn.execute(
                    """
                    UPDATE pending_actions
                    SET status = ?, updated_at = ?
                    WHERE thread_id = ? AND msisdn = ? AND status IN (?, ?)
                    """,
                    (
                        ActionStatus.CANCELLED.value,
                        now_iso,
                        thread_id,
                        normalize_msisdn(msisdn),
                        ActionStatus.PROPOSED.value,
                        ActionStatus.AWAITING_SMS.value,
                    ),
                )
            else:
                cursor = await conn.execute(
                    """
                    UPDATE pending_actions
                    SET status = ?, updated_at = ?
                    WHERE thread_id = ? AND status IN (?, ?)
                    """,
                    (
                        ActionStatus.CANCELLED.value,
                        now_iso,
                        thread_id,
                        ActionStatus.PROPOSED.value,
                        ActionStatus.AWAITING_SMS.value,
                    ),
                )
            await conn.commit()
            return cursor.rowcount
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

    async def record_ticket(
        self,
        idempotency_key: str,
        thread_id: str,
        msisdn: str,
        ticket_id: str,
        payload: HandoffPayload,
    ) -> None:
        """Persist confirmed operator handoff ticket in tickets_log."""
        conn = self._require_conn()
        now_iso = datetime.now(UTC).isoformat()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                """
                INSERT OR IGNORE INTO tickets_log (
                    idempotency_key,
                    ticket_id,
                    thread_id,
                    msisdn,
                    handoff_reason,
                    payload_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idempotency_key,
                    ticket_id,
                    thread_id,
                    normalize_msisdn(msisdn),
                    payload.handoff_reason,
                    payload.model_dump_json(),
                    now_iso,
                ),
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

    async def get_ticket_by_idempotency_key(self, idempotency_key: str) -> str | None:
        """Return ticket_id if an idempotent ticket was already logged."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT ticket_id FROM tickets_log WHERE idempotency_key = ?",
            (idempotency_key,),
        )
        row = await cursor.fetchone()
        return str(row["ticket_id"]) if row is not None else None

    async def get_processed_response(
        self,
        thread_id: str,
        client_message_id: str,
    ) -> str | None:
        """Return cached serialized ChatTurnResponse for (thread_id, client_message_id)."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT response_json FROM processed_requests
            WHERE thread_id = ? AND client_message_id = ?
            """,
            (thread_id, client_message_id),
        )
        row = await cursor.fetchone()
        return str(row["response_json"]) if row is not None else None

    async def save_processed_response(
        self,
        thread_id: str,
        client_message_id: str,
        response_json: str,
    ) -> None:
        """Persist serialized ChatTurnResponse idempotently for HTTP retries."""
        conn = self._require_conn()
        now_iso = datetime.now(UTC).isoformat()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                """
                INSERT OR IGNORE INTO processed_requests (
                    thread_id,
                    client_message_id,
                    response_json,
                    created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (thread_id, client_message_id, response_json, now_iso),
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

    @staticmethod
    def _row_to_action(row: aiosqlite.Row) -> PendingAction:
        col_names = set(row.keys())
        raw_type = str(row["action_type"]) if "action_type" in col_names else "ACTIVATE_OPTION"
        action_type = cast(
            Literal[
                "ACTIVATE_OPTION",
                "DEACTIVATE_OPTION",
                "ENABLE_CONTENT_BLOCK",
                "ACTIVATE_PROMISED_PAYMENT",
            ],
            raw_type
            if raw_type
            in (
                "ACTIVATE_OPTION",
                "DEACTIVATE_OPTION",
                "ENABLE_CONTENT_BLOCK",
                "ACTIVATE_PROMISED_PAYMENT",
            )
            else "ACTIVATE_OPTION",
        )
        return PendingAction(
            action_id=str(row["action_id"]),
            thread_id=str(row["thread_id"]),
            msisdn=str(row["msisdn"]),
            option_id=str(row["option_id"]),
            action_type=action_type,
            offer_id=str(row["offer_id"]),
            expected_price_rub=float(row["expected_price_rub"]),
            terms_snapshot=json.loads(str(row["terms_snapshot"])),
            terms_hash=str(row["terms_hash"]),
            idempotency_key=str(row["idempotency_key"]),
            status=ActionStatus(str(row["status"])),
            requires_sms=bool(row["requires_sms"]),
            expires_at=datetime.fromisoformat(str(row["expires_at"])),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
            result_summary=(
                str(row["result_summary"]) if row["result_summary"] is not None else None
            ),
        )
