"""SQLite audit log repository implementing AuditLogPort with safe rollbacks."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import aiosqlite

from motiv_agent.domain.admin_models import AdminAuditEntryOut
from motiv_agent.domain.masking import sanitize_dialog_payload


class SqliteAuditLogRepository:
    """Async SQLite repository implementing AuditLogPort (`admin_audit_log`)."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        """Open SQLite connection with WAL/busy_timeout and ensure admin_audit_log schema."""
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
            raise RuntimeError("SqliteAuditLogRepository is not connected; call connect() first.")
        return self._conn

    async def init_schema(self) -> None:
        """Create admin_audit_log table and query indexes if missing."""
        conn = self._require_conn()
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS admin_audit_log (
                audit_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                actor TEXT NOT NULL,
                request_id TEXT NOT NULL,
                action TEXT NOT NULL,
                target_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                before_json TEXT,
                after_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_admin_audit_created_at
                ON admin_audit_log(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_admin_audit_target
                ON admin_audit_log(target_type, target_id);
            """
        )
        await conn.commit()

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
        """Persist an audit entry atomically with sanitized before/after snapshots."""
        conn = self._require_conn()
        audit_id = uuid4().hex
        now = datetime.now(UTC)
        now_iso = now.isoformat()

        safe_before = sanitize_dialog_payload(before) if before is not None else None
        safe_after = sanitize_dialog_payload(after) if after is not None else None
        before_str = (
            json.dumps(safe_before, ensure_ascii=False) if safe_before is not None else None
        )
        after_str = json.dumps(safe_after, ensure_ascii=False) if safe_after is not None else None

        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                """
                INSERT INTO admin_audit_log (
                    audit_id,
                    created_at,
                    actor,
                    request_id,
                    action,
                    target_type,
                    target_id,
                    before_json,
                    after_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    now_iso,
                    actor,
                    request_id,
                    action,
                    target_type,
                    target_id,
                    before_str,
                    after_str,
                ),
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

        return AdminAuditEntryOut(
            audit_id=audit_id,
            created_at=now,
            actor=actor,
            request_id=request_id,
            action=action,
            target_type=target_type,
            target_id=target_id,
            before_json=safe_before,
            after_json=safe_after,
        )

    async def list_entries(
        self,
        *,
        action: str | None = None,
        target_type: str | None = None,
        limit: int = 50,
    ) -> list[AdminAuditEntryOut]:
        """List audit log entries ordered newest first."""
        conn = self._require_conn()
        clauses: list[str] = []
        params: list[object] = []
        if action:
            clauses.append("action = ?")
            params.append(action)
        if target_type:
            clauses.append("target_type = ?")
            params.append(target_type)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 500)))
        cursor = await conn.execute(
            f"""
            SELECT * FROM admin_audit_log
            {where_sql}
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            params,
        )
        rows = await cursor.fetchall()
        return [self._row_to_entry(row) for row in rows]

    @staticmethod
    def _row_to_entry(row: aiosqlite.Row) -> AdminAuditEntryOut:
        before_raw = row["before_json"]
        after_raw = row["after_json"]
        return AdminAuditEntryOut(
            audit_id=str(row["audit_id"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            actor=str(row["actor"]),
            request_id=str(row["request_id"]),
            action=str(row["action"]),
            target_type=str(row["target_type"]),
            target_id=str(row["target_id"]),
            before_json=json.loads(str(before_raw)) if before_raw is not None else None,
            after_json=json.loads(str(after_raw)) if after_raw is not None else None,
        )
