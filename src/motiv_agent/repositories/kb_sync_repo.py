"""SQLite repository tracking KB chunk content hashes for incremental/blue-green sync."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import aiosqlite

from motiv_agent.domain.schemas import KbSyncRecord


class SqliteKbSyncRepository:
    """Async SQLite repository implementing KbSyncRepositoryPort (`kb_sync_state`)."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        """Open SQLite connection with WAL + busy_timeout and ensure kb_sync_state schema."""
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
            raise RuntimeError("SqliteKbSyncRepository is not connected; call connect() first.")
        return self._conn

    async def init_schema(self) -> None:
        """Create kb_sync_state table if it does not exist."""
        conn = self._require_conn()
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS kb_sync_state (
                parent_chunk_id TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        await conn.commit()

    async def get_all_states(self) -> dict[str, str]:
        """Return mapping parent_chunk_id -> content_hash."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT parent_chunk_id, content_hash FROM kb_sync_state"
        )
        rows = await cursor.fetchall()
        return {str(row["parent_chunk_id"]): str(row["content_hash"]) for row in rows}

    async def get_last_sync_at(self) -> str | None:
        """Return most recent updated_at ISO timestamp or None if never synced."""
        conn = self._require_conn()
        cursor = await conn.execute("SELECT MAX(updated_at) AS last_sync_at FROM kb_sync_state")
        row = await cursor.fetchone()
        if row is None or row["last_sync_at"] is None:
            return None
        return str(row["last_sync_at"])

    async def upsert_states(self, records: Sequence[KbSyncRecord]) -> None:
        """Insert or update chunk sync hashes in a single transaction."""
        if not records:
            return
        conn = self._require_conn()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.executemany(
                """
                INSERT INTO kb_sync_state (parent_chunk_id, content_hash, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(parent_chunk_id) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    updated_at = excluded.updated_at
                """,
                [(r.parent_chunk_id, r.content_hash, r.updated_at) for r in records],
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

    async def delete_states(self, parent_chunk_ids: Sequence[str]) -> None:
        """Delete rows matching removed parent_chunk_ids in a single transaction."""
        if not parent_chunk_ids:
            return
        conn = self._require_conn()
        placeholders = ", ".join("?" for _ in parent_chunk_ids)
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                f"DELETE FROM kb_sync_state WHERE parent_chunk_id IN ({placeholders})",
                tuple(parent_chunk_ids),
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

    async def replace_all_states(self, records: Sequence[KbSyncRecord]) -> None:
        """Atomically replace all rows in kb_sync_state (used after blue-green rebuild)."""
        conn = self._require_conn()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute("DELETE FROM kb_sync_state")
            if records:
                await conn.executemany(
                    """
                    INSERT INTO kb_sync_state (parent_chunk_id, content_hash, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    [(r.parent_chunk_id, r.content_hash, r.updated_at) for r in records],
                )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise
