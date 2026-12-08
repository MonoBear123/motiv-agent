"""SQLite KB store repository implementing KbStorePort for editable parent chunks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import aiosqlite

from motiv_agent.domain.admin_models import StoredKbChunk
from motiv_agent.domain.schemas import RetrievedChunk, compute_chunk_hash
from motiv_agent.repositories.catalog_repo import normalize_region_name, normalize_tariff_name


class SqliteKbStoreRepository:
    """Async SQLite repository storing editable KB parent chunks and review flags."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        """Open SQLite connection with WAL/busy_timeout and ensure kb_chunks schema."""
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
            raise RuntimeError("SqliteKbStoreRepository is not connected; call connect() first.")
        return self._conn

    async def init_schema(self) -> None:
        """Create kb_chunks table and indexes if missing."""
        conn = self._require_conn()
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS kb_chunks (
                parent_chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                category TEXT NOT NULL,
                tariff TEXT,
                region TEXT,
                roaming_country TEXT,
                effective_from TEXT NOT NULL,
                valid_until TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                footnotes_json TEXT NOT NULL DEFAULT '[]',
                contextual_prefix TEXT,
                synthetic_questions_json TEXT NOT NULL DEFAULT '[]',
                content_hash TEXT NOT NULL,
                needs_review INTEGER NOT NULL DEFAULT 0,
                review_comment TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_kb_chunks_category_active
                ON kb_chunks(category, is_active, needs_review);
            """
        )
        await conn.commit()

    async def seed_if_empty(self, chunks: Sequence[RetrievedChunk]) -> None:
        """Seed initial KB chunks only if kb_chunks is currently empty."""
        if not chunks:
            return
        conn = self._require_conn()
        cursor = await conn.execute("SELECT COUNT(*) AS cnt FROM kb_chunks")
        row = await cursor.fetchone()
        if row is not None and int(row["cnt"]) > 0:
            return

        now = datetime.now(UTC)
        now_iso = now.isoformat()
        records = [
            (
                c.chunk_id,
                c.doc_id,
                c.title,
                c.text,
                c.metadata.category,
                c.metadata.tariff,
                c.metadata.region,
                c.metadata.roaming_country,
                c.metadata.effective_from or c.metadata.effective_date,
                c.metadata.valid_until,
                1 if c.metadata.is_active else 0,
                json.dumps(c.metadata.footnotes, ensure_ascii=False),
                c.contextual_prefix,
                json.dumps(c.synthetic_questions, ensure_ascii=False),
                compute_chunk_hash(c),
                0,
                None,
                now_iso,
            )
            for c in chunks
        ]
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.executemany(
                """
                INSERT OR IGNORE INTO kb_chunks (
                    parent_chunk_id,
                    doc_id,
                    title,
                    text,
                    category,
                    tariff,
                    region,
                    roaming_country,
                    effective_from,
                    valid_until,
                    is_active,
                    footnotes_json,
                    contextual_prefix,
                    synthetic_questions_json,
                    content_hash,
                    needs_review,
                    review_comment,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise

    async def list_chunks(
        self,
        *,
        category: str | None = None,
        region: str | None = None,
        tariff: str | None = None,
        is_active: bool | None = None,
        needs_review: bool | None = None,
    ) -> list[StoredKbChunk]:
        """List stored KB parent chunks filtered by metadata and review status."""
        conn = self._require_conn()
        cursor = await conn.execute("SELECT * FROM kb_chunks ORDER BY parent_chunk_id ASC")
        rows = await cursor.fetchall()
        all_chunks = [self._row_to_chunk(row) for row in rows]

        cat_cf = category.strip().casefold() if category and category.strip() else None
        reg_cf = (
            normalize_region_name(region).casefold() if region and region.strip() else None
        )
        tariff_cf = (
            normalize_tariff_name(tariff) if tariff and tariff.strip() else None
        )

        filtered: list[StoredKbChunk] = []
        for chunk in all_chunks:
            if cat_cf is not None and chunk.category.strip().casefold() != cat_cf:
                continue
            if reg_cf is not None:
                chunk_reg = normalize_region_name(chunk.region).casefold() if chunk.region else ""
                if chunk_reg != reg_cf:
                    continue
            if tariff_cf is not None:
                chunk_tariff = normalize_tariff_name(chunk.tariff) if chunk.tariff else ""
                if chunk_tariff != tariff_cf:
                    continue
            if is_active is not None and chunk.is_active != is_active:
                continue
            if needs_review is not None and chunk.needs_review != needs_review:
                continue
            filtered.append(chunk)
        return filtered

    async def get_chunk(self, parent_chunk_id: str) -> StoredKbChunk | None:
        """Fetch a single stored KB chunk by parent_chunk_id."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT * FROM kb_chunks WHERE parent_chunk_id = ?",
            (parent_chunk_id,),
        )
        row = await cursor.fetchone()
        return self._row_to_chunk(row) if row is not None else None

    async def upsert_chunk(self, chunk: StoredKbChunk) -> StoredKbChunk:
        """Insert or update a KB chunk with canonical SHA-256 content_hash."""
        conn = self._require_conn()
        retrieved = chunk.to_retrieved_chunk()
        canonical_hash = compute_chunk_hash(retrieved)
        now = datetime.now(UTC)
        stored = chunk.model_copy(
            update={
                "content_hash": canonical_hash,
                "updated_at": now,
            }
        )
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                """
                INSERT INTO kb_chunks (
                    parent_chunk_id,
                    doc_id,
                    title,
                    text,
                    category,
                    tariff,
                    region,
                    roaming_country,
                    effective_from,
                    valid_until,
                    is_active,
                    footnotes_json,
                    contextual_prefix,
                    synthetic_questions_json,
                    content_hash,
                    needs_review,
                    review_comment,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(parent_chunk_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    title = excluded.title,
                    text = excluded.text,
                    category = excluded.category,
                    tariff = excluded.tariff,
                    region = excluded.region,
                    roaming_country = excluded.roaming_country,
                    effective_from = excluded.effective_from,
                    valid_until = excluded.valid_until,
                    is_active = excluded.is_active,
                    footnotes_json = excluded.footnotes_json,
                    contextual_prefix = excluded.contextual_prefix,
                    synthetic_questions_json = excluded.synthetic_questions_json,
                    content_hash = excluded.content_hash,
                    needs_review = excluded.needs_review,
                    review_comment = excluded.review_comment,
                    updated_at = excluded.updated_at
                """,
                (
                    stored.parent_chunk_id,
                    stored.doc_id,
                    stored.title,
                    stored.text,
                    stored.category,
                    stored.tariff,
                    stored.region,
                    stored.roaming_country,
                    stored.effective_from.isoformat(),
                    stored.valid_until.isoformat() if stored.valid_until else None,
                    1 if stored.is_active else 0,
                    json.dumps(stored.footnotes, ensure_ascii=False),
                    stored.contextual_prefix,
                    json.dumps(stored.synthetic_questions, ensure_ascii=False),
                    stored.content_hash,
                    1 if stored.needs_review else 0,
                    stored.review_comment,
                    stored.updated_at.isoformat(),
                ),
            )
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise
        return stored

    async def set_needs_review(
        self,
        parent_chunk_id: str,
        *,
        needs_review: bool,
        comment: str | None = None,
    ) -> StoredKbChunk | None:
        """Update needs_review flag and optional comment on an existing KB chunk."""
        conn = self._require_conn()
        now_iso = datetime.now(UTC).isoformat()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            cursor = await conn.execute(
                """
                UPDATE kb_chunks
                SET needs_review = ?,
                    review_comment = COALESCE(?, review_comment),
                    updated_at = ?
                WHERE parent_chunk_id = ?
                """,
                (1 if needs_review else 0, comment, now_iso, parent_chunk_id),
            )
            if cursor.rowcount == 0:
                await conn.rollback()
                return None
            await conn.commit()
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise
        return await self.get_chunk(parent_chunk_id)

    @staticmethod
    def _row_to_chunk(row: aiosqlite.Row) -> StoredKbChunk:
        valid_until_raw = row["valid_until"]
        return StoredKbChunk(
            parent_chunk_id=str(row["parent_chunk_id"]),
            doc_id=str(row["doc_id"]),
            title=str(row["title"]),
            text=str(row["text"]),
            category=str(row["category"]),
            tariff=str(row["tariff"]) if row["tariff"] is not None else None,
            region=str(row["region"]) if row["region"] is not None else None,
            roaming_country=(
                str(row["roaming_country"]) if row["roaming_country"] is not None else None
            ),
            effective_from=date.fromisoformat(str(row["effective_from"])[:10]),
            valid_until=(
                date.fromisoformat(str(valid_until_raw)[:10])
                if valid_until_raw is not None
                else None
            ),
            is_active=bool(row["is_active"]),
            footnotes=[str(x) for x in json.loads(str(row["footnotes_json"]))],
            contextual_prefix=(
                str(row["contextual_prefix"])
                if row["contextual_prefix"] is not None
                else None
            ),
            synthetic_questions=[
                str(q) for q in json.loads(str(row["synthetic_questions_json"]))
            ],
            content_hash=str(row["content_hash"]),
            needs_review=bool(row["needs_review"]),
            review_comment=(
                str(row["review_comment"]) if row["review_comment"] is not None else None
            ),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
        )
