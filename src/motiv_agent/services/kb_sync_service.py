"""Application service for incremental SHA-256 sync and Blue-Green KB rebuilds in Qdrant."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime

from qdrant_client import QdrantClient, models

from motiv_agent.adapters.qdrant_retriever import (
    build_child_point_specs,
    build_meta_point,
    build_points_structs,
    compute_corpus_sha256,
    create_qdrant_collection_schema,
    l2_normalize_matrix,
    text_to_sparse_vector,
)
from motiv_agent.domain.schemas import (
    KbSyncRecord,
    RebuildReport,
    RetrievedChunk,
    SyncReport,
    compute_chunk_hash,
)
from motiv_agent.ports import EmbeddingPort, KbSyncRepositoryPort

SmokeCheckHook = Callable[[QdrantClient, str], Awaitable[None] | None]


class CollectionNotFoundError(LookupError):
    """Raised when attempting to switch Qdrant alias to a missing collection."""

    def __init__(self, collection_name: str) -> None:
        self.collection_name = collection_name
        super().__init__(f"Qdrant collection {collection_name!r} does not exist.")


class KbSyncService:
    """Manages incremental SHA-256 sync with cascade delete & Blue-Green alias switching."""

    def __init__(
        self,
        *,
        client: QdrantClient,
        repo: KbSyncRepositoryPort,
        embedder: EmbeddingPort | None,
        collection_base_name: str,
        alias_name: str,
        provider_id: str = "stub",
        model_id: str = "stub-v1",
        is_server: bool = False,
        smoke_check: SmokeCheckHook | None = None,
    ) -> None:
        self._client = client
        self._repo = repo
        self._embedder = embedder
        self._collection_base_name = collection_base_name
        self._alias_name = alias_name
        self._provider_id = provider_id
        self._model_id = model_id
        self._is_server = is_server
        self._smoke_check = smoke_check

    @property
    def alias_name(self) -> str:
        """Configured Qdrant alias name."""
        return self._alias_name

    @property
    def collection_base_name(self) -> str:
        """Configured base Qdrant collection name."""
        return self._collection_base_name

    async def preview_diff(self, chunks: Sequence[RetrievedChunk]) -> tuple[int, int, int, int]:
        """Return (added, updated, deleted, unchanged) counts against kb_sync_state."""
        incoming_hashes = {chunk.chunk_id: compute_chunk_hash(chunk) for chunk in chunks}
        existing_hashes = await self._repo.get_all_states()
        deleted = len(set(existing_hashes) - set(incoming_hashes))
        added = sum(1 for c in chunks if c.chunk_id not in existing_hashes)
        updated = sum(
            1
            for c in chunks
            if c.chunk_id in existing_hashes
            and existing_hashes[c.chunk_id] != incoming_hashes[c.chunk_id]
        )
        unchanged = len(chunks) - added - updated
        return added, updated, deleted, unchanged

    async def get_alias_info(self) -> tuple[str, str | None, list[str]]:
        """Return (alias_name, active_collection, available_collections) from Qdrant."""

        def _fetch() -> tuple[str | None, list[str]]:
            aliases = self._client.get_aliases().aliases
            active: str | None = None
            for entry in aliases:
                if entry.alias_name == self._alias_name:
                    active = entry.collection_name
                    break
            cols = sorted(c.name for c in self._client.get_collections().collections)
            return active, cols

        active_col, available = await asyncio.to_thread(_fetch)
        return self._alias_name, active_col, available

    async def switch_alias(self, target_collection: str) -> str | None:
        """Atomically point alias_name at target_collection after verifying it exists."""

        def _switch() -> str | None:
            if not self._client.collection_exists(target_collection):
                raise CollectionNotFoundError(target_collection)
            previous: str | None = None
            for entry in self._client.get_aliases().aliases:
                if entry.alias_name == self._alias_name:
                    previous = entry.collection_name
                    break
            self._switch_alias_atomically(target_collection)
            return previous

        return await asyncio.to_thread(_switch)

    async def is_healthy(self) -> bool:
        """Check whether Qdrant client responds cleanly."""
        try:
            await asyncio.to_thread(self._client.get_collections)
            return True
        except Exception:
            return False

    async def get_last_sync_at(self) -> str | None:
        """Return latest sync ISO timestamp from KbSyncRepositoryPort."""
        return await self._repo.get_last_sync_at()

    async def sync_incremental(
        self,
        chunks: Sequence[RetrievedChunk],
        *,
        dry_run: bool = False,
    ) -> SyncReport:
        """Sync chunks incrementally by content_hash with cascade deletes per parent_chunk_id."""
        incoming_hashes = {chunk.chunk_id: compute_chunk_hash(chunk) for chunk in chunks}
        existing_hashes = await self._repo.get_all_states()

        deleted_ids = sorted(set(existing_hashes) - set(incoming_hashes))
        added_chunks = [c for c in chunks if c.chunk_id not in existing_hashes]
        updated_chunks = [
            c
            for c in chunks
            if c.chunk_id in existing_hashes
            and existing_hashes[c.chunk_id] != incoming_hashes[c.chunk_id]
        ]
        unchanged_count = len(chunks) - len(added_chunks) - len(updated_chunks)

        if dry_run or (not added_chunks and not updated_chunks and not deleted_ids):
            return SyncReport(
                added=len(added_chunks),
                updated=len(updated_chunks),
                deleted=len(deleted_ids),
                unchanged=unchanged_count,
                total_points_upserted=0,
            )

        to_upsert_chunks = [*added_chunks, *updated_chunks]
        specs = build_child_point_specs(to_upsert_chunks)
        dense_vectors: list[list[float]] | None = None
        vector_size = 0

        if self._embedder is not None and specs:
            raw_vectors = await self._embedder.embed_texts([text for _, text, _ in specs])
            if len(raw_vectors) != len(specs) or not raw_vectors or not raw_vectors[0]:
                raise ValueError(
                    f"Unexpected embedding batch size during sync: "
                    f"{len(raw_vectors)} vs {len(specs)}"
                )
            dense_vectors = l2_normalize_matrix(raw_vectors)
            vector_size = len(dense_vectors[0])

        target = await self._ensure_target_collection(vector_size=vector_size)

        cascade_delete_ids = [*deleted_ids, *(c.chunk_id for c in to_upsert_chunks)]
        if cascade_delete_ids and target is not None:
            await asyncio.to_thread(
                self._cascade_delete_parents,
                target,
                cascade_delete_ids,
            )

        points_upserted = 0
        if target is not None:
            points = build_points_structs(specs, dense_vectors=dense_vectors)
            resolved_vec_size, has_dense = await asyncio.to_thread(
                self._inspect_collection_dense_info,
                target,
                fallback_size=vector_size,
            )
            meta_pt = build_meta_point(
                provider_id=self._provider_id,
                model_id=self._model_id,
                vector_size=resolved_vec_size,
                has_dense=has_dense,
                chunks_sha256=compute_corpus_sha256(chunks),
            )
            all_points = [*points, meta_pt]
            await asyncio.to_thread(self._upsert_batches, target, all_points)
            points_upserted = len(specs)

        now_iso = datetime.now(UTC).isoformat()
        if deleted_ids:
            await self._repo.delete_states(deleted_ids)
        if to_upsert_chunks:
            await self._repo.upsert_states(
                [
                    KbSyncRecord(
                        parent_chunk_id=c.chunk_id,
                        content_hash=incoming_hashes[c.chunk_id],
                        updated_at=now_iso,
                    )
                    for c in to_upsert_chunks
                ]
            )

        return SyncReport(
            added=len(added_chunks),
            updated=len(updated_chunks),
            deleted=len(deleted_ids),
            unchanged=unchanged_count,
            total_points_upserted=points_upserted,
        )

    async def rebuild_blue_green(
        self,
        chunks: Sequence[RetrievedChunk],
        *,
        version_tag: str | None = None,
        smoke_query: str = "баланс тариф *104#",
    ) -> RebuildReport:
        """Build a new versioned collection, smoke-test it, and switch alias atomically."""
        tag = version_tag or datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        new_collection = f"{self._collection_base_name}_{tag}"
        if new_collection == self._alias_name:
            new_collection = f"{new_collection}_bg"

        created_collection = False
        try:
            specs = build_child_point_specs(chunks)
            if not specs:
                raise ValueError("Cannot perform Blue-Green rebuild with zero chunks.")

            dense_vectors: list[list[float]] | None = None
            vector_size = 0
            if self._embedder is not None:
                raw_vectors = await self._embedder.embed_texts([text for _, text, _ in specs])
                if len(raw_vectors) != len(specs) or not raw_vectors or not raw_vectors[0]:
                    raise ValueError(
                        f"Unexpected embedding batch size during rebuild: "
                        f"{len(raw_vectors)} vs {len(specs)}"
                    )
                dense_vectors = l2_normalize_matrix(raw_vectors)
                vector_size = len(dense_vectors[0])

            has_dense = dense_vectors is not None and vector_size > 0
            await asyncio.to_thread(
                create_qdrant_collection_schema,
                self._client,
                collection_name=new_collection,
                vector_size=vector_size if has_dense else None,
                is_server=self._is_server,
            )
            created_collection = True

            points = build_points_structs(specs, dense_vectors=dense_vectors)
            points.append(
                build_meta_point(
                    provider_id=self._provider_id,
                    model_id=self._model_id,
                    vector_size=vector_size,
                    has_dense=has_dense,
                    chunks_sha256=compute_corpus_sha256(chunks),
                )
            )
            await asyncio.to_thread(self._upsert_batches, new_collection, points)

            # Smoke test BEFORE switching alias
            col_info = await asyncio.to_thread(self._client.get_collection, new_collection)
            if (col_info.points_count or 0) <= 0:
                raise RuntimeError(f"Smoke check failed: collection {new_collection!r} is empty.")

            await asyncio.to_thread(
                self._client.query_points,
                collection_name=new_collection,
                query=text_to_sparse_vector(smoke_query),
                using="sparse",
                limit=1,
                with_payload=True,
            )
            if self._smoke_check is not None:
                hook_result = self._smoke_check(self._client, new_collection)
                if hook_result is not None:
                    await hook_result

            await asyncio.to_thread(self._switch_alias_atomically, new_collection)
        except Exception:
            if created_collection:
                await asyncio.to_thread(self._safe_delete_collection, new_collection)
            raise

        now_iso = datetime.now(UTC).isoformat()
        await self._repo.replace_all_states(
            [
                KbSyncRecord(
                    parent_chunk_id=c.chunk_id,
                    content_hash=compute_chunk_hash(c),
                    updated_at=now_iso,
                )
                for c in chunks
            ]
        )
        return RebuildReport(
            collection_name=new_collection,
            alias_name=self._alias_name,
            total_chunks=len(chunks),
            total_points_upserted=len(specs),
            version_tag=tag,
            switched_at=now_iso,
        )

    async def _ensure_target_collection(self, *, vector_size: int) -> str | None:
        exists = await asyncio.to_thread(self._client.collection_exists, self._alias_name)
        if exists:
            return self._alias_name
        if vector_size == 0 and self._embedder is not None:
            return None

        def _create_initial_backing() -> str:
            physical = (
                f"{self._collection_base_name}_v1"
                if self._collection_base_name == self._alias_name
                else self._collection_base_name
            )
            if self._client.collection_exists(physical):
                self._client.delete_collection(physical)
            create_qdrant_collection_schema(
                self._client,
                collection_name=physical,
                vector_size=vector_size if vector_size > 0 else None,
                is_server=self._is_server,
            )
            self._switch_alias_atomically(physical)
            return self._alias_name

        return await asyncio.to_thread(_create_initial_backing)

    def _cascade_delete_parents(
        self,
        collection_name: str,
        parent_ids: Sequence[str],
    ) -> None:
        for parent_id in parent_ids:
            self._client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="parent_chunk_id",
                                match=models.MatchValue(value=parent_id),
                            )
                        ]
                    )
                ),
            )

    def _upsert_batches(
        self,
        collection_name: str,
        points: Sequence[models.PointStruct],
    ) -> None:
        batch_size = 100
        for start in range(0, len(points), batch_size):
            self._client.upsert(
                collection_name=collection_name,
                points=list(points[start : start + batch_size]),
            )

    def _inspect_collection_dense_info(
        self,
        collection_name: str,
        *,
        fallback_size: int,
    ) -> tuple[int, bool]:
        col_info = self._client.get_collection(collection_name)
        vectors = (
            col_info.config.params.vectors
            if (col_info.config and col_info.config.params)
            else None
        )
        if isinstance(vectors, dict) and "dense" in vectors:
            dense_cfg = vectors["dense"]
            return int(dense_cfg.size), True
        if fallback_size > 0:
            return fallback_size, True
        return 0, False

    def _switch_alias_atomically(self, target_collection: str) -> None:
        existing_aliases = {a.alias_name for a in self._client.get_aliases().aliases}
        ops: list[models.AliasOperations] = []
        if self._alias_name in existing_aliases:
            ops.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=self._alias_name)
                )
            )
        ops.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=target_collection,
                    alias_name=self._alias_name,
                )
            )
        )
        self._client.update_collection_aliases(change_aliases_operations=ops)

    def _safe_delete_collection(self, collection_name: str) -> None:
        try:
            if self._client.collection_exists(collection_name):
                self._client.delete_collection(collection_name)
        except Exception:
            pass
