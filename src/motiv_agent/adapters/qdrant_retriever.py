"""Qdrant RetrieverPort adapter with Hybrid Dense + Sparse + RRF, Parent-Document, & dates."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
import zlib
from collections.abc import Sequence
from datetime import date
from typing import Any, Literal

import numpy as np
from qdrant_client import QdrantClient, models

from motiv_agent.domain.schemas import (
    ChunkMetadata,
    RetrievalFilters,
    RetrievedChunk,
    compute_chunk_hash,
)
from motiv_agent.ports import EmbeddingPort
from motiv_agent.repositories.catalog_repo import normalize_region_name, normalize_tariff_name

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\*[0-9*#]+#|[a-zа-яё0-9]+", re.IGNORECASE)
META_POINT_ID = str(uuid.uuid5(uuid.NAMESPACE_OID, "__motiv_kb_index_meta__"))
_SPARSE_STOPWORDS = frozenset(
    {
        "в",
        "и",
        "на",
        "по",
        "с",
        "к",
        "о",
        "у",
        "за",
        "от",
        "до",
        "для",
        "при",
        "из",
        "а",
        "но",
        "не",
        "как",
        "что",
        "это",
        "то",
        "ли",
        "или",
        "же",
        "бы",
        "во",
        "со",
    }
)


def date_to_int(date_str: str | None, *, default: int = 99991231) -> int:
    """Convert YYYY-MM-DD ISO string into YYYYMMDD int for Qdrant Range filters."""
    if not date_str or not date_str.strip():
        return default
    cleaned = date_str.strip()[:10].replace("-", "")
    if len(cleaned) != 8 or not cleaned.isdigit():
        raise ValueError(f"Expected ISO date YYYY-MM-DD, got {date_str!r}")
    return int(cleaned)


def tokenize_telecom_text(text: str) -> list[str]:
    """Tokenize text preserving telecom USSD codes (*104#), 4G/LTE/eSIM/VoLTE, and numbers."""
    return [tok.lower().replace("ё", "е") for tok in _TOKEN_RE.findall(text)]


def text_to_sparse_vector(text: str) -> models.SparseVector:
    """Build deterministic TF sparse vector hashed with zlib.crc32(token) % 2**31."""
    counts: dict[int, float] = {}
    for token in tokenize_telecom_text(text):
        if token in _SPARSE_STOPWORDS:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        idx = zlib.crc32(token.encode("utf-8")) % (2**31)
        counts[idx] = counts.get(idx, 0.0) + 1.0

    if not counts:
        return models.SparseVector(indices=[], values=[])

    sorted_items = sorted(counts.items(), key=lambda pair: pair[0])
    return models.SparseVector(
        indices=[idx for idx, _ in sorted_items],
        values=[val for _, val in sorted_items],
    )


def point_uuid(chunk_id: str, suffix: str) -> str:
    """Return deterministic UUIDv5 for a child point belonging to chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"{chunk_id}:{suffix}"))


def l2_normalize_vector(raw: Sequence[float]) -> list[float]:
    """L2-normalize a dense vector cleanly."""
    arr = np.asarray(raw, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return []
    normalized = arr / norm
    return [float(x) for x in normalized.tolist()]


def l2_normalize_matrix(raw_vectors: list[list[float]]) -> list[list[float]]:
    """L2-normalize a 2D embedding matrix cleanly."""
    matrix = np.asarray(raw_vectors, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = matrix / np.where(norms == 0.0, 1.0, norms)
    return [[float(val) for val in row] for row in normalized.tolist()]


def compute_corpus_sha256(chunks: Sequence[RetrievedChunk]) -> str:
    """Compute canonical SHA-256 over the full KBChunk sequence."""
    payload = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "hash": compute_chunk_hash(c)}
        for c in chunks
    ]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def build_parent_payload(parent: RetrievedChunk, *, point_type: str) -> dict[str, Any]:
    """Build full Parent-Document payload with integer effective_from/valid_until bounds."""
    meta = parent.metadata
    canonical_region = normalize_region_name(meta.region) if meta.region else None
    eff_from = meta.effective_from or meta.effective_date
    return {
        "parent_chunk_id": parent.chunk_id,
        "point_type": point_type,
        "content_hash": compute_chunk_hash(parent),
        "doc_id": parent.doc_id,
        "title": parent.title,
        "text": parent.text,
        "category": meta.category,
        "tariff": meta.tariff,
        "region": canonical_region,
        "raw_region": meta.region,
        "roaming_country": meta.roaming_country,
        "effective_date": eff_from,
        "effective_from": eff_from,
        "valid_until": meta.valid_until,
        "effective_from_int": date_to_int(eff_from),
        "valid_until_int": date_to_int(meta.valid_until, default=99991231),
        "is_active": meta.is_active,
        "footnotes": list(meta.footnotes),
        "contextual_prefix": parent.contextual_prefix,
        "synthetic_questions": list(parent.synthetic_questions),
    }


def build_child_point_specs(
    chunks: Sequence[RetrievedChunk],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Expand parent KBChunks into (point_id, text_to_embed, payload) child records."""
    specs: list[tuple[str, str, dict[str, Any]]] = []
    for parent in chunks:
        chunk_text = (
            f"{parent.contextual_prefix}\n{parent.text}"
            if parent.contextual_prefix
            else parent.text
        )
        specs.append(
            (
                point_uuid(parent.chunk_id, "chunk"),
                chunk_text,
                build_parent_payload(parent, point_type="chunk"),
            )
        )
        for idx, question in enumerate(parent.synthetic_questions):
            clean_q = question.strip()
            if not clean_q:
                continue
            specs.append(
                (
                    point_uuid(parent.chunk_id, f"q:{idx}"),
                    clean_q,
                    build_parent_payload(parent, point_type="question"),
                )
            )
    return specs


def build_meta_point(
    *,
    provider_id: str,
    model_id: str,
    vector_size: int,
    has_dense: bool,
    chunks_sha256: str,
) -> models.PointStruct:
    """Create non-retrievable metadata point storing collection index version info."""
    meta_vec: dict[str, Any] = (
        {"dense": [1.0] + [0.0] * (vector_size - 1)}
        if has_dense and vector_size > 0
        else {"sparse": models.SparseVector(indices=[], values=[])}
    )
    return models.PointStruct(
        id=META_POINT_ID,
        vector=meta_vec,
        payload={
            "point_type": "__meta__",
            "is_active": False,
            "embedding_provider": provider_id,
            "embedding_model": model_id,
            "vector_size": vector_size,
            "has_dense": has_dense,
            "chunks_sha256": chunks_sha256,
        },
    )


def create_qdrant_collection_schema(
    client: QdrantClient,
    *,
    collection_name: str,
    vector_size: int | None,
    is_server: bool,
) -> None:
    """Create Qdrant collection with named dense+sparse vectors and optional server indexes."""
    has_dense = vector_size is not None and vector_size > 0
    vectors_cfg: dict[str, models.VectorParams] = (
        {"dense": models.VectorParams(size=vector_size, distance=models.Distance.COSINE)}
        if has_dense and vector_size is not None
        else {}
    )
    client.create_collection(
        collection_name=collection_name,
        vectors_config=vectors_cfg,
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    if is_server:
        schema_fields: tuple[tuple[str, models.PayloadSchemaType], ...] = (
            ("is_active", models.PayloadSchemaType.BOOL),
            ("region", models.PayloadSchemaType.KEYWORD),
            ("tariff", models.PayloadSchemaType.KEYWORD),
            ("roaming_country", models.PayloadSchemaType.KEYWORD),
            ("category", models.PayloadSchemaType.KEYWORD),
            ("parent_chunk_id", models.PayloadSchemaType.KEYWORD),
            ("effective_from_int", models.PayloadSchemaType.INTEGER),
            ("valid_until_int", models.PayloadSchemaType.INTEGER),
        )
        for field_name, field_type in schema_fields:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_type,
            )


def build_points_structs(
    specs: Sequence[tuple[str, str, dict[str, Any]]],
    *,
    dense_vectors: Sequence[list[float]] | None,
) -> list[models.PointStruct]:
    """Assemble Qdrant PointStruct list combining sparse TF vectors and optional dense vectors."""
    has_dense = dense_vectors is not None
    points: list[models.PointStruct] = []
    for idx, (pt_id, text, payload) in enumerate(specs):
        vector_dict: dict[str, Any] = {"sparse": text_to_sparse_vector(text)}
        if has_dense and dense_vectors is not None:
            vector_dict["dense"] = dense_vectors[idx]
        points.append(models.PointStruct(id=pt_id, vector=vector_dict, payload=payload))
    return points


def _payload_to_retrieved_chunk(payload: dict[str, Any], *, score: float) -> RetrievedChunk:
    region_val = payload.get("raw_region")
    if region_val is None:
        region_val = payload.get("region")
    eff_from = str(payload.get("effective_from") or payload.get("effective_date") or "")
    valid_until_raw = payload.get("valid_until")
    return RetrievedChunk(
        chunk_id=str(payload["parent_chunk_id"]),
        doc_id=str(payload["doc_id"]),
        title=str(payload["title"]),
        text=str(payload["text"]),
        score=score,
        metadata=ChunkMetadata(
            category=str(payload["category"]),
            tariff=str(payload["tariff"]) if payload.get("tariff") is not None else None,
            region=str(region_val) if region_val is not None else None,
            roaming_country=(
                str(payload["roaming_country"])
                if payload.get("roaming_country") is not None
                else None
            ),
            effective_date=eff_from,
            effective_from=eff_from,
            valid_until=str(valid_until_raw) if valid_until_raw is not None else None,
            is_active=bool(payload.get("is_active", True)),
            footnotes=[str(item) for item in (payload.get("footnotes") or [])],
        ),
        contextual_prefix=(
            str(payload["contextual_prefix"])
            if payload.get("contextual_prefix") is not None
            else None
        ),
        synthetic_questions=[str(q) for q in (payload.get("synthetic_questions") or [])],
    )


class QdrantRetriever:
    """RetrieverPort using Qdrant Hybrid Dense + Sparse + Fusion.RRF + Parent-Document."""

    def __init__(
        self,
        *,
        client: QdrantClient,
        collection_name: str,
        chunks: Sequence[RetrievedChunk],
        embedder: EmbeddingPort | None,
        provider_id: str,
        model_id: str,
        alias_name: str | None = None,
        is_server: bool = False,
        min_semantic_score: float = 0.35,
        min_sparse_score: float = 0.5,
        warmup_retry_cooldown_sec: float = 60.0,
    ) -> None:
        self._client = client
        self._base_collection_name = collection_name
        self._alias_name = alias_name
        self._collection_name = alias_name or collection_name
        self._chunks = list(chunks)
        self._embedder = embedder
        self._provider_id = provider_id
        self._model_id = model_id
        self._is_server = is_server
        self._min_semantic_score = min_semantic_score
        self._min_sparse_score = min_sparse_score
        self._warmup_retry_cooldown_sec = warmup_retry_cooldown_sec

        self._warmup_lock = asyncio.Lock()
        self._index_ready = False
        self._collection_has_dense = False
        self.last_warmup_attempt_at: float | None = None
        self.index_mode: Literal["hybrid", "sparse_fallback"] = (
            "sparse_fallback" if embedder is None else "hybrid"
        )
        self._embedding_error_count = 0
        self._qdrant_error_count = 0

        self._tariff_map: dict[str, str] = {}
        self._roaming_map: dict[str, str] = {}
        self._category_map: dict[str, str] = {}
        self._rebuild_metadata_maps()

    def _rebuild_metadata_maps(self) -> None:
        self._tariff_map.clear()
        self._roaming_map.clear()
        self._category_map.clear()
        for chunk in self._chunks:
            if chunk.metadata.tariff:
                self._tariff_map[normalize_tariff_name(chunk.metadata.tariff)] = (
                    chunk.metadata.tariff
                )
            if chunk.metadata.roaming_country:
                self._roaming_map[chunk.metadata.roaming_country.strip().casefold()] = (
                    chunk.metadata.roaming_country
                )
            if chunk.metadata.category:
                self._category_map[chunk.metadata.category.strip().casefold()] = (
                    chunk.metadata.category
                )

    def update_chunks(self, chunks: Sequence[RetrievedChunk]) -> None:
        """Update in-memory chunk list and metadata maps after admin KB edits."""
        self._chunks = list(chunks)
        self._rebuild_metadata_maps()

    @property
    def error_counts(self) -> dict[str, int]:
        """Return external dependency error counters observed by this retriever."""
        return {
            "embeddings": self._embedding_error_count,
            "qdrant": self._qdrant_error_count,
        }

    @property
    def active_collection_name(self) -> str:
        """Collection or alias name queried at runtime."""
        return self._collection_name

    @property
    def search_mode(self) -> Literal["hybrid", "sparse_fallback"]:
        """Return current active retrieval mode for health checks and telemetry."""
        return self.index_mode

    async def warmup(self) -> None:
        """Ensure target collection/alias matches KB chunks & embedding metadata."""
        async with self._warmup_lock:
            await self._warmup_locked()

    async def force_warmup(self) -> None:
        """Force immediate embedding/Qdrant warmup retry bypassing cooldown."""
        async with self._warmup_lock:
            self.last_warmup_attempt_at = None
            self._index_ready = False
            await self._warmup_locked()
            if self._embedder is not None and self._collection_has_dense:
                try:
                    raw_q = await self._embedder.embed_query("тест")
                    normed = l2_normalize_vector(raw_q)
                    if not normed:
                        raise ValueError("embed_query returned zero or empty vector")
                    self.index_mode = "hybrid"
                except Exception as exc:
                    self._embedding_error_count += 1
                    self.last_warmup_attempt_at = time.monotonic()
                    self.index_mode = "sparse_fallback"
                    logger.warning("Qdrant force_warmup embed_query check failed: %s", exc)

    async def _is_collection_up_to_date(self, chunks_sha: str) -> tuple[bool, bool]:
        exists = await asyncio.to_thread(self._client.collection_exists, self._collection_name)
        if not exists:
            return False, False
        records = await asyncio.to_thread(
            self._client.retrieve,
            collection_name=self._collection_name,
            ids=[META_POINT_ID],
            with_payload=True,
        )
        if not records or records[0].payload is None:
            # Collection may have been created externally via rebuild_blue_green/sync
            col_info = await asyncio.to_thread(self._client.get_collection, self._collection_name)
            has_dense = bool(
                col_info.config
                and col_info.config.params
                and isinstance(col_info.config.params.vectors, dict)
                and "dense" in col_info.config.params.vectors
            )
            return True, has_dense
        meta = records[0].payload
        if meta.get("chunks_sha256") != chunks_sha:
            return False, False
        if meta.get("embedding_provider") != self._provider_id:
            return False, False
        if meta.get("embedding_model") != self._model_id:
            return False, False

        has_dense = bool(meta.get("has_dense", False))
        if self._embedder is not None and not has_dense:
            return False, False
        return True, has_dense

    async def _warmup_locked(self) -> None:
        if not self._chunks:
            exists = await asyncio.to_thread(
                self._client.collection_exists, self._collection_name
            )
            if exists:
                col_info = await asyncio.to_thread(
                    self._client.get_collection, self._collection_name
                )
                has_dense = bool(
                    col_info.config
                    and col_info.config.params
                    and isinstance(col_info.config.params.vectors, dict)
                    and "dense" in col_info.config.params.vectors
                )
                self._collection_has_dense = has_dense
                self.index_mode = (
                    "hybrid" if (has_dense and self._embedder is not None) else "sparse_fallback"
                )
            else:
                self._collection_has_dense = False
                self.index_mode = "sparse_fallback"
            self._index_ready = True
            return

        chunks_sha = compute_corpus_sha256(self._chunks)
        if self._index_ready and (self._embedder is None or self._collection_has_dense):
            return

        up_to_date, existing_dense = await self._is_collection_up_to_date(chunks_sha)
        if up_to_date:
            self._collection_has_dense = existing_dense
            self.index_mode = (
                "hybrid" if (existing_dense and self._embedder is not None) else "sparse_fallback"
            )
            self._index_ready = True
            return

        specs = build_child_point_specs(self._chunks)
        self.last_warmup_attempt_at = time.monotonic()

        dense_vectors: list[list[float]] | None = None
        vector_size = 0
        if self._embedder is not None and specs:
            texts = [text for _, text, _ in specs]
            try:
                raw = await self._embedder.embed_texts(texts)
                if len(raw) != len(specs) or not raw or not raw[0]:
                    raise ValueError(
                        f"Unexpected embedding batch size: {len(raw)} vs {len(specs)}"
                    )
                dense_vectors = l2_normalize_matrix(raw)
                vector_size = len(dense_vectors[0])
            except Exception as exc:
                self._embedding_error_count += 1
                logger.warning(
                    "Qdrant dense embedding warmup failed, using sparse_fallback: %s", exc
                )
                dense_vectors = None
                vector_size = 0

        has_dense = dense_vectors is not None and vector_size > 0
        await asyncio.to_thread(
            self._recreate_and_upsert,
            specs=specs,
            dense_vectors=dense_vectors,
            vector_size=vector_size,
            has_dense=has_dense,
            chunks_sha=chunks_sha,
        )
        self._collection_has_dense = has_dense
        self.index_mode = "hybrid" if has_dense else "sparse_fallback"
        self._index_ready = True

    def _recreate_and_upsert(
        self,
        *,
        specs: list[tuple[str, str, dict[str, Any]]],
        dense_vectors: list[list[float]] | None,
        vector_size: int,
        has_dense: bool,
        chunks_sha: str,
    ) -> None:
        if self._alias_name:
            physical = (
                self._base_collection_name
                if self._base_collection_name != self._alias_name
                else f"{self._base_collection_name}_v1"
            )
            existing_aliases = {a.alias_name for a in self._client.get_aliases().aliases}
            if self._client.collection_exists(physical):
                self._client.delete_collection(physical)
            create_qdrant_collection_schema(
                self._client,
                collection_name=physical,
                vector_size=vector_size if has_dense else None,
                is_server=self._is_server,
            )
            points = build_points_structs(specs, dense_vectors=dense_vectors)
            points.append(
                build_meta_point(
                    provider_id=self._provider_id,
                    model_id=self._model_id,
                    vector_size=vector_size,
                    has_dense=has_dense,
                    chunks_sha256=chunks_sha,
                )
            )
            batch_size = 100
            for start in range(0, len(points), batch_size):
                self._client.upsert(
                    collection_name=physical,
                    points=points[start : start + batch_size],
                )
            alias_ops: list[models.AliasOperations] = []
            if self._alias_name in existing_aliases:
                alias_ops.append(
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=self._alias_name)
                    )
                )
            alias_ops.append(
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=physical,
                        alias_name=self._alias_name,
                    )
                )
            )
            self._client.update_collection_aliases(change_aliases_operations=alias_ops)
            return

        if self._client.collection_exists(self._collection_name):
            self._client.delete_collection(self._collection_name)

        create_qdrant_collection_schema(
            self._client,
            collection_name=self._collection_name,
            vector_size=vector_size if has_dense else None,
            is_server=self._is_server,
        )
        points = build_points_structs(specs, dense_vectors=dense_vectors)
        points.append(
            build_meta_point(
                provider_id=self._provider_id,
                model_id=self._model_id,
                vector_size=vector_size,
                has_dense=has_dense,
                chunks_sha256=chunks_sha,
            )
        )
        batch_size = 100
        for start in range(0, len(points), batch_size):
            self._client.upsert(
                collection_name=self._collection_name,
                points=points[start : start + batch_size],
            )

    async def _ensure_index(self) -> bool:
        """Warm up index if needed and return whether dense retry should run after cooldown."""
        if not self._index_ready:
            await self.warmup()
            return self._collection_has_dense

        if self._embedder is None or self.index_mode != "sparse_fallback":
            return self._collection_has_dense and self.index_mode == "hybrid"

        now = time.monotonic()
        if (
            self.last_warmup_attempt_at is not None
            and (now - self.last_warmup_attempt_at) < self._warmup_retry_cooldown_sec
        ):
            return False

        async with self._warmup_lock:
            if not self._collection_has_dense:
                if (
                    self.last_warmup_attempt_at is None
                    or (time.monotonic() - self.last_warmup_attempt_at)
                    >= self._warmup_retry_cooldown_sec
                ):
                    await self._warmup_locked()
                return self._collection_has_dense
            if (
                self.index_mode == "sparse_fallback"
                and (
                    self.last_warmup_attempt_at is None
                    or (time.monotonic() - self.last_warmup_attempt_at)
                    >= self._warmup_retry_cooldown_sec
                )
            ):
                return True
        return False

    def _build_qdrant_filter(
        self,
        filters: RetrievalFilters,
        *,
        today_int: int,
    ) -> models.Filter:
        must: list[models.Condition] = [
            models.FieldCondition(key="is_active", match=models.MatchValue(value=True)),
            models.FieldCondition(
                key="effective_from_int",
                range=models.Range(lte=today_int),
            ),
            models.FieldCondition(
                key="valid_until_int",
                range=models.Range(gte=today_int),
            ),
        ]
        if filters.region:
            norm_region = normalize_region_name(filters.region)
            must.append(
                models.Filter(
                    should=[
                        models.FieldCondition(
                            key="region",
                            match=models.MatchValue(value=norm_region),
                        ),
                        models.IsNullCondition(is_null=models.PayloadField(key="region")),
                    ]
                )
            )
        if filters.tariff:
            target_tariff = self._tariff_map.get(
                normalize_tariff_name(filters.tariff),
                filters.tariff.strip(),
            )
            must.append(
                models.FieldCondition(key="tariff", match=models.MatchValue(value=target_tariff))
            )
        if filters.roaming_country:
            target_country = self._roaming_map.get(
                filters.roaming_country.strip().casefold(),
                filters.roaming_country.strip(),
            )
            must.append(
                models.FieldCondition(
                    key="roaming_country",
                    match=models.MatchValue(value=target_country),
                )
            )
        if filters.category:
            target_category = self._category_map.get(
                filters.category.strip().casefold(),
                filters.category.strip(),
            )
            must.append(
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=target_category),
                )
            )
        return models.Filter(must=must)

    async def retrieve(
        self,
        query: str,
        filters: RetrievalFilters | None = None,
        top_k: int = 5,
        as_of_date: date | None = None,
    ) -> list[RetrievedChunk]:
        """Run Qdrant hybrid/sparse search with date/metadata filter & Parent-Document dedup."""
        allow_dense = await self._ensure_index()
        exists = await asyncio.to_thread(self._client.collection_exists, self._collection_name)
        if not exists:
            return []

        active_filters = filters or RetrievalFilters()
        effective_day = as_of_date or date.today()
        today_int = int(effective_day.strftime("%Y%m%d"))
        qdrant_filter = self._build_qdrant_filter(active_filters, today_int=today_int)
        prefetch_limit = max(top_k * 6, 30)
        query_sparse = text_to_sparse_vector(query)

        query_dense: list[float] | None = None
        if allow_dense and self._embedder is not None and self._collection_has_dense:
            try:
                raw_q = await self._embedder.embed_query(query)
                normed = l2_normalize_vector(raw_q)
                if not normed:
                    raise ValueError("embed_query returned zero or empty vector")
                query_dense = normed
                self.index_mode = "hybrid"
            except Exception as exc:
                self._embedding_error_count += 1
                logger.warning(
                    "Qdrant embed_query failed; falling back to sparse_fallback: %s", exc
                )
                self.index_mode = "sparse_fallback"
                self.last_warmup_attempt_at = time.monotonic()
                query_dense = None

        points: list[models.ScoredPoint] = []
        if query_dense is not None:
            prefetches: list[models.Prefetch] = [
                models.Prefetch(
                    query=query_dense,
                    using="dense",
                    filter=qdrant_filter,
                    limit=prefetch_limit,
                    score_threshold=self._min_semantic_score,
                )
            ]
            if query_sparse.indices:
                prefetches.append(
                    models.Prefetch(
                        query=query_sparse,
                        using="sparse",
                        filter=qdrant_filter,
                        limit=prefetch_limit,
                        score_threshold=self._min_sparse_score,
                    )
                )
            response = await asyncio.to_thread(
                self._client.query_points,
                collection_name=self._collection_name,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=prefetch_limit,
                with_payload=True,
            )
            points = list(response.points)
        else:
            self.index_mode = "sparse_fallback"
            if not query_sparse.indices:
                return []
            response = await asyncio.to_thread(
                self._client.query_points,
                collection_name=self._collection_name,
                query=query_sparse,
                using="sparse",
                query_filter=qdrant_filter,
                limit=prefetch_limit,
                score_threshold=self._min_sparse_score,
                with_payload=True,
            )
            points = list(response.points)

        return self._deduplicate_parents(
            points,
            active_only=active_filters.active_only,
            today_int=today_int,
            top_k=top_k,
        )

    @staticmethod
    def _deduplicate_parents(
        points: Sequence[models.ScoredPoint],
        *,
        active_only: bool,
        today_int: int,
        top_k: int,
    ) -> list[RetrievedChunk]:
        best_by_parent: dict[str, tuple[float, RetrievedChunk]] = {}
        for pt in points:
            payload = pt.payload or {}
            parent_id = str(payload.get("parent_chunk_id") or "")
            if not parent_id:
                continue
            if active_only:
                eff_from_int = int(
                    payload.get("effective_from_int")
                    or date_to_int(payload.get("effective_date"), default=0)
                )
                valid_until_int = int(
                    payload.get("valid_until_int")
                    or date_to_int(payload.get("valid_until"), default=99991231)
                )
                if eff_from_int > today_int or valid_until_int < today_int:
                    continue
            score = float(pt.score)
            chunk = _payload_to_retrieved_chunk(payload, score=score)
            prev = best_by_parent.get(parent_id)
            if prev is None or score > prev[0]:
                best_by_parent[parent_id] = (score, chunk)

        ordered = sorted(best_by_parent.values(), key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in ordered[:top_k]]
