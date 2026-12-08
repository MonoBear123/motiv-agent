"""Hybrid BM25 + L2-normalized .npy semantic retriever with RRF fusion."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rank_bm25 import BM25Okapi

from motiv_agent.domain.schemas import RetrievalFilters, RetrievedChunk
from motiv_agent.ports import EmbeddingPort

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\*[0-9]+#|[a-zа-яё0-9]+", re.IGNORECASE)


def tokenize_kb_text(text: str) -> list[str]:
    """Lowercase tokenization preserving numbers and telecom USSD/tech codes."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def load_kb_chunks(kb_path: str | Path) -> list[RetrievedChunk]:
    """Load knowledge base chunks from JSON file."""
    path = Path(kb_path)
    raw_items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return [RetrievedChunk.model_validate(item) for item in raw_items]


def _normalize_region_token(region: str) -> str:
    cf = region.strip().casefold()
    if "свердловск" in cf or "екатеринбург" in cf:
        return "свердловская область"
    if "хмао" in cf or "ханты" in cf or "югр" in cf:
        return "хмао"
    return cf


class HybridRetriever:
    """RetrieverPort combining metadata pre-filtering, BM25Okapi, .npy dense cache, and RRF."""

    def __init__(
        self,
        chunks: Sequence[RetrievedChunk],
        embedder: EmbeddingPort | None,
        cache_path: Path,
        provider_id: str,
        model_id: str,
        rrf_k: int = 60,
        min_semantic_score: float = 0.35,
        min_bm25_score: float = 0.5,
        warmup_retry_cooldown_sec: float = 60.0,
    ) -> None:
        self._chunks = list(chunks)
        self._embedder = embedder
        self._cache_path = Path(cache_path)
        self._provider_id = provider_id
        self._model_id = model_id
        self._rrf_k = rrf_k
        self._min_semantic_score = min_semantic_score
        self._min_bm25_score = min_bm25_score
        self._warmup_retry_cooldown_sec = warmup_retry_cooldown_sec

        tokenized_corpus = [
            tokenize_kb_text(f"{chunk.title} {chunk.text}")
            for chunk in self._chunks
        ]
        self._bm25: BM25Okapi | None = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self._embeddings_matrix: np.ndarray | None = None
        self._index_ready = False
        self._warmup_lock = asyncio.Lock()
        self.last_warmup_attempt_at: float | None = None
        self.index_mode: Literal["hybrid", "bm25_fallback", "disabled"] = (
            "disabled" if embedder is None else "bm25_fallback"
        )
        self._embedding_error_count = 0

    def update_chunks(self, chunks: Sequence[RetrievedChunk]) -> None:
        """Update in-memory chunks and BM25 index after admin KB edits."""
        self._chunks = list(chunks)
        tokenized_corpus = [
            tokenize_kb_text(f"{chunk.title} {chunk.text}")
            for chunk in self._chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self._embeddings_matrix = None
        self._index_ready = False

    @property
    def error_counts(self) -> dict[str, int]:
        """Return external dependency error counters observed by this retriever."""
        return {"embeddings": self._embedding_error_count}

    def _resolve_cache_files(self) -> tuple[Path, Path]:
        if self._cache_path.suffix == ".npy":
            npy_file = self._cache_path
            meta_file = self._cache_path.parent / "kb_embeddings.meta.json"
        else:
            npy_file = self._cache_path / "kb_embeddings.npy"
            meta_file = self._cache_path / "kb_embeddings.meta.json"
        return npy_file, meta_file

    def _compute_chunks_sha256(self) -> str:
        payload = json.dumps(
            [
                {
                    "chunk_id": c.chunk_id,
                    "title": c.title,
                    "text": c.text,
                    "metadata": c.metadata.model_dump(),
                }
                for c in self._chunks
            ],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def warmup(self) -> None:
        """Load cached .npy embeddings if valid or compute, normalize, and persist them."""
        async with self._warmup_lock:
            await self._warmup_locked()

    async def force_warmup(self) -> None:
        """Force immediate embedding warmup retry bypassing cooldown."""
        async with self._warmup_lock:
            self.last_warmup_attempt_at = None
            self._index_ready = False
            await self._warmup_locked()
            if self._embedder is not None and self._embeddings_matrix is not None:
                try:
                    q_raw = await self._embedder.embed_query("тест")
                    q_vec = np.asarray(q_raw, dtype=np.float32)
                    if float(np.linalg.norm(q_vec)) <= 0.0:
                        raise ValueError("embed_query returned zero vector")
                    self.index_mode = "hybrid"
                except Exception as exc:
                    self._embedding_error_count += 1
                    self.last_warmup_attempt_at = time.monotonic()
                    self.index_mode = "bm25_fallback"
                    logger.warning("Hybrid force_warmup embed_query check failed: %s", exc)

    async def _ensure_index(self) -> None:
        """Run initial warmup or retry failed warmup once cooldown has elapsed."""
        if not self._index_ready:
            await self.warmup()
            return
        if self._embedder is None or self.index_mode != "bm25_fallback" or not self._chunks:
            return
        now = time.monotonic()
        if (
            self.last_warmup_attempt_at is not None
            and (now - self.last_warmup_attempt_at) < self._warmup_retry_cooldown_sec
        ):
            return
        async with self._warmup_lock:
            if (
                self._index_ready
                and self.index_mode == "bm25_fallback"
                and (
                    self.last_warmup_attempt_at is None
                    or (time.monotonic() - self.last_warmup_attempt_at)
                    >= self._warmup_retry_cooldown_sec
                )
            ):
                await self._warmup_locked()

    async def _warmup_locked(self) -> None:
        if self._embedder is None or not self._chunks:
            self._embeddings_matrix = None
            self.index_mode = "disabled"
            self._index_ready = True
            return
        if self._index_ready and self.index_mode == "hybrid":
            return

        self.last_warmup_attempt_at = time.monotonic()
        npy_file, meta_file = self._resolve_cache_files()
        chunks_sha = self._compute_chunks_sha256()
        expected_meta = {
            "provider_id": self._provider_id,
            "model_id": self._model_id,
            "chunks_sha256": chunks_sha,
            "num_chunks": len(self._chunks),
        }

        if npy_file.exists() and meta_file.exists():
            try:
                saved_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if saved_meta == expected_meta:
                    loaded = np.load(npy_file, allow_pickle=False)
                    if loaded.shape[0] == len(self._chunks):
                        self._embeddings_matrix = np.asarray(loaded, dtype=np.float32)
                        self.index_mode = "hybrid"
                        self._index_ready = True
                        return
            except Exception as exc:
                logger.warning("Failed to load embedding cache, rebuilding: %s", exc)

        texts = [f"{c.title}\n{c.text}" for c in self._chunks]
        try:
            raw_vectors = await self._embedder.embed_texts(texts)
            matrix = np.asarray(raw_vectors, dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[0] != len(self._chunks):
                raise ValueError(f"Unexpected embedding matrix shape: {matrix.shape}")
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            normalized = matrix / np.where(norms == 0.0, 1.0, norms)

            npy_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy_file, normalized, allow_pickle=False)
            meta_file.write_text(
                json.dumps(expected_meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._embeddings_matrix = normalized
            self.index_mode = "hybrid"
            self._index_ready = True
        except Exception as exc:
            self._embedding_error_count += 1
            logger.warning("Embedding index warmup failed, using BM25-only fallback: %s", exc)
            self._embeddings_matrix = None
            self.index_mode = "bm25_fallback"
            self._index_ready = True

    def _prefilter_indices(
        self,
        filters: RetrievalFilters,
        *,
        as_of_date: date | None = None,
    ) -> list[int]:
        indices: list[int] = []
        today_iso = (as_of_date or date.today()).isoformat()
        f_cat = filters.category.casefold() if filters.category else None
        f_tariff = filters.tariff.casefold() if filters.tariff else None
        f_region = _normalize_region_token(filters.region) if filters.region else None
        f_roaming = filters.roaming_country.casefold() if filters.roaming_country else None

        for idx, chunk in enumerate(self._chunks):
            meta = chunk.metadata
            if filters.active_only:
                if not meta.is_active or meta.effective_from > today_iso:
                    continue
                if meta.valid_until is not None and meta.valid_until < today_iso:
                    continue
            if f_cat is not None and meta.category.casefold() != f_cat:
                continue
            if f_tariff is not None and (
                meta.tariff is None or meta.tariff.casefold() != f_tariff
            ):
                continue
            if (
                f_region is not None
                and meta.region is not None
                and _normalize_region_token(meta.region) != f_region
            ):
                continue
            if f_roaming is not None and (
                meta.roaming_country is None or meta.roaming_country.casefold() != f_roaming
            ):
                continue
            indices.append(idx)
        return indices

    async def retrieve(
        self,
        query: str,
        filters: RetrievalFilters | None = None,
        top_k: int = 5,
        as_of_date: date | None = None,
    ) -> list[RetrievedChunk]:
        """Pre-filter chunks, score via BM25 + cosine similarity, fuse with RRF, and cutoff."""
        if not self._chunks or self._bm25 is None:
            return []

        await self._ensure_index()
        active_filters = filters or RetrievalFilters()
        candidate_indices = self._prefilter_indices(active_filters, as_of_date=as_of_date)
        if not candidate_indices:
            return []

        query_tokens = tokenize_kb_text(query)
        bm25_all = (
            self._bm25.get_scores(query_tokens)
            if query_tokens
            else np.zeros(len(self._chunks))
        )
        bm25_scores: dict[int, float] = {
            idx: max(0.0, float(bm25_all[idx])) for idx in candidate_indices
        }

        sem_scores: dict[int, float] = {idx: 0.0 for idx in candidate_indices}
        use_semantic = False
        if self._embedder is not None and self._embeddings_matrix is not None:
            try:
                q_raw = await self._embedder.embed_query(query)
                q_vec = np.asarray(q_raw, dtype=np.float32)
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm > 0.0 and q_vec.shape[0] == self._embeddings_matrix.shape[1]:
                    q_unit = q_vec / q_norm
                    sims = self._embeddings_matrix[candidate_indices] @ q_unit
                    for pos, idx in enumerate(candidate_indices):
                        sem_scores[idx] = float(sims[pos])
                    use_semantic = True
            except Exception as exc:
                self._embedding_error_count += 1
                self.index_mode = "bm25_fallback"
                self.last_warmup_attempt_at = time.monotonic()
                logger.warning("embed_query failed; falling back to BM25-only: %s", exc)

        bm25_ranked = [
            idx
            for idx in sorted(candidate_indices, key=lambda i: bm25_scores[i], reverse=True)
            if bm25_scores[idx] > 0.0
        ]
        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}

        sem_ranks: dict[int, int] = {}
        if use_semantic:
            sem_ranked = [
                idx
                for idx in sorted(candidate_indices, key=lambda i: sem_scores[i], reverse=True)
                if sem_scores[idx] > 0.0
            ]
            sem_ranks = {idx: rank for rank, idx in enumerate(sem_ranked, start=1)}

        results: list[RetrievedChunk] = []
        for idx in candidate_indices:
            b_score = bm25_scores[idx]
            s_score = sem_scores[idx]
            if b_score < self._min_bm25_score and s_score < self._min_semantic_score:
                continue

            rrf = 0.0
            if idx in bm25_ranks:
                rrf += 1.0 / (self._rrf_k + bm25_ranks[idx])
            if idx in sem_ranks:
                rrf += 1.0 / (self._rrf_k + sem_ranks[idx])

            results.append(
                self._chunks[idx].model_copy(
                    update={
                        "score": rrf,
                        "bm25_score": b_score,
                        "semantic_score": s_score,
                    }
                )
            )

        results.sort(key=lambda c: (c.score, c.bm25_score, c.semantic_score), reverse=True)
        return results[:top_k]
