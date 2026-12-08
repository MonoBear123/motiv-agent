"""Embedding adapters (OpenAI-compatible API, local FRIDA, offline stub) + factory."""

from __future__ import annotations

import asyncio
import hashlib
import re
from typing import Any

import numpy as np
from openai import AsyncOpenAI

from motiv_agent.config import Settings
from motiv_agent.ports import EmbeddingPort

_TOKEN_RE = re.compile(r"\*[0-9]+#|[a-zа-яё0-9]+", re.IGNORECASE)

# Semantic concept clusters for offline deterministic StubEmbeddingAdapter.
_CONCEPT_CLUSTERS: tuple[tuple[str, ...], ...] = (
    # 0: Paid content subscriptions / unexpected charges ("куда улетают деньги со счёта")
    (
        "подписк",
        "контент",
        "улета",
        "уход",
        "деньг",
        "счет",
        "счёт",
        "списан",
        "платн",
        "сторонн",
        "провайдер",
        "*152#",
    ),
    # 1: APN / LTE / mobile internet settings
    ("apn", "lte", "4g", "точк", "доступ", "настро", "передач", "volte", "inet"),
    # 2: eSIM activation
    ("esim", "есим", "qr", "активац", "профил", "сканир"),
    # 3: USSD balance & package remaining
    ("ussd", "баланс", "остаток", "пакет", "гигабайт", "минут", "*100#", "*104#"),
    # 4: Tethering / hotspot / modem
    ("раздач", "модем", "wifi", "wi-fi", "usb", "квот", "ноутбук"),
    # 5: Tariff Svoy / Sverdlovsk / HMAO (avoid generic 'тариф' alone matching unknown tariffs)
    ("свой", "свердловск", "хмао", "екатеринбург", "мессенджер", "абонент"),
    # 6: Roaming
    ("роуминг", "поездк", "турц", "казахстан", "заграниц", "сутки"),
)

_CONCEPT_DIM = len(_CONCEPT_CLUSTERS)
_HASH_DIM = 128
_TOTAL_DIM = _CONCEPT_DIM + _HASH_DIM


def _l2_normalize(vec: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return [float(x) for x in vec.tolist()]
    normalized = vec / norm
    return [float(x) for x in normalized.tolist()]


class ApiEmbeddingAdapter:
    """OpenAI-compatible embedding client isolated from LLM router credentials."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        model: str,
        timeout_sec: float = 15.0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._model = model
        self._timeout = timeout_sec
        self._client = client or AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "no-key",
            timeout=timeout_sec,
        )

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts via remote OpenAI-compatible embeddings endpoint."""
        if not texts:
            return []
        resp = await self._client.embeddings.create(
            model=self._model,
            input=texts,
            timeout=self._timeout,
        )
        return [list(item.embedding) for item in resp.data]

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        vectors = await self.embed_texts([query])
        return vectors[0] if vectors else []


class LocalEmbeddingAdapter:
    """Local sentence-transformers adapter (lazy-loaded, supports Sber ai-forever/FRIDA)."""

    def __init__(
        self,
        *,
        model_name: str = "ai-forever/FRIDA",
        device: str = "auto",
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None

    def _resolve_device(self) -> str:
        if self._device != "auto":
            return self._device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _get_or_load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self._model_name,
                device=self._resolve_device(),
            )
        return self._model

    def _is_frida(self) -> bool:
        return "frida" in self._model_name.lower()

    def _encode_sync(self, inputs: list[str], *, is_query: bool) -> list[list[float]]:
        model = self._get_or_load_model()
        prepared = inputs
        if self._is_frida():
            prefix = "search_query: " if is_query else "search_document: "
            prepared = [f"{prefix}{text}" for text in inputs]
        matrix = model.encode(prepared, normalize_embeddings=True)
        return [[float(v) for v in row] for row in np.asarray(matrix, dtype=np.float32)]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode documents off the event loop via asyncio.to_thread."""
        if not texts:
            return []
        return await asyncio.to_thread(self._encode_sync, texts, is_query=False)

    async def embed_query(self, query: str) -> list[float]:
        """Encode query off the event loop via asyncio.to_thread."""
        vectors = await asyncio.to_thread(self._encode_sync, [query], is_query=True)
        return vectors[0] if vectors else []


class StubEmbeddingAdapter:
    """Deterministic offline embedding adapter combining concept clusters + char n-grams."""

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(_TOTAL_DIM, dtype=np.float32)
        lower = text.lower()
        tokens = _TOKEN_RE.findall(lower)

        for idx, stems in enumerate(_CONCEPT_CLUSTERS):
            hits = sum(1 for stem in stems if stem in lower)
            if hits > 0:
                vec[idx] = float(hits) * 2.5

        for tok in tokens:
            grams = [tok] if len(tok) <= 3 else [tok[i : i + 3] for i in range(len(tok) - 2)]
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
                bucket = _CONCEPT_DIM + (int.from_bytes(digest, "little") % _HASH_DIM)
                vec[bucket] += 0.35

        return _l2_normalize(vec)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Compute deterministic L2-normalized vectors for documents."""
        return [self._embed_one(text) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        """Compute deterministic L2-normalized vector for a query."""
        return self._embed_one(query)


def create_embedding_adapter(settings: Settings) -> EmbeddingPort | None:
    """Instantiate EmbeddingPort strictly from the embedding config block."""
    provider = settings.embedding_provider
    if provider == "disabled":
        return None
    if provider == "stub":
        return StubEmbeddingAdapter()
    if provider == "local":
        return LocalEmbeddingAdapter(
            model_name=settings.embedding_model,
            device=settings.embedding_device,
        )
    if provider == "openai_compat":
        if not settings.embedding_base_url or not settings.embedding_base_url.strip():
            raise ValueError(
                "embedding_base_url is required for embedding_provider='openai_compat'."
            )
        return ApiEmbeddingAdapter(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
            timeout_sec=settings.embedding_timeout_sec,
        )
    raise ValueError(f"Unsupported embedding_provider: {provider!r}")
