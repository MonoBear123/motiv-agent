"""Acceptance tests for QdrantRetriever (Hybrid Dense + Sparse + RRF + Parent-Document)."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from motiv_agent.adapters.embeddings import StubEmbeddingAdapter
from motiv_agent.adapters.hybrid_retriever import load_kb_chunks
from motiv_agent.adapters.mock_api import DEFAULT_SUBSCRIBER_MSISDN
from motiv_agent.adapters.qdrant_retriever import QdrantRetriever, text_to_sparse_vector
from motiv_agent.api.app import create_app
from motiv_agent.bootstrap import open_runtime
from motiv_agent.config import Settings
from motiv_agent.domain.schemas import (
    AgentState,
    GroundingStatus,
    RetrievalFilters,
    RetrievedChunk,
)


def _load_demo_chunks() -> list[RetrievedChunk]:
    kb_path = Path(__file__).resolve().parents[1] / "data" / "kb_demo.json"
    return load_kb_chunks(kb_path)


async def test_qdrant_prefilter_excludes_archive_and_wrong_region() -> None:
    """is_active=False chunks (and their child questions) & foreign regions never leak."""
    chunks = _load_demo_chunks()
    client = QdrantClient(":memory:")
    retriever = QdrantRetriever(
        client=client,
        collection_name="test_prefilter",
        chunks=chunks,
        embedder=StubEmbeddingAdapter(),
        provider_id="stub",
        model_id="stub-v1",
    )
    try:
        await retriever.warmup()

        # Even querying exact archived question / wap.motiv must never return kb_archive_2023
        archive_query_res = await retriever.retrieve(
            "архивный тариф свой 2023 за 350 рублей старая точка доступа wap motiv",
            RetrievalFilters(region="Свердловская область", active_only=True),
            top_k=10,
        )
        assert all(c.chunk_id != "kb_archive_2023" for c in archive_query_res)
        assert all(c.metadata.region in (None, "Свердловская область") for c in archive_query_res)

        # Querying HMAO tariff with Sverdlovsk filter must exclude kb_tariff_svoy_hmao
        svoy_ekb = await retriever.retrieve(
            "сколько стоит тариф свой в хмао сургуте",
            RetrievalFilters(tariff="Свой", region="Свердловская область", active_only=True),
            top_k=5,
        )
        assert all(c.metadata.region == "Свердловская область" for c in svoy_ekb)
        assert all(c.chunk_id != "kb_tariff_svoy_hmao" for c in svoy_ekb)
    finally:
        client.close()


async def test_qdrant_parent_document_augmentation_and_deduplication() -> None:
    """Colloquial query matches child question point, dedups by parent, returns full parent."""
    chunks = _load_demo_chunks()
    paid_parent = next(c for c in chunks if c.chunk_id == "kb_paid_subscriptions")
    assert paid_parent.contextual_prefix
    assert len(paid_parent.synthetic_questions) >= 3

    client = QdrantClient(":memory:")
    retriever = QdrantRetriever(
        client=client,
        collection_name="test_parent_doc",
        chunks=chunks,
        embedder=StubEmbeddingAdapter(),
        provider_id="stub",
        model_id="stub-v1",
    )
    try:
        await retriever.warmup()

        # Verify multiple child points exist in collection under same parent_chunk_id
        col_info = client.get_collection("test_parent_doc")
        expected_child_points = sum(1 + len(c.synthetic_questions) for c in chunks)
        # +1 for __meta__ point
        assert col_info.points_count == expected_child_points + 1

        results = await retriever.retrieve(
            "куда улетают деньги со счёта как отключить платные подписки",
            RetrievalFilters(active_only=True),
            top_k=5,
        )
        assert results
        assert results[0].chunk_id == "kb_paid_subscriptions"
        assert results[0].text == paid_parent.text
        assert results[0].metadata.footnotes == paid_parent.metadata.footnotes
        # Parent must appear at most once even though chunk + multiple questions matched
        chunk_ids = [c.chunk_id for c in results]
        assert len(chunk_ids) == len(set(chunk_ids))
        assert chunk_ids.count("kb_paid_subscriptions") == 1
    finally:
        client.close()


async def test_qdrant_sparse_exact_ussd_code_top1() -> None:
    """Exact telecom USSD code *104# ranks kb_ussd_packages top-1 even without dense."""
    vec_ussd = text_to_sparse_vector("Остаток пакетов *104# для 4G/LTE и VoLTE eSIM")
    assert len(vec_ussd.indices) == len(set(vec_ussd.indices))
    assert len(vec_ussd.indices) >= 5

    chunks = _load_demo_chunks()
    client = QdrantClient(":memory:")
    retriever = QdrantRetriever(
        client=client,
        collection_name="test_sparse_ussd",
        chunks=chunks,
        embedder=None,
        provider_id="disabled",
        model_id="none",
    )
    try:
        await retriever.warmup()
        assert retriever.index_mode == "sparse_fallback"
        res = await retriever.retrieve("*104#", RetrievalFilters(active_only=True), top_k=5)
        assert res
        assert res[0].chunk_id == "kb_ussd_packages"
        assert "*104#" in res[0].text

        # Unmatched query returns empty list for NO_GROUNDED_DATA
        miss = await retriever.retrieve(
            "квантовая телепортация в андромеде",
            RetrievalFilters(active_only=True),
            top_k=5,
        )
        assert miss == []
    finally:
        client.close()


async def test_qdrant_embed_query_timeout_fallback_and_health_recovery(tmp_path: Path) -> None:
    """Timeout in embed_query falls back to sparse_fallback and reports search_mode in /health."""

    class FlakyQueryEmbedder(StubEmbeddingAdapter):
        def __init__(self, *, fail_query: bool = True) -> None:
            self.fail_query = fail_query

        async def embed_query(self, query: str) -> list[float]:
            if self.fail_query:
                raise TimeoutError("Embedding query timed out")
            return await super().embed_query(query)

    flaky = FlakyQueryEmbedder(fail_query=True)
    db_path = tmp_path / "qdrant_fallback.db"
    chunks = _load_demo_chunks()
    mem_client = QdrantClient(":memory:")
    retriever = QdrantRetriever(
        client=mem_client,
        collection_name="motiv_kb_test",
        chunks=chunks,
        embedder=flaky,
        provider_id="stub",
        model_id="stub-v1",
        warmup_retry_cooldown_sec=0.05,
    )
    await retriever.warmup()

    app = create_app(
        db_path=db_path,
        settings=Settings.for_test(
            db_path=db_path,
            retriever_backend="qdrant",
            qdrant_mode="memory",
        ),
        retriever=retriever,
    )
    headers = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Trigger KB search while embed_query fails -> sparse_fallback
                r1 = await client.post(
                    "/api/v1/chat",
                    headers=headers,
                    json={"thread_id": "thr-q-fb", "message": "Как настроить APN 4G?"},
                )
                assert r1.status_code == 200
                assert "inet.motiv" in r1.json()["reply"]

                h1 = await client.get("/health")
                assert h1.status_code == 200
                assert h1.json() == {
                    "status": "ok",
                    "graph_ready": True,
                    "retriever_backend": "qdrant",
                    "search_mode": "sparse_fallback",
                    "kb_collection": "motiv_kb_test",
                    "kb_last_sync_at": None,
                }

                # 2. Recover embed_query & wait past cooldown -> recovers to hybrid
                flaky.fail_query = False
                await asyncio.sleep(0.06)
                r2 = await client.post(
                    "/api/v1/chat",
                    headers=headers,
                    json={
                        "thread_id": "thr-q-fb",
                        "message": "Как работает раздача интернета в режиме модема?",
                    },
                )
                assert r2.status_code == 200
                assert "раздача" in r2.json()["reply"].lower()

                h2 = await client.get("/health")
                assert h2.status_code == 200
                assert h2.json() == {
                    "status": "ok",
                    "graph_ready": True,
                    "retriever_backend": "qdrant",
                    "search_mode": "hybrid",
                    "kb_collection": "motiv_kb_test",
                    "kb_last_sync_at": None,
                }
    finally:
        mem_client.close()


async def test_qdrant_open_runtime_e2e_and_client_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """open_runtime with retriever_backend='qdrant' runs KnowledgeService & closes client."""
    closed_clients: list[QdrantClient] = []
    orig_close = QdrantClient.close

    def _tracked_close(self: QdrantClient, **kwargs: Any) -> None:
        closed_clients.append(self)
        orig_close(self, **kwargs)

    monkeypatch.setattr(QdrantClient, "close", _tracked_close)
    assert "qdrant_client" not in AgentState.model_fields

    db_path = tmp_path / "qdrant_runtime.db"
    cfg = Settings.for_test(
        db_path=db_path,
        retriever_backend="qdrant",
        qdrant_mode="memory",
    )

    runtime_client: QdrantClient | None = None
    async with open_runtime(db_path, settings=cfg) as rt:
        assert isinstance(rt.deps.retriever, QdrantRetriever)
        runtime_client = rt.deps.retriever._client
        assert runtime_client not in closed_clients

        r_sub = await rt.chat_service.invoke_turn(
            thread_id="thr-q-e2e",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Почему улетают деньги со счёта каждый день?",
        )
        assert r_sub.grounding_result is not None
        assert r_sub.grounding_result.status == GroundingStatus.GROUNDED
        assert "*152#" in r_sub.reply

        r_tariff = await rt.chat_service.invoke_turn(
            thread_id="thr-q-tariff",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько стоит тариф Свой в Свердловской области?",
        )
        assert r_tariff.grounding_result is not None
        assert r_tariff.grounding_result.status == GroundingStatus.GROUNDED
        assert "450" in r_tariff.reply

        state = await rt.chat_service.get_state("thr-q-e2e")
        assert all(not isinstance(val, QdrantClient) for val in state.values())

    assert runtime_client is not None
    assert runtime_client in closed_clients


def test_qdrant_server_config_requires_url() -> None:
    """retriever_backend='qdrant' with qdrant_mode='server' without qdrant_url raises error."""
    with pytest.raises(ValidationError):
        Settings(
            app_mode="test",
            router_mode="stub",
            embedding_provider="disabled",
            retriever_backend="qdrant",
            qdrant_mode="server",
            qdrant_url=None,
        )

    with pytest.raises(ValidationError):
        Settings(
            app_mode="test",
            router_mode="stub",
            embedding_provider="disabled",
            retriever_backend="qdrant",
            qdrant_mode="server",
            qdrant_url="   ",
        )

    ok = Settings(
        app_mode="test",
        router_mode="stub",
        embedding_provider="disabled",
        retriever_backend="qdrant",
        qdrant_mode="server",
        qdrant_url="http://localhost:6333",
    )
    assert ok.qdrant_url == "http://localhost:6333"


async def test_augment_kb_preserves_original_text_and_footnotes() -> None:
    """Offline augmentation helper adds questions without altering original text/footnotes."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "augment_kb.py"
    spec = importlib.util.spec_from_file_location("augment_kb_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["augment_kb_mod"] = mod
    spec.loader.exec_module(mod)

    sample = _load_demo_chunks()[0].model_copy(
        update={"contextual_prefix": None, "synthetic_questions": []}
    )

    class StubAugmentor:
        async def generate(self, chunk: RetrievedChunk) -> Any:
            return mod.ChunkAugmentation(
                contextual_prefix=f"Мотив | {chunk.title}",
                synthetic_questions=["как включить 4g", "не работает интернет", "настройки apn"],
            )

    augmented = await mod.augment_chunks([sample], StubAugmentor())
    assert len(augmented) == 1
    assert augmented[0].text == sample.text
    assert augmented[0].metadata == sample.metadata
    assert augmented[0].contextual_prefix == f"Мотив | {sample.title}"
    assert len(augmented[0].synthetic_questions) == 3
