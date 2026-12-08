"""Acceptance tests for KB_SYNC: incremental SHA-256, cascade delete, dates, Blue-Green."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import httpx
import pytest
from qdrant_client import QdrantClient, models

from motiv_agent.adapters.embeddings import StubEmbeddingAdapter
from motiv_agent.adapters.hybrid_retriever import load_kb_chunks
from motiv_agent.adapters.qdrant_retriever import QdrantRetriever
from motiv_agent.api.app import create_app
from motiv_agent.cli import main as cli_main
from motiv_agent.config import Settings
from motiv_agent.domain.schemas import (
    ChunkMetadata,
    KBChunk,
    RetrievalFilters,
    compute_chunk_hash,
)
from motiv_agent.repositories.kb_sync_repo import SqliteKbSyncRepository
from motiv_agent.services.kb_sync_service import KbSyncService


def _make_chunk(
    chunk_id: str,
    *,
    title: str,
    text: str,
    questions: list[str],
    effective_from: str = "2026-01-01",
    valid_until: str | None = None,
    is_active: bool = True,
    footnotes: list[str] | None = None,
) -> KBChunk:
    return KBChunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        title=title,
        text=text,
        contextual_prefix=f"Мотив | {title}",
        synthetic_questions=questions,
        metadata=ChunkMetadata(
            category="faq",
            effective_from=effective_from,
            valid_until=valid_until,
            is_active=is_active,
            footnotes=footnotes or [],
        ),
    )


async def test_kb_sync_1_incremental_idempotency_zero_reembeds(tmp_path: Path) -> None:
    """First sync adds all chunks; repeated sync with same content makes 0 embed calls."""

    class CountingEmbedder(StubEmbeddingAdapter):
        def __init__(self) -> None:
            self.embed_texts_calls = 0

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.embed_texts_calls += 1
            return await super().embed_texts(texts)

    repo = SqliteKbSyncRepository(tmp_path / "sync_idem.db")
    await repo.connect()
    client = QdrantClient(":memory:")
    embedder = CountingEmbedder()

    c1 = _make_chunk(
        "c1",
        title="Подписки",
        text="Отключение подписок через *152#.",
        questions=["куда улетают деньги", "отключить подписки"],
    )
    c2 = _make_chunk(
        "c2",
        title="APN",
        text="Точка доступа inet.motiv для 4G.",
        questions=["настройка apn"],
    )
    assert compute_chunk_hash(c1) != compute_chunk_hash(
        c1.model_copy(update={"synthetic_questions": ["другой вопрос"]})
    )

    try:
        svc = KbSyncService(
            client=client,
            repo=repo,
            embedder=embedder,
            collection_base_name="motiv_kb",
            alias_name="motiv_kb_active",
        )
        rep1 = await svc.sync_incremental([c1, c2])
        assert rep1.added == 2
        assert rep1.updated == 0
        assert rep1.deleted == 0
        assert rep1.unchanged == 0
        assert rep1.total_points_upserted == 5  # (1+2) + (1+1)
        assert embedder.embed_texts_calls == 1

        # Repeat with identical chunks -> unchanged=2 and ZERO embed_texts calls
        rep2 = await svc.sync_incremental([c1, c2])
        assert rep2.added == 0
        assert rep2.updated == 0
        assert rep2.deleted == 0
        assert rep2.unchanged == 2
        assert rep2.total_points_upserted == 0
        assert embedder.embed_texts_calls == 1
    finally:
        client.close()
        await repo.close()


async def test_kb_sync_2_cascade_delete_on_update_no_orphan_questions(tmp_path: Path) -> None:
    """Updating a chunk deletes old chunk+questions by parent_chunk_id before upserting new."""
    repo = SqliteKbSyncRepository(tmp_path / "sync_update.db")
    await repo.connect()
    client = QdrantClient(":memory:")
    embedder = StubEmbeddingAdapter()

    c1_old = _make_chunk(
        "c1",
        title="Старая заметка альфа",
        text="Устаревшие условия сервиса альфа123.",
        questions=["квантовый маркер альфа123"],
    )
    c2_keep = _make_chunk(
        "c2",
        title="Настройка eSIM",
        text="Подключите eSIM по QR-коду.",
        questions=["как подключить esim"],
    )

    try:
        svc = KbSyncService(
            client=client,
            repo=repo,
            embedder=embedder,
            collection_base_name="motiv_kb",
            alias_name="motiv_kb_active",
        )
        await svc.sync_incremental([c1_old, c2_keep])

        retriever = QdrantRetriever(
            client=client,
            collection_name="motiv_kb",
            alias_name="motiv_kb_active",
            chunks=[],
            embedder=embedder,
            provider_id="stub",
            model_id="stub-v1",
        )
        hit_old = await retriever.retrieve(
            "квантовый маркер альфа123",
            RetrievalFilters(active_only=True),
        )
        assert [c.chunk_id for c in hit_old] == ["c1"]

        # Update c1 text + replace question (plus remove 2nd question test via shorter list)
        c1_new = _make_chunk(
            "c1",
            title="Обновлённый регламент бета",
            text="Актуальная инструкция опции бета456.",
            questions=["оптический триггер бета456"],
        )
        rep_up = await svc.sync_incremental([c1_new, c2_keep])
        assert rep_up.updated == 1
        assert rep_up.unchanged == 1
        assert rep_up.added == 0
        assert rep_up.deleted == 0

        # Ensure no orphan old payload/questions remain in Qdrant under parent_chunk_id="c1"
        pts_c1, _ = client.scroll(
            collection_name="motiv_kb_active",
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="parent_chunk_id",
                        match=models.MatchValue(value="c1"),
                    )
                ]
            ),
            limit=20,
            with_payload=True,
        )
        assert len(pts_c1) == 2
        assert all(
            pt.payload is not None
            and pt.payload["synthetic_questions"] == ["оптический триггер бета456"]
            for pt in pts_c1
        )

        # Old orphan question must no longer match c1
        hit_after_old = await retriever.retrieve(
            "квантовый маркер альфа123",
            RetrievalFilters(active_only=True),
        )
        assert all(c.chunk_id != "c1" for c in hit_after_old)

        # New question must return updated c1 text
        hit_after_new = await retriever.retrieve(
            "оптический триггер бета456",
            RetrievalFilters(active_only=True),
        )
        assert [c.chunk_id for c in hit_after_new] == ["c1"]
        assert hit_after_new[0].text == "Актуальная инструкция опции бета456."
    finally:
        client.close()
        await repo.close()


async def test_kb_sync_3_cascade_delete_on_removed_document(tmp_path: Path) -> None:
    """Removing c1 from input deletes all Qdrant points for c1 and its kb_sync_state row."""
    repo = SqliteKbSyncRepository(tmp_path / "sync_delete.db")
    await repo.connect()
    client = QdrantClient(":memory:")
    embedder = StubEmbeddingAdapter()

    c1 = _make_chunk(
        "c1",
        title="Удаляемый регламент",
        text="Специфический текст маркер_удаления_777.",
        questions=["вопрос маркер_удаления_777 а", "вопрос маркер_удаления_777 б"],
    )
    c2 = _make_chunk(
        "c2",
        title="Стабильный документ",
        text="Проверка остатка пакетов *104#.",
        questions=["остаток трафика"],
    )

    try:
        svc = KbSyncService(
            client=client,
            repo=repo,
            embedder=embedder,
            collection_base_name="motiv_kb",
            alias_name="motiv_kb_active",
        )
        await svc.sync_incremental([c1, c2])
        assert set((await repo.get_all_states()).keys()) == {"c1", "c2"}

        rep_del = await svc.sync_incremental([c2])
        assert rep_del.deleted == 1
        assert rep_del.unchanged == 1
        assert set((await repo.get_all_states()).keys()) == {"c2"}

        # Ensure 0 Qdrant points remain for parent_chunk_id="c1"
        remaining, _ = client.scroll(
            collection_name="motiv_kb_active",
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="parent_chunk_id",
                        match=models.MatchValue(value="c1"),
                    )
                ]
            ),
            limit=10,
        )
        assert remaining == []

        retriever = QdrantRetriever(
            client=client,
            collection_name="motiv_kb",
            alias_name="motiv_kb_active",
            chunks=[c2],
            embedder=embedder,
            provider_id="stub",
            model_id="stub-v1",
        )
        res = await retriever.retrieve("маркер_удаления_777", RetrievalFilters(active_only=True))
        assert res == []
    finally:
        client.close()
        await repo.close()


async def test_kb_sync_4_temporal_windows_effective_from_and_valid_until() -> None:
    """Qdrant Range filters enforce effective_from_int <= today <= valid_until_int."""
    kb_path = Path(__file__).resolve().parents[1] / "data" / "kb_demo.json"
    chunks = load_kb_chunks(kb_path)
    # Also include explicit open-ended 2026 document check
    open_doc = _make_chunk(
        "kb_open_2026",
        title="Бессрочная памятка 2026",
        text="Правило бессрочного роумингового контроля 2026.",
        questions=["бессрочная памятка 2026"],
        effective_from="2026-01-01",
        valid_until=None,
    )
    all_chunks = [*chunks, open_doc]

    client = QdrantClient(":memory:")
    retriever = QdrantRetriever(
        client=client,
        collection_name="test_temporal",
        chunks=all_chunks,
        embedder=StubEmbeddingAdapter(),
        provider_id="stub",
        model_id="stub-v1",
    )
    try:
        await retriever.warmup()
        as_of = date(2026, 12, 1)

        # Future effective_from="2027-01-01" excluded on 2026-12-01
        res_future = await retriever.retrieve(
            "условия новогодней акции безлимит 2027",
            RetrievalFilters(active_only=True),
            top_k=5,
            as_of_date=as_of,
        )
        assert all(c.chunk_id != "kb_promo_future_2027" for c in res_future)

        # Expired valid_until="2026-11-30" excluded on 2026-12-01
        res_expired = await retriever.retrieve(
            "осенняя акция кешбэк ноябрь 2026",
            RetrievalFilters(active_only=True),
            top_k=5,
            as_of_date=as_of,
        )
        assert all(c.chunk_id != "kb_promo_expired_2026" for c in res_expired)

        # Open-ended effective_from="2026-01-01", valid_until=None IS returned on 2026-12-01
        res_open = await retriever.retrieve(
            "бессрочная памятка 2026",
            RetrievalFilters(active_only=True),
            top_k=5,
            as_of_date=as_of,
        )
        assert [c.chunk_id for c in res_open] == ["kb_open_2026"]

        # Sanity check with shifted dates: Nov 15 sees expired doc; Jan 15 2027 sees future doc
        res_nov = await retriever.retrieve(
            "осенняя акция кешбэк ноябрь 2026",
            RetrievalFilters(active_only=True),
            top_k=5,
            as_of_date=date(2026, 11, 15),
        )
        assert any(c.chunk_id == "kb_promo_expired_2026" for c in res_nov)

        res_2027 = await retriever.retrieve(
            "условия новогодней акции безлимит 2027",
            RetrievalFilters(active_only=True),
            top_k=5,
            as_of_date=date(2027, 1, 15),
        )
        assert any(c.chunk_id == "kb_promo_future_2027" for c in res_2027)
    finally:
        client.close()


async def test_kb_sync_5_blue_green_alias_switch_and_smoke_rollback(tmp_path: Path) -> None:
    """rebuild_blue_green atomically switches alias after smoke test & leaves old alias on fail."""
    repo = SqliteKbSyncRepository(tmp_path / "sync_bg.db")
    await repo.connect()
    client = QdrantClient(":memory:")
    embedder = StubEmbeddingAdapter()

    v1_chunk = _make_chunk(
        "doc_v1",
        title="Первичная публикация",
        text="Спецификация синхрофазотрон111.",
        questions=["синхрофазотрон111"],
    )
    v2_chunk = _make_chunk(
        "doc_v2",
        title="Обновлённый релиз",
        text="Мануал гиперболоид999.",
        questions=["гиперболоид999"],
    )
    v3_bad_chunk = _make_chunk(
        "doc_v3",
        title="Сбойная сборка",
        text="Поломка омега777.",
        questions=["омега777"],
    )

    try:
        retriever = QdrantRetriever(
            client=client,
            collection_name="motiv_kb",
            alias_name="motiv_kb_active",
            chunks=[v1_chunk],
            embedder=embedder,
            provider_id="stub",
            model_id="stub-v1",
        )
        await retriever.warmup()
        r_v1 = await retriever.retrieve("синхрофазотрон111", RetrievalFilters(active_only=True))
        assert [c.chunk_id for c in r_v1] == ["doc_v1"]

        svc = KbSyncService(
            client=client,
            repo=repo,
            embedder=embedder,
            collection_base_name="motiv_kb",
            alias_name="motiv_kb_active",
        )
        rep_bg = await svc.rebuild_blue_green([v2_chunk], version_tag="v2_green")
        assert rep_bg.collection_name == "motiv_kb_v2_green"
        assert rep_bg.alias_name == "motiv_kb_active"
        assert client.collection_exists("motiv_kb_v2_green")

        # Retriever querying motiv_kb_active immediately sees v2 and not v1
        r_v2 = await retriever.retrieve("гиперболоид999", RetrievalFilters(active_only=True))
        assert [c.chunk_id for c in r_v2] == ["doc_v2"]
        r_v1_gone = await retriever.retrieve(
            "синхрофазотрон111",
            RetrievalFilters(active_only=True),
        )
        assert r_v1_gone == []

        # Simulate failure during smoke check -> temp collection removed, alias stays v2
        async def _failing_smoke(_cli: QdrantClient, _col: str) -> None:
            raise RuntimeError("Simulated smoke failure")

        failing_svc = KbSyncService(
            client=client,
            repo=repo,
            embedder=embedder,
            collection_base_name="motiv_kb",
            alias_name="motiv_kb_active",
            smoke_check=_failing_smoke,
        )
        with pytest.raises(RuntimeError, match="Simulated smoke failure"):
            await failing_svc.rebuild_blue_green([v3_bad_chunk], version_tag="v3_broken")

        assert not client.collection_exists("motiv_kb_v3_broken")
        aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
        assert aliases["motiv_kb_active"] == "motiv_kb_v2_green"

        # Existing traffic still resolves v2 without degradation
        r_still_v2 = await retriever.retrieve(
            "гиперболоид999",
            RetrievalFilters(active_only=True),
        )
        assert [c.chunk_id for c in r_still_v2] == ["doc_v2"]
    finally:
        client.close()
        await repo.close()


def test_kb_sync_6_cli_sync_kb_and_health_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI `sync-kb` syncs embedded Qdrant + SQLite and /health exposes kb_collection & sync_at."""
    kb_path = Path(__file__).resolve().parents[1] / "data" / "kb_demo.json"
    db_path = tmp_path / "cli_sync.db"
    qdrant_dir = tmp_path / "qdrant_cli"

    monkeypatch.setenv("MOTIV_APP_MODE", "demo")
    monkeypatch.setenv("MOTIV_EMBEDDING_PROVIDER", "stub")

    assert (
        cli_main(
            [
                "sync-kb",
                "--path",
                str(kb_path),
                "--mode",
                "incremental",
                "--db-path",
                str(db_path),
                "--qdrant-path",
                str(qdrant_dir),
                "--qdrant-mode",
                "embedded",
            ]
        )
        == 0
    )

    assert (
        cli_main(
            [
                "sync-kb",
                "--path",
                str(kb_path),
                "--mode",
                "rebuild",
                "--db-path",
                str(db_path),
                "--qdrant-path",
                str(qdrant_dir),
                "--qdrant-mode",
                "embedded",
                "--version-tag",
                "cli_v2",
            ]
        )
        == 0
    )

    async def _check_health() -> None:
        cfg = Settings.for_test(
            db_path=db_path,
            kb_path=kb_path,
            retriever_backend="qdrant",
            qdrant_mode="embedded",
            qdrant_path=qdrant_dir,
        )
        app = create_app(db_path=db_path, settings=cfg)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                res = await client.get("/health")
                assert res.status_code == 200
                body = res.json()
                assert body["status"] == "ok"
                assert body["graph_ready"] is True
                assert body["retriever_backend"] == "qdrant"
                assert body["search_mode"] == "hybrid"
                assert body["kb_collection"] == "motiv_kb_active"
                last_sync = body["kb_last_sync_at"]
                assert isinstance(last_sync, str) and len(last_sync) > 10

    asyncio.run(_check_health())
