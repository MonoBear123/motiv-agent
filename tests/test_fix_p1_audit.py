"""P1 production hardening acceptance tests."""

from __future__ import annotations

import asyncio
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from motiv_agent.adapters.embeddings import StubEmbeddingAdapter
from motiv_agent.adapters.hybrid_retriever import HybridRetriever, load_kb_chunks
from motiv_agent.adapters.llm_router import LlmRouterAdapter
from motiv_agent.adapters.mock_api import (
    DEFAULT_SUBSCRIBER_MSISDN,
    MockBillingAdapter,
    MockTicketAdapter,
)
from motiv_agent.api.app import create_app
from motiv_agent.bootstrap import open_runtime
from motiv_agent.cli import main as cli_main
from motiv_agent.config import Settings
from motiv_agent.domain.schemas import (
    ActionStatus,
    ActionStatusConflictError,
    CatalogRecord,
    DialogPhase,
    DuplicateActiveActionError,
    PendingAction,
    RetrievalFilters,
    compute_terms_hash,
)
from motiv_agent.repositories.action_repo import SqliteActionRepository
from motiv_agent.repositories.catalog_repo import SqliteCatalogRepository
from motiv_agent.services.handoff_service import HandoffService


async def test_p1_1_sqlite_conflict_rollback_and_single_active_action(tmp_path: Path) -> None:
    """Conflicting UPDATE rolls back cleanly; partial unique index blocks duplicate actives."""
    db_path = tmp_path / "p1_sqlite.db"
    repo1 = SqliteActionRepository(db_path)
    repo2 = SqliteActionRepository(db_path)
    await repo1.connect()
    await repo2.connect()

    try:
        assert repo1._conn is not None
        busy_row = await (await repo1._conn.execute("PRAGMA busy_timeout;")).fetchone()
        mode_row = await (await repo1._conn.execute("PRAGMA journal_mode;")).fetchone()
        assert busy_row is not None and int(busy_row[0]) == 5000
        assert mode_row is not None and str(mode_row[0]).lower() == "wal"

        now = datetime.now(UTC)
        terms = {"title": "Пакет 5 ГБ", "offer_id": "offer_5", "price_rub": 90.0}
        action1 = PendingAction(
            action_id="act-conflict-1",
            thread_id="thr-p1-lock",
            msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            option_id="pkg_internet_5gb",
            offer_id="offer_5",
            expected_price_rub=90.0,
            terms_snapshot=terms,
            terms_hash=compute_terms_hash(
                msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                option_id="pkg_internet_5gb",
                offer_id="offer_5",
                expected_price_rub=90.0,
                terms_snapshot=terms,
            ),
            idempotency_key="act:thr-p1-lock:act-conflict-1",
            status=ActionStatus.PROPOSED,
            expires_at=now + timedelta(minutes=5),
            created_at=now,
            updated_at=now,
        )
        await repo1.create_pending_action(action1)

        # Wrong expected_status triggers conflict rollback BEFORE exception
        with pytest.raises(ActionStatusConflictError) as exc_info:
            await repo1.update_action_status(
                action1.action_id,
                ActionStatus.EXECUTING,
                expected_status=ActionStatus.AWAITING_SMS,
            )
        assert exc_info.value.expected_status == ActionStatus.AWAITING_SMS
        assert exc_info.value.current_status == ActionStatus.PROPOSED
        assert repo1._conn.in_transaction is False

        # Second connection immediately succeeds without database is locked
        updated = await repo2.update_action_status(
            action1.action_id,
            ActionStatus.AWAITING_SMS,
            expected_status=ActionStatus.PROPOSED,
        )
        assert updated.status == ActionStatus.AWAITING_SMS

        # Partial unique index forbids creating a second active action in the same thread
        duplicate = PendingAction(
            action_id="act-conflict-2",
            thread_id="thr-p1-lock",
            msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            option_id="pkg_internet_10gb",
            offer_id="offer_10",
            expected_price_rub=150.0,
            terms_snapshot=terms,
            terms_hash=action1.terms_hash,
            idempotency_key="act:thr-p1-lock:act-conflict-2",
            status=ActionStatus.PROPOSED,
            expires_at=now + timedelta(minutes=5),
            created_at=now,
            updated_at=now,
        )
        with pytest.raises(DuplicateActiveActionError) as dup_err:
            await repo2.create_pending_action(duplicate)
        assert dup_err.value.existing_action is not None
        assert dup_err.value.existing_action.action_id == action1.action_id

        # Once terminal (CANCELLED), a new active action in the same thread succeeds
        await repo2.update_action_status(
            action1.action_id,
            ActionStatus.CANCELLED,
            expected_status=ActionStatus.AWAITING_SMS,
        )
        created_after_cancel = await repo2.create_pending_action(duplicate)
        assert created_after_cancel.status == ActionStatus.PROPOSED
    finally:
        await repo2.close()
        await repo1.close()


async def test_p1_2_http_idempotency_and_stable_handoff_key(tmp_path: Path) -> None:
    """HTTP retries with client_message_id/Idempotency-Key & message-count drift reuse ticket."""
    db_path = tmp_path / "p1_idempotency.db"
    mock_tickets = MockTicketAdapter()
    app = create_app(
        db_path=db_path,
        settings=Settings.for_test(db_path=db_path),
        tickets=mock_tickets,
    )
    headers = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Duplicate POST using body client_message_id -> single ticket & cached response
            payload1 = {
                "thread_id": "thr-http-idem-1",
                "client_message_id": "cli-msg-001",
                "message": "Верните деньги за списание",
            }
            r1 = await client.post("/api/v1/chat", headers=headers, json=payload1)
            r2 = await client.post("/api/v1/chat", headers=headers, json=payload1)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r1.json() == r2.json()
            assert r1.json()["handoff"]["ticket_confirmation"] == "MOTIV-00001"
            assert mock_tickets.create_call_count == 1

            # 2. Duplicate POST using Idempotency-Key HTTP header
            stolen_payload = {
                "thread_id": "thr-http-idem-2",
                "message": "Украли телефон, заблокируйте SIM",
            }
            r3 = await client.post(
                "/api/v1/chat",
                headers={**headers, "Idempotency-Key": "hdr-key-002"},
                json=stolen_payload,
            )
            r4 = await client.post(
                "/api/v1/chat",
                headers={**headers, "Idempotency-Key": "hdr-key-002"},
                json=stolen_payload,
            )
            assert r3.status_code == 200
            assert r4.status_code == 200
            assert r3.json() == r4.json()
            assert r3.json()["handoff"]["ticket_confirmation"] == "MOTIV-00002"
            assert mock_tickets.create_call_count == 2

            # 3. Without client_message_id: changing len(messages) still hashes same handoff key
            r_no_id_1 = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "thr-len-drift", "message": "Верните деньги за списание"},
            )
            assert r_no_id_1.status_code == 200
            tkt_before = r_no_id_1.json()["handoff"]["ticket_confirmation"]
            assert tkt_before == "MOTIV-00003"
            assert mock_tickets.create_call_count == 3

            # Ask unrelated question so len(state.messages) grows before replay
            await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "thr-len-drift", "message": "Какой у меня баланс?"},
            )
            r_no_id_2 = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "thr-len-drift", "message": "Верните деньги за списание"},
            )
            assert r_no_id_2.status_code == 200
            assert r_no_id_2.json()["handoff"]["ticket_confirmation"] == tkt_before
            assert mock_tickets.create_call_count == 3

    key_a = HandoffService.build_idempotency_key(
        thread_id="t1",
        authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
        handoff_reason="POLICY_RESTRICTED_REFUND",
        user_goal="  Верните   деньги ",
    )
    key_b = HandoffService.build_idempotency_key(
        thread_id="t1",
        authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
        handoff_reason="POLICY_RESTRICTED_REFUND",
        user_goal="верните деньги",
    )
    assert key_a == key_b

    with sqlite3.connect(db_path) as conn:
        cached_count = conn.execute("SELECT COUNT(*) FROM processed_requests").fetchone()[0]
    assert cached_count == 2


async def test_p1_3_sms_error_keeps_proposed_and_recovers_on_second_yes(tmp_path: Path) -> None:
    """Transient send_otp error stays PROPOSED + confirm_offer and retries same action_id."""
    db_path = tmp_path / "p1_sms_retry.db"
    billing = MockBillingAdapter(simulate_sms_error=True, default_otp="4829")

    async with open_runtime(
        db_path, settings=Settings.for_test(db_path=db_path), billing=billing
    ) as rt:
        tid = "thr-sms-retry"
        r1 = await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 5 ГБ",
        )
        assert r1.action_status == ActionStatus.PROPOSED
        assert r1.pending_action is not None
        original_action_id = r1.pending_action.action_id
        original_idem_key = r1.pending_action.idempotency_key

        # First "да": send_otp fails -> remain PROPOSED with retry prompt
        r2 = await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        assert r2.action_status == ActionStatus.PROPOSED
        assert r2.dialog_phase == DialogPhase.INFO_PROVIDED
        assert r2.pending_question == "confirm_offer"
        assert r2.reply == "Не удалось отправить SMS-код, попробуйте подтвердить ещё раз."
        assert billing.send_otp_count == 1
        assert billing._otp_challenges == {}

        stored_after_fail = await rt.deps.action_service.get_latest_action(
            tid, msisdn=DEFAULT_SUBSCRIBER_MSISDN
        )
        assert stored_after_fail is not None
        assert stored_after_fail.status == ActionStatus.PROPOSED
        assert stored_after_fail.action_id == original_action_id

        # Recover billing SMS gateway and send second "да"
        billing.simulate_sms_error = False
        r3 = await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        assert r3.action_status == ActionStatus.AWAITING_SMS
        assert r3.pending_question == "enter_otp"
        assert r3.pending_action is not None
        assert r3.pending_action.action_id == original_action_id
        assert r3.pending_action.idempotency_key == original_idem_key
        assert billing.send_otp_count == 2

        r4 = await rt.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code="4829",
        )
        assert r4.action_status == ActionStatus.COMPLETED
        assert billing.activation_count == 1
        assert billing.charge_count == 1


async def test_p1_4_prod_config_forbids_stub_and_uses_llm_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_app() without explicit settings requires prod config and uses LlmRouterAdapter."""
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith("MOTIV_"):
            monkeypatch.delenv(key, raising=False)

    # 1. Explicit stub in prod fails validation
    with pytest.raises(ValidationError):
        Settings(app_mode="prod", router_mode="stub", embedding_provider="disabled")
    with pytest.raises(ValidationError):
        Settings(
            app_mode="prod",
            llm_base_url="https://llm.example.test/v1",
            llm_api_key="sk-test",
            embedding_provider="stub",
        )

    # 2. Missing LLM env vars -> create_app() fails fast during lifespan startup
    unconfigured_app = create_app(db_path=tmp_path / "unconfigured.db")
    with pytest.raises(ValidationError):
        async with unconfigured_app.router.lifespan_context(unconfigured_app):
            pass

    # 3. With LLM env vars set -> create_app() uses LlmRouterAdapter & skips auto-seeding
    monkeypatch.setenv("MOTIV_LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("MOTIV_LLM_API_KEY", "sk-prod-test")
    monkeypatch.setenv("MOTIV_EMBEDDING_PROVIDER", "disabled")
    monkeypatch.setenv("MOTIV_KB_CACHE_DIR", str(tmp_path / "kb_cache"))

    prod_db = tmp_path / "prod_app.db"
    prod_app = create_app(db_path=prod_db)
    async with prod_app.router.lifespan_context(prod_app):
        assert isinstance(prod_app.state.runtime.deps.router, LlmRouterAdapter)

    with sqlite3.connect(prod_db) as conn:
        catalog_rows = conn.execute("SELECT COUNT(*) FROM catalog_records").fetchone()[0]
    assert catalog_rows == 0


def test_p1_4b_cli_seed_demo_preserves_manual_edits(tmp_path: Path) -> None:
    """`cli seed-demo` inserts demo rows once via INSERT OR IGNORE without overwriting edits."""
    db_path = tmp_path / "cli_seed.db"
    assert cli_main(["seed-demo", "--db-path", str(db_path)]) == 0

    async def _edit_and_verify() -> None:
        repo = SqliteCatalogRepository(db_path)
        await repo.connect()
        try:
            svoy = await repo.find_tariff_price("Свой", region="Свердловская область")
            assert len(svoy) == 1
            assert svoy[0].price_rub == 450.0

            # Simulate admin price edit & option deactivation
            edited_svoy = CatalogRecord(
                record_id=svoy[0].record_id,
                entity_type=svoy[0].entity_type,
                name=svoy[0].name,
                region=svoy[0].region,
                roaming_country=svoy[0].roaming_country,
                price_rub=499.0,
                billing_period=svoy[0].billing_period,
                ussd_code=svoy[0].ussd_code,
                effective_date=svoy[0].effective_date,
                is_active=True,
                footnotes=svoy[0].footnotes,
            )
            await repo.upsert_record(edited_svoy)

            roaming = await repo.find_roaming_rate("Турция")
            assert len(roaming) == 1
            deactivated_roaming = CatalogRecord(
                record_id=roaming[0].record_id,
                entity_type=roaming[0].entity_type,
                name=roaming[0].name,
                region=roaming[0].region,
                roaming_country=roaming[0].roaming_country,
                price_rub=roaming[0].price_rub,
                billing_period=roaming[0].billing_period,
                ussd_code=roaming[0].ussd_code,
                effective_date=roaming[0].effective_date,
                is_active=False,
                footnotes=roaming[0].footnotes,
            )
            await repo.upsert_record(deactivated_roaming)
        finally:
            await repo.close()

    asyncio.run(_edit_and_verify())

    # Re-run seed-demo: INSERT OR IGNORE must preserve operator edits and deactivation
    assert cli_main(["seed-demo", "--db-path", str(db_path)]) == 0

    with sqlite3.connect(db_path) as conn:
        price = conn.execute(
            "SELECT price_rub FROM catalog_records WHERE record_id = 'tariff_svoy_ekb'"
        ).fetchone()[0]
        is_active = conn.execute(
            "SELECT is_active FROM catalog_records WHERE record_id = 'roaming_turkey'"
        ).fetchone()[0]
    assert price == 499.0
    assert is_active == 0


async def test_p1_5_lazy_embedding_warmup_recovery_and_health_search_mode(tmp_path: Path) -> None:
    """Warmup error enters bm25_fallback, retries after cooldown, and switches /health to hybrid."""

    class FlakyEmbedder(StubEmbeddingAdapter):
        def __init__(self, *, fail_texts: bool = True) -> None:
            self.fail_texts = fail_texts
            self.embed_texts_calls = 0

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.embed_texts_calls += 1
            if self.fail_texts:
                raise ConnectionError("Embedding service temporarily unreachable")
            return await super().embed_texts(texts)

    kb_path = Path(__file__).resolve().parents[1] / "data" / "kb_demo.json"
    chunks = load_kb_chunks(kb_path)
    flaky = FlakyEmbedder(fail_texts=True)
    retriever = HybridRetriever(
        chunks=chunks,
        embedder=flaky,
        cache_path=tmp_path / "unit_cache",
        provider_id="flaky",
        model_id="flaky-v1",
        warmup_retry_cooldown_sec=0.05,
    )

    await retriever.warmup()
    assert retriever.index_mode == "bm25_fallback"
    assert flaky.embed_texts_calls == 1

    # Within cooldown window: BM25 still answers exact codes, no extra embed_texts call
    bm25_res = await retriever.retrieve("*104#", RetrievalFilters(active_only=True))
    assert any(c.chunk_id == "kb_ussd_packages" for c in bm25_res)
    assert flaky.embed_texts_calls == 1

    # After endpoint recovers and cooldown expires, retrieve() retries warmup -> hybrid
    flaky.fail_texts = False
    await asyncio.sleep(0.06)
    sem_res = await retriever.retrieve(
        "как раздать вайфай с телефона на ноутбук",
        RetrievalFilters(active_only=True),
        top_k=3,
    )
    assert flaky.embed_texts_calls == 2
    assert retriever.index_mode == "hybrid"
    assert any(c.chunk_id == "kb_tethering_rules" for c in sem_res)

    # End-to-end /health search_mode reflects bm25_fallback -> hybrid recovery
    app_flaky = FlakyEmbedder(fail_texts=True)
    app_retriever = HybridRetriever(
        chunks=chunks,
        embedder=app_flaky,
        cache_path=tmp_path / "app_cache",
        provider_id="flaky",
        model_id="flaky-v1",
        warmup_retry_cooldown_sec=0.05,
    )
    await app_retriever.warmup()

    app_db = tmp_path / "p1_health.db"
    app = create_app(
        db_path=app_db,
        settings=Settings.for_test(db_path=app_db, retriever_backend="hybrid_npy"),
        retriever=app_retriever,
    )
    headers = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            h1 = await client.get("/health")
            assert h1.status_code == 200
            assert h1.json() == {
                "status": "ok",
                "graph_ready": True,
                "retriever_backend": "hybrid_npy",
                "search_mode": "bm25_fallback",
                "kb_collection": "motiv_kb_active",
                "kb_last_sync_at": None,
            }

            app_flaky.fail_texts = False
            await asyncio.sleep(0.06)
            chat_res = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"thread_id": "thr-health-rec", "message": "Как настроить APN 4G?"},
            )
            assert chat_res.status_code == 200
            assert "inet.motiv" in chat_res.json()["reply"]

            h2 = await client.get("/health")
            assert h2.status_code == 200
            assert h2.json() == {
                "status": "ok",
                "graph_ready": True,
                "retriever_backend": "hybrid_npy",
                "search_mode": "hybrid",
                "kb_collection": "motiv_kb_active",
                "kb_last_sync_at": None,
            }
