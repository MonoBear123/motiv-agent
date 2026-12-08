"""Acceptance tests for operational Admin Panel, /admin/api/*, audit log, and PII masking."""

from __future__ import annotations

import base64
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from qdrant_client import QdrantClient, models

from motiv_agent.adapters.embeddings import StubEmbeddingAdapter
from motiv_agent.adapters.mock_api import (
    DEFAULT_SUBSCRIBER_MSISDN,
    MockBillingAdapter,
    MockTicketAdapter,
)
from motiv_agent.adapters.qdrant_retriever import QdrantRetriever
from motiv_agent.api.app import create_app
from motiv_agent.bootstrap import open_runtime
from motiv_agent.config import Settings
from motiv_agent.domain.masking import mask_msisdn, sanitize_dialog_payload
from motiv_agent.domain.schemas import ActionStatus, DialogPhase, PaymentRecord, ReceiptAttachment

ADMIN_TOKEN = "super-secret-admin-token-42"


def _admin_settings(
    db_path: Path,
    *,
    enabled: bool = True,
    token: str | None = ADMIN_TOKEN,
    session_secret: str | None = "session-signing-secret-99",
) -> Settings:
    return Settings.for_test(
        db_path=db_path,
        admin_panel_enabled=enabled,
        admin_api_token=token,
        admin_session_secret=session_secret,
    )


def test_masking_utilities_strip_secrets_and_mask_phones() -> None:
    """mask_msisdn and sanitize_dialog_payload remove secrets/OTPs and mask all phones."""
    assert mask_msisdn("+79001234567") == "+7***4567"
    assert mask_msisdn("89001234567") == "+7***4567"
    assert mask_msisdn(None) is None

    payload = {
        "authenticated_msisdn": "+79990001122",
        "otp_code": "991122",
        "nested": {
            "admin_token": "leak-token",
            "db_password": "pw",
            "api_secret": "sec",
            "note": "Звонок по номеру +7 (999) 000-11-22 и 89001234567",
        },
        "items": [{"user_otp": "0000", "text": "Номер +79001234567 подтверждён"}],
    }
    sanitized = sanitize_dialog_payload(payload)
    dumped = json.dumps(sanitized, ensure_ascii=False)
    assert "991122" not in dumped
    assert "leak-token" not in dumped
    assert "otp_code" not in dumped
    assert "admin_token" not in dumped
    assert "db_password" not in dumped
    assert "api_secret" not in dumped
    assert "+79990001122" not in dumped
    assert "89001234567" not in dumped
    assert "+79001234567" not in dumped
    assert sanitized["authenticated_msisdn"] == "+7***1122"
    assert "+7***1122" in sanitized["nested"]["note"]
    assert "+7***4567" in sanitized["items"][0]["text"]


async def test_admin_1_isolation_and_auth(tmp_path: Path) -> None:
    """Disabled panel returns 404 everywhere; missing/bad token returns 401; empty token fails."""
    # 1. Fail-fast RuntimeError in open_runtime when enabled=True and token empty/missing
    for bad_token in (None, "", "   "):
        cfg_bad = _admin_settings(tmp_path / "bad.db", enabled=True, token=bad_token)
        with pytest.raises(RuntimeError, match="admin_api_token"):
            async with open_runtime(tmp_path / "bad.db", settings=cfg_bad):
                pass

    # 2. When admin_panel_enabled=False, all /admin/* and /admin/api/* return 404
    db_disabled = tmp_path / "disabled.db"
    app_off = create_app(
        db_path=db_disabled,
        settings=_admin_settings(db_disabled, enabled=False, token=None),
    )
    async with app_off.router.lifespan_context(app_off):
        transport = httpx.ASGITransport(app=app_off)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for path in (
                "/admin",
                "/admin/login",
                "/admin/catalog",
                "/admin/kb",
                "/admin/handoffs",
                "/admin/dialogs",
                "/admin/system",
                "/admin/static/htmx.min.js",
                "/admin/api/catalog",
                "/admin/api/kb/chunks",
                "/admin/api/kb/aliases",
                "/admin/api/handoffs",
                "/admin/api/dialogs",
                "/admin/api/system/status",
                "/admin/api/audit",
            ):
                resp = await client.get(path)
                assert resp.status_code == 404, f"Expected 404 for {path}, got {resp.status_code}"

    # 3. When enabled: missing/invalid X-Admin-Token, query param, or subscriber header -> 401
    db_on = tmp_path / "enabled.db"
    app_on = create_app(db_path=db_on, settings=_admin_settings(db_on, enabled=True))
    async with app_on.router.lifespan_context(app_on):
        transport = httpx.ASGITransport(app=app_on)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/admin/api/catalog")).status_code == 401
            assert (
                await client.get(
                    "/admin/api/catalog",
                    headers={"X-Admin-Token": "wrong-token"},
                )
            ).status_code == 401
            assert (
                await client.get(f"/admin/api/catalog?token={ADMIN_TOKEN}")
            ).status_code == 401
            assert (
                await client.get(
                    "/admin/api/catalog",
                    headers={"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN},
                )
            ).status_code == 401

            # Subscriber endpoint never accepts X-Admin-Token
            sub_res = await client.post(
                "/api/v1/chat",
                headers={"X-Admin-Token": ADMIN_TOKEN},
                json={"thread_id": "t-iso", "message": "Какой баланс?"},
            )
            assert sub_res.status_code == 401

            # Valid X-Admin-Token succeeds
            ok_res = await client.get(
                "/admin/api/catalog",
                headers={"X-Admin-Token": ADMIN_TOKEN, "X-Admin-Actor": "ops-lead"},
            )
            assert ok_res.status_code == 200
            assert len(ok_res.json()) >= 1


async def test_admin_2_zero_rag_catalog_update_audit_and_immediate_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PATCH /admin/api/catalog updates price, logs audit, and /chat sees 490 RUB without Qdrant."""
    db_path = tmp_path / "catalog_zero_rag.db"
    app = create_app(db_path=db_path, settings=_admin_settings(db_path))
    admin_hdrs = {"X-Admin-Token": ADMIN_TOKEN, "X-Admin-Actor": "tariff-editor"}
    sub_hdrs = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    upsert_calls = 0
    orig_upsert = QdrantClient.upsert

    def _spy_upsert(self: QdrantClient, *args: Any, **kwargs: Any) -> Any:
        nonlocal upsert_calls
        upsert_calls += 1
        return orig_upsert(self, *args, **kwargs)

    async with app.router.lifespan_context(app):
        # Spy after startup warmup
        monkeypatch.setattr(QdrantClient, "upsert", _spy_upsert)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Create a new catalog record and verify duplicate -> 409
            create_payload = {
                "record_id": "opt_test_100",
                "entity_type": "option",
                "name": "Тестовая опция",
                "region": "Свердловская область",
                "price_rub": 120.0,
                "billing_period": "30 дней",
                "effective_date": "2026-01-01",
                "is_active": True,
                "footnotes": ["Тестовая сноска"],
            }
            created = await client.post(
                "/admin/api/catalog", headers=admin_hdrs, json=create_payload
            )
            assert created.status_code == 201
            dup = await client.post("/admin/api/catalog", headers=admin_hdrs, json=create_payload)
            assert dup.status_code == 409

            # Update tariff 'Свой' in Sverdlovsk from 450 to 490
            patched = await client.patch(
                "/admin/api/catalog/tariff_svoy_ekb",
                headers=admin_hdrs,
                json={"price_rub": 490.0},
            )
            assert patched.status_code == 200
            assert patched.json()["price_rub"] == 490.0
            assert upsert_calls == 0  # Zero-RAG: Qdrant untouched

            # Verify 404 on unknown record
            missing = await client.patch(
                "/admin/api/catalog/unknown_rec_999",
                headers=admin_hdrs,
                json={"price_rub": 100.0},
            )
            assert missing.status_code == 404

            # Verify audit log has CATALOG_UPDATE with before=450, after=490
            audit_res = await client.get(
                "/admin/api/audit",
                headers=admin_hdrs,
                params={"action": "CATALOG_UPDATE", "target_type": "catalog"},
            )
            assert audit_res.status_code == 200
            entries = audit_res.json()
            assert len(entries) == 1
            assert entries[0]["actor"] == "tariff-editor"
            assert entries[0]["target_id"] == "tariff_svoy_ekb"
            assert entries[0]["before_json"]["price_rub"] == 450.0
            assert entries[0]["after_json"]["price_rub"] == 490.0

            # Next subscriber chat immediately returns 490 ₽ without Qdrant reindex
            chat_res = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={
                    "thread_id": "thr-zero-rag-price",
                    "message": "Сколько стоит тариф Свой в Свердловской области?",
                },
            )
            assert chat_res.status_code == 200
            assert "490 ₽" in chat_res.json()["reply"]
            assert upsert_calls == 0

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT action, before_json, after_json FROM admin_audit_log "
            "WHERE target_id = 'tariff_svoy_ekb'"
        ).fetchone()
        assert row is not None
        assert row[0] == "CATALOG_UPDATE"
        assert json.loads(row[1])["price_rub"] == 450.0
        assert json.loads(row[2])["price_rub"] == 490.0


async def test_admin_3_kb_upsert_cascade_sync_and_alias_rollback(tmp_path: Path) -> None:
    """KB chunk PUT cascade-deletes old questions; full_rebuild_alias & alias switch work."""
    db_path = tmp_path / "kb_admin.db"
    app = create_app(db_path=db_path, settings=_admin_settings(db_path))
    admin_hdrs = {"X-Admin-Token": ADMIN_TOKEN}
    sub_hdrs = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Date validation: valid_until < effective_from -> 422
            bad_dates = await client.put(
                "/admin/api/kb/chunks/kb_bad_dates",
                headers=admin_hdrs,
                json={
                    "title": "Неверные даты",
                    "text": "Текст достаточной длины для проверки валидации.",
                    "category": "faq",
                    "effective_from": "2026-06-01",
                    "valid_until": "2026-05-01",
                },
            )
            assert bad_dates.status_code == 422

            # 2. First create a custom chunk with old marker question and sync_now=True
            put_v1 = await client.put(
                "/admin/api/kb/chunks/kb_custom_marker",
                headers=admin_hdrs,
                json={
                    "title": "Временная памятка квантум",
                    "text": "Старая инструкция сервиса альфа111.",
                    "category": "faq",
                    "effective_from": "2026-01-01",
                    "is_active": True,
                    "footnotes": [],
                    "synthetic_questions": [
                        "квантовый запрос альфа111",
                        "устаревший дубль гамма111",
                    ],
                    "sync_now": True,
                },
            )
            assert put_v1.status_code == 200
            old_hash = put_v1.json()["content_hash"]

            # Confirm old question matches via chat
            r_old = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={
                    "thread_id": "thr-kb-1",
                    "message": "инструкция квантовый запрос альфа111",
                },
            )
            assert r_old.status_code == 200
            assert "альфа111" in r_old.json()["reply"]

            # 3. Update chunk replacing text & shrinking synthetic_questions -> cascade delete old
            put_v2 = await client.put(
                "/admin/api/kb/chunks/kb_custom_marker",
                headers=admin_hdrs,
                json={
                    "title": "Обновлённая памятка фотон",
                    "text": "Актуальная регламентная опция бета222.",
                    "category": "faq",
                    "effective_from": "2026-01-01",
                    "is_active": True,
                    "footnotes": ["Актуально с 2026 года."],
                    "synthetic_questions": ["оптический триггер бета222"],
                    "sync_now": True,
                },
            )
            assert put_v2.status_code == 200
            assert put_v2.json()["content_hash"] != old_hash

            # Old orphan question must NOT find kb_custom_marker
            retriever = app.state.runtime.deps.retriever
            assert isinstance(retriever, QdrantRetriever)
            old_hits = await retriever.retrieve("квантовый запрос альфа111")
            assert all(c.chunk_id != "kb_custom_marker" for c in old_hits)
            old_hits_dup = await retriever.retrieve("устаревший дубль гамма111")
            assert all(c.chunk_id != "kb_custom_marker" for c in old_hits_dup)

            # New question DOES find updated text (both via retriever & /api/v1/chat)
            new_hits = await retriever.retrieve("оптический триггер бета222")
            assert [c.chunk_id for c in new_hits] == ["kb_custom_marker"]
            assert "бета222" in new_hits[0].text
            r_new = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={
                    "thread_id": "thr-kb-2",
                    "message": "инструкция оптический триггер бета222",
                },
            )
            assert r_new.status_code == 200
            assert "бета222" in r_new.json()["reply"]

            # Verify no orphan points in Qdrant for parent_chunk_id='kb_custom_marker'
            pts, _ = retriever._client.scroll(
                collection_name="motiv_kb_active",
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="parent_chunk_id",
                            match=models.MatchValue(value="kb_custom_marker"),
                        )
                    ]
                ),
                limit=20,
                with_payload=True,
            )
            assert len(pts) == 2  # 1 chunk + 1 question

            # 4. Dry-run incremental sync reports 0 changes
            dry_res = await client.post(
                "/admin/api/kb/sync",
                headers=admin_hdrs,
                json={"mode": "incremental", "dry_run": True},
            )
            assert dry_res.status_code == 200
            assert dry_res.json()["dry_run"] is True
            assert dry_res.json()["added"] == 0
            assert dry_res.json()["updated"] == 0

            # 5. Check alias info before rebuild
            aliases_before = await client.get("/admin/api/kb/aliases", headers=admin_hdrs)
            assert aliases_before.status_code == 200
            prev_collection = aliases_before.json()["active_collection"]
            assert prev_collection is not None

            # 6. Full Blue-Green rebuild creates a new collection and switches motiv_kb_active
            rebuild_res = await client.post(
                "/admin/api/kb/sync",
                headers=admin_hdrs,
                json={"mode": "full_rebuild_alias", "dry_run": False},
            )
            assert rebuild_res.status_code == 200
            new_collection = rebuild_res.json()["collection_name"]
            assert new_collection != prev_collection

            aliases_after = await client.get("/admin/api/kb/aliases", headers=admin_hdrs)
            assert aliases_after.status_code == 200
            assert aliases_after.json()["active_collection"] == new_collection
            assert prev_collection in aliases_after.json()["available_collections"]
            assert new_collection in aliases_after.json()["available_collections"]

            # 7. Missing collection on switch -> 404
            switch_404 = await client.post(
                "/admin/api/kb/aliases/switch",
                headers=admin_hdrs,
                json={"target_collection": "non_existent_col", "reason": "test missing"},
            )
            assert switch_404.status_code == 404

            # 8. Rollback alias to previous collection -> switches & records KB_ALIAS_SWITCH audit
            rollback_res = await client.post(
                "/admin/api/kb/aliases/switch",
                headers=admin_hdrs,
                json={"target_collection": prev_collection, "reason": "Откат на прошлую версию"},
            )
            assert rollback_res.status_code == 200
            assert rollback_res.json()["active_collection"] == prev_collection

            audit_sw = await client.get(
                "/admin/api/audit",
                headers=admin_hdrs,
                params={"action": "KB_ALIAS_SWITCH"},
            )
            assert audit_sw.status_code == 200
            sw_entries = audit_sw.json()
            assert len(sw_entries) == 1
            assert sw_entries[0]["before_json"]["active_collection"] == new_collection
            assert sw_entries[0]["after_json"]["active_collection"] == prev_collection


async def test_admin_4_handoff_queue_status_and_flag_chunk(tmp_path: Path) -> None:
    """Receipt escalation appears with masked MSISDN & AMBIGUOUS status; flag-chunk sets flag."""
    db_path = tmp_path / "handoff_admin.db"
    mock_billing = MockBillingAdapter()
    # Two duplicate payments at exact same minute so follow-up time stays AMBIGUOUS -> escalates
    same_dt = datetime(2026, 12, 1, 10, 15, tzinfo=UTC)
    mock_billing.set_payments(
        DEFAULT_SUBSCRIBER_MSISDN,
        [
            PaymentRecord(
                payment_id="pay_amb_1",
                msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                amount_rub=500.0,
                paid_at=same_dt,
                status="CREDITED",
                transaction_id="TXN-AMB-1",
            ),
            PaymentRecord(
                payment_id="pay_amb_2",
                msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                amount_rub=500.0,
                paid_at=same_dt,
                status="CREDITED",
                transaction_id="TXN-AMB-2",
            ),
        ],
    )
    mock_tickets = MockTicketAdapter()
    app = create_app(
        db_path=db_path,
        settings=_admin_settings(db_path),
        billing=mock_billing,
        tickets=mock_tickets,
    )
    admin_hdrs = {"X-Admin-Token": ADMIN_TOKEN}
    sub_hdrs = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={
                    "thread_id": "thr-rcpt-handoff",
                    "message": "оплатила 500 руб, вот чек",
                    "attachment": ReceiptAttachment(
                        attachment_id="rcpt-ambiguous-1",
                        filename="rcpt.png",
                        mime_type="image/png",
                        content_base64=base64.b64encode(b"fake").decode("ascii"),
                    ).model_dump(),
                },
            )
            assert r1.status_code == 200
            assert r1.json()["reconciliation_status"] == "AMBIGUOUS"

            r2 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-rcpt-handoff", "message": "время оплаты 10:15"},
            )
            assert r2.status_code == 200
            assert r2.json()["dialog_phase"] == DialogPhase.HANDOFF_DONE.value
            ticket_id = r2.json()["handoff"]["ticket_confirmation"]

            # Inspect handoff queue
            h_list = await client.get(
                "/admin/api/handoffs",
                headers=admin_hdrs,
                params={"status": "OPEN"},
            )
            assert h_list.status_code == 200
            items = h_list.json()
            assert len(items) == 1
            assert items[0]["ticket_id"] == ticket_id
            assert items[0]["masked_msisdn"] == "+7***1122"
            assert DEFAULT_SUBSCRIBER_MSISDN not in h_list.text
            assert items[0]["has_receipt"] is True
            assert items[0]["receipt_status"] == "AMBIGUOUS"

            # Update ticket status -> IN_PROGRESS
            upd = await client.patch(
                f"/admin/api/handoffs/{ticket_id}/status",
                headers=admin_hdrs,
                json={"status": "IN_PROGRESS", "resolution_note": "Взято в работу"},
            )
            assert upd.status_code == 200
            assert upd.json()["status"] == "IN_PROGRESS"

            # Flag KB chunk from ticket
            flagged = await client.post(
                f"/admin/api/handoffs/{ticket_id}/flag-chunk",
                headers=admin_hdrs,
                json={
                    "parent_chunk_id": "kb_apn_lte",
                    "comment": "Абонент сообщил о неточной формулировке APN",
                },
            )
            assert flagged.status_code == 200
            assert "kb_apn_lte" in flagged.json()["flagged_chunk_ids"]

            # Chunk now has needs_review=True
            chunks = await client.get(
                "/admin/api/kb/chunks",
                headers=admin_hdrs,
                params={"needs_review": "true"},
            )
            assert chunks.status_code == 200
            assert [c["parent_chunk_id"] for c in chunks.json()] == ["kb_apn_lte"]

            # Audit log contains HANDOFF_FLAG_CHUNK
            audit_flag = await client.get(
                "/admin/api/audit",
                headers=admin_hdrs,
                params={"action": "HANDOFF_FLAG_CHUNK"},
            )
            assert audit_flag.status_code == 200
            assert len(audit_flag.json()) == 1
            assert audit_flag.json()[0]["target_id"] == ticket_id


async def test_admin_5_dialog_inspector_pii_and_zero_otp(tmp_path: Path) -> None:
    """GET /admin/api/dialogs/{id} masks MSISDN, shows COMPLETED status, and leaks zero OTP."""
    db_path = tmp_path / "dialog_inspector.db"
    otp_secret = "991122"
    mock_billing = MockBillingAdapter(default_otp=otp_secret)
    app = create_app(
        db_path=db_path,
        settings=_admin_settings(db_path),
        billing=mock_billing,
    )
    admin_hdrs = {"X-Admin-Token": ADMIN_TOKEN}
    sub_hdrs = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            t1 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-otp-admin", "message": "Подключи пакет интернета 5 ГБ"},
            )
            assert t1.status_code == 200
            t2 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-otp-admin", "message": "да"},
            )
            assert t2.status_code == 200
            t3 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-otp-admin", "otp_code": otp_secret},
            )
            assert t3.status_code == 200
            assert t3.json()["pending_action_status"] == ActionStatus.COMPLETED.value

            # Also run a KB query thread to inspect grounding trace
            g1 = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-kb-trace", "message": "Как настроить APN 4G?"},
            )
            assert g1.status_code == 200

            dialogs_res = await client.get("/admin/api/dialogs", headers=admin_hdrs)
            assert dialogs_res.status_code == 200
            assert DEFAULT_SUBSCRIBER_MSISDN not in dialogs_res.text
            by_tid = {d["thread_id"]: d for d in dialogs_res.json()}
            assert by_tid["thr-otp-admin"]["masked_msisdn"] == "+7***1122"
            assert by_tid["thr-otp-admin"]["active_action_status"] == "COMPLETED"
            assert by_tid["thr-kb-trace"]["grounding_status"] == "GROUNDED"

            detail_res = await client.get("/admin/api/dialogs/thr-otp-admin", headers=admin_hdrs)
            assert detail_res.status_code == 200
            raw_body = detail_res.text
            assert otp_secret not in raw_body
            assert DEFAULT_SUBSCRIBER_MSISDN not in raw_body

            detail = detail_res.json()
            assert detail["masked_msisdn"] == "+7***1122"
            assert len(detail["actions"]) == 1
            assert detail["actions"][0]["status"] == "COMPLETED"
            assert detail["actions"][0]["msisdn"] == "+7***1122"

            # Unknown thread -> 404
            assert (
                await client.get("/admin/api/dialogs/thr-does-not-exist", headers=admin_hdrs)
            ).status_code == 404


async def test_admin_6_forced_embeddings_warmup(tmp_path: Path) -> None:
    """POST /admin/api/system/embeddings/warmup bypasses cooldown and restores hybrid mode."""

    class FlakyEmbedder(StubEmbeddingAdapter):
        def __init__(self) -> None:
            self.fail_texts = True
            self.fail_query = False

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            if self.fail_texts:
                raise ConnectionError("Simulated embedding server offline")
            return await super().embed_texts(texts)

        async def embed_query(self, query: str) -> list[float]:
            if self.fail_query:
                raise TimeoutError("Simulated query timeout")
            return await super().embed_query(query)

    flaky = FlakyEmbedder()
    db_path = tmp_path / "warmup_admin.db"
    app = create_app(
        db_path=db_path,
        settings=_admin_settings(db_path),
        embedder=flaky,
    )
    admin_hdrs = {"X-Admin-Token": ADMIN_TOKEN}
    sub_hdrs = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            st1 = await client.get("/admin/api/system/status", headers=admin_hdrs)
            assert st1.status_code == 200
            assert st1.json()["retrieval_mode"] == "bm25_fallback"
            assert st1.json()["qdrant_healthy"] is True
            assert st1.json()["external_error_counts"]["embeddings"] >= 1

            # Recover embedder and trigger immediate forced warmup outside 60s cooldown
            flaky.fail_texts = False
            warm1 = await client.post("/admin/api/system/embeddings/warmup", headers=admin_hdrs)
            assert warm1.status_code == 200
            assert warm1.json()["retrieval_mode"] == "hybrid"

            st2 = await client.get("/admin/api/system/status", headers=admin_hdrs)
            assert st2.status_code == 200
            assert st2.json()["retrieval_mode"] == "hybrid"

            # Also verify runtime embed_query failure fallback -> forced warmup recovery
            flaky.fail_query = True
            chat_fb = await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-fb", "message": "Как настроить APN 4G?"},
            )
            assert chat_fb.status_code == 200
            st3 = await client.get("/admin/api/system/status", headers=admin_hdrs)
            assert st3.json()["retrieval_mode"] == "bm25_fallback"

            flaky.fail_query = False
            warm2 = await client.post("/admin/api/system/embeddings/warmup", headers=admin_hdrs)
            assert warm2.status_code == 200
            assert warm2.json()["retrieval_mode"] == "hybrid"


async def test_admin_7_ui_login_cookie_and_all_tabs(tmp_path: Path) -> None:
    """Unauthenticated UI redirects to /admin/login; valid login sets HttpOnly cookie & 5 tabs."""
    db_path = tmp_path / "ui_smoke.db"
    app = create_app(db_path=db_path, settings=_admin_settings(db_path))
    sub_hdrs = {"X-Authenticated-MSISDN": DEFAULT_SUBSCRIBER_MSISDN}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Seed one dialog so /admin/dialogs/{thread_id} has content
            await client.post(
                "/api/v1/chat",
                headers=sub_hdrs,
                json={"thread_id": "thr-ui-1", "message": "Как настроить APN 4G?"},
            )

            # Without cookie -> redirect to /admin/login
            unauth_cat = await client.get("/admin/catalog")
            assert unauth_cat.status_code in (302, 303)
            assert unauth_cat.headers["location"] == "/admin/login"

            # Unauthenticated HTMX PATCH blocked with 401
            unauth_patch = await client.patch(
                "/admin/catalog/tariff_svoy_ekb",
                data={"price_rub": "999"},
            )
            assert unauth_patch.status_code == 401

            # Login page renders
            login_get = await client.get("/admin/login")
            assert login_get.status_code == 200

            # Invalid token -> 401
            bad_login = await client.post(
                "/admin/login",
                data={"token": "wrong", "actor": "operator1"},
            )
            assert bad_login.status_code == 401

            # Valid login sets HttpOnly + SameSite=strict cookie and redirects
            ok_login = await client.post(
                "/admin/login",
                data={"token": ADMIN_TOKEN, "actor": "operator1"},
            )
            assert ok_login.status_code == 303
            set_cookie_hdr = ok_login.headers.get("set-cookie", "")
            assert "admin_session=" in set_cookie_hdr
            assert "httponly" in set_cookie_hdr.lower()
            assert "samesite=strict" in set_cookie_hdr.lower()
            assert ADMIN_TOKEN not in set_cookie_hdr

            # Local static HTMX asset served offline
            htmx_res = await client.get("/admin/static/htmx.min.js")
            assert htmx_res.status_code == 200
            assert "htmx" in htmx_res.text

            # All 5 UI tabs + dialog detail return 200 OK with session cookie
            for tab in (
                "/admin/catalog",
                "/admin/kb",
                "/admin/handoffs",
                "/admin/dialogs",
                "/admin/dialogs/thr-ui-1",
                "/admin/system",
            ):
                res = await client.get(tab)
                assert res.status_code == 200, f"Expected 200 for {tab}, got {res.status_code}"

            # Cookie also authenticates HTMX inline PATCH and /admin/api/* calls
            patch_ui = await client.patch(
                "/admin/catalog/tariff_svoy_ekb",
                data={
                    "price_rub": "505",
                    "effective_date": "2025-01-01",
                    "is_active": "true",
                    "footnotes": "Обновлено через UI",
                },
            )
            assert patch_ui.status_code == 200
            assert "505" in patch_ui.text

            api_with_cookie = await client.get("/admin/api/audit")
            assert api_with_cookie.status_code == 200
            assert api_with_cookie.json()[0]["actor"] == "operator1"
            assert api_with_cookie.json()[0]["action"] == "CATALOG_UPDATE"

            # HTMX sync, warmup, and logout endpoints work with cookie
            kb_sync_ui = await client.post("/admin/kb/sync", data={"mode": "incremental"})
            assert kb_sync_ui.status_code == 200
            warmup_ui = await client.post("/admin/system/embeddings/warmup")
            assert warmup_ui.status_code == 200
            assert "hybrid" in warmup_ui.text

            logout_res = await client.post("/admin/logout")
            assert logout_res.status_code == 303
            assert (await client.get("/admin/catalog")).status_code == 302
