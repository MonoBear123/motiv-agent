"""Stage 2 acceptance tests: split config, SQLite catalog, HybridRetriever, and LLM router."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from motiv_agent.adapters.embeddings import StubEmbeddingAdapter, create_embedding_adapter
from motiv_agent.adapters.hybrid_retriever import HybridRetriever, load_kb_chunks
from motiv_agent.adapters.llm_router import LlmRouterAdapter
from motiv_agent.adapters.mock_api import (
    DEFAULT_SUBSCRIBER_MSISDN,
    MockBillingAdapter,
    MockTicketAdapter,
)
from motiv_agent.bootstrap import open_runtime
from motiv_agent.config import Settings
from motiv_agent.domain.schemas import (
    ActionStatus,
    DialogPhase,
    GroundingStatus,
    OperationType,
    PolicyDecision,
    RetrievalFilters,
)


def test_split_config_validation_no_fallback_to_llm() -> None:
    """embedding_provider='openai_compat' without embedding_base_url must fail immediately."""
    with pytest.raises(ValidationError):
        Settings(
            llm_base_url="https://api.deepseek.com/v1",
            llm_api_key="sk-llm-only",
            embedding_provider="openai_compat",
            embedding_base_url=None,
        )

    with pytest.raises(ValidationError):
        Settings(
            router_mode="llm",
            llm_base_url="",
            llm_api_key="",
            embedding_provider="stub",
        )

    ok_cfg = Settings(
        llm_base_url="https://api.deepseek.com/v1",
        llm_api_key="sk-llm-only",
        embedding_provider="openai_compat",
        embedding_base_url="http://localhost:8001/v1",
    )
    assert ok_cfg.embedding_api_key is None
    assert ok_cfg.embedding_base_url != ok_cfg.llm_base_url

    disabled_cfg = Settings(app_mode="test", router_mode="stub", embedding_provider="disabled")
    assert create_embedding_adapter(disabled_cfg) is None


async def test_tariff_price_region_footnotes_and_archive_filtered(tmp_path: Path) -> None:
    """Tariff 'Свой' in Sverdlovsk returns 450 RUB + footnote, never HMAO 520 or archive 350."""
    db_path = tmp_path / "stage2_tariff.db"
    async with open_runtime(db_path, settings=Settings.for_test(db_path=db_path)) as runtime:
        res_ekb = await runtime.chat_service.invoke_turn(
            thread_id="thr-tariff-ekb",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько стоит тариф Свой в Свердловской области?",
        )
        assert res_ekb.policy_decision == PolicyDecision.READ
        assert res_ekb.dialog_phase == DialogPhase.INFO_PROVIDED
        assert res_ekb.grounding_result is not None
        assert res_ekb.grounding_result.status == GroundingStatus.GROUNDED
        assert "450" in res_ekb.reply
        assert "520" not in res_ekb.reply
        assert "350" not in res_ekb.reply
        assert "раздача" in res_ekb.reply.lower()
        assert len(res_ekb.grounding_result.footnotes) >= 1

        # Missing region on a regionally priced tariff -> CLARIFY home_region
        res_no_reg = await runtime.chat_service.invoke_turn(
            thread_id="thr-tariff-ask-reg",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько стоит тариф Свой?",
        )
        assert res_no_reg.policy_decision == PolicyDecision.CLARIFY
        assert res_no_reg.pending_question == "clarify_home_region"

        # Follow-up region answer "ХМАО" -> 520 RUB + footnote
        res_hmao = await runtime.chat_service.invoke_turn(
            thread_id="thr-tariff-ask-reg",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="ХМАО",
        )
        assert res_hmao.dialog_phase == DialogPhase.INFO_PROVIDED
        assert "520" in res_hmao.reply
        assert "450" not in res_hmao.reply


async def test_roaming_without_country_clarifies_and_followup_resolves(tmp_path: Path) -> None:
    """Known home_region must never replace roaming_country; follow-up 'Турция' gives rate."""
    db_path = tmp_path / "stage2_roaming.db"
    mock_billing = MockBillingAdapter()

    async with open_runtime(
        db_path, settings=Settings.for_test(db_path=db_path), billing=mock_billing
    ) as runtime:
        tid = "thr-roaming-1"
        res_clarify = await runtime.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько стоит интернет в роуминге?",
            home_region="Свердловская область",
        )
        assert res_clarify.policy_decision == PolicyDecision.CLARIFY
        assert res_clarify.dialog_phase == DialogPhase.CLARIFYING
        assert res_clarify.pending_question == "clarify_roaming_country"

        # Follow-up short answer "Турция" fills roaming_country and returns rate + footnote
        res_turkey = await runtime.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Турция",
        )
        assert res_turkey.policy_decision == PolicyDecision.READ
        assert res_turkey.dialog_phase == DialogPhase.INFO_PROVIDED
        assert res_turkey.pending_question is None
        assert "390" in res_turkey.reply
        assert "продлевается автоматически" in res_turkey.reply.lower()

        # Single "Да" right after INFO_PROVIDED (pending_question is None) must not mutate
        res_yes = await runtime.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Да",
        )
        assert res_yes.pending_action is None
        assert res_yes.dialog_phase == DialogPhase.CLARIFYING
        assert mock_billing.send_otp_count == 0
        assert mock_billing.activation_count == 0


async def test_hybrid_retriever_synonyms_and_exact_ussd_code(tmp_path: Path) -> None:
    """Semantic search catches colloquial queries; BM25 ranks exact USSD code *104# top-1."""
    kb_path = Path(__file__).resolve().parents[1] / "data" / "kb_demo.json"
    chunks = load_kb_chunks(kb_path)
    retriever = HybridRetriever(
        chunks=chunks,
        embedder=StubEmbeddingAdapter(),
        cache_path=tmp_path / "kb_cache",
        provider_id="stub",
        model_id="stub-v1",
    )

    res_colloquial = await retriever.retrieve(
        "куда улетают деньги со счёта",
        RetrievalFilters(active_only=True),
        top_k=3,
    )
    assert res_colloquial
    assert res_colloquial[0].chunk_id == "kb_paid_subscriptions"
    assert res_colloquial[0].semantic_score >= 0.35

    res_ussd = await retriever.retrieve(
        "*104#",
        RetrievalFilters(active_only=True),
        top_k=3,
    )
    assert res_ussd
    assert res_ussd[0].chunk_id == "kb_ussd_packages"
    assert res_ussd[0].bm25_score >= 0.5


async def test_hybrid_retriever_npy_cache_invalidation_and_bm25_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify .npy reuse, cache invalidation on model change, and BM25 fallback on embed failure."""
    kb_path = Path(__file__).resolve().parents[1] / "data" / "kb_demo.json"
    chunks = load_kb_chunks(kb_path)
    cache_dir = tmp_path / "cache"

    class CountingEmbedder(StubEmbeddingAdapter):
        def __init__(self, *, fail_query: bool = False) -> None:
            self.embed_texts_calls = 0
            self.fail_query = fail_query

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.embed_texts_calls += 1
            return await super().embed_texts(texts)

        async def embed_query(self, query: str) -> list[float]:
            if self.fail_query:
                raise TimeoutError("Embedding endpoint timed out")
            return await super().embed_query(query)

    # 1. Cold start computes and writes .npy + .meta.json
    emb1 = CountingEmbedder()
    r1 = HybridRetriever(
        chunks=chunks,
        embedder=emb1,
        cache_path=cache_dir,
        provider_id="stub",
        model_id="model-a",
    )
    await r1.warmup()
    assert emb1.embed_texts_calls == 1
    assert (cache_dir / "kb_embeddings.npy").exists()
    assert (cache_dir / "kb_embeddings.meta.json").exists()

    # 2. Warm restart with same provider_id & model_id loads .npy without calling embed_texts
    emb2 = CountingEmbedder()
    r2 = HybridRetriever(
        chunks=chunks,
        embedder=emb2,
        cache_path=cache_dir,
        provider_id="stub",
        model_id="model-a",
    )
    await r2.warmup()
    assert emb2.embed_texts_calls == 0

    # 3. Changing model_id invalidates cache and recomputes embeddings
    emb3 = CountingEmbedder()
    r3 = HybridRetriever(
        chunks=chunks,
        embedder=emb3,
        cache_path=cache_dir,
        provider_id="stub",
        model_id="model-b",
    )
    await r3.warmup()
    assert emb3.embed_texts_calls == 1

    # 4. embed_query failure logs warning and falls back cleanly to BM25
    emb_fail = CountingEmbedder(fail_query=True)
    r_fail = HybridRetriever(
        chunks=chunks,
        embedder=emb_fail,
        cache_path=cache_dir,
        provider_id="stub",
        model_id="model-b",
    )
    with caplog.at_level(logging.WARNING):
        res_fallback = await r_fail.retrieve("*104#", RetrievalFilters(active_only=True))
    assert res_fallback
    assert res_fallback[0].chunk_id == "kb_ussd_packages"
    assert res_fallback[0].semantic_score == 0.0
    assert any("falling back to BM25" in rec.message for rec in caplog.records)


async def test_metadata_filter_excludes_archive_and_unknown_tariff_hits_no_grounded(
    tmp_path: Path,
) -> None:
    """Archived chunks & wrong regions are excluded; fictitious tariff triggers NO_GROUNDED_DATA."""
    kb_path = Path(__file__).resolve().parents[1] / "data" / "kb_demo.json"
    chunks = load_kb_chunks(kb_path)
    retriever = HybridRetriever(
        chunks=chunks,
        embedder=StubEmbeddingAdapter(),
        cache_path=tmp_path / "kb_cache",
        provider_id="stub",
        model_id="stub-v1",
    )

    active_res = await retriever.retrieve(
        "архивный тариф 2023 wap.motiv",
        RetrievalFilters(region="Свердловская область", active_only=True),
        top_k=5,
    )
    assert all(c.chunk_id != "kb_archive_2023" for c in active_res)
    assert all(c.metadata.region in (None, "Свердловская область") for c in active_res)

    unknown_db = tmp_path / "stage2_unknown.db"
    async with open_runtime(
        unknown_db, settings=Settings.for_test(db_path=unknown_db)
    ) as runtime:
        res_fictitious = await runtime.chat_service.invoke_turn(
            thread_id="thr-kosmos",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Сколько стоит тариф Космос-999?",
        )
        assert res_fictitious.policy_decision == PolicyDecision.CLARIFY
        assert res_fictitious.pending_question == "confirm_handoff"
        assert res_fictitious.grounding_result is not None
        assert res_fictitious.grounding_result.status == GroundingStatus.NO_GROUNDED_DATA
        assert "не найдено" in res_fictitious.reply.lower()

        # Accepting handoff offer registers real ticket
        res_escalate = await runtime.chat_service.invoke_turn(
            thread_id="thr-kosmos",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        assert res_escalate.policy_decision == PolicyDecision.HANDOFF
        assert res_escalate.dialog_phase == DialogPhase.HANDOFF_DONE
        assert res_escalate.ticket_id == "MOTIV-00001"


async def test_stage1_regression_and_retrieved_docs_reset_between_turns(tmp_path: Path) -> None:
    """Ensure retrieved_docs clears between turns, m117/m007 work, and timeout restarts safely."""
    db_path = tmp_path / "stage2_reg.db"
    mock_billing = MockBillingAdapter(simulate_lost_response=True, default_otp="4829")
    mock_tickets = MockTicketAdapter()

    cfg = Settings.for_test(db_path=db_path)
    async with open_runtime(
        db_path, settings=cfg, billing=mock_billing, tickets=mock_tickets
    ) as runtime:
        tid = "thr-reg-1"
        # Turn 1: KB query populates retrieved_docs
        res_kb = await runtime.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Как настроить APN 4G?",
        )
        assert len(res_kb.retrieved_docs) > 0
        assert res_kb.retrieved_docs[0].chunk_id == "kb_apn_lte"

        # Turn 2: Balance query clears retrieved_docs
        res_bal = await runtime.chat_service.invoke_turn(
            thread_id=tid,
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Какой у меня баланс?",
        )
        assert res_bal.retrieved_docs == []
        assert "500.00" in res_bal.reply

        # m117 vs m007
        res_m117 = await runtime.chat_service.invoke_turn(
            thread_id="thr-reg-m117",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Почему сегодня было списание 308 руб? Проверьте пож",
        )
        assert res_m117.policy_decision == PolicyDecision.READ
        assert "308.00" in res_m117.reply

        res_m007 = await runtime.chat_service.invoke_turn(
            thread_id="thr-reg-m007",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Списали дважды, верните деньги пожалуйста",
        )
        assert res_m007.policy_decision == PolicyDecision.HANDOFF
        assert res_m007.ticket_id == "MOTIV-00001"

        # Timeout flow part 1
        await runtime.chat_service.invoke_turn(
            thread_id="thr-reg-timeout",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="Подключи пакет интернета 10 ГБ",
        )
        await runtime.chat_service.invoke_turn(
            thread_id="thr-reg-timeout",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            text="да",
        )
        res_to = await runtime.chat_service.invoke_turn(
            thread_id="thr-reg-timeout",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code="4829",
        )
        assert res_to.action_status == ActionStatus.EXECUTING

    # Restart open_runtime and reconcile
    async with open_runtime(
        db_path, settings=cfg, billing=mock_billing, tickets=mock_tickets
    ) as restarted:
        res_ok = await restarted.chat_service.invoke_turn(
            thread_id="thr-reg-timeout",
            authenticated_msisdn=DEFAULT_SUBSCRIBER_MSISDN,
            otp_code="4829",
        )
        assert res_ok.action_status == ActionStatus.COMPLETED
        assert mock_billing.activation_count == 1
        assert mock_billing.charge_count == 1


async def test_llm_router_adapter_json_fallback_and_short_reply_guard() -> None:
    """LlmRouterAdapter handles parse failure -> JSON fallback -> safe UNKNOWN on total error."""
    settings = Settings(
        llm_base_url="https://api.example.test/v1",
        llm_api_key="sk-test",
        router_mode="llm",
        embedding_provider="disabled",
    )

    class FakeCompletions:
        def __init__(self, *, parse_exc: Exception | None, raw_json: str | None) -> None:
            self._parse_exc = parse_exc
            self._raw_json = raw_json

        async def parse(self, **kwargs: Any) -> Any:
            del kwargs
            if self._parse_exc is not None:
                raise self._parse_exc
            raise RuntimeError("unused")

        async def create(self, **kwargs: Any) -> Any:
            del kwargs
            if self._raw_json is None:
                raise TimeoutError("LLM timeout")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=self._raw_json))]
            )

    class FakeClient:
        def __init__(self, completions: FakeCompletions) -> None:
            self.beta = SimpleNamespace(chat=SimpleNamespace(completions=completions))
            self.chat = SimpleNamespace(completions=completions)

    # 1. JSON fallback works when beta.parse fails, and standalone "да" -> UNKNOWN
    raw_payload = (
        '{"intent":"option","requested_operation":"ACTIVATE_OPTION",'
        '"slots":{"short_reply_intent":"AFFIRM"},"confidence":0.9,"missing_slots":[]}'
    )
    adapter = LlmRouterAdapter(
        settings,
        client=FakeClient(FakeCompletions(parse_exc=RuntimeError("no beta"), raw_json=raw_payload)),  # type: ignore[arg-type]
    )
    out = await adapter.route(
        message="Да",
        dialog_phase=DialogPhase.INFO_PROVIDED,
        pending_question=None,
        known_slots={},
        recent_messages=[],
    )
    assert out.requested_operation == OperationType.UNKNOWN
    assert out.slots.short_reply_intent == "AFFIRM"

    # 2. Both endpoints fail -> returns safe UNKNOWN with confidence=0.0 without raising
    broken = LlmRouterAdapter(
        settings,
        client=FakeClient(FakeCompletions(parse_exc=TimeoutError("fail"), raw_json=None)),  # type: ignore[arg-type]
    )
    out_broken = await broken.route(
        message="Сколько стоит тариф Свой?",
        dialog_phase=DialogPhase.IDLE,
        pending_question=None,
        known_slots={},
        recent_messages=[],
    )
    assert out_broken.requested_operation == OperationType.UNKNOWN
    assert out_broken.confidence == 0.0


@pytest.mark.live_llm
@pytest.mark.skipif(
    not (os.getenv("MOTIV_LLM_API_KEY") and os.getenv("MOTIV_LLM_BASE_URL")),
    reason="Set MOTIV_LLM_API_KEY and MOTIV_LLM_BASE_URL to run live_llm tests.",
)
async def test_live_llm_router_smoke() -> None:
    """Optional live LLM smoke test verifying real Structured Outputs routing."""
    settings = Settings(
        llm_base_url=os.environ["MOTIV_LLM_BASE_URL"],
        llm_api_key=os.environ["MOTIV_LLM_API_KEY"],
        llm_model=os.getenv("MOTIV_LLM_MODEL", "deepseek/deepseek-v3.2"),
        router_mode="llm",
        embedding_provider="disabled",
    )
    adapter = LlmRouterAdapter(settings)
    out = await adapter.route(
        message="Сколько стоит интернет в Турции?",
        dialog_phase=DialogPhase.IDLE,
        pending_question=None,
        known_slots={"home_region": "Свердловская область"},
        recent_messages=[],
    )
    assert out.requested_operation == OperationType.CHECK_ROAMING_PRICE
    assert out.slots.roaming_country is not None
