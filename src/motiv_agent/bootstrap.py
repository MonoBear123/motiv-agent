"""Bottom-up composition root (`AppDeps`, `AppRuntime`, `open_runtime`)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from qdrant_client import QdrantClient

from motiv_agent.adapters.document_extractor import create_document_extractor_adapter
from motiv_agent.adapters.embeddings import create_embedding_adapter
from motiv_agent.adapters.hybrid_retriever import HybridRetriever, load_kb_chunks
from motiv_agent.adapters.llm_router import LlmRouterAdapter, StubRouterAdapter
from motiv_agent.adapters.mock_api import MockBillingAdapter, MockTicketAdapter
from motiv_agent.adapters.qdrant_retriever import QdrantRetriever
from motiv_agent.adapters.response_generator import (
    LlmResponseGeneratorAdapter,
    TemplateResponseGeneratorAdapter,
)
from motiv_agent.config import Settings
from motiv_agent.graph import build_graph
from motiv_agent.policy import PolicyEngine
from motiv_agent.ports import (
    BillingPort,
    CatalogPort,
    DocumentExtractorPort,
    EmbeddingPort,
    KbSyncRepositoryPort,
    ReceiptParserPort,
    ResponseGeneratorPort,
    RetrieverPort,
    RouterPort,
    TicketPort,
)
from motiv_agent.repositories.action_repo import SqliteActionRepository
from motiv_agent.repositories.audit_repo import SqliteAuditLogRepository
from motiv_agent.repositories.catalog_repo import SqliteCatalogRepository, seed_demo_catalog
from motiv_agent.repositories.checkpointer_reader import SqliteCheckpointerReader
from motiv_agent.repositories.handoff_repo import SqliteHandoffRepository
from motiv_agent.repositories.kb_store_repo import SqliteKbStoreRepository
from motiv_agent.repositories.kb_sync_repo import SqliteKbSyncRepository
from motiv_agent.services.action_service import ActionService
from motiv_agent.services.admin_service import AdminService
from motiv_agent.services.chat_service import ChatService
from motiv_agent.services.diagnostics_service import DiagnosticsService
from motiv_agent.services.handoff_service import HandoffService
from motiv_agent.services.kb_sync_service import KbSyncService
from motiv_agent.services.knowledge_service import KnowledgeService
from motiv_agent.services.receipt_service import ReceiptService

ALLOWED_CHECKPOINT_MODULES: list[tuple[str, str]] = [
    ("motiv_agent.domain.schemas", "DialogPhase"),
    ("motiv_agent.domain.schemas", "ActionStatus"),
    ("motiv_agent.domain.schemas", "PolicyDecision"),
    ("motiv_agent.domain.schemas", "OperationType"),
    ("motiv_agent.domain.schemas", "OperationStatusEnum"),
    ("motiv_agent.domain.schemas", "GroundingStatus"),
    ("motiv_agent.domain.schemas", "PaymentMatchStatus"),
    ("motiv_agent.domain.schemas", "AttachmentKind"),
    ("motiv_agent.domain.schemas", "DialogMessage"),
    ("motiv_agent.domain.schemas", "GeoContext"),
    ("motiv_agent.domain.schemas", "DiagnosticSlots"),
    ("motiv_agent.domain.schemas", "ExtractedSlots"),
    ("motiv_agent.domain.schemas", "RouterOutput"),
    ("motiv_agent.domain.schemas", "CatalogRecord"),
    ("motiv_agent.domain.schemas", "ChunkMetadata"),
    ("motiv_agent.domain.schemas", "RetrievedChunk"),
    ("motiv_agent.domain.schemas", "RetrievalFilters"),
    ("motiv_agent.domain.schemas", "GroundingResult"),
    ("motiv_agent.domain.schemas", "AttachmentMetadata"),
    ("motiv_agent.domain.schemas", "ReceiptData"),
    ("motiv_agent.domain.schemas", "ExtractedAttachment"),
    ("motiv_agent.domain.schemas", "PaymentReconciliationResult"),
    ("motiv_agent.domain.schemas", "ReceiptOutcome"),
    ("motiv_agent.domain.schemas", "PendingAction"),
    ("motiv_agent.domain.schemas", "HandoffPayload"),
    ("motiv_agent.domain.schemas", "PackageRemainders"),
    ("motiv_agent.domain.schemas", "ActiveSubscription"),
    ("motiv_agent.domain.schemas", "NetworkIncident"),
    ("motiv_agent.domain.schemas", "DocChunk"),
    ("motiv_agent.domain.schemas", "NLUOutput"),
    ("motiv_agent.domain.schemas", "PolicyEvaluation"),
    ("motiv_agent.domain.schemas", "AgentState"),
]


class SanitizingSqliteSaver(AsyncSqliteSaver):
    """AsyncSqliteSaver that strips transient secret keys (otp_code) before DB persistence."""

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        raw_cfg = dict(config.get("configurable", {}))
        raw_cfg.pop("otp_code", None)
        raw_cfg.pop("__otp_code", None)
        sanitized_config: RunnableConfig = {**config, "configurable": raw_cfg}

        raw_meta: dict[str, Any] = dict(metadata)
        raw_meta.pop("otp_code", None)
        raw_meta.pop("__otp_code", None)

        return await super().aput(
            sanitized_config,
            checkpoint,
            raw_meta,  # type: ignore[arg-type]
            new_versions,
        )


def _resolve_kb_path(candidate: Path) -> Path:
    if candidate.exists():
        return candidate
    repo_relative = Path(__file__).resolve().parents[2] / "data" / "kb_demo.json"
    if repo_relative.exists():
        return repo_relative
    return candidate


@dataclass(frozen=True)
class AppDeps:
    """Explicit dependency container injected into LangGraph nodes via closures."""

    policy: PolicyEngine
    router: RouterPort
    billing: BillingPort
    action_service: ActionService
    handoff_service: HandoffService
    diagnostics_service: DiagnosticsService
    knowledge: KnowledgeService
    response_generator: ResponseGeneratorPort
    receipt_service: ReceiptService
    retriever: RetrieverPort
    admin: AdminService


def _create_qdrant_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_mode == "memory":
        return QdrantClient(":memory:")
    if settings.qdrant_mode == "embedded":
        Path(settings.qdrant_path).mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=settings.qdrant_path)
    if settings.qdrant_mode == "server":
        if not settings.qdrant_url or not settings.qdrant_url.strip():
            raise ValueError("qdrant_url is required when qdrant_mode='server'.")
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    raise ValueError(f"Unsupported qdrant_mode: {settings.qdrant_mode!r}")


@dataclass(frozen=True)
class AppRuntime:
    """Live runtime bundle held in FastAPI app.state or test context."""

    deps: AppDeps
    graph: CompiledStateGraph[Any, Any, Any, Any]
    chat_service: ChatService
    admin_service: AdminService
    settings: Settings
    kb_sync_repo: KbSyncRepositoryPort


@asynccontextmanager
async def open_runtime(
    db_path: str | Path | None = None,
    *,
    settings: Settings | None = None,
    billing: BillingPort | None = None,
    tickets: TicketPort | None = None,
    router: RouterPort | None = None,
    catalog: CatalogPort | None = None,
    embedder: EmbeddingPort | None = None,
    retriever: RetrieverPort | None = None,
    receipt_parser: ReceiptParserPort | DocumentExtractorPort | None = None,
    response_generator: ResponseGeneratorPort | None = None,
    policy_engine: PolicyEngine | None = None,
    offer_ttl_seconds: int | None = None,
    kb_path: str | Path | None = None,
    kb_cache_dir: str | Path | None = None,
) -> AsyncIterator[AppRuntime]:
    """Assemble dependencies bottom-up and manage SQLite and embedding cache lifecycles."""
    resolved_settings = settings if settings is not None else Settings()
    if resolved_settings.admin_panel_enabled and not (
        resolved_settings.admin_api_token and resolved_settings.admin_api_token.strip()
    ):
        raise RuntimeError("admin_api_token must be configured when admin_panel_enabled=True.")

    db_str = str(db_path) if db_path is not None else str(resolved_settings.db_path)
    if db_str != ":memory:":
        Path(db_str).parent.mkdir(parents=True, exist_ok=True)

    resolved_ttl = (
        offer_ttl_seconds
        if offer_ttl_seconds is not None
        else resolved_settings.offer_ttl_seconds
    )
    resolved_kb_path = _resolve_kb_path(
        Path(kb_path) if kb_path is not None else resolved_settings.kb_path
    )
    resolved_cache_dir = (
        Path(kb_cache_dir) if kb_cache_dir is not None else resolved_settings.kb_cache_dir
    )

    checkpoint_conn = await aiosqlite.connect(db_str)
    await checkpoint_conn.execute("PRAGMA busy_timeout = 5000;")
    if db_str != ":memory:":
        await checkpoint_conn.execute("PRAGMA journal_mode = WAL;")
    action_repo = SqliteActionRepository(db_str)
    kb_sync_repo = SqliteKbSyncRepository(db_str)
    audit_repo = SqliteAuditLogRepository(db_str)
    kb_store_repo = SqliteKbStoreRepository(db_str)
    handoff_repo = SqliteHandoffRepository(db_str)
    owned_catalog_repo = SqliteCatalogRepository(db_str) if catalog is None else None
    qdrant_client: QdrantClient | None = None

    try:
        serde = JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MODULES)
        checkpointer = SanitizingSqliteSaver(checkpoint_conn, serde=serde)
        await checkpointer.setup()
        await action_repo.connect()
        await kb_sync_repo.connect()
        await audit_repo.connect()
        await kb_store_repo.connect()
        await handoff_repo.connect()

        active_catalog: CatalogPort
        if owned_catalog_repo is not None:
            await owned_catalog_repo.connect()
            if resolved_settings.seed_demo_catalog:
                await seed_demo_catalog(owned_catalog_repo)
            active_catalog = owned_catalog_repo
        else:
            assert catalog is not None
            active_catalog = catalog

        # 1. Adapters (operator API, router, embeddings, RetrieverPort, receipt parser)
        billing_adapter = billing or MockBillingAdapter()
        if isinstance(billing_adapter, MockBillingAdapter):
            billing_adapter.attach_catalog(active_catalog)
        ticket_adapter = tickets or MockTicketAdapter()

        router_adapter: RouterPort
        if router is not None:
            router_adapter = router
        elif resolved_settings.router_mode == "llm":
            router_adapter = LlmRouterAdapter(resolved_settings)
        else:
            if resolved_settings.app_mode == "prod":
                raise ValueError("StubRouterAdapter is forbidden when app_mode='prod'.")
            router_adapter = StubRouterAdapter()

        raw_chunks = load_kb_chunks(resolved_kb_path) if resolved_kb_path.exists() else []
        await kb_store_repo.seed_if_empty(raw_chunks)
        stored_chunks = [c.to_retrieved_chunk() for c in await kb_store_repo.list_chunks()]
        chunks = stored_chunks if stored_chunks else raw_chunks

        resolved_embedder: EmbeddingPort | None = embedder
        retriever_adapter: RetrieverPort
        if retriever is not None:
            retriever_adapter = retriever
            if resolved_embedder is None:
                resolved_embedder = getattr(retriever, "_embedder", None)
        else:
            resolved_embedder = (
                embedder if embedder is not None else create_embedding_adapter(resolved_settings)
            )
            if resolved_settings.retriever_backend == "qdrant":
                qdrant_client = await asyncio.to_thread(_create_qdrant_client, resolved_settings)
                qdrant_retriever = QdrantRetriever(
                    client=qdrant_client,
                    collection_name=resolved_settings.qdrant_collection,
                    alias_name=resolved_settings.qdrant_alias,
                    chunks=chunks,
                    embedder=resolved_embedder,
                    provider_id=resolved_settings.embedding_provider,
                    model_id=resolved_settings.embedding_model,
                    is_server=(resolved_settings.qdrant_mode == "server"),
                )
                await qdrant_retriever.warmup()
                retriever_adapter = qdrant_retriever
            else:
                hybrid = HybridRetriever(
                    chunks=chunks,
                    embedder=resolved_embedder,
                    cache_path=resolved_cache_dir,
                    provider_id=resolved_settings.embedding_provider,
                    model_id=resolved_settings.embedding_model,
                )
                await hybrid.warmup()
                retriever_adapter = hybrid

        parser_adapter: ReceiptParserPort | DocumentExtractorPort = (
            receipt_parser or create_document_extractor_adapter(resolved_settings)
        )
        generator_adapter: ResponseGeneratorPort
        if response_generator is not None:
            generator_adapter = response_generator
        elif resolved_settings.router_mode == "llm" and resolved_settings.app_mode != "test":
            generator_adapter = LlmResponseGeneratorAdapter(resolved_settings)
        else:
            generator_adapter = TemplateResponseGeneratorAdapter()

        # 2. Domain
        policy = policy_engine or PolicyEngine()

        # 3. Services
        action_service = ActionService(
            repo=action_repo,
            billing=billing_adapter,
            catalog=active_catalog,
            offer_ttl_seconds=resolved_ttl,
        )
        handoff_service = HandoffService(tickets=ticket_adapter, repo=action_repo)
        diagnostics_service = DiagnosticsService(
            billing=billing_adapter,
            handoff_service=handoff_service,
        )
        knowledge_service = KnowledgeService(catalog=active_catalog, retriever=retriever_adapter)
        receipt_service = ReceiptService(parser=parser_adapter, billing=billing_adapter)

        sync_qdrant_client = qdrant_client or getattr(retriever_adapter, "_client", None)
        kb_sync_service: KbSyncService | None = None
        if isinstance(sync_qdrant_client, QdrantClient):
            kb_sync_service = KbSyncService(
                client=sync_qdrant_client,
                repo=kb_sync_repo,
                embedder=resolved_embedder,
                collection_base_name=getattr(
                    retriever_adapter,
                    "_base_collection_name",
                    resolved_settings.qdrant_collection,
                ),
                alias_name=(
                    getattr(retriever_adapter, "_alias_name", None)
                    or resolved_settings.qdrant_alias
                ),
                provider_id=resolved_settings.embedding_provider,
                model_id=resolved_settings.embedding_model,
                is_server=(resolved_settings.qdrant_mode == "server"),
            )

        checkpointer_reader = SqliteCheckpointerReader(
            conn=checkpoint_conn,
            checkpointer=checkpointer,
        )
        admin_service = AdminService(
            catalog=active_catalog,
            kb_sync=kb_sync_service,
            kb_store=kb_store_repo,
            retriever=retriever_adapter,
            handoffs=handoff_repo,
            actions=action_repo,
            thread_owners=action_repo,
            checkpointer_reader=checkpointer_reader,
            audit_log=audit_repo,
            settings=resolved_settings,
        )

        # 4. Dependency container
        deps = AppDeps(
            policy=policy,
            router=router_adapter,
            billing=billing_adapter,
            action_service=action_service,
            handoff_service=handoff_service,
            diagnostics_service=diagnostics_service,
            knowledge=knowledge_service,
            response_generator=generator_adapter,
            receipt_service=receipt_service,
            retriever=retriever_adapter,
            admin=admin_service,
        )

        # 5. Graph + 6. ChatService facade
        graph = build_graph(deps, checkpointer)
        checkpointer_reader.attach_graph(graph)
        chat_service = ChatService(
            graph=graph,
            receipt_service=receipt_service,
            action_repo=action_repo,
        )
        yield AppRuntime(
            deps=deps,
            graph=graph,
            chat_service=chat_service,
            admin_service=admin_service,
            settings=resolved_settings,
            kb_sync_repo=kb_sync_repo,
        )
    finally:
        if qdrant_client is not None:
            await asyncio.to_thread(qdrant_client.close)
        if owned_catalog_repo is not None:
            await owned_catalog_repo.close()
        await handoff_repo.close()
        await kb_store_repo.close()
        await audit_repo.close()
        await kb_sync_repo.close()
        await action_repo.close()
        await checkpoint_conn.close()
