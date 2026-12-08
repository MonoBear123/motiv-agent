"""CLI entrypoints for offline catalog seeding and Qdrant KB synchronization."""

from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

from pydantic import ValidationError
from qdrant_client import QdrantClient

from motiv_agent.adapters.embeddings import create_embedding_adapter
from motiv_agent.adapters.hybrid_retriever import load_kb_chunks
from motiv_agent.config import Settings
from motiv_agent.domain.schemas import RebuildReport, SyncReport
from motiv_agent.repositories.catalog_repo import SqliteCatalogRepository, seed_demo_catalog
from motiv_agent.repositories.kb_sync_repo import SqliteKbSyncRepository
from motiv_agent.services.kb_ingest_service import ingest_kb_to_json
from motiv_agent.services.kb_sync_service import KbSyncService


async def run_seed_demo(db_path: str | Path) -> None:
    """Seed demo tariffs, options, and roaming rates idempotently without overwriting edits."""
    repo = SqliteCatalogRepository(db_path)
    await repo.connect()
    try:
        await seed_demo_catalog(repo)
    finally:
        await repo.close()


def _resolve_sync_settings() -> Settings:
    try:
        return Settings()
    except ValidationError:
        if os.environ.get("MOTIV_LLM_API_KEY") or os.environ.get("MOTIV_LLM_BASE_URL"):
            raise
        raw_mode = os.environ.get("MOTIV_APP_MODE", "demo")
        app_mode = cast(Literal["prod", "demo", "test"], raw_mode)
        raw_emb = os.environ.get(
            "MOTIV_EMBEDDING_PROVIDER",
            "openai_compat" if os.environ.get("MOTIV_EMBEDDING_BASE_URL") else "disabled",
        )
        emb_provider = cast(
            Literal["openai_compat", "local", "stub", "disabled"],
            raw_emb,
        )
        return Settings(
            app_mode="demo" if app_mode == "prod" else app_mode,
            router_mode="stub",
            embedding_provider=emb_provider,
        )


def _open_qdrant_for_sync(settings: Settings) -> QdrantClient:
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


async def run_sync_kb(
    *,
    kb_path: str | Path = Path("data/kb_demo.json"),
    mode: Literal["incremental", "rebuild"] = "incremental",
    db_path: str | Path | None = None,
    qdrant_path: str | Path | None = None,
    qdrant_mode: Literal["embedded", "memory", "server"] | None = None,
    version_tag: str | None = None,
    settings: Settings | None = None,
) -> SyncReport | RebuildReport:
    """Run incremental SHA-256 sync or Blue-Green rebuild against Qdrant + SQLite."""
    resolved = settings if settings is not None else _resolve_sync_settings()
    updates: dict[str, object] = {}
    if db_path is not None:
        updates["db_path"] = Path(db_path)
    if qdrant_path is not None:
        updates["qdrant_path"] = str(qdrant_path)
    if qdrant_mode is not None:
        updates["qdrant_mode"] = qdrant_mode
    if updates:
        resolved = resolved.model_copy(update=updates)

    chunks = load_kb_chunks(Path(kb_path))
    repo = SqliteKbSyncRepository(resolved.db_path)
    await repo.connect()
    client = _open_qdrant_for_sync(resolved)
    embedder = create_embedding_adapter(resolved)

    try:
        service = KbSyncService(
            client=client,
            repo=repo,
            embedder=embedder,
            collection_base_name=resolved.qdrant_collection,
            alias_name=resolved.qdrant_alias,
            provider_id=resolved.embedding_provider,
            model_id=resolved.embedding_model,
            is_server=(resolved.qdrant_mode == "server"),
        )
        if mode == "rebuild":
            return await service.rebuild_blue_green(chunks, version_tag=version_tag)
        return await service.sync_incremental(chunks)
    finally:
        client.close()
        await repo.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting `seed-demo` and `sync-kb`."""
    parser = argparse.ArgumentParser(prog="motiv-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    seed_parser = subparsers.add_parser(
        "seed-demo",
        help="Insert demo catalog records with INSERT OR IGNORE without overwriting edits.",
    )
    seed_parser.add_argument(
        "--db-path",
        default=os.environ.get("MOTIV_DB_PATH", "data/motiv_agent.db"),
        help="Path to SQLite database file (default: MOTIV_DB_PATH or data/motiv_agent.db).",
    )

    sync_parser = subparsers.add_parser(
        "sync-kb",
        help="Synchronize knowledge base chunks to Qdrant (incremental or blue-green rebuild).",
    )
    sync_parser.add_argument(
        "--path",
        default="data/kb_demo.json",
        help="Path to KB JSON file (default: data/kb_demo.json).",
    )
    sync_parser.add_argument(
        "--mode",
        choices=["incremental", "rebuild"],
        default="incremental",
        help="Sync strategy: incremental SHA-256 diff or blue-green alias rebuild.",
    )
    sync_parser.add_argument(
        "--db-path",
        default=None,
        help="Optional override for SQLite db_path.",
    )
    sync_parser.add_argument(
        "--qdrant-path",
        default=None,
        help="Optional override for embedded Qdrant storage directory.",
    )
    sync_parser.add_argument(
        "--qdrant-mode",
        choices=["embedded", "memory", "server"],
        default=None,
        help="Optional override for Qdrant client mode.",
    )
    sync_parser.add_argument(
        "--version-tag",
        default=None,
        help="Optional version suffix for blue-green rebuild collection.",
    )

    ingest_parser = subparsers.add_parser(
        "ingest-kb",
        help="Convert JSON/PDF/DOCX/TXT/MD/CSV document into KB JSON chunks (optionally sync).",
    )
    ingest_parser.add_argument(
        "--input",
        required=True,
        help="Source document path (.json, .pdf, .docx, .txt, .md, .csv).",
    )
    ingest_parser.add_argument(
        "--output",
        required=True,
        help="Output JSON path for generated RetrievedChunk list.",
    )
    ingest_parser.add_argument(
        "--category",
        default="faq",
        help="Default KB category for ingested chunks (default: faq).",
    )
    ingest_parser.add_argument(
        "--effective-from",
        default=None,
        help="Default effective_from date YYYY-MM-DD (default: today).",
    )
    ingest_parser.add_argument(
        "--sync",
        action="store_true",
        help="Run incremental Qdrant sync immediately after generating output JSON.",
    )
    ingest_parser.add_argument(
        "--db-path",
        default=None,
        help="Optional override for SQLite db_path when --sync is set.",
    )
    ingest_parser.add_argument(
        "--qdrant-path",
        default=None,
        help="Optional override for embedded Qdrant storage directory when --sync is set.",
    )
    ingest_parser.add_argument(
        "--qdrant-mode",
        choices=["embedded", "memory", "server"],
        default=None,
        help="Optional override for Qdrant client mode when --sync is set.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "seed-demo":
        asyncio.run(run_seed_demo(Path(args.db_path)))
        print(f"Seeded demo catalog (insert-or-ignore) in {args.db_path}")
        return 0
    if args.command == "sync-kb":
        report = asyncio.run(
            run_sync_kb(
                kb_path=Path(args.path),
                mode=args.mode,
                db_path=args.db_path,
                qdrant_path=args.qdrant_path,
                qdrant_mode=args.qdrant_mode,
                version_tag=args.version_tag,
            )
        )
        print(f"KB sync ({args.mode}) complete: {report.model_dump_json()}")
        return 0
    if args.command == "ingest-kb":
        out_path = Path(args.output)
        chunks = ingest_kb_to_json(
            input_path=Path(args.input),
            output_path=out_path,
            category=str(args.category),
            effective_from=args.effective_from,
        )
        print(f"Ingested {len(chunks)} chunks to {out_path}")
        if args.sync:
            report = asyncio.run(
                run_sync_kb(
                    kb_path=out_path,
                    mode="incremental",
                    db_path=args.db_path,
                    qdrant_path=args.qdrant_path,
                    qdrant_mode=args.qdrant_mode,
                )
            )
            print(f"KB sync (incremental) complete: {report.model_dump_json()}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
