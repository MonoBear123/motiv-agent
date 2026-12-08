"""Application configuration with strictly separated blocks and prod/demo/test modes."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Independent configuration blocks for runtime mode, LLM router, embeddings, and vision."""

    model_config = SettingsConfigDict(
        env_prefix="MOTIV_",
        env_file=".env",
        extra="ignore",
    )

    # 0. Runtime mode and catalog seeding controls
    app_mode: Literal["prod", "demo", "test"] = "prod"
    seed_demo_catalog: bool = False

    # 1. LLM agent router block (e.g. DeepSeek)
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "deepseek/deepseek-v3.2"
    llm_timeout_sec: float = 15.0
    router_mode: Literal["llm", "stub"] = "llm"

    # 2. Independent embedding block (e.g. Sber ai-forever/FRIDA; never falls back to LLM block)
    embedding_provider: Literal["openai_compat", "local", "stub", "disabled"] = "openai_compat"
    embedding_model: str = "ai-forever/FRIDA"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_timeout_sec: float = 15.0
    embedding_device: str = "auto"

    # 3. Independent Vision / receipt parsing block
    vision_provider: Literal["openai_compat", "stub"] = "stub"
    vision_model: str = "openai/gpt-4.1-mini"
    vision_base_url: str | None = None
    vision_api_key: str | None = None
    vision_timeout_sec: float = 20.0

    # 4. Retriever backend & Qdrant storage block (independent from LLM / embeddings)
    retriever_backend: Literal["qdrant", "hybrid_npy"] = "qdrant"
    qdrant_mode: Literal["embedded", "memory", "server"] = "embedded"
    qdrant_path: str = "data/qdrant_db"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "motiv_kb"
    qdrant_alias: str = "motiv_kb_active"

    # 5. Runtime persistence and KB paths
    db_path: Path = Path("data/motiv_agent.db")
    kb_path: Path = Path("data/kb_demo.json")
    kb_cache_dir: Path = Path("data/kb_cache")
    offer_ttl_seconds: int = 300

    # 6. Admin panel, demo UI & REST API block
    admin_panel_enabled: bool = False
    admin_api_token: str | None = None
    admin_session_secret: str | None = None  # for signing HttpOnly cookie in UI
    demo_ui_enabled: bool = False

    @model_validator(mode="after")
    def _validate_independent_endpoints(self) -> Settings:
        if self.app_mode == "prod":
            if self.router_mode == "stub":
                raise ValueError(
                    "router_mode='stub' is forbidden when app_mode='prod'; "
                    "configure LLM credentials or set app_mode='demo'/'test'."
                )
            if self.embedding_provider == "stub":
                raise ValueError(
                    "embedding_provider='stub' is forbidden when app_mode='prod'; "
                    "use 'openai_compat', 'local', or 'disabled'."
                )

        if self.router_mode == "llm":
            if not self.llm_base_url.strip():
                raise ValueError("llm_base_url is required when router_mode='llm'.")
            if not self.llm_api_key.strip():
                raise ValueError("llm_api_key is required when router_mode='llm'.")

        if self.embedding_provider == "openai_compat" and not (
            self.embedding_base_url and self.embedding_base_url.strip()
        ):
            raise ValueError(
                "embedding_base_url is required when embedding_provider='openai_compat' "
                "(no fallback to llm_base_url)."
            )

        if self.vision_provider == "openai_compat" and not (
            self.vision_base_url and self.vision_base_url.strip()
        ):
            raise ValueError(
                "vision_base_url is required when vision_provider='openai_compat' "
                "(no fallback to llm_base_url)."
            )

        if (
            self.retriever_backend == "qdrant"
            and self.qdrant_mode == "server"
            and not (self.qdrant_url and self.qdrant_url.strip())
        ):
            raise ValueError(
                "qdrant_url is required when retriever_backend='qdrant' and qdrant_mode='server'."
            )
        return self

    @classmethod
    def for_test(
        cls,
        *,
        db_path: str | Path = "data/motiv_agent.db",
        kb_path: str | Path = "data/kb_demo.json",
        kb_cache_dir: str | Path | None = None,
        offer_ttl_seconds: int = 300,
        embedding_provider: Literal["stub", "disabled"] = "stub",
        seed_demo_catalog: bool = True,
        retriever_backend: Literal["qdrant", "hybrid_npy"] = "qdrant",
        qdrant_mode: Literal["embedded", "memory", "server"] = "memory",
        qdrant_path: str | Path | None = None,
        qdrant_collection: str = "motiv_kb",
        qdrant_alias: str = "motiv_kb_active",
        admin_panel_enabled: bool = False,
        admin_api_token: str | None = None,
        admin_session_secret: str | None = None,
        demo_ui_enabled: bool = False,
    ) -> Settings:
        """Build an explicit offline Settings instance for automated tests."""
        db_p = Path(db_path)
        resolved_cache = (
            Path(kb_cache_dir)
            if kb_cache_dir is not None
            else (db_p.parent / "kb_cache" if str(db_path) != ":memory:" else Path("data/kb_cache"))
        )
        resolved_qdrant_path = (
            str(qdrant_path)
            if qdrant_path is not None
            else str(db_p.parent / "qdrant_db" if str(db_path) != ":memory:" else "data/qdrant_db")
        )
        return cls(
            app_mode="test",
            seed_demo_catalog=seed_demo_catalog,
            router_mode="stub",
            embedding_provider=embedding_provider,
            vision_provider="stub",
            retriever_backend=retriever_backend,
            qdrant_mode=qdrant_mode,
            qdrant_path=resolved_qdrant_path,
            qdrant_collection=qdrant_collection,
            qdrant_alias=qdrant_alias,
            db_path=db_p,
            kb_path=Path(kb_path),
            kb_cache_dir=resolved_cache,
            offer_ttl_seconds=offer_ttl_seconds,
            admin_panel_enabled=admin_panel_enabled,
            admin_api_token=admin_api_token,
            admin_session_secret=admin_session_secret,
            demo_ui_enabled=demo_ui_enabled,
        )
