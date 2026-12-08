# Motiv AI Support Agent (`ENIGMA HACK`)

Прототип AI-агента клиентской поддержки мобильного оператора «Мотив», разработанный на хакатоне **ENIGMA HACK** (06–07.12.2026).

Система построена по гексагональной архитектуре (**Ports & Adapters**) с детерминированной матрицей бизнес-правил, графом состояний **LangGraph**, гибридным RAG-поиском в **Qdrant**, проверкой фактической опоры (grounding) и входными/выходными **guardrails**.

> Квалификационное задание хакатона по классификации обращений и шагов оператора вынесено в отдельный репозиторий: [`MonoBear123/enigma-motiv-intents`](https://github.com/MonoBear123/enigma-motiv-intents).

---

## Ключевые особенности

- **Графовая оркестрация (`LangGraph` + `SanitizingSqliteSaver`)** — управляемые переходы между чтением знаний и биллинга (`READ`), пошаговой диагностикой связи (`DIAGNOSE`), подтверждаемыми транзакционными действиями (`CONFIRM_AND_ACT`), эскалацией оператору (`HANDOFF`) и уточнением слотов (`CLARIFY`).
- **Входные и выходные Guardrails**:
  - `input_guardrail` — отсекает попытки `prompt injection` до вызова LLM-роутера;
  - `output_guardrail` + `SanitizingSqliteSaver` — маскирует `otp_code` в ответах (`***`) и очищает чувствительные поля перед сохранением чекпоинтов графа в SQLite;
  - `ThreadOwnershipError` + `PolicyEngine._check_auth_boundary` — привязывает диалог к заголовку `X-Authenticated-MSISDN` и блокирует запросы по чужим номерам.
- **Двухконтурный Grounding (`KnowledgeService`)**:
  - точные параметры тарифов, роуминга и USSD-команды извлекаются из структурированного SQLite-каталога без fallback на общие FAQ при отсутствии активной записи;
  - инструкции и статьи БЗ ищутся через `QdrantRetriever` (**Dense + Sparse + `Fusion.RRF` + Parent-Document**) с фильтрацией по региону и датам действия (`effective_from`, `valid_until`), инкрементальным SHA-256 синком и Blue-Green переключением алиасов (`KbSyncService`).
- **Транзакционность и сверка чеков**:
  - `ActionService`: конечный автомат (`PROPOSED -> AWAITING_SMS -> EXECUTING -> COMPLETED`) с TTL, блокировкой цены (`Price Lock`) и проверкой идемпотентности;
  - `ReceiptService`: разбор чеков оплаты (Vision LLM) вне состояния графа и сверка с платежами биллинга.
- **FastAPI + Demo UI + Admin Panel**:
  - REST API (`/health`, `POST /api/v1/chat`, `GET /api/v1/threads/{thread_id}`),
  - интерактивный демо-чат (`/demo`, `MOTIV_DEMO_UI_ENABLED=true`),
  - HTMX-админка (`/admin`, `MOTIV_ADMIN_PANEL_ENABLED=true`) для управления каталогом, чанками БЗ, алиасами Qdrant, тикетами и аудитом.

## Архитектура

```text
API / Demo UI / Admin UI (FastAPI)
   └─► Services + LangGraph StateGraph (graph.py)
          ├─► Pure Domain & Policy (domain/, policy.py — без инфраструктурных импортов)
          └─► Ports / Protocols (ports.py)
                 ▲  DI в bootstrap.py
          Adapters (Qdrant, LLM Router, Embeddings, Vision, Billing) & SQLite Repositories (WAL)
```

Подробная техническая документация со схемами Mermaid и описанием всех слоёв находится в [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Стек

`Python 3.11+` · `LangGraph` · `OpenAI SDK` · `Qdrant` · `rank-bm25` · `FastAPI` · `Pydantic v2` · `SQLite (aiosqlite, WAL)` · `HTMX + Jinja2` · `uv` · `pytest` · `ruff` · `mypy --strict`

## Быстрый старт

### 1. Установка зависимостей

```bash
uv sync
```

### 2. Инициализация демо-каталога и индекса БЗ в Qdrant

```bash
uv run python -m motiv_agent.cli seed-demo --db-path data/motiv_agent.db
uv run python -m motiv_agent.cli sync-kb --path data/kb_demo.json --mode incremental
```

### 3. Запуск сервера

Для запуска без внешнего LLM-ключа можно включить `demo`-режим и стаб-роутер (в `prod`-режиме стабы заблокированы валидатором `Settings`):

```bash
MOTIV_APP_MODE=demo \
MOTIV_ROUTER_MODE=stub \
MOTIV_EMBEDDING_PROVIDER=disabled \
MOTIV_DEMO_UI_ENABLED=true \
uv run uvicorn motiv_agent.api.app:app --reload
```

После запуска:
- Swagger / OpenAPI: `http://127.0.0.1:8000/docs`
- Демо-чат абонента: `http://127.0.0.1:8000/demo`
- Healthcheck: `http://127.0.0.1:8000/health`

## Проверки качества

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy src
```

На текущем снимке репозитория проходят `pytest` (`69 passed, 1 skipped`), `ruff check` и `mypy src` (`48 source files`).
