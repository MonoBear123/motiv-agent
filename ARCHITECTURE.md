# Архитектура проекта `motiv-agent` (AI-агент поддержки «Мотив»)

Документ описывает текущую архитектуру прототипа AI-агента поддержки мобильного оператора «Мотив» с учётом исправлений P0/P1, интеграции `QdrantRetriever` (Hybrid Dense + Sparse + RRF + Parent-Document) и контура актуализации `KB_SYNC` (SHA-256 синк, временные окна и Blue-Green переключение алиаса).

---

## 1. Архитектурный стиль и слои

Проект построен по принципам **Ports & Adapters (гексагональная архитектура)** с чётким направлением зависимостей к ядру домена:

```text
API / CLI (api/app.py, cli.py)
   └─► Services (services/*.py) + LangGraph State Machine (graph.py)
          ├─► Pure Domain & Policy (domain/schemas.py, policy.py)
          └─► Ports / Protocols (ports.py)
                 ▲
                 │ реализуются через DI в bootstrap.py
          Adapters & Repositories (adapters/*.py, repositories/*.py)
```

### Ключевой инвариант разделения ответственности

- **Ядро (`domain/schemas.py`, `policy.py`)** — чистый Python + Pydantic v2, без инфраструктурных импортов (`fastapi`, `sqlite3`, `aiosqlite`, `httpx`, `openai`, `langgraph`, `numpy`). Инвариант контролируется автоматическим тестом [`test_core_domain_and_policy_have_no_infra_imports`](tests/test_stage1_action_timeout.py).
- **NLU/LLM не принимает бизнес-решений**: `RouterPort` только классифицирует намерение и извлекает слоты (`RouterOutput`). Все решения о доступе, подтверждениях, эскалациях и запретах принимает детерминированный `PolicyEngine`.
- **Сборка зависимостей (Composition Root)** сосредоточена в [`open_runtime`](src/motiv_agent/bootstrap.py) — граф получает сервисы через замыкания (`AppDeps`), а `AgentState` остаётся чисто сериализуемым состоянием без ссылок на БД и клиенты.

### Общая схема потока запроса

```mermaid
flowchart TD
    HTTP["HTTP POST /api/v1/chat\n(X-Authenticated-MSISDN, Idempotency-Key)"] --> API["FastAPI (api/app.py)"]
    API --> CS["ChatService\n1) check thread_owners\n2) check processed_requests\n3) parse ReceiptAttachment before graph"]
    CS --> LG["LangGraph CompiledStateGraph\n(+ SanitizingSqliteSaver)"]
    LG --> IG["input_guardrail\n(reset per-turn fields + injection filter)"]
    IG -->|rejected| OG["output_guardrail\n(mask otp_code, append assistant reply)"]
    IG -->|ok| RN["router_node (RouterPort)"]
    RN --> PN["policy_node (PolicyEngine + TTL expire)"]
    PN -->|READ| LD["live_data_node\n(Knowledge / Receipt / Billing READ)"]
    PN -->|DIAGNOSE| DN["diagnostics_node"]
    PN -->|CONFIRM_AND_ACT| AE["action_executor_node (ActionService)"]
    PN -->|HANDOFF| HN["handoff_node (HandoffService)"]
    PN -->|CLARIFY| CN["clarify_node"]
    LD --> OG
    DN --> OG
    AE --> OG
    HN --> OG
    CN --> OG
    OG --> END_NODE["END -> save processed_requests -> ChatResponse"]
```

---

## 2. Технологический стек и назначение компонентов

Зависимости зафиксированы в [`pyproject.toml`](pyproject.toml) (Python `>=3.11`, локально `.python-version`: `3.12`, пакетный менеджер `uv`).

| Технология / Пакет | Где используется | Назначение |
|---|---|---|
| **FastAPI + Uvicorn** (`fastapi>=0.115`, `uvicorn[standard]>=0.32`) | [`src/motiv_agent/api/app.py`](src/motiv_agent/api/app.py) | HTTP-интерфейс (`POST /api/v1/chat`, `GET /api/v1/threads/{thread_id}`, `GET /health`), `lifespan`-инициализация `AppRuntime`, валидация заголовков `X-Authenticated-MSISDN` и `Idempotency-Key`. |
| **LangGraph + SQLite Checkpointer** (`langgraph>=0.3`, `langgraph-checkpoint-sqlite>=2.0`) | [`src/motiv_agent/graph.py`](src/motiv_agent/graph.py), [`src/motiv_agent/bootstrap.py`](src/motiv_agent/bootstrap.py) | Оркестрация диалоговых переходов через `StateGraph(AgentState)` и сохранение контекста диалога между перезапусками через `SanitizingSqliteSaver` (наследник `AsyncSqliteSaver`). |
| **SQLite + aiosqlite** (`aiosqlite>=0.20`) | [`src/motiv_agent/repositories/`](src/motiv_agent/repositories/) | Асинхронное локальное хранилище (режим `WAL`, `busy_timeout = 5000` мс) для чекпоинтов графа, владения диалогами (`thread_owners`), транзакций (`pending_actions`), тикетов (`tickets_log`), кэша HTTP-идемпотентности (`processed_requests`), каталога (`catalog_records`) и состояния синка БЗ (`kb_sync_state`). |
| **Pydantic v2 + pydantic-settings** (`pydantic>=2.10`, `pydantic-settings>=2.6`) | [`src/motiv_agent/domain/schemas.py`](src/motiv_agent/domain/schemas.py), [`src/motiv_agent/config.py`](src/motiv_agent/config.py) | Строгие доменные модели, Structured Outputs для LLM и Vision, загрузка конфигурации из `.env` / `MOTIV_*`, изоляция блоков LLM / Embeddings / Vision / Retriever, блокировка stub-адаптеров в `prod`. |
| **OpenAI Python SDK** (`openai>=1.55`, `AsyncOpenAI`) | [`adapters/llm_router.py`](src/motiv_agent/adapters/llm_router.py), [`adapters/embeddings.py`](src/motiv_agent/adapters/embeddings.py), [`adapters/receipt_parser.py`](src/motiv_agent/adapters/receipt_parser.py) | Унифицированный клиент для OpenAI-совместимых API: NLU-роутинг (`deepseek/deepseek-v3.2`), удалённые эмбеддинги (`ApiEmbeddingAdapter`), распознавание чеков (`VisionReceiptParserAdapter`, `openai/gpt-4.1-mini`) и офлайн-аугментация БЗ (`scripts/augment_kb.py`). |
| **Qdrant Client** (`qdrant-client>=1.12`) | [`adapters/qdrant_retriever.py`](src/motiv_agent/adapters/qdrant_retriever.py), [`services/kb_sync_service.py`](src/motiv_agent/services/kb_sync_service.py), [`bootstrap.py`](src/motiv_agent/bootstrap.py) | Основной поисковый бэкенд (`retriever_backend="qdrant"`): режимы `embedded`, `memory` и `server`, именованные векторы `dense` + `sparse`, нативный `Prefetch` + `FusionQuery(Fusion.RRF)`, Parent-Document, `Range`-фильтры дат, каскадное удаление `FilterSelector` и Blue-Green переключение алиасов. |
| **rank-bm25 + NumPy** (`rank-bm25>=0.2.2`, `numpy>=1.26`) | [`adapters/hybrid_retriever.py`](src/motiv_agent/adapters/hybrid_retriever.py), [`adapters/qdrant_retriever.py`](src/motiv_agent/adapters/qdrant_retriever.py), [`adapters/embeddings.py`](src/motiv_agent/adapters/embeddings.py) | Резервный бэкенд `hybrid_npy` (`BM25Okapi` + `.npy`-кэш), а также L2-нормализация dense-векторов в `QdrantRetriever` и `StubEmbeddingAdapter`. |
| **sentence-transformers** (`sentence-transformers>=3.0`, optional extra `local-embeddings`) | [`adapters/embeddings.py`](src/motiv_agent/adapters/embeddings.py) | Локальный расчёт эмбеддингов через `LocalEmbeddingAdapter` с поддержкой `ai-forever/FRIDA` (асимметричные префиксы `search_query: ` и `search_document: `) вне event loop через `asyncio.to_thread`. |
| **httpx** (`httpx>=0.28`) | `tests/` + runtime dependency | Асинхронный HTTP-клиент для E2E-тестов FastAPI через `ASGITransport`. |
| **pytest + pytest-asyncio + ruff + mypy** (`dev` group) | `tests/`, [`pyproject.toml`](pyproject.toml) | Автотесты (`asyncio_mode = "auto"`), линтинг (`ruff`, line-length 100) и строгая статическая типизация (`mypy --strict` с плагином `pydantic.mypy`). |

---

## 3. Структура каталогов и модулей

```text
motiv_test/
├── data/
│   └── kb_demo.json                 # Чанки БЗ (text, metadata + contextual_prefix и synthetic_questions)
├── scripts/
│   └── augment_kb.py                # Офлайн-генерация contextual_prefix и synthetic_questions через LLM
├── src/motiv_agent/
│   ├── domain/schemas.py            # Enum'ы, доменные модели (incl. RetrievedChunk/KBChunk), ошибки, AgentState
│   ├── policy.py                    # PolicyEngine — матрица правил, auth boundary, short replies
│   ├── ports.py                     # typing.Protocol контракты всех внешних портов
│   ├── config.py                    # Settings (prod/demo/test), независимые блоки LLM/Embedding/Vision/Retriever
│   ├── bootstrap.py                 # open_runtime(), AppDeps, AppRuntime, QdrantClient lifecycle, SanitizingSqliteSaver
│   ├── graph.py                     # build_graph() — узлы и условные рёбра LangGraph
│   ├── cli.py                       # python -m motiv_agent.cli (seed-demo, sync-kb)
│   ├── api/app.py                   # FastAPI приложение и маршруты (/health, /api/v1/*)
│   ├── services/
│   │   ├── chat_service.py          # Фасад хода: auth ownership, HTTP cache, парсинг чека, вызов графа
│   │   ├── action_service.py        # Конечный автомат PROPOSED -> AWAITING_SMS -> EXECUTING -> COMPLETED
│   │   ├── handoff_service.py       # Детерминированные idempotency-ключи и регистрация тикетов
│   │   ├── kb_sync_service.py       # Инкрементальный SHA-256 sync и Blue-Green переключение алиаса
│   │   ├── knowledge_service.py     # Двухконтурный поиск (CatalogPort + RetrieverPort) и grounding
│   │   └── receipt_service.py       # Валидация получателя, мердж уточнений и сверка платежей
│   ├── repositories/
│   │   ├── action_repo.py           # SqliteActionRepository (BEGIN IMMEDIATE, locks, processed_requests)
│   │   ├── catalog_repo.py          # SqliteCatalogRepository + DEMO_CATALOG_RECORDS + INSERT OR IGNORE
│   │   └── kb_sync_repo.py          # SqliteKbSyncRepository (таблица kb_sync_state для SHA-256 хэшей)
│   └── adapters/
│       ├── llm_router.py            # LlmRouterAdapter (Structured Outputs + JSON fallback) и StubRouterAdapter
│       ├── qdrant_retriever.py      # QdrantRetriever (dense + sparse + Fusion.RRF + Parent-Document + dates)
│       ├── hybrid_retriever.py      # HybridRetriever (BM25Okapi + .npy cache + RRF, режим hybrid_npy)
│       ├── embeddings.py            # ApiEmbeddingAdapter, LocalEmbeddingAdapter, StubEmbeddingAdapter
│       ├── receipt_parser.py        # VisionReceiptParserAdapter и StubReceiptParserAdapter
│       ├── mock_api.py              # MockBillingAdapter и MockTicketAdapter (симуляция сбоев/таймаутов/drift)
│       └── stub_nlu.py              # Legacy StubNLUAdapter (сохранён для обратной совместимости экспорта)
└── tests/
    ├── test_action_service.py
    ├── test_kb_sync.py
    ├── test_qdrant_retriever.py
    ├── test_stage1_action_timeout.py
    ├── test_stage2_knowledge_and_router.py
    ├── test_stage3_receipt_and_e2e.py
    ├── test_fix_p0_audit.py
    └── test_fix_p1_audit.py
```

---

## 4. Как работает поиск и grounding знаний (`KnowledgeService`)

В проекте реализован **двухконтурный поиск с жёсткой проверкой фактической опоры (grounding)**: точные коммерческие параметры (цены тарифов, ставки роуминга, USSD-команды) берутся из структурированного SQLite-каталога, а инструкции и FAQ — из гибридного ретривера по JSON-базе знаний.

```mermaid
flowchart LR
    Q["Query + ExtractedSlots + GeoContext"] --> KS["KnowledgeService.query_knowledge"]
    KS -->|CHECK_TARIFF_PRICE| CT["CatalogPort.find_tariff_price\n(точное имя тарифа + регион)"]
    KS -->|CHECK_ROAMING_PRICE| CR["CatalogPort.find_roaming_rate\n(строго roaming_country != home_region)"]
    KS -->|GET_FAQ_INSTRUCTION| CF["CatalogPort.find_ussd\n+ RetrieverPort.retrieve\n(QdrantRetriever | HybridRetriever)"]

    CT -->|нет активного тарифа| NGD["NO_GROUNDED_DATA\n(запрет fallback на FAQ!) -> confirm_handoff"]
    CT -->|много регионов, нет home_region| MS1["MISSING_SLOT: home_region\n-> clarify_home_region"]
    CT -->|найден + чанки тарифа| VG["validate_grounding\n(is_active, effective_date <= today,\nсовпадение региона/тарифа, footnotes)"]

    CR -->|нет roaming_country| MS2["MISSING_SLOT: roaming_country"]
    CR -->|страны нет в каталоге| NGD
    CR -->|найден| VG

    CF --> VG
    VG -->|пусто| NGD
    VG -->|ок| RES["GroundingStatus.GROUNDED\n+ summary_text + footnotes"]
```

### Контур 1: Структурированный SQLite-каталог (`SqliteCatalogRepository`)

Хранится в таблице `catalog_records` (`entity_type`: `tariff`, `roaming`, `ussd`, `option`; индекс `idx_catalog_type_active_region` по `(entity_type, is_active, region)`):

1. **Нормализация названий тарифов и регионов** ([`catalog_repo.py`](src/motiv_agent/repositories/catalog_repo.py#L14-L34)):
   - `normalize_region_name` приводит частые алиасы к каноническим названиям (`Екатеринбург` / `ekb` → `Свердловская область`, `Сургут` / `Ханты` / `Югра` → `ХМАО`, `Курган` → `Курганская область`, `Ямал` → `ЯНАО`).
   - `normalize_tariff_name` очищает кавычки и префикс `тариф ` для **строгого точного сравнения** (`==`), чтобы запрос несуществующего «Свой Плюс» не сматчился на активный «Свой».
2. **Фильтр по актуальности и дате вступления в силу**:
   - При `active_only=True` выбираются только строки с `is_active = 1 AND effective_date <= today_iso` (`_fetch_by_type`). Записи с `is_active = 0` (например, архивный тариф `tariff_svoy_archive_2024` за 350 ₽) или будущей датой `effective_date` в ответ не попадают.
3. **Запрет подстановки несвязанных сущностей и fallback на FAQ**:
   - Если у тарифа различаются цены по регионам (например, «Свой» стоит 450 ₽ в Свердловской области и 520 ₽ в ХМАО), а `home_region` не указан — возвращается `GroundingStatus.MISSING_SLOT` (`clarify_home_region`).
   - Если в вопросе про роуминг не указана страна (`roaming_country`), `home_region` **никогда** не подставляется вместо страны поездки (`clarify_roaming_country`).
   - Если тарифа (например, «Космос-999» / «Свой Плюс») или страны роуминга (например, «Грузия») нет среди активных записей каталога — `KnowledgeService` сразу возвращает `NO_GROUNDED_DATA` и **не ищет в общих FAQ-чанках БЗ**, а граф предлагает эскалацию оператору.

### Контур 2A (по умолчанию): `QdrantRetriever` + Parent-Document и офлайн-аугментация

Реализован в [`src/motiv_agent/adapters/qdrant_retriever.py`](src/motiv_agent/adapters/qdrant_retriever.py) при `Settings.retriever_backend == "qdrant"` (режимы `embedded` по умолчанию в `data/qdrant_db`, `memory` для автотестов, `server` с `qdrant_url`).

1. **Офлайн-аугментация базы знаний (`scripts/augment_kb.py` + `data/kb_demo.json`)**
   - В модель чанка [`RetrievedChunk`](src/motiv_agent/domain/schemas.py) (алиас `KBChunk`) / `ChunkMetadata` добавлены поля `contextual_prefix: str | None`, `synthetic_questions: list[str]`, `effective_from: str`, `valid_until: str | None = None`, а также детерминированный `compute_chunk_hash(chunk) -> str` (`SHA-256`).
   - Скрипт [`scripts/augment_kb.py`](scripts/augment_kb.py) через `Settings.llm_*` (Structured Output + JSON fallback) генерирует контекстный префикс и 3–5 разговорных вопросов абонентов, не меняя исходный `text`, цены, USSD-коды и `footnotes`, и сохраняет в `data/kb_augmented.json` (`0 мс` задержки в рантайме).
   - Для демо-чанков в [`data/kb_demo.json`](data/kb_demo.json) префиксы, вопросы и временные окна (`effective_from`, `valid_until`, включая примеры на будущую и истёкшую даты) уже предзаполнены.

2. **Схема коллекции Qdrant и индексация Parent-Document (Small-to-Big)**
   - Коллекция (`motiv_kb` по умолчанию) подключается в рантайме через алиас (`qdrant_alias = "motiv_kb_active"`) и использует два именованных вектора:
     - `dense` (`Distance.COSINE`, размерность определяется динамически по первому вектору от `EmbeddingPort`);
     - `sparse` (`SparseVectorParams`) для точного телеком-лексического поиска.
   - `text_to_sparse_vector` токенизирует текст с сохранением USSD-кодов и терминов (`*104#`, `4G`, `LTE`, `eSIM`, `VoLTE`), нормализует `ё -> е`, отфильтровывает частые русские стоп-слова и строит TF-веса по стабильному хэшу `zlib.crc32(token.encode("utf-8")) % 2**31`.
   - Каждый родительский чанк порождает группу дочерних точек с общим `parent_chunk_id`:
     - `1` точка типа `"chunk"` (векторизуется `f"{contextual_prefix}\n{text}"`);
     - `N` точек типа `"question"` (отдельный неразмытый вектор на каждый вопрос из `synthetic_questions`).
     Во все дочерние точки записывается полный `payload` родителя, включая целочисленные границы `effective_from_int` (формат `YYYYMMDD`) и `valid_until_int` (`99991231` для бессрочных); в режиме `server` создаются payload-индексы (`is_active`, `region`, `tariff`, `roaming_country`, `category`, `parent_chunk_id`, `effective_from_int`, `valid_until_int`).
   - Служебная мета-точка (`is_active=False`) хранит `embedding_provider`, `embedding_model`, `vector_size`, `has_dense` и `chunks_sha256` — при смене модели или состава БЗ коллекция пересоздаётся и переиндексируется автоматически.

3. **Пайплайн `retrieve(query, filters, top_k=5, as_of_date=None)` и дедупликация**
   - **Pre-filter (`models.Filter`)**: обязательное `is_active == True`, `Range(lte=today_int)` по `effective_from_int`, `Range(gte=today_int)` по `valid_until_int`, `MatchValue` для `tariff` / `roaming_country` / `category`, и условие для `region` (`MatchValue` или `IsNullCondition` для общесетевых чанков). Архив, будущие/истёкшие документы и чужой регион (включая их дочерние `question`-точки) отсекаются на уровне Qdrant до ранжирования.
   - **Гибридный `query_points`**: `prefetch_limit = max(top_k * 6, 30)`, две ветки `Prefetch` (`dense` с `score_threshold = 0.35`, `sparse` с `score_threshold = 0.5`) и нативное слияние `FusionQuery(fusion=Fusion.RRF)`.
   - **Small-to-Big дедупликация**: точки группируются по `payload["parent_chunk_id"]` с сохранением максимального RRF-скора среди совпавших вопросов и чанка, сортируются и возвращаются `[:top_k]` уникальных родительских `RetrievedChunk` со всеми `footnotes`.
   - **Отказоустойчивость**: если `embedder is None` или `embed_texts` / `embed_query` падает по таймауту/ошибке, `QdrantRetriever` переключается в `index_mode = "sparse_fallback"` (поиск по ветке `using="sparse"` с тем же фильтром) и повторяет прогрев/восстановление `"hybrid"` по `warmup_retry_cooldown_sec` (по умолчанию `60.0` с).
   - **Изоляция клиента**: `QdrantClient` создаётся и гарантированно закрывается (`client.close()`) в `open_runtime()` ([`bootstrap.py`](src/motiv_agent/bootstrap.py)), в `AgentState` не хранится.

4. **Контур актуализации БЗ (`KbSyncService` + `SqliteKbSyncRepository`)**
   - В SQLite поддерживается таблица `kb_sync_state (parent_chunk_id TEXT PRIMARY KEY, content_hash TEXT NOT NULL, updated_at TEXT NOT NULL)` ([`kb_sync_repo.py`](src/motiv_agent/repositories/kb_sync_repo.py)).
   - **Инкрементальный синк (`sync_incremental`)**: сравнивает входящие чанки по `compute_chunk_hash` с `kb_sync_state`. Неизменённые чанки пропускаются без вызовов `EmbeddingPort`; для обновлённых и удалённых выполняется каскадное удаление всех точек (`chunk` + `question`) в Qdrant по фильтру `parent_chunk_id`, после чего загружаются новые/изменённые точки.
   - **Blue-Green переиндексация (`rebuild_blue_green`)**: создаёт версионированную коллекцию `f"{qdrant_collection}_{version_tag}"`, индексирует весь корпус, выполняет smoke-проверку (`points_count > 0` + пробный `query_points`) и атомарно переключает алиас `qdrant_alias` (`motiv_kb_active`) через `update_collection_aliases`. При сбое временная коллекция удаляется без переключения алиаса.

```mermaid
flowchart TD
    KB["KB JSON (chunks + metadata)"] --> MODE{"sync-kb --mode"}
    MODE -->|incremental| HASH["Сравнение SHA-256 (compute_chunk_hash)\nс SQLite kb_sync_state"]
    HASH -->|unchanged| SKIP["Пропуск (0 вызовов EmbeddingPort)"]
    HASH -->|updated / deleted| DEL["Каскадное удаление в Qdrant\nFilter(parent_chunk_id == chunk_id)"]
    HASH -->|added| EMB["Вычисление dense + sparse\nи upsert в активный алиас"]
    DEL --> EMB
    EMB --> SQL1["Обновление kb_sync_state"]

    MODE -->|rebuild| BG["Создание коллекции motiv_kb_{version_tag}"]
    BG --> BGU["Полная индексация Parent-Document"]
    BGU --> SMOKE["Smoke-проверка\n(points_count > 0 + query_points)"]
    SMOKE -->|ok| SWITCH["Атомарное переключение алиаса\nmotiv_kb_active -> motiv_kb_{version_tag}"]
    SWITCH --> SQL2["replace_all_states в kb_sync_state"]
    SMOKE -->|error| ROLLBACK["Удаление временной коллекции\n(алиас остаётся на старой версии)"]
```

### Контур 2B (резервный `retriever_backend="hybrid_npy"`): `HybridRetriever`

Реализован в [`src/motiv_agent/adapters/hybrid_retriever.py`](src/motiv_agent/adapters/hybrid_retriever.py) и используется при `Settings.retriever_backend == "hybrid_npy"`:
1. Metadata pre-filtering (`_prefilter_indices`) по `is_active`, `effective_from <= today` и `valid_until >= today`, `category`, `tariff`, `region`, `roaming_country`.
2. Лексический поиск `BM25Okapi` (с сохранением USSD-кодов) + косинусный поиск по L2-нормированному `.npy`-кэшу на диске (`kb_embeddings.npy` + `kb_embeddings.meta.json`).
3. RRF (`rrf_k = 60`), пороги `min_bm25_score = 0.5` и `min_semantic_score = 0.35`, fallback `"bm25_fallback"` при отказе эмбеддингов с повтором прогрева по `warmup_retry_cooldown_sec`.

### Финальная проверка `validate_grounding`

После получения записей каталога и чанков из ретривера `KnowledgeService.validate_grounding` повторно отфильтровывает неактивные/будущие записи, проверяет строгое совпадение тарифа/региона/страны, дедуплицирует и прикрепляет все `footnotes` в результирующий `GroundingResult`.

---

## 5. Классификация запросов (`RouterPort`) и оркестрация в LangGraph

### Маршрутизатор (`llm_router.py`)

`RouterPort.route(...)` принимает сообщение, `dialog_phase`, `pending_question`, `known_slots` и последние `recent_messages` (до 6 сообщений) и возвращает `RouterOutput` (`intent`, `requested_operation: OperationType`, `slots: ExtractedSlots`, `missing_slots`, `confidence`):

- **`LlmRouterAdapter`** (`router_mode="llm"`):
  1. Сначала пытается вызвать `client.beta.chat.completions.parse(..., response_format=RouterOutput, temperature=0.0)`.
  2. При сбое Structured Outputs переключается на JSON-режим `chat.completions.create(..., response_format={"type": "json_object"})` с валидацией `RouterOutput.model_validate_json(...)`.
  3. При полном отказе возвращает безопасный `OperationType.UNKNOWN` (`confidence=0.0`).
  4. Детерминированный guardrail: одиночные `"да"`/`"нет"` при `pending_question is None` принудительно переводятся в `OperationType.UNKNOWN` + `short_reply_intent="AFFIRM"/"DENY"`, чтобы не вызвать ложную операцию.
- **`StubRouterAdapter`** (`router_mode="stub"`, запрещён в `app_mode="prod"`): детерминированный роутер на правилах и регулярках для оффлайн-тестов и demo.

### Граф LangGraph (`build_graph`)

Узлы графа (`StateGraph(AgentState)`):

1. **`input_guardrail`** — сбрасывает эфемерные поля текущего хода (`turn_handoff=None`, `turn_reply=""`, `retrieved_docs=[]`, `grounding_result=None`) и при отсутствии активного `EXECUTING`-действия отклоняет сообщения, совпадающие с `_INJECTION_PATTERNS` (`system prompt`, `ignore previous instructions` и т.п.).
2. **`router`** — обрабатывает новое вложение (`RECONCILE_PAYMENT`) либо вызывает `deps.router.route(...)`, сливает гео-контекст и обновляет `receipt_flow_active`.
3. **`policy`** — проверяет активное действие из SQLite с учётом истечения TTL (`expire_if_needed`), вызывает `deps.policy.evaluate_router(...)` и при смене темы (`evaluation.cancel_stale_action=True`) локально отменяет неподтверждённую заявку в статусе `PROPOSED`/`AWAITING_SMS`.
4. **Ветки исполнения после `policy`**:
   - `READ` → **`live_data`**: чеки (`RECONCILE_PAYMENT`), база знаний/каталог (`CHECK_TARIFF_PRICE`, `CHECK_ROAMING_PRICE`, `GET_FAQ_INSTRUCTION`) или живые данные биллинга (`CHECK_CHARGES`, `CHECK_BLOCK_REASON`, `CHECK_BALANCE`).
   - `DIAGNOSE` → **`diagnostics`**: пошаговая диагностика интернета (счёт/SIM → голосовые звонки `are_voice_calls_working` → мобильные данные `is_mobile_data_on` → рекомендации или эскалация `UNRESOLVED_DIAGNOSTICS`).
   - `CONFIRM_AND_ACT` → **`action_executor`**: делегирует `ActionService` (`propose`, `request_sms`, `execute_otp`, `cancel`, `reconcile_executing`).
   - `HANDOFF` → **`handoff`**: регистрирует тикет через `HandoffService` (передавая `receipt_data` только при `receipt_flow_active=True`).
   - `CLARIFY` → **`clarify`**: задаёт уточняющий вопрос и сохраняет инвариант фазы `AWAITING_SMS` (при ожидании OTP).
5. **`output_guardrail`** — маскирует случайное появление `otp_code` из `configurable` в тексте ответа (`"***"`), добавляет сообщение ассистента в `messages`, заполняет `turn_reply`, `last_response` и `processed_message_count`.

---

## 6. Безопасность, транзакции и отказоустойчивость

### Контур авторизации и привязки диалогов
- `POST /api/v1/chat` и `GET /api/v1/threads/{thread_id}` принимают номер абонента **строго** из заголовка `X-Authenticated-MSISDN` (формат проверяется после `normalize_msisdn`, отсутствие → `401`, некорректный формат → `403`).
- Таблица `thread_owners` в SQLite жёстко связывает `thread_id` с первым `owner_msisdn`; любая попытка чтения или записи в чужой `thread_id` выбрасывает `ThreadOwnershipError` (`403 Forbidden`).
- `PolicyEngine._check_auth_boundary` блокирует `READ` / `DIAGNOSE` / `CONFIRM_AND_ACT`, если в тексте упомянут телефон, отличающийся от `authenticated_msisdn`.

### Идемпотентность HTTP и операторских заявок (`HandoffService`)
- HTTP-повторы с одинаковым `(thread_id, client_message_id)` (из тела `ChatRequest.client_message_id` или заголовка `Idempotency-Key`) возвращают кэшированный `ChatTurnResponse` из таблицы `processed_requests` до запуска графа.
- `HandoffService.build_idempotency_key` строит ключ тикета из `client_message_id` или SHA-256 от `(thread_id, authenticated_msisdn, handoff_reason, normalized_goal)`, не завися от длины истории `messages`.
- Дублирование тикетов дополнительно пресекается в таблице `tickets_log` (`idempotency_key PRIMARY KEY`). Ответ *«Обращение принято...»* возвращается **только** при получении реального `ticket_id` от `TicketPort`.

### Конечный автомат операций (`ActionService`) и защита `otp_code`

```mermaid
stateDiagram-v2
    [*] --> PROPOSED: propose_offer (offer_id, expected_price_rub, terms_hash, TTL)
    PROPOSED --> PROPOSED: send_otp error (остаётся confirm_offer для retry)
    PROPOSED --> AWAITING_SMS: "да" + send_otp ok
    PROPOSED --> CANCELLED: "нет" / "отмена" / смена темы
    PROPOSED --> EXPIRED: TTL истёк
    AWAITING_SMS --> AWAITING_SMS: неверный OTP
    AWAITING_SMS --> CANCELLED: "нет" / "отмена" / смена темы
    AWAITING_SMS --> EXPIRED: TTL истёк
    AWAITING_SMS --> EXECUTING: верный out-of-band OTP
    EXECUTING --> EXECUTING: TimeoutError или PENDING (отмена запрещена)
    EXECUTING --> COMPLETED: activate_option или reconcile COMPLETED
    EXECUTING --> CANCELLED: PRICE_CHANGED (без списания)
    EXECUTING --> FAILED: ошибка биллинга
```

- **Изоляция OTP**: `otp_code` не является полем `AgentState` (`assert "otp_code" not in AgentState.model_fields`), передаётся одноразово через `config["configurable"]["otp_code"]`, вырезается из `configurable` и `metadata` внутри `SanitizingSqliteSaver.aput` до записи в чекпоинты SQLite.
- **SQLite-целостность**: `SqliteActionRepository` выполняет записи через `BEGIN IMMEDIATE` с явным `commit()` / `rollback()`. Частичный уникальный индекс `uq_pending_actions_active_thread ON pending_actions (thread_id) WHERE status IN ('PROPOSED', 'AWAITING_SMS', 'EXECUTING')` гарантирует не более одной активной операции на диалог.
- **Фиксация цены (Price Lock)**: в `activate_option` передаются `offer_id`, `expected_price_rub` и `idempotency_key = f"act:{thread_id}:{action_id}"`. Если цена изменилась (`OperationStatusEnum.PRICE_CHANGED`), операция отменяется без списания. При потере ответа (`TimeoutError`) или `PENDING` повторный запрос сверяется через `get_operation_status(idempotency_key)`.

### Разбор и сверка чеков (`ReceiptService` + `ReceiptParserPort`)
- Вложение `ReceiptAttachment.content_base64` преобразуется в `(AttachmentMetadata, ReceiptData)` в [`ChatService.handle_turn`](src/motiv_agent/services/chat_service.py#L64-L74) **до** `graph.ainvoke(...)` — сырые байты изображения не попадают в `AgentState` и SQLite.
- Проверяются получатель («Мотив» / «Екатеринбург-2000») и совпадение номера в чеке с `authenticated_msisdn` (чужой номер → `WRONG_RECIPIENT` без обращения в биллинг за чужими платежами).
- Поддерживаются текстовые уточнения суммы/даты (`clarify_receipt_fields`) и номера транзакции при совпадении нескольких платежей (`AMBIGUOUS` → `clarify_receipt_transaction_id`).

---

## 7. Конфигурация, режимы запуска и CLI

Настройки в [`src/motiv_agent/config.py`](src/motiv_agent/config.py) используют префикс `MOTIV_` (и `.env`) и строго разделены на независимые блоки:
1. **Runtime**: `app_mode: Literal["prod", "demo", "test"] = "prod"`, `seed_demo_catalog: bool = False`.
2. **LLM Router**: `router_mode` (`"llm"` / `"stub"`), `llm_base_url`, `llm_api_key`, `llm_model`, `llm_timeout_sec`.
3. **Embeddings (без fallback на LLM)**: `embedding_provider` (`"openai_compat"` / `"local"` / `"stub"` / `"disabled"`), `embedding_model`, `embedding_base_url`, `embedding_api_key`, `embedding_timeout_sec`, `embedding_device`.
4. **Vision / Receipt Parser (без fallback на LLM)**: `vision_provider` (`"openai_compat"` / `"stub"`), `vision_model`, `vision_base_url`, `vision_api_key`, `vision_timeout_sec`.
5. **Retriever & Qdrant (независимо от LLM и эмбеддингов)**: `retriever_backend` (`"qdrant"` / `"hybrid_npy"`), `qdrant_mode` (`"embedded"` / `"memory"` / `"server"`), `qdrant_path` (`"data/qdrant_db"`), `qdrant_url` (обязателен при `qdrant_mode="server"`), `qdrant_api_key`, `qdrant_collection` (`"motiv_kb"`), `qdrant_alias` (`"motiv_kb_active"`).
6. **Хранилища и TTL**: `db_path`, `kb_path`, `kb_cache_dir`, `offer_ttl_seconds`.

### Поведение по режимам

- **`prod` (режим по умолчанию в `create_app()` и `open_runtime()`)**:
  - Обязывает задать валидные настройки LLM (`MOTIV_LLM_BASE_URL`, `MOTIV_LLM_API_KEY`), проверяет `qdrant_url` при `qdrant_mode="server"` и явно запрещает `StubRouterAdapter` и `StubEmbeddingAdapter`.
  - Не запускает `seed_demo_catalog()` при старте (`seed_demo_catalog = False`).
  - *(Примечание: `MockBillingAdapter` и `MockTicketAdapter` пока остаются адаптерами по умолчанию в `open_runtime`, если в коде/тестах не переданы собственные реализации `BillingPort` / `TicketPort`.)*
- **`test`**: используется конструирование `Settings.for_test(...)` (локальные стабы, `qdrant_mode="memory"`, изоляция БД и кэша в `tmp_path`).
- **Ручное наполнение демо-каталога**:
  ```bash
  uv run python -m motiv_agent.cli seed-demo --db-path data/motiv_agent.db
  ```
  Использует `INSERT OR IGNORE` (`insert_ignore_record`), поэтому повторный запуск безопасен и не перезаписывает изменённые цены или выключенные записи (`is_active = 0`).
- **Синхронизация БЗ в Qdrant (`sync-kb`)**:
  ```bash
  uv run python -m motiv_agent.cli sync-kb --path data/kb_demo.json --mode incremental
  uv run python -m motiv_agent.cli sync-kb --path data/kb_demo.json --mode rebuild
  ```
- **Офлайн-аугментация базы знаний**:
  ```bash
  uv run python scripts/augment_kb.py --input data/kb_demo.json --output data/kb_augmented.json
  ```

### HTTP API эндпоинты

- `GET /health` → `{"status": "ok", "graph_ready": true, "retriever_backend": "qdrant" | "hybrid_npy", "search_mode": "hybrid" | "sparse_fallback" | "bm25_fallback" | "disabled", "kb_collection": "motiv_kb_active", "kb_last_sync_at": <ISO | null>}`
- `POST /api/v1/chat` → заголовок `X-Authenticated-MSISDN` + опционально `Idempotency-Key`; тело `ChatRequest` (`thread_id`, `client_message_id`, `message`, `otp_code`, `attachment`, `home_region`) → `ChatResponse`.
- `GET /api/v1/threads/{thread_id}` → проверка владельца треда и выдача метаданных состояния (`dialog_phase`, `pending_question`, `message_count`).
