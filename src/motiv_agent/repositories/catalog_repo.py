"""SQLite structured catalog repository implementing CatalogPort."""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path

import aiosqlite

from motiv_agent.domain.schemas import CatalogRecord


class DuplicateCatalogRecordError(RuntimeError):
    """Raised when attempting to create a catalog record with an existing record_id."""

    def __init__(self, record_id: str) -> None:
        self.record_id = record_id
        super().__init__(f"Catalog record {record_id!r} already exists.")


def normalize_region_name(region: str) -> str:
    """Normalize common regional aliases to canonical catalog region names."""
    cf = region.strip().casefold()
    if "свердловск" in cf or "екатеринбург" in cf or "ekb" in cf:
        return "Свердловская область"
    if "хмао" in cf or "ханты" in cf or "югр" in cf or "сургут" in cf:
        return "ХМАО"
    if "курган" in cf:
        return "Курганская область"
    if "янао" in cf or "ямал" in cf:
        return "ЯНАО"
    return region.strip()


def normalize_tariff_name(name: str) -> str:
    """Normalize tariff names for strict exact equality (preserving distinct variants)."""
    cleaned = name.strip().strip("«»\"'").strip().casefold()
    if cleaned.startswith("тариф "):
        cleaned = cleaned[len("тариф ") :].strip().strip("«»\"'").strip()
    return " ".join(cleaned.split())


class SqliteCatalogRepository:
    """Async SQLite repository for tariffs, options, roaming rates, and USSD codes."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        """Open SQLite connection and initialize catalog_records schema."""
        if self._conn is not None:
            return
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self._db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA busy_timeout=5000;")
        if self._db_path != ":memory:":
            await conn.execute("PRAGMA journal_mode=WAL;")
        self._conn = conn
        await self.init_schema()

    async def close(self) -> None:
        """Close SQLite connection if open."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SqliteCatalogRepository is not connected; call connect() first.")
        return self._conn

    async def init_schema(self) -> None:
        """Create catalog_records table and (entity_type, is_active, region) index."""
        conn = self._require_conn()
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS catalog_records (
                record_id TEXT PRIMARY KEY,
                entity_type TEXT NOT NULL,
                name TEXT NOT NULL,
                region TEXT,
                roaming_country TEXT,
                price_rub REAL,
                billing_period TEXT,
                ussd_code TEXT,
                effective_date TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                footnotes_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS idx_catalog_type_active_region
                ON catalog_records(entity_type, is_active, region);
            """
        )
        await conn.commit()

    async def insert_ignore_record(self, record: CatalogRecord) -> None:
        """Insert a catalog record only if record_id does not exist (never overwrites edits)."""
        conn = self._require_conn()
        await conn.execute(
            """
            INSERT OR IGNORE INTO catalog_records (
                record_id,
                entity_type,
                name,
                region,
                roaming_country,
                price_rub,
                billing_period,
                ussd_code,
                effective_date,
                is_active,
                footnotes_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.record_id,
                record.entity_type,
                record.name,
                record.region,
                record.roaming_country,
                record.price_rub,
                record.billing_period,
                record.ussd_code,
                record.effective_date,
                1 if record.is_active else 0,
                json.dumps(record.footnotes, ensure_ascii=False),
            ),
        )
        await conn.commit()

    async def upsert_record(self, record: CatalogRecord) -> None:
        """Insert or update a catalog record idempotently by record_id."""
        conn = self._require_conn()
        await conn.execute(
            """
            INSERT INTO catalog_records (
                record_id,
                entity_type,
                name,
                region,
                roaming_country,
                price_rub,
                billing_period,
                ussd_code,
                effective_date,
                is_active,
                footnotes_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(record_id) DO UPDATE SET
                entity_type = excluded.entity_type,
                name = excluded.name,
                region = excluded.region,
                roaming_country = excluded.roaming_country,
                price_rub = excluded.price_rub,
                billing_period = excluded.billing_period,
                ussd_code = excluded.ussd_code,
                effective_date = excluded.effective_date,
                is_active = excluded.is_active,
                footnotes_json = excluded.footnotes_json
            """,
            (
                record.record_id,
                record.entity_type,
                record.name,
                record.region,
                record.roaming_country,
                record.price_rub,
                record.billing_period,
                record.ussd_code,
                record.effective_date,
                1 if record.is_active else 0,
                json.dumps(record.footnotes, ensure_ascii=False),
            ),
        )
        await conn.commit()

    async def get_record(self, record_id: str) -> CatalogRecord | None:
        """Fetch a single catalog record by record_id."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT * FROM catalog_records WHERE record_id = ?",
            (record_id,),
        )
        row = await cursor.fetchone()
        return self._row_to_record(row) if row is not None else None

    async def create_record(self, record: CatalogRecord) -> CatalogRecord:
        """Insert a new catalog record strictly, raising DuplicateCatalogRecordError on clash."""
        conn = self._require_conn()
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                """
                INSERT INTO catalog_records (
                    record_id,
                    entity_type,
                    name,
                    region,
                    roaming_country,
                    price_rub,
                    billing_period,
                    ussd_code,
                    effective_date,
                    is_active,
                    footnotes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.record_id,
                    record.entity_type,
                    record.name,
                    record.region,
                    record.roaming_country,
                    record.price_rub,
                    record.billing_period,
                    record.ussd_code,
                    record.effective_date,
                    1 if record.is_active else 0,
                    json.dumps(record.footnotes, ensure_ascii=False),
                ),
            )
            await conn.commit()
        except sqlite3.IntegrityError as exc:
            if conn.in_transaction:
                await conn.rollback()
            raise DuplicateCatalogRecordError(record.record_id) from exc
        except Exception:
            if conn.in_transaction:
                await conn.rollback()
            raise
        return record

    async def list_records(
        self,
        *,
        entity_type: str | None = None,
        region: str | None = None,
        is_active: bool | None = None,
        query: str | None = None,
    ) -> list[CatalogRecord]:
        """List catalog records matching optional admin filters."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT * FROM catalog_records ORDER BY entity_type ASC, record_id ASC"
        )
        rows = await cursor.fetchall()
        records = [self._row_to_record(r) for r in rows]

        type_cf = entity_type.strip().casefold() if entity_type and entity_type.strip() else None
        reg_cf = normalize_region_name(region).casefold() if region and region.strip() else None
        q_cf = query.strip().casefold() if query and query.strip() else None

        filtered: list[CatalogRecord] = []
        for rec in records:
            if type_cf is not None and rec.entity_type.casefold() != type_cf:
                continue
            if reg_cf is not None:
                rec_reg = normalize_region_name(rec.region).casefold() if rec.region else ""
                if rec_reg != reg_cf:
                    continue
            if is_active is not None and rec.is_active != is_active:
                continue
            if q_cf is not None:
                haystack = " ".join(
                    [
                        rec.record_id,
                        rec.name,
                        rec.region or "",
                        rec.roaming_country or "",
                        rec.ussd_code or "",
                        " ".join(rec.footnotes),
                    ]
                ).casefold()
                if q_cf not in haystack:
                    continue
            filtered.append(rec)
        return filtered

    async def _fetch_by_type(
        self,
        entity_type: str,
        *,
        active_only: bool,
        as_of_date: date | None = None,
    ) -> list[CatalogRecord]:
        conn = self._require_conn()
        today_iso = (as_of_date or date.today()).isoformat()
        if active_only:
            cursor = await conn.execute(
                """
                SELECT * FROM catalog_records
                WHERE entity_type = ? AND is_active = 1 AND effective_date <= ?
                ORDER BY effective_date DESC, record_id ASC
                """,
                (entity_type, today_iso),
            )
        else:
            cursor = await conn.execute(
                """
                SELECT * FROM catalog_records
                WHERE entity_type = ?
                ORDER BY effective_date DESC, record_id ASC
                """,
                (entity_type,),
            )
        rows = await cursor.fetchall()
        return [self._row_to_record(r) for r in rows]

    async def find_tariff_price(
        self,
        tariff_name: str,
        region: str | None = None,
        *,
        active_only: bool = True,
    ) -> list[CatalogRecord]:
        """Find tariff records with strict exact normalized tariff_name match."""
        records = await self._fetch_by_type("tariff", active_only=active_only)
        needle = normalize_tariff_name(tariff_name)
        if not needle:
            return []
        norm_region = normalize_region_name(region).casefold() if region else None

        matched: list[CatalogRecord] = []
        for rec in records:
            if normalize_tariff_name(rec.name) != needle:
                continue
            if norm_region is not None:
                rec_reg = normalize_region_name(rec.region).casefold() if rec.region else ""
                if rec_reg != norm_region:
                    continue
            matched.append(rec)
        return matched

    async def find_roaming_rate(
        self,
        roaming_country: str | None = None,
        *,
        active_only: bool = True,
    ) -> list[CatalogRecord]:
        """Find roaming rate records matching optional roaming_country."""
        records = await self._fetch_by_type("roaming", active_only=active_only)
        if not roaming_country:
            return records
        target = roaming_country.strip().casefold()
        return [
            rec
            for rec in records
            if rec.roaming_country and rec.roaming_country.strip().casefold() == target
        ]

    async def find_ussd(
        self,
        query: str,
        *,
        active_only: bool = True,
    ) -> list[CatalogRecord]:
        """Find USSD command records matching query text or USSD code."""
        records = await self._fetch_by_type("ussd", active_only=active_only)
        q_cf = query.strip().casefold()
        if not q_cf:
            return records
        matched: list[CatalogRecord] = []
        for rec in records:
            if rec.ussd_code and rec.ussd_code.casefold() in q_cf:
                matched.append(rec)
                continue
            name_tokens = [tok for tok in rec.name.casefold().split() if len(tok) > 3]
            if any(tok in q_cf for tok in name_tokens) or q_cf in rec.name.casefold():
                matched.append(rec)
        return matched

    @staticmethod
    def _row_to_record(row: aiosqlite.Row) -> CatalogRecord:
        return CatalogRecord(
            record_id=str(row["record_id"]),
            entity_type=row["entity_type"],
            name=str(row["name"]),
            region=str(row["region"]) if row["region"] is not None else None,
            roaming_country=(
                str(row["roaming_country"]) if row["roaming_country"] is not None else None
            ),
            price_rub=float(row["price_rub"]) if row["price_rub"] is not None else None,
            billing_period=(
                str(row["billing_period"]) if row["billing_period"] is not None else None
            ),
            ussd_code=str(row["ussd_code"]) if row["ussd_code"] is not None else None,
            effective_date=str(row["effective_date"]),
            is_active=bool(row["is_active"]),
            footnotes=json.loads(str(row["footnotes_json"])),
        )


DEMO_CATALOG_RECORDS: list[CatalogRecord] = [
    CatalogRecord(
        record_id="tariff_svoy_ekb",
        entity_type="tariff",
        name="Свой",
        region="Свердловская область",
        price_rub=450.0,
        billing_period="30 дней",
        effective_date="2025-01-01",
        is_active=True,
        footnotes=[
            "Раздача интернета по Wi-Fi/USB включена в объёме до 5 ГБ/мес, далее 50 ₽/сутки."
        ],
    ),
    CatalogRecord(
        record_id="tariff_svoy_hmao",
        entity_type="tariff",
        name="Свой",
        region="ХМАО",
        price_rub=520.0,
        billing_period="30 дней",
        effective_date="2025-01-01",
        is_active=True,
        footnotes=[
            "Раздача интернета по Wi-Fi/USB включена в объёме до 5 ГБ/мес, далее 50 ₽/сутки."
        ],
    ),
    CatalogRecord(
        record_id="tariff_svoy_archive_2024",
        entity_type="tariff",
        name="Свой",
        region="Свердловская область",
        price_rub=350.0,
        billing_period="30 дней",
        effective_date="2024-01-01",
        is_active=False,
        footnotes=["Архивная версия тарифа «Свой», закрытая для подключений с 01.01.2024."],
    ),
    CatalogRecord(
        record_id="roaming_turkey",
        entity_type="roaming",
        name="Безлимитный интернет в роуминге — Турция",
        roaming_country="Турция",
        price_rub=390.0,
        billing_period="сутки (1 ГБ на высокой скорости)",
        effective_date="2025-02-01",
        is_active=True,
        footnotes=["Пакет продлевается автоматически при выходе в интернет на следующие сутки."],
    ),
    CatalogRecord(
        record_id="roaming_kazakhstan",
        entity_type="roaming",
        name="Интернет в роуминге — Казахстан",
        roaming_country="Казахстан",
        price_rub=250.0,
        billing_period="сутки (1 ГБ на высокой скорости)",
        effective_date="2025-02-01",
        is_active=True,
        footnotes=["Пакет продлевается автоматически при выходе в интернет на следующие сутки."],
    ),
    CatalogRecord(
        record_id="ussd_balance",
        entity_type="ussd",
        name="Проверка баланса счёта",
        ussd_code="*100#",
        price_rub=0.0,
        effective_date="2025-01-01",
        is_active=True,
        footnotes=["Запрос бесплатный в домашней сети и в роуминге."],
    ),
    CatalogRecord(
        record_id="ussd_packages",
        entity_type="ussd",
        name="Остаток пакетов интернета и минут",
        ussd_code="*104#",
        price_rub=0.0,
        effective_date="2025-01-01",
        is_active=True,
        footnotes=["Показывает актуальный остаток гигабайтов и минут по тарифу и опциям."],
    ),
    CatalogRecord(
        record_id="ussd_subscriptions",
        entity_type="ussd",
        name="Проверка и отключение платных подписок",
        ussd_code="*152#",
        price_rub=0.0,
        effective_date="2025-01-01",
        is_active=True,
        footnotes=["Отображает активные контент-подписки и позволяет отключить их."],
    ),
    CatalogRecord(
        record_id="pkg_internet_5gb",
        entity_type="option",
        name="Пакет интернета 5 ГБ",
        price_rub=90.0,
        billing_period="30 дней",
        effective_date="2025-01-01",
        is_active=True,
        footnotes=["Дополнительный пакет 5 ГБ интернета на 30 дней."],
    ),
    CatalogRecord(
        record_id="pkg_internet_10gb",
        entity_type="option",
        name="Пакет интернета 10 ГБ",
        price_rub=150.0,
        billing_period="30 дней",
        effective_date="2025-01-01",
        is_active=True,
        footnotes=["Дополнительный пакет 10 ГБ интернета на 30 дней."],
    ),
    CatalogRecord(
        record_id="opt_content_block",
        entity_type="option",
        name="Запрет платного контента",
        price_rub=0.0,
        billing_period="бессрочно",
        effective_date="2025-01-01",
        is_active=True,
        footnotes=["Бесплатная блокировка подключения платных контент-подписок."],
    ),
    CatalogRecord(
        record_id="opt_promised_payment",
        entity_type="option",
        name="Обещанный платёж 300 ₽",
        price_rub=30.0,
        billing_period="3 дня",
        effective_date="2025-01-01",
        is_active=True,
        footnotes=["Зачисление 300 ₽ на 3 дня; комиссия 30 ₽ списывается при погашении."],
    ),
]


async def seed_demo_catalog(repo: SqliteCatalogRepository) -> None:
    """Idempotently seed demo catalog using INSERT OR IGNORE so existing rows stay intact."""
    for record in DEMO_CATALOG_RECORDS:
        await repo.insert_ignore_record(record)
