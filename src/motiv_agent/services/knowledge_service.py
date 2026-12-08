"""KnowledgeService combining SQLite catalog, HybridRetriever, and deterministic grounding."""

from __future__ import annotations

import re
from datetime import date

from motiv_agent.domain.schemas import (
    CatalogRecord,
    ExtractedSlots,
    GeoContext,
    GroundingResult,
    GroundingStatus,
    OperationType,
    RetrievalFilters,
    RetrievedChunk,
)
from motiv_agent.ports import CatalogPort, RetrieverPort
from motiv_agent.repositories.catalog_repo import normalize_region_name, normalize_tariff_name

_USSD_CODE_RE = re.compile(r"\*[0-9*#]+#")


class KnowledgeService:
    """Orchestrates CatalogPort and RetrieverPort with deterministic metadata validation."""

    def __init__(self, catalog: CatalogPort, retriever: RetrieverPort) -> None:
        self._catalog = catalog
        self._retriever = retriever

    async def query_knowledge(
        self,
        *,
        operation: OperationType,
        query: str,
        slots: ExtractedSlots,
        geo_context: GeoContext,
        known_tariff: str | None = None,
    ) -> GroundingResult:
        """Fetch catalog records and/or KB chunks and enforce strict grounding checks."""
        if operation == OperationType.CHECK_TARIFF_PRICE:
            return await self._handle_tariff_price(
                query=query,
                slots=slots,
                geo_context=geo_context,
                known_tariff=known_tariff,
            )

        if operation == OperationType.CHECK_ROAMING_PRICE:
            return await self._handle_roaming_price(
                query=query,
                slots=slots,
                geo_context=geo_context,
            )

        return await self._handle_faq_instruction(
            query=query,
            slots=slots,
            geo_context=geo_context,
        )

    async def _handle_tariff_price(
        self,
        *,
        query: str,
        slots: ExtractedSlots,
        geo_context: GeoContext,
        known_tariff: str | None,
    ) -> GroundingResult:
        tariff_name = slots.tariff_name or known_tariff
        if not tariff_name:
            return GroundingResult(
                status=GroundingStatus.MISSING_SLOT,
                missing_slot="tariff_name",
                reason="Не указано название тарифа.",
            )

        all_active_tariff = await self._catalog.find_tariff_price(
            tariff_name,
            region=None,
            active_only=True,
        )
        # Never fall back to general KB/FAQ chunks when tariff does not exist in CatalogPort.
        if not all_active_tariff:
            return GroundingResult(
                status=GroundingStatus.NO_GROUNDED_DATA,
                reason=f"Актуальный тариф «{tariff_name}» не найден в справочнике.",
            )

        home_region = slots.home_region or geo_context.home_region
        if not home_region:
            distinct_prices = {rec.price_rub for rec in all_active_tariff}
            distinct_regions = {rec.region for rec in all_active_tariff if rec.region}
            if len(distinct_regions) > 1 or len(distinct_prices) > 1:
                return GroundingResult(
                    status=GroundingStatus.MISSING_SLOT,
                    missing_slot="home_region",
                    reason="Стоимость тарифа зависит от домашнего региона подключения SIM.",
                )

        matched_records = await self._catalog.find_tariff_price(
            tariff_name,
            region=home_region,
            active_only=True,
        )
        if not matched_records:
            return GroundingResult(
                status=GroundingStatus.NO_GROUNDED_DATA,
                reason=f"Нет актуальной цены для тарифа «{tariff_name}» в регионе «{home_region}».",
            )

        matched_chunks = await self._retriever.retrieve(
            query,
            RetrievalFilters(tariff=tariff_name, region=home_region, active_only=True),
            top_k=5,
        )
        return self.validate_grounding(
            operation=OperationType.CHECK_TARIFF_PRICE,
            records=matched_records,
            chunks=matched_chunks,
            home_region=home_region,
            roaming_country=None,
            tariff_name=tariff_name,
        )

    async def _handle_roaming_price(
        self,
        *,
        query: str,
        slots: ExtractedSlots,
        geo_context: GeoContext,
    ) -> GroundingResult:
        del query
        # Critical invariant: never substitute home_region into roaming_country.
        roaming_country = slots.roaming_country or geo_context.roaming_country
        if not roaming_country:
            return GroundingResult(
                status=GroundingStatus.MISSING_SLOT,
                missing_slot="roaming_country",
                reason="Для расчёта роуминга требуется указать страну поездки.",
            )

        records = await self._catalog.find_roaming_rate(roaming_country, active_only=True)
        # Never fall back to general FAQ chunks when roaming country is absent in CatalogPort.
        if not records:
            return GroundingResult(
                status=GroundingStatus.NO_GROUNDED_DATA,
                reason=f"Актуальный тариф роуминга для страны «{roaming_country}» не найден.",
            )

        return self.validate_grounding(
            operation=OperationType.CHECK_ROAMING_PRICE,
            records=records,
            chunks=[],
            home_region=None,
            roaming_country=roaming_country,
        )

    async def _handle_faq_instruction(
        self,
        *,
        query: str,
        slots: ExtractedSlots,
        geo_context: GeoContext,
    ) -> GroundingResult:
        ussd_match = _USSD_CODE_RE.search(query)
        ussd_query = slots.ussd_query or (ussd_match.group(0) if ussd_match else query)
        ussd_records = await self._catalog.find_ussd(ussd_query, active_only=True)

        home_region = slots.home_region or geo_context.home_region
        filters = RetrievalFilters(
            tariff=slots.tariff_name,
            region=home_region,
            roaming_country=slots.roaming_country or geo_context.roaming_country,
            active_only=True,
        )
        chunks = await self._retriever.retrieve(query, filters, top_k=5)
        return self.validate_grounding(
            operation=OperationType.GET_FAQ_INSTRUCTION,
            records=ussd_records,
            chunks=chunks,
            home_region=home_region,
            roaming_country=slots.roaming_country or geo_context.roaming_country,
            tariff_name=slots.tariff_name,
        )

    def validate_grounding(
        self,
        *,
        operation: OperationType,
        records: list[CatalogRecord],
        chunks: list[RetrievedChunk],
        home_region: str | None,
        roaming_country: str | None,
        tariff_name: str | None = None,
        as_of_date: date | None = None,
    ) -> GroundingResult:
        """Deterministically filter inactive/future/mismatched data and preserve footnotes."""
        today_iso = (as_of_date or date.today()).isoformat()
        norm_home = normalize_region_name(home_region).casefold() if home_region else None
        norm_roaming = roaming_country.strip().casefold() if roaming_country else None
        norm_tariff = normalize_tariff_name(tariff_name) if tariff_name else None

        if operation == OperationType.CHECK_TARIFF_PRICE and norm_home is None:
            return GroundingResult(
                status=GroundingStatus.MISSING_SLOT,
                missing_slot="home_region",
                reason="Не указан домашний регион для проверки цены тарифа.",
            )
        if operation == OperationType.CHECK_ROAMING_PRICE and norm_roaming is None:
            return GroundingResult(
                status=GroundingStatus.MISSING_SLOT,
                missing_slot="roaming_country",
                reason="Не указана страна поездки для проверки роуминга.",
            )

        valid_records: list[CatalogRecord] = []
        for rec in records:
            if not rec.is_active or rec.effective_date > today_iso:
                continue
            if operation == OperationType.CHECK_TARIFF_PRICE:
                if norm_tariff is not None and normalize_tariff_name(rec.name) != norm_tariff:
                    continue
                if norm_home is not None:
                    rec_reg = normalize_region_name(rec.region).casefold() if rec.region else ""
                    if rec_reg != norm_home:
                        continue
            if operation == OperationType.CHECK_ROAMING_PRICE and norm_roaming is not None:
                rec_country = (
                    rec.roaming_country.strip().casefold() if rec.roaming_country else ""
                )
                if rec_country != norm_roaming:
                    continue
            valid_records.append(rec)

        valid_chunks: list[RetrievedChunk] = []
        for chunk in chunks:
            meta = chunk.metadata
            if not meta.is_active or meta.effective_from > today_iso:
                continue
            if meta.valid_until is not None and meta.valid_until < today_iso:
                continue
            if operation == OperationType.CHECK_TARIFF_PRICE and (
                not meta.tariff
                or (
                    norm_tariff is not None
                    and normalize_tariff_name(meta.tariff) != norm_tariff
                )
            ):
                continue
            if operation == OperationType.CHECK_ROAMING_PRICE and (
                not meta.roaming_country or meta.roaming_country.strip().casefold() != norm_roaming
            ):
                continue
            if (
                norm_home is not None
                and meta.region is not None
                and normalize_region_name(meta.region).casefold() != norm_home
            ):
                continue
            if (
                norm_roaming is not None
                and meta.roaming_country is not None
                and meta.roaming_country.strip().casefold() != norm_roaming
            ):
                continue
            valid_chunks.append(chunk)

        if not valid_records and not valid_chunks:
            return GroundingResult(
                status=GroundingStatus.NO_GROUNDED_DATA,
                reason="Нет актуальных проверенных записей каталога или базы знаний по запросу.",
            )

        footnotes: list[str] = []
        for rec in valid_records:
            for note in rec.footnotes:
                if note not in footnotes:
                    footnotes.append(note)
        for chunk in valid_chunks:
            for note in chunk.metadata.footnotes:
                if note not in footnotes:
                    footnotes.append(note)

        summary = self._format_grounded_summary(
            records=valid_records,
            chunks=valid_chunks,
            footnotes=footnotes,
        )
        return GroundingResult(
            status=GroundingStatus.GROUNDED,
            catalog_records=valid_records,
            chunks=valid_chunks,
            footnotes=footnotes,
            summary_text=summary,
        )

    @staticmethod
    def _format_grounded_summary(
        *,
        records: list[CatalogRecord],
        chunks: list[RetrievedChunk],
        footnotes: list[str],
    ) -> str:
        parts: list[str] = []
        for rec in records:
            if rec.entity_type == "tariff":
                price_part = f"{rec.price_rub:.0f} ₽" if rec.price_rub is not None else "по запросу"
                period_part = f" за {rec.billing_period}" if rec.billing_period else ""
                region_part = f" ({rec.region})" if rec.region else ""
                parts.append(
                    f"Тариф «{rec.name}»{region_part}: {price_part}{period_part} "
                    f"(действует с {rec.effective_date})."
                )
            elif rec.entity_type == "roaming":
                price_part = f"{rec.price_rub:.0f} ₽" if rec.price_rub is not None else "по запросу"
                period_part = f" / {rec.billing_period}" if rec.billing_period else ""
                parts.append(
                    f"{rec.name} ({rec.roaming_country}): {price_part}{period_part}."
                )
            elif rec.entity_type == "ussd":
                code = rec.ussd_code or ""
                parts.append(f"USSD-команда {code}: {rec.name}.")

        if chunks:
            top_chunk = chunks[0]
            parts.append(f"{top_chunk.title}: {top_chunk.text}")

        if footnotes:
            parts.append("Примечание: " + " ".join(footnotes))

        return "\n".join(parts)
