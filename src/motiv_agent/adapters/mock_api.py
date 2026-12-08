"""Mock adapters for operator BillingPort and TicketPort with fault injection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal

from motiv_agent.domain.schemas import (
    ActivateOptionResult,
    ActiveSubscription,
    BillingCharge,
    HandoffPayload,
    NetworkIncident,
    OperationStatusEnum,
    OperationStatusResult,
    OptionOffer,
    PackageRemainders,
    PaymentMatchStatus,
    PaymentReconciliationResult,
    PaymentRecord,
    SubscriberProfile,
    TicketResult,
)
from motiv_agent.ports import CatalogPort
from motiv_agent.repositories.catalog_repo import normalize_region_name


@dataclass
class _MockSubscriberRecord:
    msisdn: str
    home_region: str
    tariff_id: str
    tariff_name: str
    balance_rub: float
    sim_status: Literal["ACTIVE", "BLOCKED_DEBT", "BLOCKED_USER", "BLOCKED_LOST"] = "ACTIVE"
    block_reason: str | None = None
    active_options: list[str] = field(default_factory=list)
    charges: list[BillingCharge] = field(default_factory=list)
    payments: list[PaymentRecord] = field(default_factory=list)
    remainders: PackageRemainders = field(
        default_factory=lambda: PackageRemainders(
            gb_left=12.5,
            gb_total=30.0,
            minutes_left=420,
            sms_left=50,
            speed_throttled=False,
        )
    )
    subscriptions: list[ActiveSubscription] = field(default_factory=list)
    content_block_enabled: bool = False


@dataclass
class _MockOperationRecord:
    idempotency_key: str
    msisdn: str
    option_id: str
    status: OperationStatusEnum
    charged_rub: float
    new_balance_rub: float
    detail: str


DEFAULT_SUBSCRIBER_MSISDN = "+79990001122"


class MockBillingAdapter:
    """In-memory operator billing mock supporting lost-response TimeoutError simulation."""

    def __init__(
        self,
        *,
        simulate_lost_response: bool = False,
        simulate_pending_activation: bool = False,
        simulate_sms_error: bool = False,
        default_otp: str = "4829",
        catalog: CatalogPort | None = None,
    ) -> None:
        self.simulate_lost_response = simulate_lost_response
        self.simulate_pending_activation = simulate_pending_activation
        self.simulate_sms_error = simulate_sms_error
        self.default_otp = default_otp
        self._catalog: CatalogPort | None = catalog
        self._price_overrides: dict[str, float] = {}
        self._network_incidents: dict[str, list[NetworkIncident]] = {}

        self.activation_count: int = 0
        self.charge_count: int = 0
        self.activate_call_count: int = 0
        self.status_check_count: int = 0
        self.send_otp_count: int = 0
        self.reconcile_call_count: int = 0
        self.reconcile_queried_msisdns: list[str] = []

        now = datetime.now(UTC)
        self._subscribers: dict[str, _MockSubscriberRecord] = {
            DEFAULT_SUBSCRIBER_MSISDN: _MockSubscriberRecord(
                msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                home_region="Свердловская область",
                tariff_id="tariff_svoy",
                tariff_name="Тариф Свой",
                balance_rub=500.0,
                sim_status="ACTIVE",
                active_options=["base_volte"],
                charges=[
                    BillingCharge(
                        charge_id="chg_001",
                        amount_rub=308.0,
                        description="Абонентская плата по тарифу «Свой» за месяц",
                        charged_at=now - timedelta(hours=6),
                        status="POSTED",
                    ),
                ],
                payments=[
                    PaymentRecord(
                        payment_id="pay_001",
                        msisdn=DEFAULT_SUBSCRIBER_MSISDN,
                        amount_rub=500.0,
                        paid_at=now - timedelta(days=2),
                        status="CREDITED",
                        transaction_id="TXN-INIT-001",
                    ),
                ],
            ),
            "+79990002233": _MockSubscriberRecord(
                msisdn="+79990002233",
                home_region="Курганская область",
                tariff_id="tariff_svoy",
                tariff_name="Тариф Свой",
                balance_rub=-45.0,
                sim_status="BLOCKED_DEBT",
                block_reason="Добровольно-финансовая блокировка из-за задолженности -45.00 руб.",
                active_options=[],
                remainders=PackageRemainders(
                    gb_left=5.0,
                    gb_total=30.0,
                    minutes_left=200,
                    sms_left=20,
                    speed_throttled=False,
                ),
            ),
            "+79990003344": _MockSubscriberRecord(
                msisdn="+79990003344",
                home_region="Свердловская область",
                tariff_id="tariff_svoy",
                tariff_name="Тариф Свой",
                balance_rub=350.0,
                sim_status="ACTIVE",
                active_options=["base_volte"],
                remainders=PackageRemainders(
                    gb_left=0.0,
                    gb_total=30.0,
                    minutes_left=320,
                    sms_left=40,
                    speed_throttled=True,
                ),
            ),
            "+79990004455": _MockSubscriberRecord(
                msisdn="+79990004455",
                home_region="Свердловская область",
                tariff_id="tariff_svoy",
                tariff_name="Тариф Свой",
                balance_rub=180.0,
                sim_status="ACTIVE",
                active_options=["base_volte"],
                charges=[
                    BillingCharge(
                        charge_id="chg_sub_001",
                        amount_rub=15.0,
                        description="Ежедневное списание по контент-подписке «Гороскоп Про»",
                        charged_at=now - timedelta(hours=4),
                        status="POSTED",
                    ),
                ],
                subscriptions=[
                    ActiveSubscription(
                        subscription_id="sub_horoscope_daily",
                        title="Гороскоп Про",
                        price_rub_per_day=15.0,
                        provider="ООО Контент-Партнёр",
                        activated_at=now - timedelta(days=5),
                    ),
                ],
            ),
        }

        self._offers: dict[str, OptionOffer] = {
            "pkg_internet_10gb": OptionOffer(
                option_id="pkg_internet_10gb",
                offer_id="offer_pkg_internet_10gb_v1",
                title="Пакет интернета 10 ГБ",
                price_rub=150.0,
                billing_period="30 дней",
                description="Дополнительный пакет 10 ГБ мобильного интернета на 30 дней.",
            ),
            "pkg_internet_5gb": OptionOffer(
                option_id="pkg_internet_5gb",
                offer_id="offer_pkg_internet_5gb_v1",
                title="Пакет интернета 5 ГБ",
                price_rub=90.0,
                billing_period="30 дней",
                description="Дополнительный пакет 5 ГБ мобильного интернета на 30 дней.",
            ),
            "opt_content_block": OptionOffer(
                option_id="opt_content_block",
                offer_id="offer_opt_content_block_v1",
                title="Запрет платного контента",
                price_rub=0.0,
                billing_period="бессрочно",
                description="Бесплатная блокировка подключения платных контент-подписок.",
            ),
            "opt_promised_payment": OptionOffer(
                option_id="opt_promised_payment",
                offer_id="offer_opt_promised_payment_v1",
                title="Обещанный платёж 300 ₽",
                price_rub=30.0,
                billing_period="3 дня",
                description="Временное пополнение баланса на 300 ₽ сроком на 3 дня.",
            ),
        }

        self._otp_challenges: dict[tuple[str, str], str] = {}
        self._operations: dict[str, _MockOperationRecord] = {}

    def attach_catalog(self, catalog: CatalogPort) -> None:
        """Attach CatalogPort so dynamically created admin catalog options execute cleanly."""
        self._catalog = catalog

    def set_network_incidents(
        self,
        region: str,
        incidents: list[NetworkIncident],
    ) -> None:
        """Seed active network incidents for a region in tests."""
        norm = normalize_region_name(region).casefold()
        self._network_incidents[norm] = list(incidents)

    def register_subscriber(
        self,
        msisdn: str,
        *,
        home_region: str = "Свердловская область (Екатеринбург)",
        tariff_id: str = "tariff_svoy",
        tariff_name: str = "Тариф Свой",
        balance_rub: float = 500.0,
        sim_status: Literal["ACTIVE", "BLOCKED_DEBT", "BLOCKED_USER", "BLOCKED_LOST"] = "ACTIVE",
        block_reason: str | None = None,
        charges: list[BillingCharge] | None = None,
        remainders: PackageRemainders | None = None,
        subscriptions: list[ActiveSubscription] | None = None,
    ) -> None:
        """Seed or overwrite a subscriber record for tests."""
        self._subscribers[msisdn] = _MockSubscriberRecord(
            msisdn=msisdn,
            home_region=home_region,
            tariff_id=tariff_id,
            tariff_name=tariff_name,
            balance_rub=balance_rub,
            sim_status=sim_status,
            block_reason=block_reason,
            charges=charges or [],
            remainders=remainders
            or PackageRemainders(
                gb_left=12.5,
                gb_total=30.0,
                minutes_left=420,
                sms_left=50,
                speed_throttled=False,
            ),
            subscriptions=subscriptions or [],
        )

    def _get_sub(self, msisdn: str) -> _MockSubscriberRecord:
        sub = self._subscribers.get(msisdn)
        if sub is None:
            raise LookupError(f"Subscriber {msisdn!r} not found in mock billing.")
        return sub

    async def get_subscriber_profile(self, msisdn: str) -> SubscriberProfile:
        """Return live subscriber profile strictly for the supplied MSISDN."""
        sub = self._get_sub(msisdn)
        return SubscriberProfile(
            msisdn=sub.msisdn,
            home_region=sub.home_region,
            tariff_id=sub.tariff_id,
            tariff_name=sub.tariff_name,
            balance_rub=sub.balance_rub,
            sim_status=sub.sim_status,
            block_reason=sub.block_reason,
            active_options=list(sub.active_options),
            fetched_at=datetime.now(UTC),
        )

    async def get_recent_charges(self, msisdn: str, limit: int = 10) -> list[BillingCharge]:
        """Return recent charges for the supplied MSISDN."""
        sub = self._get_sub(msisdn)
        ordered = sorted(sub.charges, key=lambda c: c.charged_at, reverse=True)
        return ordered[:limit]

    async def get_package_remainders(self, msisdn: str) -> PackageRemainders:
        """Return remaining data/voice/SMS allowances strictly for msisdn."""
        sub = self._get_sub(msisdn)
        return sub.remainders.model_copy(deep=True)

    async def get_active_subscriptions(self, msisdn: str) -> list[ActiveSubscription]:
        """Return active paid content subscriptions strictly for msisdn."""
        sub = self._get_sub(msisdn)
        return [s.model_copy(deep=True) for s in sub.subscriptions]

    async def get_network_incidents(self, region: str) -> list[NetworkIncident]:
        """Return active network incidents matching the normalized region."""
        norm = normalize_region_name(region).casefold()
        return [inc.model_copy(deep=True) for inc in self._network_incidents.get(norm, [])]

    async def _resolve_offer(self, option_id: str) -> OptionOffer | None:
        override = self._price_overrides.get(option_id)
        if override is not None and option_id in self._offers:
            return self._offers[option_id]
        if self._catalog is not None:
            rec = await self._catalog.get_record(option_id)
            if rec is not None and rec.entity_type == "option" and rec.is_active:
                base_price = rec.price_rub if rec.price_rub is not None else 0.0
                return OptionOffer(
                    option_id=rec.record_id,
                    offer_id=f"offer:{rec.record_id}:{rec.effective_date}",
                    title=rec.name,
                    price_rub=override if override is not None else base_price,
                    billing_period=rec.billing_period or "30 дней",
                    description=" ".join(rec.footnotes),
                )
        return self._offers.get(option_id)

    async def get_option_offer(self, option_id: str) -> OptionOffer | None:
        """Return exact option offer pricing and period."""
        return await self._resolve_offer(option_id)

    async def send_otp(self, msisdn: str, action_id: str) -> str:
        """Record an OTP challenge and increment send_otp_count (or raise if configured)."""
        self.send_otp_count += 1
        if self.simulate_sms_error:
            raise RuntimeError("SMS gateway temporarily unavailable.")
        self._otp_challenges[(msisdn, action_id)] = self.default_otp
        return f"otp_ref:{action_id}"

    async def verify_otp(self, msisdn: str, action_id: str, otp_code: str) -> bool:
        """Verify supplied OTP code against the challenge for (msisdn, action_id)."""
        expected = self._otp_challenges.get((msisdn, action_id))
        if expected is None:
            return False
        return otp_code.strip() == expected

    def set_option_price(self, option_id: str, new_price_rub: float) -> None:
        """Mutate current option price in mock billing to simulate price drift."""
        self._price_overrides[option_id] = new_price_rub
        offer = self._offers.get(option_id)
        if offer is not None:
            self._offers[option_id] = offer.model_copy(update={"price_rub": new_price_rub})

    async def activate_option(
        self,
        msisdn: str,
        option_id: str,
        idempotency_key: str,
        offer_id: str,
        expected_price_rub: float,
    ) -> ActivateOptionResult:
        """Idempotently apply option & debit balance after verifying expected_price_rub."""
        self.activate_call_count += 1
        existing = self._operations.get(idempotency_key)
        if existing is not None:
            if self.simulate_lost_response:
                raise TimeoutError("Simulated lost billing response after idempotent commit.")
            return ActivateOptionResult(
                idempotency_key=existing.idempotency_key,
                option_id=existing.option_id,
                offer_id=offer_id,
                status=existing.status,
                charged_rub=existing.charged_rub,
                new_balance_rub=existing.new_balance_rub,
                detail=existing.detail,
            )

        sub = self._get_sub(msisdn)
        offer = await self._resolve_offer(option_id)
        if offer is None:
            raise ValueError(f"Unknown option_id {option_id!r}.")

        if abs(offer.price_rub - expected_price_rub) > 0.001:
            return ActivateOptionResult(
                idempotency_key=idempotency_key,
                option_id=option_id,
                offer_id=offer_id,
                status=OperationStatusEnum.PRICE_CHANGED,
                charged_rub=0.0,
                new_balance_rub=sub.balance_rub,
                current_price_rub=offer.price_rub,
                detail=(
                    f"Цена опции изменилась: ожидалось {expected_price_rub:.0f} руб., "
                    f"актуальная цена {offer.price_rub:.0f} руб."
                ),
            )

        if self.simulate_pending_activation:
            pending_rec = _MockOperationRecord(
                idempotency_key=idempotency_key,
                msisdn=msisdn,
                option_id=option_id,
                status=OperationStatusEnum.PENDING,
                charged_rub=0.0,
                new_balance_rub=sub.balance_rub,
                detail="Заявка принята биллингом в обработку.",
            )
            self._operations[idempotency_key] = pending_rec
            return ActivateOptionResult(
                idempotency_key=idempotency_key,
                option_id=option_id,
                offer_id=offer_id,
                status=OperationStatusEnum.PENDING,
                charged_rub=0.0,
                new_balance_rub=sub.balance_rub,
                detail=pending_rec.detail,
            )

        if sub.balance_rub < offer.price_rub:
            raise ValueError(f"Insufficient balance for {msisdn!r}.")

        if option_id not in sub.active_options:
            sub.active_options.append(option_id)
        self.activation_count += 1

        sub.balance_rub -= offer.price_rub
        self.charge_count += 1
        sub.charges.append(
            BillingCharge(
                charge_id=f"chg_act_{self.charge_count}",
                amount_rub=offer.price_rub,
                description=f"Подключение опции «{offer.title}»",
                charged_at=datetime.now(UTC),
                status="POSTED",
            )
        )

        record = _MockOperationRecord(
            idempotency_key=idempotency_key,
            msisdn=msisdn,
            option_id=option_id,
            status=OperationStatusEnum.COMPLETED,
            charged_rub=offer.price_rub,
            new_balance_rub=sub.balance_rub,
            detail=f"Опция «{offer.title}» подключена, списано {offer.price_rub:.2f} руб.",
        )
        self._operations[idempotency_key] = record

        if self.simulate_lost_response:
            raise TimeoutError("Simulated lost billing response after billing commit.")

        return ActivateOptionResult(
            idempotency_key=idempotency_key,
            option_id=option_id,
            offer_id=offer_id,
            status=OperationStatusEnum.COMPLETED,
            charged_rub=offer.price_rub,
            new_balance_rub=sub.balance_rub,
            detail=record.detail,
        )

    async def deactivate_option(
        self,
        msisdn: str,
        option_id: str,
        idempotency_key: str,
    ) -> ActivateOptionResult:
        """Idempotently deactivate an active option or paid subscription."""
        self.activate_call_count += 1
        existing = self._operations.get(idempotency_key)
        if existing is not None:
            if self.simulate_lost_response:
                raise TimeoutError("Simulated lost billing response after idempotent commit.")
            return ActivateOptionResult(
                idempotency_key=existing.idempotency_key,
                option_id=existing.option_id,
                offer_id=f"deactivate:{existing.option_id}",
                status=existing.status,
                charged_rub=existing.charged_rub,
                new_balance_rub=existing.new_balance_rub,
                detail=existing.detail,
            )

        sub = self._get_sub(msisdn)
        if self.simulate_pending_activation:
            pending_rec = _MockOperationRecord(
                idempotency_key=idempotency_key,
                msisdn=msisdn,
                option_id=option_id,
                status=OperationStatusEnum.PENDING,
                charged_rub=0.0,
                new_balance_rub=sub.balance_rub,
                detail="Заявка на отключение принята в обработку.",
            )
            self._operations[idempotency_key] = pending_rec
            return ActivateOptionResult(
                idempotency_key=idempotency_key,
                option_id=option_id,
                offer_id=f"deactivate:{option_id}",
                status=OperationStatusEnum.PENDING,
                charged_rub=0.0,
                new_balance_rub=sub.balance_rub,
                detail=pending_rec.detail,
            )

        removed_title = option_id
        remaining_subs: list[ActiveSubscription] = []
        for s in sub.subscriptions:
            if s.subscription_id == option_id or s.title.casefold() == option_id.casefold():
                removed_title = s.title
            else:
                remaining_subs.append(s)
        sub.subscriptions = remaining_subs
        if option_id in sub.active_options:
            sub.active_options.remove(option_id)
        self.activation_count += 1

        detail = f"Опция/подписка «{removed_title}» отключена."
        record = _MockOperationRecord(
            idempotency_key=idempotency_key,
            msisdn=msisdn,
            option_id=option_id,
            status=OperationStatusEnum.COMPLETED,
            charged_rub=0.0,
            new_balance_rub=sub.balance_rub,
            detail=detail,
        )
        self._operations[idempotency_key] = record
        if self.simulate_lost_response:
            raise TimeoutError("Simulated lost billing response after deactivate commit.")
        return ActivateOptionResult(
            idempotency_key=idempotency_key,
            option_id=option_id,
            offer_id=f"deactivate:{option_id}",
            status=OperationStatusEnum.COMPLETED,
            charged_rub=0.0,
            new_balance_rub=sub.balance_rub,
            detail=detail,
        )

    async def enable_content_block(
        self,
        msisdn: str,
        idempotency_key: str,
    ) -> ActivateOptionResult:
        """Idempotently enable free paid-content block for subscriber."""
        return await self.activate_option(
            msisdn=msisdn,
            option_id="opt_content_block",
            idempotency_key=idempotency_key,
            offer_id="offer_opt_content_block_v1",
            expected_price_rub=0.0,
        )

    async def activate_promised_payment(
        self,
        msisdn: str,
        idempotency_key: str,
        offer_id: str,
        expected_price_rub: float,
    ) -> ActivateOptionResult:
        """Idempotently credit 300 RUB promised payment, charge fee, and lift debt block."""
        self.activate_call_count += 1
        existing = self._operations.get(idempotency_key)
        if existing is not None:
            if self.simulate_lost_response:
                raise TimeoutError("Simulated lost billing response after idempotent commit.")
            return ActivateOptionResult(
                idempotency_key=existing.idempotency_key,
                option_id=existing.option_id,
                offer_id=offer_id,
                status=existing.status,
                charged_rub=existing.charged_rub,
                new_balance_rub=existing.new_balance_rub,
                detail=existing.detail,
            )

        sub = self._get_sub(msisdn)
        offer = await self._resolve_offer("opt_promised_payment")
        if offer is None:
            raise ValueError("Unknown option_id 'opt_promised_payment'.")

        if abs(offer.price_rub - expected_price_rub) > 0.001:
            return ActivateOptionResult(
                idempotency_key=idempotency_key,
                option_id="opt_promised_payment",
                offer_id=offer_id,
                status=OperationStatusEnum.PRICE_CHANGED,
                charged_rub=0.0,
                new_balance_rub=sub.balance_rub,
                current_price_rub=offer.price_rub,
                detail=(
                    f"Комиссия изменилась: ожидалось {expected_price_rub:.0f} руб., "
                    f"актуальная комиссия {offer.price_rub:.0f} руб."
                ),
            )

        if self.simulate_pending_activation:
            pending_rec = _MockOperationRecord(
                idempotency_key=idempotency_key,
                msisdn=msisdn,
                option_id="opt_promised_payment",
                status=OperationStatusEnum.PENDING,
                charged_rub=0.0,
                new_balance_rub=sub.balance_rub,
                detail="Заявка на обещанный платёж принята в обработку.",
            )
            self._operations[idempotency_key] = pending_rec
            return ActivateOptionResult(
                idempotency_key=idempotency_key,
                option_id="opt_promised_payment",
                offer_id=offer_id,
                status=OperationStatusEnum.PENDING,
                charged_rub=0.0,
                new_balance_rub=sub.balance_rub,
                detail=pending_rec.detail,
            )

        sub.balance_rub = sub.balance_rub + 300.0 - offer.price_rub
        if sub.sim_status == "BLOCKED_DEBT" and sub.balance_rub > 0:
            sub.sim_status = "ACTIVE"
            sub.block_reason = None
        if "opt_promised_payment" not in sub.active_options:
            sub.active_options.append("opt_promised_payment")
        self.activation_count += 1
        self.charge_count += 1
        sub.charges.append(
            BillingCharge(
                charge_id=f"chg_pp_{self.charge_count}",
                amount_rub=offer.price_rub,
                description="Комиссия за услугу «Обещанный платёж 300 ₽»",
                charged_at=datetime.now(UTC),
                status="POSTED",
            )
        )

        detail = (
            f"Обещанный платёж на 300 руб. активирован (комиссия {offer.price_rub:.0f} руб.), "
            f"баланс: {sub.balance_rub:.2f} руб."
        )
        record = _MockOperationRecord(
            idempotency_key=idempotency_key,
            msisdn=msisdn,
            option_id="opt_promised_payment",
            status=OperationStatusEnum.COMPLETED,
            charged_rub=offer.price_rub,
            new_balance_rub=sub.balance_rub,
            detail=detail,
        )
        self._operations[idempotency_key] = record
        if self.simulate_lost_response:
            raise TimeoutError("Simulated lost billing response after promised payment commit.")
        return ActivateOptionResult(
            idempotency_key=idempotency_key,
            option_id="opt_promised_payment",
            offer_id=offer_id,
            status=OperationStatusEnum.COMPLETED,
            charged_rub=offer.price_rub,
            new_balance_rub=sub.balance_rub,
            detail=detail,
        )

    async def get_operation_status(self, idempotency_key: str) -> OperationStatusResult:
        """Return actual committed status for idempotency_key (COMPLETED / PENDING / NOT_FOUND)."""
        self.status_check_count += 1
        record = self._operations.get(idempotency_key)
        if record is None:
            return OperationStatusResult(
                idempotency_key=idempotency_key,
                status=OperationStatusEnum.NOT_FOUND,
            )
        return OperationStatusResult(
            idempotency_key=record.idempotency_key,
            status=record.status,
            option_id=record.option_id,
            charged_rub=record.charged_rub,
            detail=record.detail,
        )

    def set_operation_status(
        self,
        idempotency_key: str,
        status: OperationStatusEnum,
    ) -> None:
        """Override an operation's status in mock billing for retry/pending tests."""
        record = self._operations.get(idempotency_key)
        if record is not None:
            record.status = status

    async def find_payments(
        self,
        msisdn: str,
        amount_rub: float | None = None,
    ) -> list[PaymentRecord]:
        """Search payment records strictly by authenticated MSISDN."""
        sub = self._get_sub(msisdn)
        if amount_rub is None:
            return list(sub.payments)
        return [p for p in sub.payments if abs(p.amount_rub - amount_rub) < 0.01]

    def set_payments(self, msisdn: str, payments: list[PaymentRecord]) -> None:
        """Replace payment history for a subscriber in tests."""
        sub = self._get_sub(msisdn)
        sub.payments = list(payments)

    def add_payment(self, msisdn: str, payment: PaymentRecord) -> None:
        """Append a payment record to a subscriber in tests."""
        sub = self._get_sub(msisdn)
        sub.payments.append(payment)

    async def reconcile_payment(
        self,
        authenticated_msisdn: str,
        amount_rub: float,
        payment_date: str,
        transaction_id: str | None = None,
        payment_time: str | None = None,
    ) -> PaymentReconciliationResult:
        """Reconcile receipt fields strictly against authenticated_msisdn's payments."""
        self.reconcile_call_count += 1
        self.reconcile_queried_msisdns.append(authenticated_msisdn)

        sub = self._get_sub(authenticated_msisdn)
        if transaction_id:
            tx_norm = transaction_id.strip().casefold()
            tx_matches = [
                p
                for p in sub.payments
                if p.transaction_id and p.transaction_id.strip().casefold() == tx_norm
            ]
            if len(tx_matches) == 1:
                p = tx_matches[0]
                status = (
                    PaymentMatchStatus.MATCHED
                    if p.status == "CREDITED"
                    else PaymentMatchStatus.PENDING
                )
                return PaymentReconciliationResult(
                    status=status,
                    matched_payment_id=p.payment_id,
                    candidate_count=1,
                    reason=f"Точное совпадение по transaction_id={transaction_id}.",
                )
            if len(tx_matches) > 1:
                return PaymentReconciliationResult(
                    status=PaymentMatchStatus.AMBIGUOUS,
                    candidate_count=len(tx_matches),
                    reason=f"Найдено {len(tx_matches)} платежей с transaction_id={transaction_id}.",
                )
            return PaymentReconciliationResult(
                status=PaymentMatchStatus.NOT_FOUND,
                candidate_count=0,
                reason=f"Платёж с transaction_id={transaction_id} не найден.",
            )

        candidates = [
            p
            for p in sub.payments
            if abs(p.amount_rub - amount_rub) < 0.01
            and p.paid_at.date().isoformat() == payment_date
        ]
        if payment_time:
            time_norm = payment_time.strip()
            candidates = [
                p for p in candidates if p.paid_at.strftime("%H:%M") == time_norm
            ]

        if len(candidates) == 1:
            p = candidates[0]
            status = (
                PaymentMatchStatus.MATCHED
                if p.status == "CREDITED"
                else PaymentMatchStatus.PENDING
            )
            return PaymentReconciliationResult(
                status=status,
                matched_payment_id=p.payment_id,
                candidate_count=1,
                reason="Найден ровно один платёж по сумме и дате.",
            )
        if len(candidates) >= 2:
            return PaymentReconciliationResult(
                status=PaymentMatchStatus.AMBIGUOUS,
                candidate_count=len(candidates),
                reason=(
                    f"Найдено {len(candidates)} одинаковых платежей на {amount_rub:.2f} руб. "
                    f"за {payment_date}."
                ),
            )
        return PaymentReconciliationResult(
            status=PaymentMatchStatus.NOT_FOUND,
            candidate_count=0,
            reason=f"Платёж на {amount_rub:.2f} руб. за {payment_date} не найден.",
        )


class MockTicketAdapter:
    """In-memory idempotent TicketPort implementation for operator handoffs."""

    def __init__(self, *, simulate_error: bool = False) -> None:
        self.simulate_error = simulate_error
        self.create_call_count: int = 0
        self._tickets: dict[str, tuple[TicketResult, HandoffPayload]] = {}

    async def create_ticket(
        self,
        idempotency_key: str,
        payload: HandoffPayload,
    ) -> TicketResult:
        """Create or return an existing ticket idempotently by idempotency_key."""
        self.create_call_count += 1
        if self.simulate_error:
            raise RuntimeError("Ticket service temporarily unavailable.")

        existing = self._tickets.get(idempotency_key)
        if existing is not None:
            result, _ = existing
            return TicketResult(
                ticket_id=result.ticket_id,
                idempotency_key=result.idempotency_key,
                created=False,
            )

        ticket_id = f"MOTIV-{len(self._tickets) + 1:05d}"
        result = TicketResult(
            ticket_id=ticket_id,
            idempotency_key=idempotency_key,
            created=True,
        )
        self._tickets[idempotency_key] = (result, payload.model_copy(deep=True))
        return result

    async def get_ticket(self, idempotency_key: str) -> TicketResult | None:
        """Look up ticket by idempotency_key."""
        existing = self._tickets.get(idempotency_key)
        return existing[0] if existing is not None else None
