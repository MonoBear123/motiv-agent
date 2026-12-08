"""Business service managing the PendingAction state machine, OTP, TTL, and timeouts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import uuid4

from motiv_agent.domain.schemas import (
    ActionOutcome,
    ActionStatus,
    ActivateOptionResult,
    CatalogRecord,
    DialogPhase,
    OperationStatusEnum,
    OptionOffer,
    PendingAction,
    compute_terms_hash,
)
from motiv_agent.ports import ActionRepositoryPort, BillingPort, CatalogPort

ActionTypeLiteral = Literal[
    "ACTIVATE_OPTION",
    "DEACTIVATE_OPTION",
    "ENABLE_CONTENT_BLOCK",
    "ACTIVATE_PROMISED_PAYMENT",
]


def _catalog_record_to_offer(rec: CatalogRecord) -> OptionOffer:
    return OptionOffer(
        option_id=rec.record_id,
        offer_id=f"offer:{rec.record_id}:{rec.effective_date}",
        title=rec.name,
        price_rub=rec.price_rub if rec.price_rub is not None else 0.0,
        billing_period=rec.billing_period or "30 дней",
        description=" ".join(rec.footnotes),
    )


class ActionService:
    """Encapsulates PROPOSED -> AWAITING_SMS -> EXECUTING -> COMPLETED/CANCELLED transitions."""

    def __init__(
        self,
        repo: ActionRepositoryPort,
        billing: BillingPort,
        *,
        catalog: CatalogPort | None = None,
        offer_ttl_seconds: int = 300,
    ) -> None:
        self._repo = repo
        self._billing = billing
        self._catalog = catalog
        self._offer_ttl_seconds = offer_ttl_seconds

    async def get_active_action(
        self,
        thread_id: str,
        msisdn: str | None = None,
    ) -> PendingAction | None:
        """Return active non-terminal action for (thread_id, msisdn) if one exists."""
        return await self._repo.get_active_action_for_thread(thread_id, msisdn=msisdn)

    async def get_latest_action(
        self,
        thread_id: str,
        msisdn: str | None = None,
    ) -> PendingAction | None:
        """Return the most recent action of any status for (thread_id, msisdn)."""
        return await self._repo.get_latest_action_for_thread(thread_id, msisdn=msisdn)

    async def expire_if_needed(
        self,
        action: PendingAction | None,
        *,
        now: datetime | None = None,
    ) -> PendingAction | None:
        """Expire PROPOSED/AWAITING_SMS past TTL; never expires EXECUTING."""
        if action is None:
            return None
        if action.status not in (ActionStatus.PROPOSED, ActionStatus.AWAITING_SMS):
            return action

        current_time = now or datetime.now(UTC)
        expires_at = (
            action.expires_at
            if action.expires_at.tzinfo is not None
            else action.expires_at.replace(tzinfo=UTC)
        )
        if expires_at <= current_time:
            await self._repo.update_action_status(
                action.action_id,
                ActionStatus.EXPIRED,
                expected_status=action.status,
                msisdn=action.msisdn,
                result_summary="Срок действия предложения истёк",
            )
            return None
        return action

    async def cancel_stale_non_executing(
        self,
        thread_id: str,
        msisdn: str | None = None,
    ) -> int:
        """Cancel PROPOSED/AWAITING_SMS actions on topic change without touching EXECUTING."""
        return await self._repo.cancel_active_non_executing_actions(thread_id, msisdn=msisdn)

    async def _resolve_offer(
        self,
        *,
        msisdn: str,
        option_id: str,
        option_name: str | None,
        action_type: ActionTypeLiteral,
    ) -> OptionOffer | None:
        clean_id = option_id.strip()
        clean_name = option_name.strip() if option_name else ""

        if action_type == "DEACTIVATE_OPTION":
            subs = await self._billing.get_active_subscriptions(msisdn)
            for sub in subs:
                if (clean_id and sub.subscription_id.casefold() == clean_id.casefold()) or (
                    clean_name
                    and (
                        clean_name.casefold() in sub.title.casefold()
                        or sub.title.casefold() in clean_name.casefold()
                    )
                ):
                    return OptionOffer(
                        option_id=sub.subscription_id,
                        offer_id=f"deactivate:{sub.subscription_id}",
                        title=sub.title,
                        price_rub=0.0,
                        billing_period="отключение подписки",
                        description=(
                            f"Отключение платной подписки «{sub.title}» "
                            f"({sub.price_rub_per_day:.0f} руб./сут.)."
                        ),
                    )
            profile = await self._billing.get_subscriber_profile(msisdn)
            if clean_id and clean_id in profile.active_options:
                base = await self._lookup_catalog_or_billing_offer(clean_id, None)
                title = base.title if base is not None else clean_id
                return OptionOffer(
                    option_id=clean_id,
                    offer_id=f"deactivate:{clean_id}",
                    title=title,
                    price_rub=0.0,
                    billing_period="отключение опции",
                )
            if clean_name:
                base = await self._lookup_catalog_or_billing_offer("", clean_name)
                if base is not None and base.option_id in profile.active_options:
                    return OptionOffer(
                        option_id=base.option_id,
                        offer_id=f"deactivate:{base.option_id}",
                        title=base.title,
                        price_rub=0.0,
                        billing_period="отключение опции",
                    )
            return None

        return await self._lookup_catalog_or_billing_offer(clean_id, clean_name or None)

    async def _lookup_catalog_or_billing_offer(
        self,
        option_id: str,
        option_name: str | None,
    ) -> OptionOffer | None:
        if self._catalog is not None:
            if option_id:
                rec = await self._catalog.get_record(option_id)
                if rec is not None and rec.is_active and rec.entity_type == "option":
                    return _catalog_record_to_offer(rec)
            if option_name:
                needle = option_name.strip().casefold()
                records = await self._catalog.list_records(entity_type="option", is_active=True)
                for rec in records:
                    if rec.name.strip().casefold() == needle:
                        return _catalog_record_to_offer(rec)
                for rec in records:
                    rec_cf = rec.name.strip().casefold()
                    if needle in rec_cf or rec_cf in needle:
                        return _catalog_record_to_offer(rec)

        if option_id:
            return await self._billing.get_option_offer(option_id)
        return None

    async def propose_offer(
        self,
        *,
        thread_id: str,
        msisdn: str,
        option_id: str = "",
        option_name: str | None = None,
        action_type: ActionTypeLiteral = "ACTIVATE_OPTION",
        now: datetime | None = None,
    ) -> ActionOutcome:
        """Create and persist a PROPOSED offer locking offer_id and expected_price_rub."""
        offer = await self._resolve_offer(
            msisdn=msisdn,
            option_id=option_id,
            option_name=option_name,
            action_type=action_type,
        )
        if offer is None:
            label = option_name or option_id or "указанная опция"
            return ActionOutcome(
                dialog_phase=DialogPhase.CLARIFYING,
                pending_question="clarify_option",
                reply=f"Опция «{label}» не найдена в каталоге.",
            )

        current_time = now or datetime.now(UTC)
        action_id = uuid4().hex
        offer_id = offer.offer_id or f"offer:{offer.option_id}"
        expected_price_rub = offer.price_rub
        terms_snapshot: dict[str, Any] = {
            "action_type": action_type,
            "title": offer.title,
            "offer_id": offer_id,
            "price_rub": expected_price_rub,
            "billing_period": offer.billing_period,
            "currency": "RUB",
        }
        action = PendingAction(
            action_id=action_id,
            thread_id=thread_id,
            msisdn=msisdn,
            option_id=offer.option_id,
            action_type=action_type,
            offer_id=offer_id,
            expected_price_rub=expected_price_rub,
            terms_snapshot=terms_snapshot,
            terms_hash=compute_terms_hash(
                msisdn=msisdn,
                option_id=offer.option_id,
                offer_id=offer_id,
                expected_price_rub=expected_price_rub,
                terms_snapshot=terms_snapshot,
            ),
            idempotency_key=f"act:{thread_id}:{action_id}",
            status=ActionStatus.PROPOSED,
            requires_sms=True,
            expires_at=current_time + timedelta(seconds=self._offer_ttl_seconds),
            created_at=current_time,
            updated_at=current_time,
        )
        await self._repo.create_pending_action(action)

        if action_type == "DEACTIVATE_OPTION":
            prompt = (
                f"Предлагаю отключить «{offer.title}» "
                f"(стоимость отключения: {offer.price_rub:.0f} руб.). "
                "Подтверждаете отключение? Ответьте «да»."
            )
        elif action_type == "ACTIVATE_PROMISED_PAYMENT":
            prompt = (
                f"Предлагаю оформить «{offer.title}»: "
                f"комиссия {offer.price_rub:.0f} руб., срок действия — {offer.billing_period}. "
                "Подтверждаете оформление? Ответьте «да»."
            )
        else:
            prompt = (
                f"Предлагаю подключить «{offer.title}»: "
                f"стоимость {offer.price_rub:.0f} руб., "
                f"срок действия — {offer.billing_period}. "
                "Подтверждаете подключение? Ответьте «да»."
            )

        return ActionOutcome(
            pending_action=action,
            dialog_phase=DialogPhase.INFO_PROVIDED,
            pending_question="confirm_offer",
            reply=prompt,
        )

    async def confirm_and_request_sms(
        self,
        *,
        thread_id: str,
        msisdn: str | None = None,
        now: datetime | None = None,
    ) -> ActionOutcome:
        """Transition PROPOSED -> AWAITING_SMS and send OTP after checking TTL."""
        active = await self._repo.get_active_action_for_thread(thread_id, msisdn=msisdn)
        active = await self.expire_if_needed(active, now=now)
        if active is None:
            return ActionOutcome(
                dialog_phase=DialogPhase.IDLE,
                pending_question=None,
                reply=(
                    "Срок действия предложения истёк или заявка не найдена. "
                    "Запросите подключение заново."
                ),
            )
        if active.status != ActionStatus.PROPOSED:
            return ActionOutcome(
                pending_action=active,
                dialog_phase=DialogPhase.AWAITING_SMS
                if active.status == ActionStatus.AWAITING_SMS
                else DialogPhase.IDLE,
                pending_question="enter_otp"
                if active.status == ActionStatus.AWAITING_SMS
                else None,
                reply="Операция уже ожидает подтверждения по SMS или выполняется.",
            )

        try:
            await self._billing.send_otp(active.msisdn, active.action_id)
        except Exception:
            return ActionOutcome(
                pending_action=active,
                dialog_phase=DialogPhase.INFO_PROVIDED,
                pending_question="confirm_offer",
                reply="Не удалось отправить SMS-код, попробуйте подтвердить ещё раз.",
            )

        awaiting = await self._repo.update_action_status(
            active.action_id,
            ActionStatus.AWAITING_SMS,
            expected_status=ActionStatus.PROPOSED,
            msisdn=active.msisdn,
        )
        return ActionOutcome(
            pending_action=awaiting,
            dialog_phase=DialogPhase.AWAITING_SMS,
            pending_question="enter_otp",
            completed_check="send_otp",
            reply=(
                "На ваш номер отправлен одноразовый SMS-код. "
                "Подтвердите операцию кодом из SMS."
            ),
        )

    async def confirm_with_otp(
        self,
        *,
        thread_id: str,
        otp_code: str,
        msisdn: str | None = None,
        now: datetime | None = None,
    ) -> ActionOutcome:
        """Verify out-of-band OTP, move to EXECUTING, and activate with price lock."""
        active = await self._repo.get_active_action_for_thread(thread_id, msisdn=msisdn)
        if active is not None and active.status == ActionStatus.EXECUTING:
            return await self.reconcile_executing(thread_id=thread_id, msisdn=msisdn)

        active = await self.expire_if_needed(active, now=now)
        if active is None:
            return ActionOutcome(
                dialog_phase=DialogPhase.IDLE,
                pending_question=None,
                reply="Срок действия предложения истёк. Пожалуйста, оформите подключение заново.",
            )
        if active.status != ActionStatus.AWAITING_SMS:
            return ActionOutcome(
                pending_action=active,
                dialog_phase=DialogPhase.INFO_PROVIDED,
                pending_question="confirm_offer",
                reply="Сначала подтвердите условия предложения словом «да».",
            )

        otp_valid = await self._billing.verify_otp(active.msisdn, active.action_id, otp_code)
        if not otp_valid:
            return ActionOutcome(
                pending_action=active,
                dialog_phase=DialogPhase.AWAITING_SMS,
                pending_question="enter_otp",
                reply=(
                    "Неверный код из SMS. Проверьте код и отправьте снова "
                    "или напишите «отмена»."
                ),
            )

        executing = await self._repo.update_action_status(
            active.action_id,
            ActionStatus.EXECUTING,
            expected_status=ActionStatus.AWAITING_SMS,
            msisdn=active.msisdn,
        )
        try:
            res = await self._execute_billing_action(executing)
        except TimeoutError:
            return ActionOutcome(
                pending_action=executing,
                dialog_phase=DialogPhase.AWAITING_SMS,
                pending_question=None,
                reply="Проверяем результат подключения. Подождите, пожалуйста.",
            )
        except Exception as exc:
            failed = await self._repo.update_action_status(
                executing.action_id,
                ActionStatus.FAILED,
                expected_status=ActionStatus.EXECUTING,
                msisdn=executing.msisdn,
                result_summary=str(exc),
            )
            return ActionOutcome(
                pending_action=failed,
                dialog_phase=DialogPhase.IDLE,
                pending_question=None,
                reply=f"Не удалось подключить опцию: {exc}",
            )

        if res.status == OperationStatusEnum.PRICE_CHANGED:
            new_price = (
                f"{res.current_price_rub:.0f} руб."
                if res.current_price_rub is not None
                else "обновлённую цену"
            )
            cancelled = await self._repo.update_action_status(
                executing.action_id,
                ActionStatus.CANCELLED,
                expected_status=ActionStatus.EXECUTING,
                msisdn=executing.msisdn,
                result_summary=f"PRICE_CHANGED: {executing.expected_price_rub} -> {new_price}",
            )
            return ActionOutcome(
                pending_action=cancelled,
                dialog_phase=DialogPhase.IDLE,
                pending_question=None,
                reply=(
                    f"Стоимость опции изменилась с {executing.expected_price_rub:.0f} руб. "
                    f"на {new_price}. Списание не выполнено. "
                    "Если вы согласны с новой ценой, запросите подключение заново."
                ),
            )

        if res.status == OperationStatusEnum.PENDING:
            return ActionOutcome(
                pending_action=executing,
                dialog_phase=DialogPhase.AWAITING_SMS,
                pending_question=None,
                reply="Подключение ещё обрабатывается, проверяем результат.",
            )

        if res.status != OperationStatusEnum.COMPLETED:
            failed = await self._repo.update_action_status(
                executing.action_id,
                ActionStatus.FAILED,
                expected_status=ActionStatus.EXECUTING,
                msisdn=executing.msisdn,
                result_summary=res.detail or res.status.value,
            )
            return ActionOutcome(
                pending_action=failed,
                dialog_phase=DialogPhase.IDLE,
                pending_question=None,
                reply=res.detail or "Не удалось выполнить подключение опции в биллинге.",
            )

        completed = await self._repo.update_action_status(
            executing.action_id,
            ActionStatus.COMPLETED,
            expected_status=ActionStatus.EXECUTING,
            msisdn=executing.msisdn,
            result_summary=(
                res.detail
                or (
                    f"Отключено ({executing.option_id})"
                    if executing.action_type == "DEACTIVATE_OPTION"
                    else f"Выполнено, списано {res.charged_rub:.2f} руб."
                )
            ),
        )
        title = str(executing.terms_snapshot.get("title") or executing.option_id)
        if executing.action_type == "DEACTIVATE_OPTION":
            success_reply = (
                f"Опция/подписка «{title}» успешно отключена! "
                f"Текущий баланс: {res.new_balance_rub:.2f} руб."
            )
        elif executing.action_type == "ENABLE_CONTENT_BLOCK":
            success_reply = (
                f"Услуга «{title}» успешно подключена! "
                f"Текущий баланс: {res.new_balance_rub:.2f} руб."
            )
        elif executing.action_type == "ACTIVATE_PROMISED_PAYMENT":
            success_reply = (
                f"«{title}» успешно активирован! "
                f"Комиссия {res.charged_rub:.0f} руб., баланс: {res.new_balance_rub:.2f} руб."
            )
        else:
            success_reply = (
                f"Опция «{title}» успешно подключена! "
                f"Списано {res.charged_rub:.0f} руб., баланс: {res.new_balance_rub:.2f} руб."
            )
        return ActionOutcome(
            pending_action=completed,
            dialog_phase=DialogPhase.INFO_PROVIDED,
            pending_question=None,
            reply=success_reply,
        )

    async def _execute_billing_action(self, action: PendingAction) -> ActivateOptionResult:
        if action.action_type == "DEACTIVATE_OPTION":
            return await self._billing.deactivate_option(
                action.msisdn,
                action.option_id,
                action.idempotency_key,
            )
        if action.action_type == "ENABLE_CONTENT_BLOCK":
            return await self._billing.enable_content_block(
                action.msisdn,
                action.idempotency_key,
            )
        if action.action_type == "ACTIVATE_PROMISED_PAYMENT":
            return await self._billing.activate_promised_payment(
                action.msisdn,
                action.idempotency_key,
                action.offer_id,
                action.expected_price_rub,
            )
        return await self._billing.activate_option(
            action.msisdn,
            action.option_id,
            action.idempotency_key,
            action.offer_id,
            action.expected_price_rub,
        )

    async def submit_otp(
        self,
        *,
        thread_id: str,
        otp_code: str,
        msisdn: str | None = None,
        now: datetime | None = None,
    ) -> ActionOutcome:
        """Backward-compatible alias for confirm_with_otp."""
        return await self.confirm_with_otp(
            thread_id=thread_id,
            otp_code=otp_code,
            msisdn=msisdn,
            now=now,
        )

    async def cancel_pending(
        self,
        *,
        thread_id: str,
        msisdn: str | None = None,
    ) -> ActionOutcome:
        """Cancel PROPOSED/AWAITING_SMS locally; forbid cancel in EXECUTING and reconcile."""
        active = await self._repo.get_active_action_for_thread(thread_id, msisdn=msisdn)
        if active is None:
            return ActionOutcome(
                dialog_phase=DialogPhase.IDLE,
                pending_question=None,
                reply="Активная операция не найдена.",
            )
        if active.status == ActionStatus.EXECUTING:
            return await self.reconcile_executing(thread_id=thread_id, msisdn=msisdn)

        cancelled = await self._repo.update_action_status(
            active.action_id,
            ActionStatus.CANCELLED,
            expected_status=active.status,
            msisdn=active.msisdn,
            result_summary="Отменено абонентом",
        )
        return ActionOutcome(
            pending_action=cancelled,
            dialog_phase=DialogPhase.IDLE,
            pending_question=None,
            reply="Операция отменена без обращения в биллинг и без списания средств.",
        )

    async def reconcile_executing(
        self,
        *,
        thread_id: str,
        msisdn: str | None = None,
    ) -> ActionOutcome:
        """Query BillingPort.get_operation_status(idempotency_key) for an EXECUTING action."""
        active = await self._repo.get_active_action_for_thread(thread_id, msisdn=msisdn)
        if active is None or active.status != ActionStatus.EXECUTING:
            return ActionOutcome(
                dialog_phase=DialogPhase.IDLE,
                pending_question=None,
                reply="Активная операция в статусе выполнения не найдена.",
            )

        status_res = await self._billing.get_operation_status(active.idempotency_key)
        if status_res.status == OperationStatusEnum.COMPLETED:
            completed = await self._repo.update_action_status(
                active.action_id,
                ActionStatus.COMPLETED,
                expected_status=ActionStatus.EXECUTING,
                msisdn=active.msisdn,
                result_summary=status_res.detail or "Опция подключена",
            )
            title = str(active.terms_snapshot.get("title") or active.option_id)
            return ActionOutcome(
                pending_action=completed,
                dialog_phase=DialogPhase.INFO_PROVIDED,
                pending_question=None,
                completed_check="get_operation_status",
                reply=(
                    status_res.detail
                    or f"Подтвердили в биллинге: опция «{title}» успешно подключена."
                ),
            )

        if status_res.status == OperationStatusEnum.PENDING:
            return ActionOutcome(
                pending_action=active,
                dialog_phase=DialogPhase.AWAITING_SMS,
                pending_question=None,
                completed_check="get_operation_status",
                reply="Подключение ещё обрабатывается, проверяем результат.",
            )

        if status_res.status == OperationStatusEnum.PRICE_CHANGED:
            cancelled = await self._repo.update_action_status(
                active.action_id,
                ActionStatus.CANCELLED,
                expected_status=ActionStatus.EXECUTING,
                msisdn=active.msisdn,
                result_summary=status_res.detail or "PRICE_CHANGED",
            )
            return ActionOutcome(
                pending_action=cancelled,
                dialog_phase=DialogPhase.IDLE,
                pending_question=None,
                completed_check="get_operation_status",
                reply=status_res.detail or "Стоимость опции изменилась, операция отменена.",
            )

        failed = await self._repo.update_action_status(
            active.action_id,
            ActionStatus.FAILED,
            expected_status=ActionStatus.EXECUTING,
            msisdn=active.msisdn,
            result_summary=status_res.detail or status_res.status.value,
        )
        return ActionOutcome(
            pending_action=failed,
            dialog_phase=DialogPhase.IDLE,
            pending_question=None,
            completed_check="get_operation_status",
            reply="Операция не была завершена в биллинге. Попробуйте оформить заново.",
        )
