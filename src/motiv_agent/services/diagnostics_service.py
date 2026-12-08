"""Multi-scenario subscriber diagnostics service (internet, charges, voice/SMS, roaming)."""

from __future__ import annotations

from typing import Any, Literal

from motiv_agent.domain.schemas import (
    DiagnosticSlots,
    DialogPhase,
    ExtractedAttachment,
    GeoContext,
    NetworkIncident,
    PolicyDecision,
    RouterOutput,
    SubscriberProfile,
)
from motiv_agent.ports import BillingPort
from motiv_agent.services.handoff_service import HandoffService

IssueCategory = Literal["internet", "charges", "voice_sms", "roaming", "general"]

_DIAG_FOLLOWUP_QUESTIONS = frozenset(
    {
        "are_voice_calls_working",
        "is_mobile_data_on",
        "is_volte_reboot_tried",
        "is_roaming_data_on",
    }
)


def _match_incident(incidents: list[NetworkIncident], service: str) -> NetworkIncident | None:
    for inc in incidents:
        services = {s.casefold() for s in inc.affected_services}
        if not services or "all" in services or service.casefold() in services:
            return inc
    return None


def _resolve_issue_category(
    *,
    user_query: str,
    pending_question: str | None,
    dialog_phase: DialogPhase,
    slots: DiagnosticSlots,
    router_output: RouterOutput | None,
    attachment: ExtractedAttachment | None,
) -> IssueCategory:
    if pending_question in _DIAG_FOLLOWUP_QUESTIONS or (
        dialog_phase == DialogPhase.DIAGNOSING and pending_question == "clarify_roaming_country"
    ):
        if slots.issue_category is not None:
            return slots.issue_category
        if pending_question in ("clarify_roaming_country", "is_roaming_data_on"):
            return "roaming"
        if pending_question == "is_volte_reboot_tried":
            return "voice_sms"
        return "internet"

    fact = router_output.slots.diagnostic_fact if router_output else None
    if fact and fact.startswith("issue_category="):
        raw_cat = fact.split("=", 1)[1].strip()
        if raw_cat in ("internet", "charges", "voice_sms", "roaming", "general"):
            return raw_cat  # type: ignore[return-value]

    low = user_query.casefold()
    if attachment is not None:
        if attachment.roaming_enabled is False or "роуминг" in low:
            return "roaming"
        if attachment.network_indicator is not None or attachment.error_summary is not None:
            return "internet"

    if any(kw in low for kw in ("списа", "уходят деньг", "подписк")):
        return "charges"
    if any(kw in low for kw in ("роуминг", "за границ")):
        return "roaming"
    if any(kw in low for kw in ("звонк", "смс", "нет сети", "пропала связь", "не ловит")):
        return "voice_sms"
    return "internet"


class DiagnosticsService:
    """Orchestrates pre-checks, live remainders/incidents/subscriptions, and guided flows."""

    def __init__(self, billing: BillingPort, handoff_service: HandoffService) -> None:
        self._billing = billing
        self._handoff = handoff_service

    async def run_step(
        self,
        *,
        thread_id: str,
        msisdn: str,
        user_query: str,
        pending_question: str | None,
        dialog_phase: DialogPhase,
        diagnostic_slots: DiagnosticSlots,
        geo_context: GeoContext,
        router_output: RouterOutput | None,
        extracted_attachment: ExtractedAttachment | None,
        completed_checks: list[str],
        client_message_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute one deterministic diagnostic turn and return AgentState updates."""
        checks = list(completed_checks)
        profile = await self._billing.get_subscriber_profile(msisdn)
        if "get_subscriber_profile" not in checks:
            checks.append("get_subscriber_profile")

        slots = diagnostic_slots
        if extracted_attachment is not None:
            att_updates: dict[str, Any] = {}
            if extracted_attachment.network_indicator:
                att_updates["network_mode"] = extracted_attachment.network_indicator
            if extracted_attachment.roaming_enabled is not None:
                att_updates["roaming_data_on"] = extracted_attachment.roaming_enabled
            summary_parts = [
                p
                for p in (extracted_attachment.error_summary, extracted_attachment.error_code)
                if p
            ]
            if summary_parts:
                att_updates["screenshot_summary"] = "; ".join(summary_parts)
            if att_updates:
                slots = slots.model_copy(update=att_updates)

        category = _resolve_issue_category(
            user_query=user_query,
            pending_question=pending_question,
            dialog_phase=dialog_phase,
            slots=slots,
            router_output=router_output,
            attachment=extracted_attachment,
        )

        # Common Pre-check on SIM status & balance before running multi-step flows
        precheck_res = self._check_sim_and_balance(
            profile=profile,
            category=category,
            slots=slots,
            user_query=user_query,
            checks=checks,
        )
        if precheck_res is not None:
            return precheck_res

        if category == "charges":
            return await self._diagnose_charges(
                msisdn=msisdn,
                profile=profile,
                slots=slots,
                checks=checks,
            )

        if category == "voice_sms":
            return await self._diagnose_voice_sms(
                thread_id=thread_id,
                msisdn=msisdn,
                profile=profile,
                slots=slots,
                pending_question=pending_question,
                router_output=router_output,
                geo_context=geo_context,
                checks=checks,
                client_message_id=client_message_id,
            )

        if category == "roaming":
            return await self._diagnose_roaming(
                thread_id=thread_id,
                msisdn=msisdn,
                profile=profile,
                slots=slots,
                pending_question=pending_question,
                router_output=router_output,
                geo_context=geo_context,
                extracted_attachment=extracted_attachment,
                checks=checks,
                client_message_id=client_message_id,
            )

        return await self._diagnose_internet(
            thread_id=thread_id,
            msisdn=msisdn,
            profile=profile,
            slots=slots,
            pending_question=pending_question,
            router_output=router_output,
            geo_context=geo_context,
            extracted_attachment=extracted_attachment,
            checks=checks,
            client_message_id=client_message_id,
        )

    @staticmethod
    def _check_sim_and_balance(
        *,
        profile: SubscriberProfile,
        category: IssueCategory,
        slots: DiagnosticSlots,
        user_query: str,
        checks: list[str],
    ) -> dict[str, Any] | None:
        if profile.sim_status == "BLOCKED_DEBT" or profile.balance_rub <= 0:
            updated = slots.model_copy(
                update={
                    "balance_ok": False,
                    "sim_status": profile.sim_status,
                    "issue_category": category,
                }
            )
            reason_suffix = f" ({profile.block_reason})" if profile.block_reason else ""
            return {
                "dialog_phase": DialogPhase.CLARIFYING,
                "pending_question": "offer_promised_payment",
                "pending_handoff_reason": None,
                "pending_handoff_goal": None,
                "diagnostic_slots": updated,
                "completed_checks": checks,
                "draft_reply": (
                    f"Проверил ваш счёт ({profile.msisdn}): номер заблокирован из-за "
                    f"задолженности/отрицательного баланса ({profile.balance_rub:.2f} руб., "
                    f"статус: {profile.sim_status}){reason_suffix}. "
                    "Чтобы восстановить связь, пополните счёт или оформите "
                    "«Обещанный платёж 300 ₽» (комиссия 30 руб. на 3 дня). "
                    "Хотите оформить обещанный платёж (ответьте «да»)?"
                ),
            }

        if profile.sim_status in ("BLOCKED_LOST", "BLOCKED_USER"):
            updated = slots.model_copy(
                update={
                    "balance_ok": profile.balance_rub > 0,
                    "sim_status": profile.sim_status,
                    "issue_category": category,
                }
            )
            reason_text = profile.block_reason or profile.sim_status
            return {
                "dialog_phase": DialogPhase.CLARIFYING,
                "pending_question": "confirm_handoff",
                "pending_handoff_reason": "SIM_BLOCKED_DIAGNOSTICS",
                "pending_handoff_goal": (
                    user_query or f"Разблокировка и диагностика SIM ({profile.sim_status})"
                ),
                "diagnostic_slots": updated,
                "completed_checks": checks,
                "draft_reply": (
                    f"Проверил ваш номер {profile.msisdn}: статус SIM — {profile.sim_status} "
                    f"(причина: {reason_text}). Для снятия блокировки требуется помощь "
                    "специалиста. Перевести обращение оператору (ответьте «да»)?"
                ),
            }
        return None

    async def _diagnose_internet(
        self,
        *,
        thread_id: str,
        msisdn: str,
        profile: SubscriberProfile,
        slots: DiagnosticSlots,
        pending_question: str | None,
        router_output: RouterOutput | None,
        geo_context: GeoContext,
        extracted_attachment: ExtractedAttachment | None,
        checks: list[str],
        client_message_id: str | None,
    ) -> dict[str, Any]:
        short_intent = router_output.slots.short_reply_intent if router_output else "NONE"

        if pending_question == "are_voice_calls_working" and short_intent in ("AFFIRM", "DENY"):
            updated_slots = slots.model_copy(
                update={
                    "calls_working": short_intent == "AFFIRM",
                    "issue_category": "internet",
                }
            )
            return {
                "dialog_phase": DialogPhase.DIAGNOSING,
                "pending_question": "is_mobile_data_on",
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": (
                    "Понял, статус голосовых звонков зафиксировал. Проверьте, пожалуйста: "
                    "мобильная передача данных в настройках телефона включена?"
                ),
            }

        if pending_question == "is_mobile_data_on" and short_intent in ("AFFIRM", "DENY"):
            mobile_data_on = short_intent == "AFFIRM"
            updated_slots = slots.model_copy(
                update={
                    "mobile_data_on": mobile_data_on,
                    "issue_category": "internet",
                }
            )
            if not mobile_data_on:
                return {
                    "dialog_phase": DialogPhase.INFO_PROVIDED,
                    "pending_question": None,
                    "diagnostic_slots": updated_slots,
                    "completed_checks": checks,
                    "draft_reply": (
                        "Включите, пожалуйста, «Мобильные данные» в настройках телефона "
                        "и проверьте точку доступа APN: inet.motiv, затем перезагрузите устройство."
                    ),
                }
            if updated_slots.calls_working is False:
                handoff_out = await self._handoff.escalate(
                    thread_id=thread_id,
                    authenticated_msisdn=msisdn,
                    handoff_reason="UNRESOLVED_DIAGNOSTICS",
                    user_goal=(
                        "Не работает интернет и голосовые звонки "
                        "при активной передаче данных"
                    ),
                    geo_context=geo_context,
                    diagnostic_slots=updated_slots,
                    completed_checks=checks,
                    client_message_id=client_message_id,
                )
                return {
                    "dialog_phase": handoff_out.dialog_phase,
                    "policy_decision": PolicyDecision.HANDOFF,
                    "pending_question": None,
                    "diagnostic_slots": updated_slots,
                    "handoff_payload": handoff_out.handoff_payload,
                    "turn_handoff": handoff_out.handoff_payload,
                    "completed_checks": checks,
                    "draft_reply": handoff_out.reply,
                }
            return {
                "dialog_phase": DialogPhase.INFO_PROVIDED,
                "pending_question": None,
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": (
                    "Передача данных включена, счёт и SIM активны. Проверьте настройки APN "
                    "(inet.motiv) и режим сети 4G/LTE, а также временно включите авиарежим "
                    "на 10 секунд."
                ),
            }

        # Step 1: Check package remainders (exhaustion / speed throttle)
        remainders = await self._billing.get_package_remainders(msisdn)
        if "get_package_remainders" not in checks:
            checks.append("get_package_remainders")

        if remainders.gb_left <= 0 or remainders.speed_throttled:
            updated_slots = slots.model_copy(
                update={
                    "balance_ok": True,
                    "sim_status": profile.sim_status,
                    "issue_category": "internet",
                    "gb_left": remainders.gb_left,
                    "speed_throttled": remainders.speed_throttled,
                }
            )
            return {
                "dialog_phase": DialogPhase.CLARIFYING,
                "pending_question": "clarify_option",
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": (
                    f"Проверил остаток пакетов по вашему тарифу «{profile.tariff_name}»: "
                    f"основной пакет интернета исчерпан (остаток {remainders.gb_left:.1f} из "
                    f"{remainders.gb_total:.1f} ГБ), поэтому скорость снижена. "
                    "Вы можете подключить дополнительный пакет 5 ГБ (90 руб.) или 10 ГБ "
                    "(150 руб.) — напишите, какой пакет подключить."
                ),
            }

        # Step 2: Check regional network incidents
        incidents = await self._billing.get_network_incidents(profile.home_region)
        if "get_network_incidents" not in checks:
            checks.append("get_network_incidents")
        internet_incident = _match_incident(incidents, "internet")
        if internet_incident is not None:
            updated_slots = slots.model_copy(
                update={
                    "balance_ok": True,
                    "sim_status": profile.sim_status,
                    "issue_category": "internet",
                    "gb_left": remainders.gb_left,
                    "speed_throttled": remainders.speed_throttled,
                    "has_active_incident": True,
                }
            )
            eta_part = (
                f" Ориентировочное время восстановления: {internet_incident.eta}."
                if internet_incident.eta
                else ""
            )
            return {
                "dialog_phase": DialogPhase.INFO_PROVIDED,
                "pending_question": None,
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": (
                    f"В вашем регионе ({internet_incident.region}) сейчас зафиксирована "
                    f"сетевая авария: {internet_incident.description}.{eta_part}"
                ),
            }

        # Step 3: Check screenshot airplane mode
        if slots.network_mode == "AIRPLANE" or (
            extracted_attachment is not None
            and extracted_attachment.network_indicator == "AIRPLANE"
        ):
            updated_slots = slots.model_copy(
                update={
                    "balance_ok": True,
                    "sim_status": profile.sim_status,
                    "issue_category": "internet",
                    "gb_left": remainders.gb_left,
                    "speed_throttled": remainders.speed_throttled,
                    "has_active_incident": False,
                    "network_mode": "AIRPLANE",
                }
            )
            return {
                "dialog_phase": DialogPhase.INFO_PROVIDED,
                "pending_question": None,
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": (
                    "По скриншоту видно, что на устройстве включён авиарежим (режим полёта). "
                    "Отключите авиарежим в шторке быстрых настроек и убедитесь, что включена "
                    "передача данных."
                ),
            }

        updated_slots = DiagnosticSlots(
            balance_ok=True,
            sim_status=profile.sim_status,
            calls_working=slots.calls_working,
            mobile_data_on=slots.mobile_data_on,
            network_mode=slots.network_mode,
            after_trip=slots.after_trip,
            issue_category="internet",
            gb_left=remainders.gb_left,
            speed_throttled=remainders.speed_throttled,
            has_active_incident=False,
            roaming_data_on=slots.roaming_data_on,
            screenshot_summary=slots.screenshot_summary,
            extra=slots.extra,
        )
        screenshot_prefix = ""
        if extracted_attachment is not None and (
            extracted_attachment.network_indicator or extracted_attachment.error_summary
        ):
            detail = (
                extracted_attachment.error_summary
                or f"индикатор сети: {extracted_attachment.network_indicator}"
            )
            screenshot_prefix = f"Изучил скриншот ({detail}). "

        return {
            "dialog_phase": DialogPhase.DIAGNOSING,
            "pending_question": "are_voice_calls_working",
            "diagnostic_slots": updated_slots,
            "completed_checks": checks,
            "draft_reply": (
                f"{screenshot_prefix}"
                f"Проверил ваш счёт: баланс {profile.balance_rub:.2f} руб., "
                f"SIM активна ({profile.sim_status}). Подскажите, "
                "голосовые звонки при этом проходят?"
            ),
        }

    async def _diagnose_charges(
        self,
        *,
        msisdn: str,
        profile: SubscriberProfile,
        slots: DiagnosticSlots,
        checks: list[str],
    ) -> dict[str, Any]:
        charges = await self._billing.get_recent_charges(msisdn, limit=5)
        if "get_recent_charges" not in checks:
            checks.append("get_recent_charges")
        subs = await self._billing.get_active_subscriptions(msisdn)
        if "get_active_subscriptions" not in checks:
            checks.append("get_active_subscriptions")

        updated_slots = slots.model_copy(
            update={
                "balance_ok": profile.balance_rub > 0,
                "sim_status": profile.sim_status,
                "issue_category": "charges",
                "active_subscriptions_count": len(subs),
            }
        )
        if subs:
            sub_lines = [
                f"- «{s.title}» (ID: {s.subscription_id}): {s.price_rub_per_day:.2f} руб./сутки "
                f"(провайдер: {s.provider})"
                for s in subs
            ]
            charge_lines = [
                f"- {c.charged_at.strftime('%d.%m %H:%M')}: {c.amount_rub:.2f} руб. "
                f"({c.description})"
                for c in charges[:3]
            ]
            parts = [
                f"Проверил ваш номер {profile.msisdn} (баланс {profile.balance_rub:.2f} руб.). "
                "Найдены активные платные подписки:",
                *sub_lines,
            ]
            if charge_lines:
                parts.append("Последние списания:")
                parts.extend(charge_lines)
            parts.append(
                f"Рекомендую отключить подписку (напишите «отключи подписку {subs[0].title}») "
                "и подключить бесплатный «Запрет платного контента» "
                "(напишите «подключи запрет контента»)."
            )
            return {
                "dialog_phase": DialogPhase.INFO_PROVIDED,
                "pending_question": None,
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": "\n".join(parts),
            }

        if charges:
            charge_lines = [
                f"- {c.charged_at.strftime('%d.%m %H:%M')}: {c.amount_rub:.2f} руб. "
                f"({c.description}, статус: {c.status})"
                for c in charges
            ]
            reply = (
                f"Проверил подписки и списания по номеру {profile.msisdn}: активных платных "
                f"контент-подписок не найдено, текущий баланс {profile.balance_rub:.2f} руб.\n"
                + "\n".join(charge_lines)
            )
        else:
            reply = (
                f"По номеру {profile.msisdn} активных подписок и недавних списаний не найдено. "
                f"Текущий баланс: {profile.balance_rub:.2f} руб."
            )
        return {
            "dialog_phase": DialogPhase.INFO_PROVIDED,
            "pending_question": None,
            "diagnostic_slots": updated_slots,
            "completed_checks": checks,
            "draft_reply": reply,
        }

    async def _diagnose_voice_sms(
        self,
        *,
        thread_id: str,
        msisdn: str,
        profile: SubscriberProfile,
        slots: DiagnosticSlots,
        pending_question: str | None,
        router_output: RouterOutput | None,
        geo_context: GeoContext,
        checks: list[str],
        client_message_id: str | None,
    ) -> dict[str, Any]:
        short_intent = router_output.slots.short_reply_intent if router_output else "NONE"
        if pending_question == "is_volte_reboot_tried" and short_intent in ("AFFIRM", "DENY"):
            updated_slots = slots.model_copy(update={"issue_category": "voice_sms"})
            if short_intent == "AFFIRM":
                handoff_out = await self._handoff.escalate(
                    thread_id=thread_id,
                    authenticated_msisdn=msisdn,
                    handoff_reason="UNRESOLVED_DIAGNOSTICS",
                    user_goal="Не работают звонки/SMS после перезагрузки и проверки VoLTE",
                    geo_context=geo_context,
                    diagnostic_slots=updated_slots,
                    completed_checks=checks,
                    client_message_id=client_message_id,
                )
                return {
                    "dialog_phase": handoff_out.dialog_phase,
                    "policy_decision": PolicyDecision.HANDOFF,
                    "pending_question": None,
                    "diagnostic_slots": updated_slots,
                    "handoff_payload": handoff_out.handoff_payload,
                    "turn_handoff": handoff_out.handoff_payload,
                    "completed_checks": checks,
                    "draft_reply": handoff_out.reply,
                }
            return {
                "dialog_phase": DialogPhase.INFO_PROVIDED,
                "pending_question": None,
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": (
                    "Перезагрузите, пожалуйста, устройство и проверьте переключатель VoLTE "
                    "в настройках SIM-карты (при нестабильном сигнале временно переключитесь "
                    "в режим 3G/2G для звонков)."
                ),
            }

        incidents = await self._billing.get_network_incidents(profile.home_region)
        if "get_network_incidents" not in checks:
            checks.append("get_network_incidents")
        voice_inc = _match_incident(incidents, "voice") or _match_incident(incidents, "sms")
        if voice_inc is not None:
            updated_slots = slots.model_copy(
                update={
                    "balance_ok": True,
                    "sim_status": profile.sim_status,
                    "issue_category": "voice_sms",
                    "has_active_incident": True,
                }
            )
            eta_part = (
                f" Ориентировочное время восстановления: {voice_inc.eta}."
                if voice_inc.eta
                else ""
            )
            return {
                "dialog_phase": DialogPhase.INFO_PROVIDED,
                "pending_question": None,
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": (
                    f"В регионе {voice_inc.region} зафиксирована авария, влияющая на звонки/SMS: "
                    f"{voice_inc.description}.{eta_part}"
                ),
            }

        updated_slots = slots.model_copy(
            update={
                "balance_ok": True,
                "sim_status": profile.sim_status,
                "issue_category": "voice_sms",
                "has_active_incident": False,
            }
        )
        return {
            "dialog_phase": DialogPhase.DIAGNOSING,
            "pending_question": "is_volte_reboot_tried",
            "diagnostic_slots": updated_slots,
            "completed_checks": checks,
            "draft_reply": (
                f"Счёт ({profile.balance_rub:.2f} руб.) и SIM активны, аварий в сети не найдено. "
                "Подскажите, вы уже пробовали перезагрузить телефон и проверить настройку VoLTE?"
            ),
        }

    async def _diagnose_roaming(
        self,
        *,
        thread_id: str,
        msisdn: str,
        profile: SubscriberProfile,
        slots: DiagnosticSlots,
        pending_question: str | None,
        router_output: RouterOutput | None,
        geo_context: GeoContext,
        extracted_attachment: ExtractedAttachment | None,
        checks: list[str],
        client_message_id: str | None,
    ) -> dict[str, Any]:
        short_intent = router_output.slots.short_reply_intent if router_output else "NONE"
        if pending_question == "is_roaming_data_on" and short_intent in ("AFFIRM", "DENY"):
            roaming_on = short_intent == "AFFIRM"
            updated_slots = slots.model_copy(
                update={
                    "issue_category": "roaming",
                    "roaming_data_on": roaming_on,
                }
            )
            if not roaming_on:
                return {
                    "dialog_phase": DialogPhase.INFO_PROVIDED,
                    "pending_question": None,
                    "diagnostic_slots": updated_slots,
                    "completed_checks": checks,
                    "draft_reply": (
                        "Включите в настройках телефона «Роуминг данных» "
                        "(Передача данных в роуминге), проверьте точку доступа APN: inet.motiv "
                        "и при необходимости выберите сеть партнёра вручную."
                    ),
                }
            handoff_out = await self._handoff.escalate(
                thread_id=thread_id,
                authenticated_msisdn=msisdn,
                handoff_reason="UNRESOLVED_DIAGNOSTICS",
                user_goal="Не работает интернет в роуминге при включённом роуминге данных",
                geo_context=geo_context,
                diagnostic_slots=updated_slots,
                completed_checks=checks,
                client_message_id=client_message_id,
            )
            return {
                "dialog_phase": handoff_out.dialog_phase,
                "policy_decision": PolicyDecision.HANDOFF,
                "pending_question": None,
                "diagnostic_slots": updated_slots,
                "handoff_payload": handoff_out.handoff_payload,
                "turn_handoff": handoff_out.handoff_payload,
                "completed_checks": checks,
                "draft_reply": handoff_out.reply,
            }

        if extracted_attachment is not None and extracted_attachment.roaming_enabled is False:
            updated_slots = slots.model_copy(
                update={
                    "balance_ok": True,
                    "sim_status": profile.sim_status,
                    "issue_category": "roaming",
                    "roaming_data_on": False,
                }
            )
            return {
                "dialog_phase": DialogPhase.INFO_PROVIDED,
                "pending_question": None,
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": (
                    "На скриншоте видно, что переключатель «Роуминг данных» отключён. "
                    "Включите его в настройках сотовой сети смартфона и проверьте APN: inet.motiv."
                ),
            }

        roaming_country = geo_context.roaming_country or (
            router_output.slots.roaming_country if router_output else None
        )
        if not roaming_country:
            updated_slots = slots.model_copy(
                update={
                    "balance_ok": True,
                    "sim_status": profile.sim_status,
                    "issue_category": "roaming",
                }
            )
            return {
                "dialog_phase": DialogPhase.DIAGNOSING,
                "pending_question": "clarify_roaming_country",
                "diagnostic_slots": updated_slots,
                "completed_checks": checks,
                "draft_reply": (
                    "Чтобы диагностировать связь в роуминге, подскажите, пожалуйста, "
                    "в какой стране вы сейчас находитесь?"
                ),
            }

        updated_slots = slots.model_copy(
            update={
                "balance_ok": True,
                "sim_status": profile.sim_status,
                "issue_category": "roaming",
            }
        )
        return {
            "dialog_phase": DialogPhase.DIAGNOSING,
            "pending_question": "is_roaming_data_on",
            "diagnostic_slots": updated_slots,
            "completed_checks": checks,
            "draft_reply": (
                f"Вы находитесь в роуминге ({roaming_country}). "
                f"Баланс {profile.balance_rub:.2f} руб., SIM активна. Подскажите, "
                "переключатель «Роуминг данных» в настройках телефона включён?"
            ),
        }
