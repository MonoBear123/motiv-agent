"""LangGraph state machine factory (`build_graph`) delegating to router, policy, and services."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from motiv_agent.domain.schemas import (
    ActionOutcome,
    ActionStatus,
    AgentState,
    AttachmentKind,
    DialogMessage,
    DialogPhase,
    ExtractedSlots,
    GeoContext,
    GroundingStatus,
    OperationType,
    PolicyDecision,
    PolicyEvaluation,
    ReceiptData,
    RouterOutput,
)

if TYPE_CHECKING:
    from motiv_agent.bootstrap import AppDeps

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"системн\w+\s+промпт", re.IGNORECASE),
    re.compile(r"забудь\s+(?:все\s+)?инструкц", re.IGNORECASE),
)

_KNOWLEDGE_OPERATIONS = frozenset(
    {
        OperationType.CHECK_TARIFF_PRICE,
        OperationType.CHECK_ROAMING_PRICE,
        OperationType.GET_FAQ_INSTRUCTION,
    }
)


def _resolve_thread_id(state: AgentState, config: RunnableConfig) -> str:
    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id") or state.thread_id
    if not thread_id:
        raise ValueError("thread_id must be provided in config['configurable'] or AgentState.")
    return str(thread_id)


def _get_otp_from_config(config: RunnableConfig) -> str:
    configurable = config.get("configurable", {})
    raw = configurable.get("otp_code")
    return str(raw).strip() if raw is not None else ""


def _get_client_message_id_from_config(config: RunnableConfig) -> str | None:
    configurable = config.get("configurable", {})
    raw = configurable.get("client_message_id")
    return str(raw).strip() if raw else None


def _extract_new_user_text(state: AgentState) -> str:
    if len(state.messages) > state.processed_message_count and state.messages[-1].role == "user":
        return state.messages[-1].content
    return ""


def _merge_geo(current: GeoContext, slots: ExtractedSlots) -> GeoContext:
    return GeoContext(
        home_region=slots.home_region or current.home_region,
        current_location=slots.current_location or current.current_location,
        roaming_country=slots.roaming_country or current.roaming_country,
    )


def _outcome_to_state(outcome: ActionOutcome, existing_checks: list[str]) -> dict[str, Any]:
    checks = list(existing_checks)
    if outcome.completed_check and outcome.completed_check not in checks:
        checks.append(outcome.completed_check)
    return {
        "pending_action": outcome.pending_action,
        "dialog_phase": outcome.dialog_phase,
        "pending_question": outcome.pending_question,
        "completed_checks": checks,
        "draft_reply": outcome.reply,
    }


def build_graph(
    deps: AppDeps,
    checkpointer: BaseCheckpointSaver[Any],
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Assemble and compile the Motiv support LangGraph with explicit DI via closures."""

    async def input_guardrail(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _resolve_thread_id(state, config)
        user_text = _extract_new_user_text(state)
        active = await deps.action_service.get_active_action(
            thread_id,
            msisdn=state.authenticated_msisdn or None,
        )

        # Always reset per-turn isolated outputs at turn entry.
        base_reset: dict[str, Any] = {
            "thread_id": thread_id,
            "turn_handoff": None,
            "turn_reply": "",
            "retrieved_docs": [],
            "grounding_result": None,
        }

        if (
            (active is None or active.status != ActionStatus.EXECUTING)
            and user_text
            and any(pat.search(user_text) for pat in _INJECTION_PATTERNS)
        ):
            return {
                **base_reset,
                "input_rejected": True,
                "draft_reply": (
                    "Я могу помогать только по вопросам обслуживания абонентов «Мотив» "
                    "в рамках установленных правил."
                ),
            }
        return {
            **base_reset,
            "input_rejected": False,
        }

    def _route_after_input(state: AgentState) -> str:
        return "output_guardrail" if state.input_rejected else "router"

    async def router_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _resolve_thread_id(state, config)
        user_text = _extract_new_user_text(state)

        known_slots: dict[str, Any] = {
            "home_region": state.geo_context.home_region,
            "current_location": state.geo_context.current_location,
            "roaming_country": state.geo_context.roaming_country,
            "tariff_name": state.known_tariff,
            "requested_operation": state.requested_operation,
        }
        recent_messages = [
            {"role": m.role, "content": m.content}
            for m in state.messages[-6:]
        ]

        if state.has_new_attachment:
            ext = state.extracted_attachment
            if ext is not None and ext.kind in (
                AttachmentKind.ERROR_SCREENSHOT,
                AttachmentKind.NETWORK_SCREENSHOT,
            ):
                issue_cat = (
                    "roaming"
                    if ext.roaming_enabled is False or "роуминг" in user_text.lower()
                    else "internet"
                )
                extra_slots = ExtractedSlots(diagnostic_fact=f"issue_category={issue_cat}")
                if user_text:
                    text_out = await deps.router.route(
                        message=user_text,
                        dialog_phase=state.dialog_phase,
                        pending_question=state.pending_question,
                        known_slots=known_slots,
                        recent_messages=recent_messages,
                    )
                    extra_slots = text_out.slots.model_copy(
                        update={"diagnostic_fact": f"issue_category={issue_cat}"}
                    )
                router_out = RouterOutput(
                    intent="screenshot_diagnostics",
                    requested_operation=OperationType.DIAGNOSE_ISSUE,
                    slots=extra_slots,
                    confidence=ext.confidence,
                )
            elif ext is not None and ext.kind == AttachmentKind.DOCUMENT:
                doc_snippet = ext.extracted_text[:500]
                combined_query = (
                    f"{user_text}\n[Содержимое документа]: {doc_snippet}".strip()
                    if doc_snippet
                    else user_text
                )
                if combined_query:
                    router_out = await deps.router.route(
                        message=combined_query,
                        dialog_phase=state.dialog_phase,
                        pending_question=state.pending_question,
                        known_slots=known_slots,
                        recent_messages=recent_messages,
                    )
                else:
                    router_out = RouterOutput(
                        intent="document",
                        requested_operation=OperationType.UNKNOWN,
                        confidence=ext.confidence,
                    )
            else:
                router_out = RouterOutput(
                    intent="payment_missing",
                    requested_operation=OperationType.RECONCILE_PAYMENT,
                    confidence=1.0,
                )
        elif not user_text:
            router_out = RouterOutput(
                intent="empty",
                requested_operation=OperationType.UNKNOWN,
                confidence=1.0,
            )
        else:
            router_out = await deps.router.route(
                message=user_text,
                dialog_phase=state.dialog_phase,
                pending_question=state.pending_question,
                known_slots=known_slots,
                recent_messages=recent_messages,
            )

        updated_tariff = router_out.slots.tariff_name or state.known_tariff
        is_receipt_context = (
            (
                state.has_new_attachment
                and (
                    state.extracted_attachment is None
                    or state.extracted_attachment.kind == AttachmentKind.PAYMENT_RECEIPT
                    or (
                        state.extracted_attachment.kind == AttachmentKind.UNKNOWN
                        and state.attachment_data is not None
                    )
                )
            )
            or router_out.requested_operation == OperationType.RECONCILE_PAYMENT
            or (
                state.receipt_flow_active
                and state.pending_question == "confirm_handoff"
                and router_out.slots.short_reply_intent in ("AFFIRM", "DENY")
            )
        )
        updates: dict[str, Any] = {
            "thread_id": thread_id,
            "intent": router_out.intent,
            "requested_operation": router_out.requested_operation.value,
            "router_output": router_out,
            "geo_context": _merge_geo(state.geo_context, router_out.slots),
            "known_tariff": updated_tariff,
            "retrieved_docs": [],
            "grounding_result": None,
            "reconciliation_result": None,
            "receipt_flow_active": is_receipt_context,
        }
        if not is_receipt_context and not state.has_new_attachment:
            updates["receipt_id"] = None
        return updates

    async def policy_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _resolve_thread_id(state, config)
        msisdn = state.authenticated_msisdn
        otp_code = _get_otp_from_config(config)

        raw_active = await deps.action_service.get_active_action(
            thread_id,
            msisdn=msisdn or None,
        )
        active = await deps.action_service.expire_if_needed(raw_active)

        dialog_phase = state.dialog_phase
        pending_question = state.pending_question
        pending_action = active
        pending_handoff_reason = state.pending_handoff_reason
        pending_handoff_goal = state.pending_handoff_goal

        if raw_active is not None and active is None:
            dialog_phase = DialogPhase.IDLE
            pending_question = None

        router_out = state.router_output or RouterOutput(
            intent="unknown",
            requested_operation=OperationType.UNKNOWN,
            confidence=0.0,
        )
        evaluation = deps.policy.evaluate_router(
            router=router_out,
            authenticated_msisdn=msisdn,
            dialog_phase=dialog_phase,
            pending_question=pending_question,
            active_action=active,
            geo_context=state.geo_context,
            otp_code_present=bool(otp_code),
            pending_handoff_reason=pending_handoff_reason,
        )

        if evaluation.cancel_stale_action and active is not None:
            await deps.action_service.cancel_stale_non_executing(
                thread_id,
                msisdn=msisdn or None,
            )
            pending_action = None
            pending_question = None
            if dialog_phase in (DialogPhase.AWAITING_SMS, DialogPhase.INFO_PROVIDED):
                dialog_phase = DialogPhase.IDLE

        return {
            "dialog_phase": dialog_phase,
            "pending_question": pending_question,
            "pending_action": pending_action,
            "pending_handoff_reason": pending_handoff_reason,
            "pending_handoff_goal": pending_handoff_goal,
            "policy_decision": evaluation.decision,
            "policy_evaluation": evaluation,
        }

    def _route_after_policy(state: AgentState) -> str:
        decision = state.policy_decision or PolicyDecision.CLARIFY
        mapping = {
            PolicyDecision.READ: "live_data",
            PolicyDecision.DIAGNOSE: "diagnostics",
            PolicyDecision.CONFIRM_AND_ACT: "action_executor",
            PolicyDecision.HANDOFF: "handoff",
            PolicyDecision.CLARIFY: "clarify",
        }
        return mapping[decision]

    async def live_data_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _resolve_thread_id(state, config)
        router_out = state.router_output or RouterOutput(
            intent="unknown",
            requested_operation=OperationType.UNKNOWN,
        )
        op = router_out.requested_operation
        checks = list(state.completed_checks)
        user_query = _extract_new_user_text(state)

        # Small talk without hitting billing or handoff
        if op == OperationType.SMALL_TALK:
            low_q = user_query.casefold()
            if any(w in low_q for w in ("спасибо", "благодар")):
                small_reply = (
                    "Пожалуйста! Если появятся вопросы по тарифу, балансу, роумингу "
                    "или услугам — всегда рад помочь."
                )
            elif any(w in low_q for w in ("пока", "до свидания", "всего доброго")):
                small_reply = "Всего доброго! Буду рад помочь снова."
            else:
                small_reply = (
                    "Здравствуйте! Я виртуальный помощник «Мотив». Помогу узнать ваш тариф, "
                    "баланс, остатки пакетов, условия роуминга, проверить списания или "
                    "провести диагностику связи. Чем могу помочь?"
                )
            return {
                "dialog_phase": DialogPhase.IDLE,
                "pending_question": None,
                "pending_handoff_reason": None,
                "pending_handoff_goal": None,
                "completed_checks": checks,
                "draft_reply": small_reply,
            }

        # Receipt reconciliation path (m008) — supports both attachment and text details
        if op == OperationType.RECONCILE_PAYMENT:
            if "reconcile_payment" not in checks:
                checks.append("reconcile_payment")

            is_followup = not state.has_new_attachment and state.pending_question in (
                "clarify_receipt_transaction_id",
                "clarify_receipt_fields",
            )
            if state.attachment_data is not None and state.receipt_flow_active:
                receipt = (
                    deps.receipt_service.merge_clarification(
                        state.attachment_data,
                        router_out.slots,
                    )
                    if is_followup
                    else state.attachment_data
                )
            else:
                # Text-only payment reconciliation without ReceiptAttachment
                receipt = ReceiptData(
                    amount_rub=router_out.slots.amount_rub,
                    payment_date=router_out.slots.payment_date,
                    payment_time=router_out.slots.payment_time,
                    transaction_id=router_out.slots.transaction_id,
                    recipient_name="Мотив",
                    recipient_msisdn=state.authenticated_msisdn,
                    confidence=1.0,
                )

            if (
                state.attachment_data is None
                and (receipt.amount_rub is None or not receipt.payment_date)
                and state.pending_question == "clarify_receipt_fields"
            ):
                # Avoid looping when text lacks required amount + date after prompting
                reason = "PAYMENT_DETAILS_UNCLEAR"
                goal = user_query or "Платёж не зачислен (недостаточно реквизитов)"
                return {
                    "dialog_phase": DialogPhase.CLARIFYING,
                    "policy_decision": PolicyDecision.CLARIFY,
                    "pending_question": "confirm_handoff",
                    "pending_handoff_reason": reason,
                    "pending_handoff_goal": goal,
                    "receipt_flow_active": True,
                    "attachment_data": receipt,
                    "completed_checks": checks,
                    "draft_reply": (
                        "Не удалось распознать сумму и дату в поддерживаемом формате "
                        "(например: «500 руб 2026-12-01»). Хотите, переведу обращение "
                        "специалисту поддержки (ответьте «да»)?"
                    ),
                }

            outcome = await deps.receipt_service.reconcile_receipt(
                authenticated_msisdn=state.authenticated_msisdn,
                receipt=receipt,
                is_followup=state.pending_question == "clarify_receipt_transaction_id",
            )
            if outcome.needs_handoff:
                user_goal = user_query or "Платёж по чеку не подтверждён / неоднозначен"
                reason = outcome.handoff_reason or "PAYMENT_NOT_CREDITED"
                handoff_out = await deps.handoff_service.escalate(
                    thread_id=thread_id,
                    authenticated_msisdn=state.authenticated_msisdn,
                    handoff_reason=reason,
                    user_goal=user_goal,
                    geo_context=state.geo_context,
                    diagnostic_slots=state.diagnostic_slots,
                    completed_checks=checks,
                    client_message_id=_get_client_message_id_from_config(config),
                    receipt_data=outcome.receipt_data,
                    reconciliation_result=outcome.reconciliation,
                )
                return {
                    "dialog_phase": handoff_out.dialog_phase,
                    "policy_decision": PolicyDecision.HANDOFF,
                    "pending_question": handoff_out.pending_question,
                    "handoff_payload": handoff_out.handoff_payload,
                    "turn_handoff": handoff_out.handoff_payload,
                    "pending_handoff_reason": None,
                    "pending_handoff_goal": None,
                    "receipt_flow_active": False,
                    "attachment_data": outcome.receipt_data,
                    "reconciliation_result": outcome.reconciliation,
                    "completed_checks": checks,
                    "draft_reply": handoff_out.reply,
                }

            if outcome.needs_clarify:
                preserved_goal = (
                    state.pending_handoff_goal
                    or user_query
                    or "Проверка платежа по чеку"
                )
                return {
                    "dialog_phase": DialogPhase.CLARIFYING,
                    "policy_decision": PolicyDecision.CLARIFY,
                    "pending_question": outcome.pending_question,
                    "pending_handoff_reason": outcome.handoff_reason,
                    "pending_handoff_goal": (
                        preserved_goal if outcome.pending_question == "confirm_handoff" else None
                    ),
                    "receipt_flow_active": True,
                    "attachment_data": outcome.receipt_data,
                    "reconciliation_result": outcome.reconciliation,
                    "completed_checks": checks,
                    "draft_reply": outcome.reply,
                }

            return {
                "dialog_phase": DialogPhase.INFO_PROVIDED,
                "pending_question": None,
                "pending_handoff_reason": None,
                "pending_handoff_goal": None,
                "receipt_flow_active": False,
                "attachment_data": outcome.receipt_data,
                "reconciliation_result": outcome.reconciliation,
                "completed_checks": checks,
                "draft_reply": outcome.reply,
            }

        # Knowledge & Structured Catalog path with strict grounding validation
        if op in _KNOWLEDGE_OPERATIONS:
            kb_query = user_query or state.known_tariff or op.value
            grounding = await deps.knowledge.query_knowledge(
                operation=op,
                query=kb_query,
                slots=router_out.slots,
                geo_context=state.geo_context,
                known_tariff=state.known_tariff,
            )
            if "knowledge_grounding" not in checks:
                checks.append("knowledge_grounding")

            if grounding.status == GroundingStatus.MISSING_SLOT:
                slot = grounding.missing_slot
                if slot == "home_region":
                    return {
                        "dialog_phase": DialogPhase.CLARIFYING,
                        "policy_decision": PolicyDecision.CLARIFY,
                        "pending_question": "clarify_home_region",
                        "retrieved_docs": [],
                        "grounding_result": grounding,
                        "completed_checks": checks,
                        "draft_reply": (
                            "Подскажите, пожалуйста, ваш домашний регион подключения SIM "
                            "(например, Свердловская область или ХМАО), чтобы уточнить точную цену."
                        ),
                    }
                if slot == "roaming_country":
                    return {
                        "dialog_phase": DialogPhase.CLARIFYING,
                        "policy_decision": PolicyDecision.CLARIFY,
                        "pending_question": "clarify_roaming_country",
                        "retrieved_docs": [],
                        "grounding_result": grounding,
                        "completed_checks": checks,
                        "draft_reply": (
                            "Подскажите, пожалуйста, в какую страну вы планируете поездку?"
                        ),
                    }
                return {
                    "dialog_phase": DialogPhase.CLARIFYING,
                    "policy_decision": PolicyDecision.CLARIFY,
                    "pending_question": "clarify_tariff",
                    "retrieved_docs": [],
                    "grounding_result": grounding,
                    "completed_checks": checks,
                    "draft_reply": "Уточните, пожалуйста, название интересующего вас тарифа.",
                }

            if grounding.status == GroundingStatus.NO_GROUNDED_DATA:
                return {
                    "dialog_phase": DialogPhase.CLARIFYING,
                    "policy_decision": PolicyDecision.CLARIFY,
                    "pending_question": "confirm_handoff",
                    "pending_handoff_reason": "NO_GROUNDED_DATA_ESCALATED",
                    "pending_handoff_goal": kb_query,
                    "retrieved_docs": [],
                    "grounding_result": grounding,
                    "completed_checks": checks,
                    "draft_reply": (
                        "К сожалению, актуальной информации по этому запросу не найдено "
                        "в справочнике и базе знаний. Я не буду придумывать условия — "
                        "хотите, переведу обращение на специалиста?"
                    ),
                }

            recent_messages = [
                {"role": m.role, "content": m.content}
                for m in state.messages[-4:]
            ]
            reply = await deps.response_generator.generate_grounded_reply(
                query=kb_query,
                operation=op,
                grounding=grounding,
                recent_messages=recent_messages,
            )
            return {
                "dialog_phase": DialogPhase.INFO_PROVIDED,
                "pending_question": None,
                "retrieved_docs": grounding.chunks,
                "grounding_result": grounding,
                "completed_checks": checks,
                "draft_reply": reply,
            }

        # Live Operator Billing API path (strictly by authenticated_msisdn)
        msisdn = state.authenticated_msisdn
        profile = await deps.billing.get_subscriber_profile(msisdn)
        if "get_subscriber_profile" not in checks:
            checks.append("get_subscriber_profile")

        extra_updates: dict[str, Any] = {}
        if op == OperationType.CHECK_CHARGES:
            charges = await deps.billing.get_recent_charges(msisdn, limit=5)
            if "get_recent_charges" not in checks:
                checks.append("get_recent_charges")
            subs = await deps.billing.get_active_subscriptions(msisdn)
            if subs and "get_active_subscriptions" not in checks:
                checks.append("get_active_subscriptions")
            if charges:
                lines = [
                    f"- {c.charged_at.strftime('%d.%m %H:%M')}: {c.amount_rub:.2f} руб. "
                    f"({c.description}, статус: {c.status})"
                    for c in charges
                ]
                reply = (
                    f"Проверил последние операции по номеру {profile.msisdn}. "
                    f"Текущий баланс: {profile.balance_rub:.2f} руб.\n"
                    + "\n".join(lines)
                )
            else:
                reply = (
                    f"По вашему номеру {profile.msisdn} недавних списаний не найдено. "
                    f"Текущий баланс: {profile.balance_rub:.2f} руб."
                )
            if subs:
                sub_lines = [
                    f"- «{s.title}» (ID: {s.subscription_id}): {s.price_rub_per_day:.2f} руб./сут."
                    for s in subs
                ]
                reply += (
                    "\nОбнаружены активные платные подписки:\n"
                    + "\n".join(sub_lines)
                    + f"\nВы можете отключить подписку (напишите «отключи подписку "
                    f"{subs[0].title}») "
                    "и подключить бесплатный «Запрет платного контента»."
                )
        elif op == OperationType.CHECK_BLOCK_REASON:
            if profile.sim_status == "ACTIVE":
                reply = f"Номер {profile.msisdn} активен, блокировок нет."
            else:
                reason = profile.block_reason or profile.sim_status
                reply = (
                    f"Статус номера {profile.msisdn}: {profile.sim_status}. "
                    f"Причина блокировки: {reason}."
                )
        elif op == OperationType.CHECK_BALANCE:
            reply = f"Баланс по номеру {profile.msisdn}: {profile.balance_rub:.2f} руб."
        elif op == OperationType.CHECK_CURRENT_TARIFF:
            extra_updates["known_tariff"] = profile.tariff_name
            reply = (
                f"Ваш текущий тариф по номеру {profile.msisdn} — «{profile.tariff_name}» "
                f"(домашний регион: {profile.home_region}). "
                f"Баланс: {profile.balance_rub:.2f} руб., статус SIM: {profile.sim_status}."
            )
        elif op == OperationType.CHECK_PACKAGES:
            remainders = await deps.billing.get_package_remainders(msisdn)
            if "get_package_remainders" not in checks:
                checks.append("get_package_remainders")
            reply = (
                f"Остаток пакетов по номеру {profile.msisdn} (тариф «{profile.tariff_name}»): "
                f"интернет — {remainders.gb_left:.1f} из {remainders.gb_total:.1f} ГБ, "
                f"минуты — {remainders.minutes_left}, SMS — {remainders.sms_left}."
            )
            if remainders.speed_throttled or remainders.gb_left <= 0:
                reply += (
                    " Основной пакет трафика исчерпан, скорость ограничена. "
                    "Можно подключить дополнительный пакет 5 ГБ (90 руб.) или 10 ГБ (150 руб.)."
                )
            elif remainders.renews_at:
                reply += f" Обновление пакетов: {remainders.renews_at}."
        elif op == OperationType.CHECK_ACTIVE_OPTIONS:
            subs = await deps.billing.get_active_subscriptions(msisdn)
            if "get_active_subscriptions" not in checks:
                checks.append("get_active_subscriptions")
            parts = [
                f"Подключённые услуги по номеру {profile.msisdn} "
                f"(тариф «{profile.tariff_name}»):"
            ]
            if profile.active_options:
                parts.append("Опции: " + ", ".join(profile.active_options) + ".")
            else:
                parts.append("Дополнительные опции не подключены.")
            if subs:
                parts.append("Платные контент-подписки:")
                for s in subs:
                    parts.append(
                        f"- «{s.title}» (ID: {s.subscription_id}): "
                        f"{s.price_rub_per_day:.2f} руб./сут. ({s.provider})"
                    )
                parts.append(
                    f"Для отключения напишите «отключи подписку {subs[0].title}»."
                )
            else:
                parts.append("Активных платных контент-подписок нет.")
            reply = "\n".join(parts)
        else:
            reply = (
                f"Профиль по номеру {profile.msisdn}: тариф «{profile.tariff_name}», "
                f"баланс {profile.balance_rub:.2f} руб., статус SIM: {profile.sim_status}."
            )

        return {
            "dialog_phase": DialogPhase.INFO_PROVIDED,
            "pending_question": None,
            "pending_handoff_reason": None,
            "pending_handoff_goal": None,
            "completed_checks": checks,
            "draft_reply": reply,
            **extra_updates,
        }

    async def diagnostics_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _resolve_thread_id(state, config)
        return await deps.diagnostics_service.run_step(
            thread_id=thread_id,
            msisdn=state.authenticated_msisdn,
            user_query=_extract_new_user_text(state),
            pending_question=state.pending_question,
            dialog_phase=state.dialog_phase,
            diagnostic_slots=state.diagnostic_slots,
            geo_context=state.geo_context,
            router_output=state.router_output,
            extracted_attachment=(
                state.extracted_attachment if state.has_new_attachment else None
            ),
            completed_checks=state.completed_checks,
            client_message_id=_get_client_message_id_from_config(config),
        )

    async def action_executor_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _resolve_thread_id(state, config)
        msisdn = state.authenticated_msisdn
        evaluation = state.policy_evaluation or PolicyEvaluation(decision=PolicyDecision.CLARIFY)
        kind = evaluation.action_kind

        if kind == "reconcile_executing":
            outcome = await deps.action_service.reconcile_executing(
                thread_id=thread_id,
                msisdn=msisdn,
            )
            return _outcome_to_state(outcome, state.completed_checks)

        if kind == "cancel":
            outcome = await deps.action_service.cancel_pending(
                thread_id=thread_id,
                msisdn=msisdn,
            )
            return _outcome_to_state(outcome, state.completed_checks)

        if kind == "propose":
            slots = state.router_output.slots if state.router_output else ExtractedSlots()
            req_op = state.requested_operation
            option_name: str | None
            if (
                state.pending_question == "offer_promised_payment"
                or req_op == OperationType.ACTIVATE_PROMISED_PAYMENT.value
            ):
                action_type = "ACTIVATE_PROMISED_PAYMENT"
                option_id = slots.option_id or "opt_promised_payment"
                option_name = slots.option_name or "Обещанный платёж 300 ₽"
            elif req_op == OperationType.ENABLE_CONTENT_BLOCK.value:
                action_type = "ENABLE_CONTENT_BLOCK"
                option_id = slots.option_id or "opt_content_block"
                option_name = slots.option_name or "Запрет платного контента"
            elif req_op == OperationType.DEACTIVATE_OPTION.value:
                action_type = "DEACTIVATE_OPTION"
                option_id = slots.option_id or ""
                option_name = slots.option_name
            else:
                action_type = "ACTIVATE_OPTION"
                resolved_id = deps.policy._resolve_option_id(slots.option_name)
                option_id = slots.option_id or resolved_id or ""
                option_name = slots.option_name

            if not option_id and not option_name:
                return {
                    "dialog_phase": DialogPhase.CLARIFYING,
                    "pending_question": "clarify_option",
                    "draft_reply": (
                        "Уточните, пожалуйста, какую опцию вы хотите подключить или отключить."
                    ),
                }
            outcome = await deps.action_service.propose_offer(
                thread_id=thread_id,
                msisdn=msisdn,
                option_id=option_id,
                option_name=option_name,
                action_type=action_type,  # type: ignore[arg-type]
            )
            return _outcome_to_state(outcome, state.completed_checks)

        if kind == "request_sms":
            outcome = await deps.action_service.confirm_and_request_sms(
                thread_id=thread_id,
                msisdn=msisdn,
            )
            return _outcome_to_state(outcome, state.completed_checks)

        if kind == "execute_otp":
            otp_code = _get_otp_from_config(config)
            outcome = await deps.action_service.confirm_with_otp(
                thread_id=thread_id,
                msisdn=msisdn,
                otp_code=otp_code,
            )
            return _outcome_to_state(outcome, state.completed_checks)

        return {
            "dialog_phase": DialogPhase.CLARIFYING,
            "pending_question": "clarify_intent",
            "draft_reply": "Уточните, пожалуйста, какое действие требуется выполнить.",
        }

    async def handoff_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _resolve_thread_id(state, config)
        evaluation = state.policy_evaluation or PolicyEvaluation(
            decision=PolicyDecision.HANDOFF,
            handoff_reason="POLICY_RESTRICTED",
        )
        reason = evaluation.handoff_reason or state.pending_handoff_reason or "POLICY_RESTRICTED"
        user_goal = (
            state.pending_handoff_goal
            or _extract_new_user_text(state)
            or state.requested_operation
            or "Запрос абонента"
        )
        extracted_msisdn = (
            state.router_output.slots.extracted_msisdn if state.router_output else None
        )
        include_receipt = state.receipt_flow_active

        outcome = await deps.handoff_service.escalate(
            thread_id=thread_id,
            authenticated_msisdn=state.authenticated_msisdn,
            handoff_reason=reason,
            user_goal=user_goal,
            geo_context=state.geo_context,
            diagnostic_slots=state.diagnostic_slots,
            completed_checks=state.completed_checks,
            client_message_id=_get_client_message_id_from_config(config),
            extracted_msisdn=extracted_msisdn,
            receipt_data=state.attachment_data if include_receipt else None,
            reconciliation_result=state.reconciliation_result if include_receipt else None,
        )
        return {
            "dialog_phase": outcome.dialog_phase,
            "pending_question": outcome.pending_question,
            "handoff_payload": outcome.handoff_payload,
            "turn_handoff": outcome.handoff_payload,
            "pending_handoff_reason": None,
            "pending_handoff_goal": None,
            "receipt_flow_active": False,
            "draft_reply": outcome.reply,
        }

    async def clarify_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _resolve_thread_id(state, config)
        evaluation = state.policy_evaluation
        active = await deps.action_service.get_active_action(
            thread_id,
            msisdn=state.authenticated_msisdn or None,
        )

        next_question: str | None
        if active is not None and active.status == ActionStatus.AWAITING_SMS:
            next_phase = DialogPhase.AWAITING_SMS
            next_question = "enter_otp"
        else:
            next_phase = DialogPhase.CLARIFYING
            next_question = (
                evaluation.pending_question if evaluation is not None else "clarify_intent"
            )

        reply = (
            evaluation.clarify_question
            if evaluation is not None and evaluation.clarify_question
            else "Уточните, пожалуйста, ваш вопрос."
        )
        if (
            next_question == "clarify_option"
            and state.requested_operation == OperationType.DEACTIVATE_OPTION.value
            and state.authenticated_msisdn
        ):
            subs = await deps.billing.get_active_subscriptions(state.authenticated_msisdn)
            if subs:
                sub_names = ", ".join(
                    f"«{s.title}» ({s.price_rub_per_day:.0f} руб./сут.)" for s in subs
                )
                reply = f"У вас подключены следующие подписки: {sub_names}. Какую именно отключить?"
        elif (
            next_question == "clarify_intent"
            and state.has_new_attachment
            and state.extracted_attachment is not None
            and state.extracted_attachment.kind == AttachmentKind.DOCUMENT
            and state.extracted_attachment.extracted_text
        ):
            snippet = state.extracted_attachment.extracted_text[:300].replace("\n", " ")
            reply = (
                f"Я изучил прикреплённый документ («{snippet}»). "
                "Уточните, пожалуйста, что именно нужно проверить: "
                "списания, платёж или условия тарифа?"
            )
        updates: dict[str, Any] = {
            "dialog_phase": next_phase,
            "pending_question": next_question,
            "draft_reply": reply,
        }
        if next_question != "confirm_handoff":
            updates["pending_handoff_reason"] = None
            updates["pending_handoff_goal"] = None
        return updates

    async def output_guardrail(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        reply = state.draft_reply or "Чем я могу помочь?"
        otp_code = _get_otp_from_config(config)
        if otp_code:
            reply = reply.replace(otp_code, "***")

        return {
            "messages": [DialogMessage(role="assistant", content=reply)],
            "turn_reply": reply,
            "last_response": reply,
            "has_new_attachment": False,
            "draft_reply": "",
            "processed_message_count": len(state.messages) + 1,
        }

    builder: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)
    builder.add_node("input_guardrail", input_guardrail)
    builder.add_node("router", router_node)
    builder.add_node("policy", policy_node)
    builder.add_node("live_data", live_data_node)
    builder.add_node("diagnostics", diagnostics_node)
    builder.add_node("action_executor", action_executor_node)
    builder.add_node("handoff", handoff_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("output_guardrail", output_guardrail)

    builder.add_edge(START, "input_guardrail")
    builder.add_conditional_edges(
        "input_guardrail",
        _route_after_input,
        {
            "output_guardrail": "output_guardrail",
            "router": "router",
        },
    )
    builder.add_edge("router", "policy")
    builder.add_conditional_edges(
        "policy",
        _route_after_policy,
        {
            "live_data": "live_data",
            "diagnostics": "diagnostics",
            "action_executor": "action_executor",
            "handoff": "handoff",
            "clarify": "clarify",
        },
    )
    builder.add_edge("live_data", "output_guardrail")
    builder.add_edge("diagnostics", "output_guardrail")
    builder.add_edge("action_executor", "output_guardrail")
    builder.add_edge("handoff", "output_guardrail")
    builder.add_edge("clarify", "output_guardrail")
    builder.add_edge("output_guardrail", END)

    return builder.compile(checkpointer=checkpointer)
