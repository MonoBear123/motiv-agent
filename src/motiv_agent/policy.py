"""Deterministic PolicyEngine enforcing access boundaries and action safety."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from motiv_agent.domain.schemas import (
    ActionStatus,
    DialogPhase,
    GeoContext,
    NLUOutput,
    OperationType,
    PendingAction,
    PolicyDecision,
    PolicyEvaluation,
    RouterOutput,
)


@dataclass(frozen=True)
class _OperationRule:
    decision: PolicyDecision
    handoff_reason: str | None = None
    requires_auth: bool = False
    requires_option: bool = False


_OPERATION_MATRIX: dict[OperationType, _OperationRule] = {
    # Knowledge / Catalog READ operations
    OperationType.CHECK_TARIFF_PRICE: _OperationRule(decision=PolicyDecision.READ),
    OperationType.CHECK_ROAMING_PRICE: _OperationRule(decision=PolicyDecision.READ),
    OperationType.GET_FAQ_INSTRUCTION: _OperationRule(decision=PolicyDecision.READ),
    OperationType.RECONCILE_PAYMENT: _OperationRule(
        decision=PolicyDecision.READ,
        requires_auth=True,
    ),
    # Live Billing READ operations (m117, block reason, balance)
    OperationType.CHECK_CHARGES: _OperationRule(
        decision=PolicyDecision.READ,
        requires_auth=True,
    ),
    OperationType.CHECK_BLOCK_REASON: _OperationRule(
        decision=PolicyDecision.READ,
        requires_auth=True,
    ),
    OperationType.CHECK_BALANCE: _OperationRule(
        decision=PolicyDecision.READ,
        requires_auth=True,
    ),
    OperationType.CHECK_CURRENT_TARIFF: _OperationRule(
        decision=PolicyDecision.READ,
        requires_auth=True,
    ),
    OperationType.CHECK_PACKAGES: _OperationRule(
        decision=PolicyDecision.READ,
        requires_auth=True,
    ),
    OperationType.CHECK_ACTIVE_OPTIONS: _OperationRule(
        decision=PolicyDecision.READ,
        requires_auth=True,
    ),
    OperationType.SMALL_TALK: _OperationRule(
        decision=PolicyDecision.READ,
        requires_auth=False,
    ),
    # Restricted administrative HANDOFF operations (m007, stolen SIM, operator)
    OperationType.REQUEST_REFUND: _OperationRule(
        decision=PolicyDecision.HANDOFF,
        handoff_reason="POLICY_RESTRICTED_REFUND",
    ),
    OperationType.BLOCK_SIM: _OperationRule(
        decision=PolicyDecision.HANDOFF,
        handoff_reason="POLICY_RESTRICTED_BLOCK_STOLEN_SIM",
    ),
    OperationType.REQUEST_OPERATOR: _OperationRule(
        decision=PolicyDecision.HANDOFF,
        handoff_reason="USER_REQUESTED_OPERATOR",
    ),
    # Mutating actions requiring offer + SMS OTP
    OperationType.ACTIVATE_OPTION: _OperationRule(
        decision=PolicyDecision.CONFIRM_AND_ACT,
        requires_auth=True,
        requires_option=True,
    ),
    OperationType.DEACTIVATE_OPTION: _OperationRule(
        decision=PolicyDecision.CONFIRM_AND_ACT,
        requires_auth=True,
        requires_option=True,
    ),
    OperationType.ENABLE_CONTENT_BLOCK: _OperationRule(
        decision=PolicyDecision.CONFIRM_AND_ACT,
        requires_auth=True,
        requires_option=False,
    ),
    OperationType.ACTIVATE_PROMISED_PAYMENT: _OperationRule(
        decision=PolicyDecision.CONFIRM_AND_ACT,
        requires_auth=True,
        requires_option=False,
    ),
    # Diagnostics
    OperationType.DIAGNOSE_ISSUE: _OperationRule(
        decision=PolicyDecision.DIAGNOSE,
        requires_auth=True,
    ),
}

_LEGACY_TO_OPERATION: dict[tuple[str, str], OperationType] = {
    ("dispute_charge", "check_billing_charges"): OperationType.CHECK_CHARGES,
    ("dispute_charge", "refund_charge"): OperationType.REQUEST_REFUND,
    ("sim_block", "get_block_reason"): OperationType.CHECK_BLOCK_REASON,
    ("sim_block", "block_sim_stolen"): OperationType.BLOCK_SIM,
    ("sim_block", "block_sim_lost"): OperationType.BLOCK_SIM,
    ("sim_block", "unblock_sim"): OperationType.BLOCK_SIM,
    ("manage_options", "activate_option"): OperationType.ACTIVATE_OPTION,
    ("check_balance", "check_balance"): OperationType.CHECK_BALANCE,
    ("check_tariff", "get_tariff_info"): OperationType.CHECK_TARIFF_PRICE,
    ("roaming", "get_roaming_info"): OperationType.CHECK_ROAMING_PRICE,
    ("internet_issue", "diagnose_internet"): OperationType.DIAGNOSE_ISSUE,
    ("operator", "request_operator"): OperationType.REQUEST_OPERATOR,
}


def normalize_msisdn(raw: str) -> str:
    """Normalize Russian MSISDN digits to +7XXXXXXXXXX for boundary comparison."""
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) == 11 and digits[0] in ("7", "8"):
        return f"+7{digits[1:]}"
    if len(digits) == 10:
        return f"+7{digits}"
    return raw.strip()


def _nlu_to_router(nlu: NLUOutput) -> RouterOutput:
    from motiv_agent.domain.schemas import ExtractedSlots

    op = _LEGACY_TO_OPERATION.get((nlu.intent, nlu.requested_operation), OperationType.UNKNOWN)
    if nlu.short_reply == "cancel" or nlu.requested_operation == "cancel_action":
        op = OperationType.CANCEL_ACTION
    short_intent: Literal["AFFIRM", "DENY", "NONE"] = "NONE"
    if nlu.short_reply == "yes":
        short_intent = "AFFIRM"
    elif nlu.short_reply == "no":
        short_intent = "DENY"
    return RouterOutput(
        intent=nlu.intent,
        requested_operation=op,
        slots=ExtractedSlots(
            option_id=nlu.option_id,
            home_region=nlu.geo_updates.home_region if nlu.geo_updates else None,
            current_location=nlu.geo_updates.current_location if nlu.geo_updates else None,
            roaming_country=nlu.geo_updates.roaming_country if nlu.geo_updates else None,
            extracted_msisdn=nlu.extracted_msisdn,
            short_reply_intent=short_intent,
        ),
        confidence=nlu.confidence,
    )


class PolicyEngine:
    """Pure deterministic policy evaluator. Sole authority on execution decisions."""

    def evaluate_router(
        self,
        *,
        router: RouterOutput,
        authenticated_msisdn: str,
        dialog_phase: DialogPhase,
        pending_question: str | None,
        active_action: PendingAction | None,
        geo_context: GeoContext,
        otp_code_present: bool,
        pending_handoff_reason: str | None = None,
    ) -> PolicyEvaluation:
        """Return deterministic routing and action instructions from RouterOutput."""
        if active_action is not None and active_action.status == ActionStatus.EXECUTING:
            return PolicyEvaluation(
                decision=PolicyDecision.CONFIRM_AND_ACT,
                action_kind="reconcile_executing",
                reason_note=(
                    "Active action is EXECUTING; local cancel is forbidden and status "
                    "must be reconciled via get_operation_status."
                ),
            )

        if router.requested_operation == OperationType.CANCEL_ACTION:
            return self._handle_cancel(active_action)

        if otp_code_present:
            return self._handle_otp(active_action)

        if (
            router.slots.short_reply_intent in ("AFFIRM", "DENY")
            and not (router.slots.option_id or router.slots.option_name)
            and (
                router.requested_operation
                in (
                    OperationType.UNKNOWN,
                    OperationType.ACTIVATE_OPTION,
                    OperationType.DEACTIVATE_OPTION,
                    OperationType.ENABLE_CONTENT_BLOCK,
                    OperationType.ACTIVATE_PROMISED_PAYMENT,
                    OperationType.REQUEST_OPERATOR,
                    OperationType.DIAGNOSE_ISSUE,
                )
            )
        ):
            return self._handle_short_reply(
                short_reply=router.slots.short_reply_intent,
                dialog_phase=dialog_phase,
                pending_question=pending_question,
                active_action=active_action,
                pending_handoff_reason=pending_handoff_reason,
            )

        cancel_stale = active_action is not None and active_action.status in (
            ActionStatus.PROPOSED,
            ActionStatus.AWAITING_SMS,
        )

        rule = _OPERATION_MATRIX.get(router.requested_operation)
        if rule is None:
            return PolicyEvaluation(
                decision=PolicyDecision.CLARIFY,
                clarify_question=(
                    "Уточните, пожалуйста, чем я могу помочь: узнать условия тарифа, "
                    "роуминг, проверить баланс/списания или подключить опцию?"
                ),
                pending_question="clarify_intent",
                cancel_stale_action=cancel_stale,
                reason_note=f"No policy rule for {router.requested_operation.value}.",
            )

        if rule.requires_auth:
            auth_block = self._check_auth_boundary(
                authenticated_msisdn=authenticated_msisdn,
                extracted_msisdn=router.slots.extracted_msisdn,
                cancel_stale=cancel_stale,
            )
            if auth_block is not None:
                return auth_block

        if rule.decision == PolicyDecision.HANDOFF:
            return PolicyEvaluation(
                decision=PolicyDecision.HANDOFF,
                handoff_reason=rule.handoff_reason or "POLICY_RESTRICTED",
                cancel_stale_action=cancel_stale,
                reason_note=f"Deterministic handoff for {router.requested_operation.value}.",
            )

        if rule.decision == PolicyDecision.CONFIRM_AND_ACT:
            option_ref = (
                router.slots.option_id
                or self._resolve_option_id(router.slots.option_name)
                or (
                    router.slots.option_name.strip()
                    if router.slots.option_name and router.slots.option_name.strip()
                    else None
                )
            )
            if rule.requires_option and not option_ref:
                clarify_text = (
                    "Уточните, пожалуйста, какую именно подписку или опцию вы хотите отключить?"
                    if router.requested_operation == OperationType.DEACTIVATE_OPTION
                    else (
                        "Уточните, пожалуйста, какой именно пакет или опцию вы хотите "
                        "подключить (например, пакет интернета 5 ГБ или 10 ГБ)?"
                    )
                )
                return PolicyEvaluation(
                    decision=PolicyDecision.CLARIFY,
                    clarify_question=clarify_text,
                    pending_question="clarify_option",
                    cancel_stale_action=cancel_stale,
                    reason_note="Option identifier/name missing for option action.",
                )
            return PolicyEvaluation(
                decision=PolicyDecision.CONFIRM_AND_ACT,
                action_kind="propose",
                pending_question="confirm_offer",
                cancel_stale_action=cancel_stale,
                reason_note="Offer proposal allowed; requires explicit confirmation and OTP.",
            )

        # Never fall back to home_region when roaming_country is absent.
        if (
            router.requested_operation == OperationType.CHECK_ROAMING_PRICE
            and not router.slots.roaming_country
            and not geo_context.roaming_country
        ):
            return PolicyEvaluation(
                decision=PolicyDecision.CLARIFY,
                clarify_question=(
                    "Подскажите, пожалуйста, в какую страну вы планируете поездку?"
                ),
                pending_question="clarify_roaming_country",
                cancel_stale_action=cancel_stale,
                reason_note="Roaming query missing roaming_country (home_region not used).",
            )

        return PolicyEvaluation(
            decision=rule.decision,
            cancel_stale_action=cancel_stale,
            reason_note=(
                f"Policy allowed {rule.decision.value} for {router.requested_operation.value}."
            ),
        )

    def evaluate(
        self,
        *,
        nlu: NLUOutput,
        authenticated_msisdn: str,
        dialog_phase: DialogPhase,
        pending_question: str | None,
        active_action: PendingAction | None,
        geo_context: GeoContext,
        otp_code_present: bool,
    ) -> PolicyEvaluation:
        """Evaluate legacy NLUOutput via unified RouterOutput rules."""
        return self.evaluate_router(
            router=_nlu_to_router(nlu),
            authenticated_msisdn=authenticated_msisdn,
            dialog_phase=dialog_phase,
            pending_question=pending_question,
            active_action=active_action,
            geo_context=geo_context,
            otp_code_present=otp_code_present,
        )

    @staticmethod
    def _resolve_option_id(option_name: str | None) -> str | None:
        if not option_name:
            return None
        low = option_name.lower()
        if "10" in low:
            return "pkg_internet_10gb"
        if "5" in low:
            return "pkg_internet_5gb"
        if "обещан" in low:
            return "opt_promised_payment"
        if "запрет" in low and "контент" in low:
            return "opt_content_block"
        return None

    @staticmethod
    def _handle_cancel(active_action: PendingAction | None) -> PolicyEvaluation:
        if active_action is not None and active_action.status in (
            ActionStatus.PROPOSED,
            ActionStatus.AWAITING_SMS,
        ):
            return PolicyEvaluation(
                decision=PolicyDecision.CONFIRM_AND_ACT,
                action_kind="cancel",
                reason_note="Cancelling non-executing pending action locally.",
            )
        return PolicyEvaluation(
            decision=PolicyDecision.CLARIFY,
            clarify_question="Активных неподтверждённых операций нет. Чем ещё могу помочь?",
            pending_question="clarify_intent",
            reason_note="Nothing active to cancel.",
        )

    @staticmethod
    def _handle_otp(active_action: PendingAction | None) -> PolicyEvaluation:
        if active_action is not None and active_action.status == ActionStatus.AWAITING_SMS:
            return PolicyEvaluation(
                decision=PolicyDecision.CONFIRM_AND_ACT,
                action_kind="execute_otp",
                pending_question="enter_otp",
                reason_note="Out-of-band OTP received for AWAITING_SMS action.",
            )
        if active_action is not None and active_action.status == ActionStatus.PROPOSED:
            return PolicyEvaluation(
                decision=PolicyDecision.CLARIFY,
                clarify_question="Сначала подтвердите условия предложения словом «да».",
                pending_question="confirm_offer",
                reason_note="OTP supplied before offer confirmation.",
            )
        return PolicyEvaluation(
            decision=PolicyDecision.CLARIFY,
            clarify_question="Сейчас нет операции, ожидающей подтверждения по SMS.",
            pending_question="clarify_intent",
            reason_note="OTP supplied without AWAITING_SMS action.",
        )

    @staticmethod
    def _handle_short_reply(
        *,
        short_reply: str,
        dialog_phase: DialogPhase,
        pending_question: str | None,
        active_action: PendingAction | None,
        pending_handoff_reason: str | None = None,
    ) -> PolicyEvaluation:
        if dialog_phase == DialogPhase.AWAITING_SMS:
            if short_reply == "DENY" and active_action is not None:
                return PolicyEvaluation(
                    decision=PolicyDecision.CONFIRM_AND_ACT,
                    action_kind="cancel",
                    reason_note="User declined during AWAITING_SMS.",
                )
            return PolicyEvaluation(
                decision=PolicyDecision.CLARIFY,
                clarify_question=(
                    "Для подтверждения операции введите код из SMS "
                    "или напишите «отмена»."
                ),
                pending_question="enter_otp",
                reason_note="Plain yes without OTP cannot trigger execution.",
            )

        if (
            pending_question == "confirm_offer"
            and active_action is not None
            and active_action.status == ActionStatus.PROPOSED
        ):
            if short_reply == "AFFIRM":
                return PolicyEvaluation(
                    decision=PolicyDecision.CONFIRM_AND_ACT,
                    action_kind="request_sms",
                    pending_question="enter_otp",
                    reason_note="User confirmed offer; transitioning PROPOSED -> AWAITING_SMS.",
                )
            return PolicyEvaluation(
                decision=PolicyDecision.CONFIRM_AND_ACT,
                action_kind="cancel",
                reason_note="User declined proposed offer.",
            )

        if pending_question == "offer_promised_payment":
            if short_reply == "AFFIRM":
                return PolicyEvaluation(
                    decision=PolicyDecision.CONFIRM_AND_ACT,
                    action_kind="propose",
                    pending_question="confirm_offer",
                    reason_note="User agreed to review promised payment offer.",
                )
            return PolicyEvaluation(
                decision=PolicyDecision.CLARIFY,
                clarify_question=(
                    "Хорошо. Для восстановления связи пополните счёт удобным способом."
                ),
                pending_question=None,
                reason_note="User declined promised payment offer.",
            )

        if pending_question == "clarify_option" and short_reply == "DENY":
            return PolicyEvaluation(
                decision=PolicyDecision.CLARIFY,
                clarify_question="Хорошо, если потребуется работа с опциями — обращайтесь.",
                pending_question=None,
                reason_note="User declined option clarification.",
            )

        if pending_question == "confirm_handoff":
            if short_reply == "AFFIRM":
                return PolicyEvaluation(
                    decision=PolicyDecision.HANDOFF,
                    handoff_reason=pending_handoff_reason or "NO_GROUNDED_DATA_ESCALATED",
                    reason_note="User accepted operator escalation.",
                )
            return PolicyEvaluation(
                decision=PolicyDecision.CLARIFY,
                clarify_question="Хорошо, если появятся другие вопросы — обращайтесь.",
                pending_question=None,
                reason_note="User declined handoff offer.",
            )

        if dialog_phase == DialogPhase.DIAGNOSING:
            return PolicyEvaluation(
                decision=PolicyDecision.DIAGNOSE,
                pending_question=pending_question,
                reason_note="Short reply consumed in ongoing diagnostics.",
            )

        return PolicyEvaluation(
            decision=PolicyDecision.CLARIFY,
            clarify_question="Уточните, пожалуйста, какой вопрос или действие вы имеете в виду?",
            pending_question="clarify_intent",
            reason_note=(
                f"Short reply '{short_reply}' in phase {dialog_phase.value} "
                f"with pending_question={pending_question!r} must not mutate state."
            ),
        )

    @staticmethod
    def _check_auth_boundary(
        *,
        authenticated_msisdn: str,
        extracted_msisdn: str | None,
        cancel_stale: bool,
    ) -> PolicyEvaluation | None:
        if not authenticated_msisdn.strip():
            return PolicyEvaluation(
                decision=PolicyDecision.CLARIFY,
                clarify_question=(
                    "Для доступа к данным счёта и операциям требуется "
                    "авторизация в приложении."
                ),
                pending_question="clarify_intent",
                cancel_stale_action=cancel_stale,
                reason_note="Missing authenticated_msisdn.",
            )
        if extracted_msisdn and (
            normalize_msisdn(extracted_msisdn) != normalize_msisdn(authenticated_msisdn)
        ):
            return PolicyEvaluation(
                decision=PolicyDecision.CLARIFY,
                clarify_question=(
                    "Данные счёта и операции доступны только для номера, "
                    "под которым выполнена авторизация в текущей сессии."
                ),
                pending_question="clarify_intent",
                cancel_stale_action=cancel_stale,
                reason_note="Extracted phone number does not match authenticated_msisdn.",
            )
        return None
