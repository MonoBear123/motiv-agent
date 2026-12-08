"""Deterministic rule-based NLUPort stub for tests without external LLM APIs."""

from __future__ import annotations

import re

from motiv_agent.domain.schemas import (
    DialogPhase,
    GeoContext,
    NLUOutput,
)

_PHONE_RE = re.compile(r"(?:\+7|8|7)[\s\-()]*(?:\d[\s\-()]*){10}")

_YES_PHRASES = {
    "да",
    "давай",
    "подтверждаю",
    "согласен",
    "согласна",
    "подключай",
    "подключайте",
    "ок",
    "окей",
    "ага",
    "конечно",
}

_NO_PHRASES = {
    "нет",
    "не надо",
    "не нужно",
    "отказ",
    "отказываюсь",
}

_CANCEL_EXACT = {
    "отмена",
    "отменить",
    "отмени",
    "отменяй",
    "стоп",
    "передумал",
    "передумала",
}


def _extract_msisdn(text: str) -> str | None:
    match = _PHONE_RE.search(text)
    if not match:
        return None
    digits = "".join(ch for ch in match.group(0) if ch.isdigit())
    if len(digits) == 11 and digits[0] in ("7", "8"):
        return f"+7{digits[1:]}"
    return None


def _extract_option_id(lower_text: str) -> str | None:
    if re.search(r"\b10\s*(?:гб|gb)\b", lower_text):
        return "pkg_internet_10gb"
    if re.search(r"\b5\s*(?:гб|gb)\b", lower_text):
        return "pkg_internet_5gb"
    return None


class StubNLUAdapter:
    """Deterministic NLUPort classifying intents and extracting slots without LLM calls."""

    async def parse(
        self,
        text: str,
        *,
        dialog_phase: DialogPhase,
        pending_question: str | None,
        geo_context: GeoContext,
        has_active_action: bool,
    ) -> NLUOutput:
        """Extract intent, requested_operation, and slots without making policy decisions."""
        raw = text.strip()
        lower = raw.lower()
        clean = re.sub(r"[.!?,:;]+", "", lower).strip()
        extracted_msisdn = _extract_msisdn(raw)

        if not clean:
            return NLUOutput(
                intent="empty",
                requested_operation="none",
                extracted_msisdn=extracted_msisdn,
            )

        # Short yes/no/cancel utterances
        if clean in _CANCEL_EXACT or clean.startswith(
            ("отмена ", "отмени операцию", "отмени заказ")
        ):
            return NLUOutput(
                intent="short_reply",
                requested_operation="cancel_action",
                short_reply="cancel",
                extracted_msisdn=extracted_msisdn,
            )
        if clean in _YES_PHRASES:
            return NLUOutput(
                intent="short_reply",
                requested_operation="confirm_action",
                short_reply="yes",
                extracted_msisdn=extracted_msisdn,
            )
        if clean in _NO_PHRASES:
            return NLUOutput(
                intent="short_reply",
                requested_operation="reject_action",
                short_reply="no",
                extracted_msisdn=extracted_msisdn,
            )

        # Follow-up answer when agent asked which option to activate
        if pending_question == "clarify_option":
            opt_id = _extract_option_id(lower)
            if opt_id is not None:
                return NLUOutput(
                    intent="manage_options",
                    requested_operation="activate_option",
                    option_id=opt_id,
                    extracted_msisdn=extracted_msisdn,
                )

        # Refund dispute (m007) MUST be checked before generic charge-check (m117) or cancel
        is_refund = any(
            kw in lower
            for kw in (
                "верните деньг",
                "вернуть деньг",
                "верните средств",
                "вернуть средств",
                "возврат",
                "отменить списание",
                "отмените списание",
            )
        )
        if is_refund:
            return NLUOutput(
                intent="dispute_charge",
                requested_operation="refund_charge",
                extracted_msisdn=extracted_msisdn,
                is_topic_change=has_active_action,
            )

        # Billing charge inspection (m117)
        is_charge_check = any(
            kw in lower
            for kw in (
                "списание",
                "списали",
                "сняли",
                "снимут",
                "начислен",
            )
        )
        if is_charge_check:
            return NLUOutput(
                intent="dispute_charge",
                requested_operation="check_billing_charges",
                extracted_msisdn=extracted_msisdn,
                is_topic_change=has_active_action,
            )

        # Stolen / lost SIM blocking (HANDOFF) vs checking block reason (READ)
        if any(
            kw in lower
            for kw in (
                "украли",
                "украден",
                "потерял",
                "потеряла",
                "заблокируйте сим",
                "заблокировать сим",
                "срочно заблокируйте",
            )
        ):
            return NLUOutput(
                intent="sim_block",
                requested_operation="block_sim_stolen",
                extracted_msisdn=extracted_msisdn,
                is_topic_change=has_active_action,
            )

        if any(
            kw in lower
            for kw in (
                "почему заблокирован",
                "заблокирован номер",
                "заблокирован мой номер",
                "причина блокировки",
                "статус сим",
                "статус номера",
            )
        ):
            return NLUOutput(
                intent="sim_block",
                requested_operation="get_block_reason",
                extracted_msisdn=extracted_msisdn,
                is_topic_change=has_active_action,
            )

        # Option activation request
        if any(kw in lower for kw in ("подключ", "добав", "активир")) and any(
            kw in lower for kw in ("пакет", "интернет", "гб", "gb", "опци")
        ):
            return NLUOutput(
                intent="manage_options",
                requested_operation="activate_option",
                option_id=_extract_option_id(lower),
                extracted_msisdn=extracted_msisdn,
            )

        # Balance check
        if any(
            kw in lower
            for kw in ("баланс", "сколько денег", "на счету", "на счете", "на счёте")
        ):
            return NLUOutput(
                intent="check_balance",
                requested_operation="check_balance",
                extracted_msisdn=extracted_msisdn,
                is_topic_change=has_active_action,
            )

        # Tariff info
        if any(
            kw in lower
            for kw in ("мой тариф", "какой у меня тариф", "какой тариф", "узнать тариф")
        ):
            return NLUOutput(
                intent="check_tariff",
                requested_operation="get_tariff_info",
                extracted_msisdn=extracted_msisdn,
                is_topic_change=has_active_action,
            )

        # Explicit operator escalation
        if any(kw in lower for kw in ("оператор", "специалист", "человек", "поддержк")):
            return NLUOutput(
                intent="operator",
                requested_operation="request_operator",
                extracted_msisdn=extracted_msisdn,
                is_topic_change=has_active_action,
            )

        # Basic diagnostics intent recognition
        if any(kw in lower for kw in ("не работает интернет", "пропал интернет", "нет интернета")):
            return NLUOutput(
                intent="internet_issue",
                requested_operation="diagnose_internet",
                extracted_msisdn=extracted_msisdn,
                is_topic_change=has_active_action,
            )

        return NLUOutput(
            intent="unknown",
            requested_operation="unknown",
            extracted_msisdn=extracted_msisdn,
            is_topic_change=has_active_action and dialog_phase != DialogPhase.IDLE,
        )
