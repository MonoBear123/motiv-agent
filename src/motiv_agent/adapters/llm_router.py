"""Context-aware LLM and stub router adapters implementing RouterPort."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONObject

from motiv_agent.adapters.kb_augmentor import strip_markdown_json_fence
from motiv_agent.config import Settings
from motiv_agent.domain.date_parsing import parse_russian_date
from motiv_agent.domain.schemas import (
    DialogPhase,
    ExtractedSlots,
    OperationType,
    RouterOutput,
)

logger = logging.getLogger(__name__)

_PHONE_RE = re.compile(r"(?:\+7|8|7)[\s\-()]*(?:\d[\s\-()]*){10}")
_USSD_RE = re.compile(r"\*[0-9*#]+#")
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_RU_DATE_RE = re.compile(r"\b(\d{2})\.(\d{2})\.(20\d{2})\b")
_AMOUNT_RE = re.compile(r"(\d+(?:[.,]\d{1,2})?)\s*(?:руб\.?|р\.?|₽)", re.IGNORECASE)
_TXN_RE = re.compile(r"\b([A-Za-zА-Яа-я0-9][A-Za-zА-Яа-я0-9_-]{3,})\b")
_TARIFF_QUOTED_RE = re.compile(r"[«\"']([^«»\"']{2,40})[»\"']")
_OPT_ID_RE = re.compile(r"\b((?:opt|pkg|sub)_[a-z0-9_]+)\b", re.IGNORECASE)
_OPT_NAME_AFTER_KW_RE = re.compile(
    r"(?:опци[юяи]|подписк[уаи]|услуг[уаи]|пакет)\s+[«\"']?([А-ЯЁA-Za-zа-яё0-9][А-ЯЁA-Za-zа-яё0-9\s\-]{1,40}?)(?=\s*[?.!,]|$)",
    re.IGNORECASE,
)
_TARIFF_PHRASE_RE = re.compile(
    r"тариф\w*\s+[«\"']?([А-ЯЁA-Za-zа-яё0-9][А-ЯЁA-Za-zа-яё0-9\s\-]{0,35}?)"
    r"(?=\s+(?:в\b|для\b|по\b|на\b|за\b|сколько\b|стоит\b)|\s*[?.!,]|$)",
    re.IGNORECASE,
)
_TARIFF_STOPWORDS = {
    "стоит",
    "стоимость",
    "цена",
    "почём",
    "узнать",
    "мой",
    "на",
    "в",
    "для",
    "по",
}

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

_ROUTER_SYSTEM_PROMPT = """Ты NLU-роутер поддержки мобильного оператора «Мотив».
Твоя задача — ТОЛЬКО классифицировать intent, выбрать requested_operation и извлечь slots.
Ты НЕ принимаешь бизнес-решений и не отвечаешь пользователю.

Допустимые значения requested_operation (строго одно из них):
- CHECK_TARIFF_PRICE — узнать цену или условия конкретного тарифа в каталоге/БЗ
- CHECK_CURRENT_TARIFF — узнать свой текущий подключённый тариф («какой у меня тариф», «мой тариф»)
- CHECK_ROAMING_PRICE — стоимость связи/интернета в роуминге
- GET_FAQ_INSTRUCTION — инструкции (APN, eSIM, USSD-команды, раздача интернета, MNP, правила)
- RECONCILE_PAYMENT — сверка не пришедшего платежа / чека
- CHECK_CHARGES — проверка недавних списаний со счёта
- REQUEST_REFUND — требование вернуть/отменить списанные деньги
- CHECK_BLOCK_REASON — узнать причину блокировки своего номера / статус SIM
- BLOCK_SIM — просьба заблокировать украденную/потерянную SIM
- ACTIVATE_OPTION — подключить пакет интернета или опцию
- DEACTIVATE_OPTION — отключить подключённую опцию или платную подписку
- ENABLE_CONTENT_BLOCK — подключить бесплатный запрет платного контента
- ACTIVATE_PROMISED_PAYMENT — оформить обещанный платёж
- CHECK_BALANCE — проверить текущий баланс счёта
- CHECK_PACKAGES — проверить личный остаток гигабайт, минут и SMS
- CHECK_ACTIVE_OPTIONS — посмотреть список своих подключённых опций и подписок
- SMALL_TALK — приветствия, благодарности, прощания («привет», «здравствуйте», «спасибо», «пока»)
- REQUEST_OPERATOR — прямой запрос перевода на живого специалиста/оператора
- DIAGNOSE_ISSUE — диагностика проблем (интернет, звонки, роуминг, уходят деньги/подписки)
- CANCEL_ACTION — отмена текущей неподтверждённой операции («отмена», «отмени»)
- UNKNOWN — неясный запрос или одиночный короткий ответ без активного вопроса

Формат JSON-ответа (без markdown-обёрток, строго валидный JSON):
{
  "intent": "string",
  "requested_operation": "CHECK_TARIFF_PRICE | ... | UNKNOWN",
  "slots": {
    "tariff_name": "string | null",
    "option_name": "string | null",
    "option_id": "string | null",
    "home_region": "string | null",
    "current_location": "string | null",
    "roaming_country": "string | null",
    "ussd_query": "string | null",
    "diagnostic_fact": "string | null",
    "extracted_msisdn": "string | null",
    "transaction_id": "string | null",
    "payment_time": "string | null",
    "payment_date": "string | null (YYYY-MM-DD)",
    "amount_rub": "number | null",
    "short_reply_intent": "AFFIRM | DENY | NONE"
  },
  "confidence": 0.95,
  "missing_slots": []
}
Для отсутствующих значений в slots ОБЯЗАТЕЛЬНО используй null (а для short_reply_intent — "NONE").

Строгие правила:
1. Различай home_region (домашний регион SIM) и current_location / roaming_country
   (страна/место поездки). Никогда не подставляй home_region в roaming_country.
2. Короткие ответы «да» / «нет» интерпретируй ТОЛЬКО относительно pending_question.
   Если pending_question равен null/None, одиночное «да» или «нет» ОБЯЗАТЕЛЬНО
   классифицируй как requested_operation = UNKNOWN (short_reply_intent = AFFIRM/DENY).
3. Если активен pending_question, но пользователь задал новый самостоятельный вопрос
   (например, «Какой у меня баланс?»), распознай новую операцию и не подставляй
   текст нового вопроса в старый слот (roaming_country / home_region).
4. Приветствия и благодарности («привет», «здравствуйте», «спасибо», «пока»)
   классифицируй как SMALL_TALK.
5. Вопрос о своём текущем тарифе («какой у меня тариф», «мой тариф»)
   классифицируй как CHECK_CURRENT_TARIFF, а не CHECK_TARIFF_PRICE.
6. Различай проверку списаний (CHECK_CHARGES) и требование возврата (REQUEST_REFUND).
7. Различай проверку причины блокировки (CHECK_BLOCK_REASON) и просьбу
   заблокировать украденную/потерянную SIM (BLOCK_SIM).
8. Указывай missing_slots, если для точного ответа явно не хватает слота
   (например, roaming_country или home_region).
"""


def _extract_msisdn(text: str) -> str | None:
    match = _PHONE_RE.search(text)
    if not match:
        return None
    digits = "".join(ch for ch in match.group(0) if ch.isdigit())
    if len(digits) == 11 and digits[0] in ("7", "8"):
        return f"+7{digits[1:]}"
    return None


def _extract_region(lower: str) -> str | None:
    if any(tok in lower for tok in ("свердловск", "екатеринбург", "екб")):
        return "Свердловская область"
    if any(tok in lower for tok in ("хмао", "ханты", "югр", "сургут")):
        return "ХМАО"
    if "курган" in lower:
        return "Курганская область"
    return None


def _extract_roaming_country(lower: str) -> str | None:
    if "турц" in lower:
        return "Турция"
    if "казахстан" in lower:
        return "Казахстан"
    if "оаэ" in lower or "дуба" in lower:
        return "ОАЭ"
    if "таиланд" in lower or "тайланд" in lower:
        return "Таиланд"
    if "грузи" in lower:
        return "Грузия"
    if "армен" in lower:
        return "Армения"
    if "узбекистан" in lower:
        return "Узбекистан"
    if "егип" in lower:
        return "Египет"
    if "беларус" in lower:
        return "Беларусь"
    return None


def _extract_tariff_name(raw: str) -> str | None:
    quoted = _TARIFF_QUOTED_RE.search(raw)
    if quoted:
        return quoted.group(1).strip()
    phrase = _TARIFF_PHRASE_RE.search(raw)
    if phrase:
        cand = phrase.group(1).strip("«»\"' ").strip()
        if cand and cand.casefold() not in _TARIFF_STOPWORDS:
            return cand
    lower = raw.lower()
    if any(w in lower for w in ("свой", "своего", "своем", "своём")):
        return "Свой"
    return None


def _extract_option_ref(raw: str, lower: str) -> tuple[str | None, str | None]:
    id_match = _OPT_ID_RE.search(raw)
    if id_match:
        return id_match.group(1), None
    if re.search(r"\b10\s*(?:гб|gb)\b", lower):
        return "pkg_internet_10gb", "Пакет интернета 10 ГБ"
    if re.search(r"\b5\s*(?:гб|gb)\b", lower):
        return "pkg_internet_5gb", "Пакет интернета 5 ГБ"
    if "обещан" in lower:
        return "opt_promised_payment", "Обещанный платёж 300 ₽"
    if "запрет" in lower and "контент" in lower:
        return "opt_content_block", "Запрет платного контента"
    if "гороскоп" in lower:
        return None, "Гороскоп Про"
    quoted = _TARIFF_QUOTED_RE.search(raw)
    if quoted:
        return None, quoted.group(1).strip()
    phrase = _OPT_NAME_AFTER_KW_RE.search(raw)
    if phrase:
        cand = phrase.group(1).strip("«»\"' ").strip()
        stop = {"интернет", "интернета", "связи", "мотив", "платную", "платный"}
        if cand and cand.casefold() not in stop:
            return None, cand
    return None, None


def _extract_option_id(lower: str) -> tuple[str | None, str | None]:
    return _extract_option_ref(lower, lower)


def _extract_receipt_clarification(
    raw: str,
    *,
    allow_bare_token: bool = False,
) -> tuple[float | None, str | None, str | None, str | None]:
    amount_rub: float | None = None
    amount_match = _AMOUNT_RE.search(raw)
    if amount_match:
        amount_rub = float(amount_match.group(1).replace(",", "."))

    payment_date = parse_russian_date(raw)

    payment_time: str | None = None
    time_match = _TIME_RE.search(raw)
    if time_match:
        hour, minute = time_match.groups()
        payment_time = f"{int(hour):02d}:{minute}"

    transaction_id: str | None = None
    stripped = raw.strip()
    if payment_time is None and amount_rub is None and payment_date is None:
        # Require digits in transaction ID unless answering clarify_receipt_transaction_id
        candidates = [
            tok
            for tok in _TXN_RE.findall(stripped)
            if tok.lower() not in {"номер", "операции", "операция", "транзакция", "платеж", "чек"}
            and (allow_bare_token or any(ch.isdigit() for ch in tok))
        ]
        if candidates:
            transaction_id = candidates[-1]
        elif allow_bare_token and stripped:
            transaction_id = stripped

    return amount_rub, payment_date, payment_time, transaction_id


class LlmRouterAdapter:
    """OpenAI-compatible Structured Outputs router implementing RouterPort."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._model = settings.llm_model
        self._timeout = settings.llm_timeout_sec
        self._client = client or AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_sec,
        )

    async def route(
        self,
        message: str,
        dialog_phase: DialogPhase,
        pending_question: str | None,
        known_slots: dict[str, Any],
        recent_messages: list[dict[str, str]],
    ) -> RouterOutput:
        """Route user message with Structured Outputs and safe fallback on errors."""
        clean_lower = re.sub(r"[.!?,:;]+", "", message.strip().lower()).strip()
        if not clean_lower:
            return RouterOutput(
                intent="empty",
                requested_operation=OperationType.UNKNOWN,
                confidence=1.0,
            )

        trimmed_history = [
            {
                "role": str(m.get("role", "user")),
                "content": str(m.get("content", "")),
            }
            for m in recent_messages[-6:]
        ]
        context_payload = {
            "dialog_phase": dialog_phase.value,
            "pending_question": pending_question,
            "known_slots": known_slots,
            "recent_messages": trimmed_history,
            "current_message": message,
        }
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": _ROUTER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(context_payload, ensure_ascii=False),
            },
        ]

        parsed = await self._call_llm_with_fallback(messages)
        if parsed is None:
            return RouterOutput(
                intent="unknown",
                requested_operation=OperationType.UNKNOWN,
                confidence=0.0,
            )

        # Deterministic guardrail: standalone yes/no without pending_question cannot mutate.
        if pending_question is None and clean_lower in (_YES_PHRASES | _NO_PHRASES):
            reply_intent: Literal["AFFIRM", "DENY"] = (
                "AFFIRM" if clean_lower in _YES_PHRASES else "DENY"
            )
            return parsed.model_copy(
                update={
                    "requested_operation": OperationType.UNKNOWN,
                    "slots": parsed.slots.model_copy(update={"short_reply_intent": reply_intent}),
                }
            )
        return parsed

    async def _call_llm_with_fallback(
        self,
        messages: list[ChatCompletionMessageParam],
    ) -> RouterOutput | None:
        try:
            completion = await self._client.beta.chat.completions.parse(
                model=self._model,
                messages=messages,
                response_format=RouterOutput,
                temperature=0.0,
                timeout=self._timeout,
            )
            parsed_msg = completion.choices[0].message.parsed
            if isinstance(parsed_msg, RouterOutput):
                return parsed_msg
        except Exception as exc:
            logger.warning("Structured Outputs parse failed, falling back to JSON mode: %s", exc)

        try:
            completion_raw = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                response_format=ResponseFormatJSONObject(type="json_object"),
                temperature=0.0,
                timeout=self._timeout,
            )
            raw_content = completion_raw.choices[0].message.content or ""
            cleaned = strip_markdown_json_fence(raw_content)
            return RouterOutput.model_validate_json(cleaned)
        except Exception as exc:
            logger.warning("LLM router fallback failed, returning UNKNOWN: %s", exc)
            return None


class StubRouterAdapter:
    """Deterministic offline RouterPort implementation for Stage 1 & Stage 2 tests."""

    async def route(
        self,
        message: str,
        dialog_phase: DialogPhase,
        pending_question: str | None,
        known_slots: dict[str, Any],
        recent_messages: list[dict[str, str]],
    ) -> RouterOutput:
        """Classify message intent, requested_operation, and slots deterministically."""
        del recent_messages
        raw = message.strip()
        lower = raw.lower()
        clean = re.sub(r"[.!?,:;]+", "", lower).strip()
        extracted_msisdn = _extract_msisdn(raw)

        if not clean:
            return RouterOutput(
                intent="empty",
                requested_operation=OperationType.UNKNOWN,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        # Explicit cancellation
        if clean in _CANCEL_EXACT or clean.startswith(
            ("отмена ", "отмени операцию", "отмени заказ")
        ):
            return RouterOutput(
                intent="cancel",
                requested_operation=OperationType.CANCEL_ACTION,
                slots=ExtractedSlots(
                    extracted_msisdn=extracted_msisdn,
                    short_reply_intent="DENY",
                ),
            )

        # Short yes/no bound strictly to pending_question
        if clean in _YES_PHRASES or clean in _NO_PHRASES:
            short_intent = "AFFIRM" if clean in _YES_PHRASES else "DENY"
            if pending_question is None:
                return RouterOutput(
                    intent="short_reply",
                    requested_operation=OperationType.UNKNOWN,
                    slots=ExtractedSlots(
                        extracted_msisdn=extracted_msisdn,
                        short_reply_intent=short_intent,
                    ),
                )
            if pending_question == "confirm_offer":
                return RouterOutput(
                    intent="manage_options",
                    requested_operation=OperationType.ACTIVATE_OPTION,
                    slots=ExtractedSlots(
                        extracted_msisdn=extracted_msisdn,
                        short_reply_intent=short_intent,
                    ),
                )
            if pending_question == "offer_promised_payment":
                return RouterOutput(
                    intent="promised_payment",
                    requested_operation=OperationType.ACTIVATE_PROMISED_PAYMENT,
                    slots=ExtractedSlots(
                        option_id="opt_promised_payment",
                        option_name="Обещанный платёж 300 ₽",
                        extracted_msisdn=extracted_msisdn,
                        short_reply_intent=short_intent,
                    ),
                )
            if pending_question == "confirm_handoff":
                op = (
                    OperationType.REQUEST_OPERATOR
                    if short_intent == "AFFIRM"
                    else OperationType.UNKNOWN
                )
                return RouterOutput(
                    intent="operator",
                    requested_operation=op,
                    slots=ExtractedSlots(
                        extracted_msisdn=extracted_msisdn,
                        short_reply_intent=short_intent,
                    ),
                )
            if dialog_phase == DialogPhase.DIAGNOSING:
                return RouterOutput(
                    intent="internet_issue",
                    requested_operation=OperationType.DIAGNOSE_ISSUE,
                    slots=ExtractedSlots(
                        extracted_msisdn=extracted_msisdn,
                        short_reply_intent=short_intent,
                        diagnostic_fact=f"{pending_question}={short_intent}",
                    ),
                )
            return RouterOutput(
                intent="short_reply",
                requested_operation=OperationType.UNKNOWN,
                slots=ExtractedSlots(
                    extracted_msisdn=extracted_msisdn,
                    short_reply_intent=short_intent,
                ),
            )

        # Small talk (greetings, thanks, farewells when no substantive query is present)
        _small_talk_exact = {
            "привет",
            "здравствуйте",
            "здравствуй",
            "здрасте",
            "добрый день",
            "доброе утро",
            "добрый вечер",
            "приветствую",
            "спасибо",
            "спасибо большое",
            "благодарю",
            "пока",
            "до свидания",
            "всего доброго",
        }
        _substantive_markers = (
            "баланс",
            "тариф",
            "интернет",
            "роуминг",
            "списа",
            "чек",
            "опци",
            "подпис",
            "пакет",
            "сим",
            "sim",
            "оператор",
            "платеж",
            "платёж",
            "ussd",
            "звонк",
            "смс",
            "запрет",
            "обещан",
        )
        if not any(m in lower for m in _substantive_markers) and (
            clean in _small_talk_exact
            or (
                len(clean.split()) <= 4
                and any(
                    clean.startswith(prefix)
                    for prefix in (
                        "привет",
                        "здравств",
                        "добрый ",
                        "доброе ",
                        "спасибо",
                        "благодар",
                    )
                )
            )
        ):
            return RouterOutput(
                intent="small_talk",
                requested_operation=OperationType.SMALL_TALK,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        # Check standalone substantive intents BEFORE pending_question slot parsing
        # so topic switches (e.g. "Какой у меня баланс?") never get swallowed as slot answers.

        # Refund dispute (m007) before charge-check (m117)
        if any(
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
        ):
            return RouterOutput(
                intent="dispute_charge",
                requested_operation=OperationType.REQUEST_REFUND,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        # Charge/subscription diagnostics vs simple charge inspection
        if any(
            kw in lower
            for kw in (
                "куда уходят деньги",
                "списывают каждый день",
                "непонятные списания",
                "диагностика списаний",
                "почему списывают",
            )
        ):
            return RouterOutput(
                intent="charges_diagnostics",
                requested_operation=OperationType.DIAGNOSE_ISSUE,
                slots=ExtractedSlots(
                    diagnostic_fact="issue_category=charges",
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        # Billing charge inspection (m117)
        if any(kw in lower for kw in ("списание", "списали", "сняли", "снимут", "начислен")):
            return RouterOutput(
                intent="dispute_charge",
                requested_operation=OperationType.CHECK_CHARGES,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        # SIM block (stolen vs reason)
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
            return RouterOutput(
                intent="sim_block",
                requested_operation=OperationType.BLOCK_SIM,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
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
            return RouterOutput(
                intent="sim_block",
                requested_operation=OperationType.CHECK_BLOCK_REASON,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        # Promised payment activation (distinguished from informational FAQ queries)
        if (
            "обещан" in lower
            and any(
                w in lower
                for w in ("подключ", "оформ", "активир", "взять", "включ", "нужен", "хочу")
            )
            and not any(q in lower for q in ("что такое", "как работает", "условия"))
        ):
            return RouterOutput(
                intent="promised_payment",
                requested_operation=OperationType.ACTIVATE_PROMISED_PAYMENT,
                slots=ExtractedSlots(
                    option_id="opt_promised_payment",
                    option_name="Обещанный платёж 300 ₽",
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        # Free content block activation
        if (
            "запрет" in lower
            and "контент" in lower
            and not any(q in lower for q in ("как ", "что такое", "условия", "сколько стоит"))
        ):
            return RouterOutput(
                intent="content_block",
                requested_operation=OperationType.ENABLE_CONTENT_BLOCK,
                slots=ExtractedSlots(
                    option_id="opt_content_block",
                    option_name="Запрет платного контента",
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        # Option / subscription deactivation (not FAQ "как отключить...")
        if (
            any(kw in lower for kw in ("отключ", "убер", "убрат", "удал", "отпис"))
            and any(kw in lower for kw in ("подписк", "опци", "услуг", "пакет", "гороскоп"))
            and not lower.startswith("как ")
            and "какой командой" not in lower
            and "ussd" not in lower
            and not _USSD_RE.search(raw)
        ):
            opt_id, opt_name = _extract_option_ref(raw, lower)
            return RouterOutput(
                intent="manage_options",
                requested_operation=OperationType.DEACTIVATE_OPTION,
                slots=ExtractedSlots(
                    option_id=opt_id,
                    option_name=opt_name,
                    extracted_msisdn=extracted_msisdn,
                ),
                missing_slots=[] if (opt_id or opt_name) else ["option_id"],
            )

        # Option activation
        if (
            any(kw in lower for kw in ("подключ", "добав", "активир"))
            and any(kw in lower for kw in ("пакет", "интернет", "гб", "gb", "опци", "услуг"))
            and "esim" not in lower
            and not lower.startswith("как ")
        ):
            opt_id, opt_name = _extract_option_ref(raw, lower)
            return RouterOutput(
                intent="manage_options",
                requested_operation=OperationType.ACTIVATE_OPTION,
                slots=ExtractedSlots(
                    option_id=opt_id,
                    option_name=opt_name,
                    extracted_msisdn=extracted_msisdn,
                ),
                missing_slots=[] if (opt_id or opt_name) else ["option_id"],
            )

        # Current subscriber tariff check (MUST precede CHECK_TARIFF_PRICE)
        if any(
            kw in lower
            for kw in (
                "мой тариф",
                "какой у меня тариф",
                "какой тариф у меня",
                "на каком я тарифе",
                "на каком тарифе я",
                "текущий тариф",
                "подключенный тариф",
                "подключённый тариф",
            )
        ):
            return RouterOutput(
                intent="check_current_tariff",
                requested_operation=OperationType.CHECK_CURRENT_TARIFF,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        # Personal active options & subscriptions check
        if any(
            kw in lower
            for kw in (
                "мои опци",
                "мои подписк",
                "какие опци",
                "какие подписк",
                "подключенные услуг",
                "подключённые услуг",
                "подключенные опци",
                "подключённые опци",
                "список подписок",
                "список опций",
                "активные подписк",
                "активные опци",
            )
        ):
            return RouterOutput(
                intent="check_active_options",
                requested_operation=OperationType.CHECK_ACTIVE_OPTIONS,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        # Personal remaining packages check (when NOT asking about USSD commands)
        if (
            not _USSD_RE.search(raw)
            and "ussd" not in lower
            and "команд" not in lower
            and "коротким номером" not in lower
            and any(
                kw in lower
                for kw in (
                    "остаток гигабайт",
                    "остаток гб",
                    "остаток минут",
                    "остаток трафика",
                    "остаток пакет",
                    "сколько осталось гб",
                    "сколько осталось гигабайт",
                    "сколько осталось минут",
                    "сколько осталось трафика",
                    "сколько гб осталось",
                    "сколько гигабайт осталось",
                    "сколько трафика осталось",
                    "сколько осталось sms",
                    "сколько осталось смс",
                )
            )
        ):
            return RouterOutput(
                intent="check_packages",
                requested_operation=OperationType.CHECK_PACKAGES,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        # Live balance check (checked before pending_question slot fill so topic switches cleanly)
        if any(
            kw in lower
            for kw in ("баланс", "сколько денег", "на счету", "на счете", "на счёте")
        ):
            return RouterOutput(
                intent="check_balance",
                requested_operation=OperationType.CHECK_BALANCE,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        # Explicit operator request
        if any(kw in lower for kw in ("оператор", "специалист", "человек", "поддержк")):
            return RouterOutput(
                intent="operator",
                requested_operation=OperationType.REQUEST_OPERATOR,
                slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            )

        roaming_country = _extract_roaming_country(lower)
        # Diagnostics (roaming, voice/sms, internet)
        if any(
            kw in lower
            for kw in (
                "не работает интернет в роуминг",
                "нет интернета в роуминг",
                "пропал интернет в роуминг",
                "не работает роуминг",
                "не работает связь в роуминг",
                "нет сети в роуминг",
            )
        ):
            return RouterOutput(
                intent="roaming_issue",
                requested_operation=OperationType.DIAGNOSE_ISSUE,
                slots=ExtractedSlots(
                    roaming_country=roaming_country,
                    diagnostic_fact="issue_category=roaming",
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        if any(
            kw in lower
            for kw in (
                "не работают звонки",
                "не проходят звонки",
                "не доходят смс",
                "не отправляются смс",
                "нет сети",
                "не ловит сеть",
                "пропала связь",
            )
        ):
            return RouterOutput(
                intent="voice_sms_issue",
                requested_operation=OperationType.DIAGNOSE_ISSUE,
                slots=ExtractedSlots(
                    diagnostic_fact="issue_category=voice_sms",
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        if any(
            kw in lower
            for kw in (
                "не работает интернет",
                "пропал интернет",
                "нет интернета",
                "медленный интернет",
                "плохо работает интернет",
                "интернет не грузит",
            )
        ):
            return RouterOutput(
                intent="internet_issue",
                requested_operation=OperationType.DIAGNOSE_ISSUE,
                slots=ExtractedSlots(
                    diagnostic_fact="issue_category=internet",
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        # Roaming queries (never substitute home_region into roaming_country)
        if any(
            kw in lower
            for kw in ("роуминг", "поездк", "за границ", "загранич")
        ):
            missing = [] if roaming_country else ["roaming_country"]
            return RouterOutput(
                intent="roaming",
                requested_operation=OperationType.CHECK_ROAMING_PRICE,
                slots=ExtractedSlots(
                    roaming_country=roaming_country,
                    home_region=_extract_region(lower),
                    extracted_msisdn=extracted_msisdn,
                ),
                missing_slots=missing,
            )

        # Tariff pricing queries
        tariff_name = _extract_tariff_name(raw)
        home_region = _extract_region(lower)
        if tariff_name is not None or (
            "тариф" in lower
            and not any(
                kw in lower for kw in ("баланс", "списан", "мой тариф", "смен", "поменя")
            )
        ):
            missing = [] if (home_region or known_slots.get("home_region")) else ["home_region"]
            return RouterOutput(
                intent="check_tariff",
                requested_operation=OperationType.CHECK_TARIFF_PRICE,
                slots=ExtractedSlots(
                    tariff_name=tariff_name or known_slots.get("tariff_name"),
                    home_region=home_region,
                    extracted_msisdn=extracted_msisdn,
                ),
                missing_slots=missing,
            )

        # USSD & FAQ instructions (including colloquial money-drain queries)
        ussd_match = _USSD_RE.search(raw)
        if ussd_match or any(
            kw in lower
            for kw in (
                "ussd",
                "apn",
                "lte",
                "4g",
                "esim",
                "есим",
                "раздач",
                "модем",
                "подписк",
                "контент",
                "улетают деньги",
                "настроить",
                "остаток пакет",
                "инструкц",
                "обещан",
                "перенос номера",
                "перенести номер",
                "mnp",
                "смена тарифа",
                "сменить тариф",
                "списания абонентской",
                "блокировк",
                "разблокиров",
                "восстанов",
            )
        ):
            return RouterOutput(
                intent="faq_instruction",
                requested_operation=OperationType.GET_FAQ_INSTRUCTION,
                slots=ExtractedSlots(
                    ussd_query=ussd_match.group(0) if ussd_match else None,
                    home_region=home_region,
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        # Payment missing / receipt reconciliation (m008)
        if any(
            kw in lower
            for kw in (
                "не зачислил",
                "не дошл",
                "не пришедш",
                "деньги не при",
                "денег нет",
                "чек есть",
                "пополнил",
                "оплатил через",
                "сверка чека",
            )
        ):
            amount_rub, payment_date, payment_time, txn_id = _extract_receipt_clarification(raw)
            return RouterOutput(
                intent="payment_missing",
                requested_operation=OperationType.RECONCILE_PAYMENT,
                slots=ExtractedSlots(
                    amount_rub=amount_rub,
                    payment_date=payment_date,
                    payment_time=payment_time,
                    transaction_id=txn_id,
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        # Context follow-ups for active pending_question (only if not a new independent topic)
        if pending_question == "clarify_roaming_country" and "?" not in raw:
            country = roaming_country or raw
            if dialog_phase == DialogPhase.DIAGNOSING:
                return RouterOutput(
                    intent="roaming_issue",
                    requested_operation=OperationType.DIAGNOSE_ISSUE,
                    slots=ExtractedSlots(
                        roaming_country=country,
                        diagnostic_fact="issue_category=roaming",
                        extracted_msisdn=extracted_msisdn,
                    ),
                )
            return RouterOutput(
                intent="roaming",
                requested_operation=OperationType.CHECK_ROAMING_PRICE,
                slots=ExtractedSlots(
                    roaming_country=country,
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        if pending_question == "clarify_home_region" and "?" not in raw:
            region = home_region or raw
            return RouterOutput(
                intent="check_tariff",
                requested_operation=OperationType.CHECK_TARIFF_PRICE,
                slots=ExtractedSlots(
                    tariff_name=known_slots.get("tariff_name"),
                    home_region=region,
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        if pending_question == "clarify_option":
            opt_id, opt_name = _extract_option_ref(raw, lower)
            if opt_id is None and opt_name is None and "?" not in raw and len(raw) <= 60:
                opt_name = raw.strip("«»\"' ").strip()
            if opt_id is not None or opt_name is not None:
                target_op = (
                    OperationType.DEACTIVATE_OPTION
                    if known_slots.get("requested_operation")
                    == OperationType.DEACTIVATE_OPTION.value
                    else OperationType.ACTIVATE_OPTION
                )
                return RouterOutput(
                    intent="manage_options",
                    requested_operation=target_op,
                    slots=ExtractedSlots(
                        option_id=opt_id,
                        option_name=opt_name,
                        extracted_msisdn=extracted_msisdn,
                    ),
                )

        if pending_question in ("clarify_receipt_transaction_id", "clarify_receipt_fields"):
            amount_rub, payment_date, payment_time, txn_id = _extract_receipt_clarification(
                raw,
                allow_bare_token=(pending_question == "clarify_receipt_transaction_id"),
            )
            return RouterOutput(
                intent="payment_missing",
                requested_operation=OperationType.RECONCILE_PAYMENT,
                slots=ExtractedSlots(
                    amount_rub=amount_rub,
                    payment_date=payment_date,
                    payment_time=payment_time,
                    transaction_id=txn_id,
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        if roaming_country is not None:
            return RouterOutput(
                intent="roaming",
                requested_operation=OperationType.CHECK_ROAMING_PRICE,
                slots=ExtractedSlots(
                    roaming_country=roaming_country,
                    extracted_msisdn=extracted_msisdn,
                ),
            )

        return RouterOutput(
            intent="unknown",
            requested_operation=OperationType.UNKNOWN,
            slots=ExtractedSlots(extracted_msisdn=extracted_msisdn),
            confidence=0.2,
        )
