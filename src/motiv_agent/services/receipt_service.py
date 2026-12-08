"""Business service for receipt validation, recipient isolation, and payment reconciliation."""

from __future__ import annotations

from motiv_agent.domain.date_parsing import parse_russian_date
from motiv_agent.domain.schemas import (
    AttachmentKind,
    AttachmentMetadata,
    ExtractedAttachment,
    ExtractedSlots,
    PaymentMatchStatus,
    PaymentReconciliationResult,
    ReceiptAttachment,
    ReceiptData,
    ReceiptOutcome,
)
from motiv_agent.policy import normalize_msisdn
from motiv_agent.ports import BillingPort, DocumentExtractorPort, ReceiptParserPort


class ReceiptService:
    """Validates parsed receipt fields and reconciles payments strictly by authenticated_msisdn."""

    def __init__(
        self,
        parser: ReceiptParserPort | DocumentExtractorPort,
        billing: BillingPort,
    ) -> None:
        self._parser = parser
        self._billing = billing

    async def extract_attachment(
        self,
        attachment: ReceiptAttachment,
    ) -> tuple[AttachmentMetadata, ExtractedAttachment]:
        """Extract unified attachment payload at boundary without storing raw bytes."""
        meta = AttachmentMetadata(
            attachment_id=attachment.attachment_id,
            filename=attachment.filename,
            mime_type=attachment.mime_type,
        )
        if isinstance(self._parser, DocumentExtractorPort):
            extracted = await self._parser.extract(attachment)
        else:
            receipt = await self._parser.parse(attachment)
            extracted = ExtractedAttachment(
                kind=AttachmentKind.PAYMENT_RECEIPT,
                receipt=receipt,
                confidence=receipt.confidence,
            )
        if extracted.receipt is not None and extracted.receipt.payment_date:
            normalized_date = parse_russian_date(extracted.receipt.payment_date)
            if normalized_date:
                extracted = extracted.model_copy(
                    update={
                        "receipt": extracted.receipt.model_copy(
                            update={"payment_date": normalized_date}
                        )
                    }
                )
        return meta, extracted

    async def parse_attachment(
        self,
        attachment: ReceiptAttachment,
    ) -> tuple[AttachmentMetadata, ReceiptData]:
        """Parse ReceiptAttachment at boundary and return metadata + ReceiptData without bytes."""
        meta, extracted = await self.extract_attachment(attachment)
        receipt_data = extracted.receipt or ReceiptData(
            unreadable_fields=["all"],
            confidence=extracted.confidence,
        )
        return meta, receipt_data

    @staticmethod
    def merge_clarification(receipt: ReceiptData, slots: ExtractedSlots) -> ReceiptData:
        """Apply follow-up user clarifications onto a previously parsed ReceiptData."""
        unreadable = list(receipt.unreadable_fields)
        if slots.amount_rub is not None and "amount_rub" in unreadable:
            unreadable.remove("amount_rub")
        if slots.payment_date is not None and "payment_date" in unreadable:
            unreadable.remove("payment_date")
        if slots.transaction_id is not None and "transaction_id" in unreadable:
            unreadable.remove("transaction_id")
        if slots.payment_time is not None and "payment_time" in unreadable:
            unreadable.remove("payment_time")

        raw_date = slots.payment_date or receipt.payment_date
        norm_date = parse_russian_date(raw_date) if raw_date else None
        return receipt.model_copy(
            update={
                "amount_rub": (
                    slots.amount_rub if slots.amount_rub is not None else receipt.amount_rub
                ),
                "payment_date": norm_date or raw_date,
                "payment_time": slots.payment_time or receipt.payment_time,
                "transaction_id": slots.transaction_id or receipt.transaction_id,
                "unreadable_fields": unreadable,
            }
        )

    async def reconcile_receipt(
        self,
        *,
        authenticated_msisdn: str,
        receipt: ReceiptData,
        is_followup: bool = False,
    ) -> ReceiptOutcome:
        """Validate recipient and required fields, then reconcile via BillingPort."""
        if receipt.recipient_name and receipt.recipient_name.strip():
            low_name = receipt.recipient_name.strip().casefold()
            is_motiv = any(tok in low_name for tok in ("мотив", "motiv", "екатеринбург-2000"))
            if not is_motiv:
                reason = (
                    f"В чеке указан получатель «{receipt.recipient_name}», "
                    "который не относится к «Мотив» («Екатеринбург-2000»)."
                )
                return ReceiptOutcome(
                    status=PaymentMatchStatus.WRONG_RECIPIENT,
                    needs_clarify=True,
                    pending_question="confirm_handoff",
                    handoff_reason="RECEIPT_WRONG_RECIPIENT",
                    receipt_data=receipt,
                    reconciliation=PaymentReconciliationResult(
                        status=PaymentMatchStatus.WRONG_RECIPIENT,
                        reason=reason,
                    ),
                    reply=(
                        f"{reason} Перевести обращение специалисту для проверки (ответьте «да»)?"
                    ),
                )

        if receipt.recipient_msisdn and (
            normalize_msisdn(receipt.recipient_msisdn)
            != normalize_msisdn(authenticated_msisdn)
        ):
            reason = (
                "Номер телефона в чеке не совпадает с авторизованным номером текущей сессии."
            )
            return ReceiptOutcome(
                status=PaymentMatchStatus.WRONG_RECIPIENT,
                needs_clarify=True,
                pending_question="confirm_handoff",
                handoff_reason="RECEIPT_WRONG_RECIPIENT_MSISDN",
                receipt_data=receipt,
                reconciliation=PaymentReconciliationResult(
                    status=PaymentMatchStatus.WRONG_RECIPIENT,
                    reason=reason,
                ),
                reply=(
                    f"{reason} Доступ к данным чужого номера запрещён. "
                    "Уточните реквизиты или ответьте «да» для перевода на оператора."
                ),
            )

        if receipt.payment_date:
            normalized_date = parse_russian_date(receipt.payment_date)
            if normalized_date and normalized_date != receipt.payment_date:
                receipt = receipt.model_copy(update={"payment_date": normalized_date})

        if receipt.amount_rub is None or receipt.amount_rub <= 0 or not receipt.payment_date:
            return ReceiptOutcome(
                needs_clarify=True,
                pending_question="clarify_receipt_fields",
                receipt_data=receipt,
                reply=(
                    "Не удалось распознать обязательные реквизиты чека (сумму или дату оплаты). "
                    "Уточните сумму и дату платежа (например: 500 руб 2026-12-01) "
                    "или отправьте более чёткое фото чека."
                ),
            )

        reconcile = await self._billing.reconcile_payment(
            authenticated_msisdn=authenticated_msisdn,
            amount_rub=receipt.amount_rub,
            payment_date=receipt.payment_date,
            transaction_id=receipt.transaction_id,
            payment_time=receipt.payment_time,
        )

        if reconcile.status == PaymentMatchStatus.MATCHED:
            return ReceiptOutcome(
                status=PaymentMatchStatus.MATCHED,
                receipt_data=receipt,
                reconciliation=reconcile,
                reply=(
                    f"Платёж на сумму {receipt.amount_rub:.2f} руб. от {receipt.payment_date} "
                    f"подтверждён и зачислен на счёт (ID платежа: {reconcile.matched_payment_id})."
                ),
            )

        if reconcile.status == PaymentMatchStatus.PENDING:
            return ReceiptOutcome(
                status=PaymentMatchStatus.PENDING,
                receipt_data=receipt,
                reconciliation=reconcile,
                reply=(
                    f"Платёж на сумму {receipt.amount_rub:.2f} руб. от {receipt.payment_date} "
                    f"найден в системе и сейчас находится в обработке "
                    f"(ID: {reconcile.matched_payment_id})."
                ),
            )

        if reconcile.status == PaymentMatchStatus.AMBIGUOUS:
            if not is_followup:
                return ReceiptOutcome(
                    status=PaymentMatchStatus.AMBIGUOUS,
                    needs_clarify=True,
                    pending_question="clarify_receipt_transaction_id",
                    receipt_data=receipt,
                    reconciliation=reconcile,
                    reply=(
                        f"За дату {receipt.payment_date} найдено несколько "
                        f"({reconcile.candidate_count}) платежей на сумму "
                        f"{receipt.amount_rub:.2f} руб. Уточните номер операции (transaction_id) "
                        "или точное время оплаты с чека."
                    ),
                )
            return ReceiptOutcome(
                status=PaymentMatchStatus.AMBIGUOUS,
                needs_handoff=True,
                handoff_reason="PAYMENT_AMBIGUOUS_ESCALATED",
                receipt_data=receipt,
                reconciliation=reconcile,
                reply="",
            )

        return ReceiptOutcome(
            status=PaymentMatchStatus.NOT_FOUND,
            needs_handoff=True,
            handoff_reason="PAYMENT_NOT_CREDITED",
            receipt_data=receipt,
            reconciliation=reconcile,
            reply="",
        )
