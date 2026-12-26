"""Why an order does not move, and what the person who asks may do about it. Plain code: no model, no clock, no network."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Literal

from purchasing.identity import Person
from purchasing.orders import ActionKind, Facts, Shape

Cause = Literal[
    "cancelled",
    "closed",
    "release_rejected",
    "waiting_for_release",
    "supplier_blocked",
    "delivery_overdue",
    "delivery_postponed",
    "invoice_price",
    "invoice_quantity",
    "on_track",
]


class Finding(Shape):
    cause: Cause
    line: int | None = None
    person: str | None = None  # who it waits for
    since: date | None = None
    until: date | None = None
    missing: int | None = None
    quote: str = ""  # words of a person, passed on as a quotation
    invoice: str | None = None


class Proposal(Shape):
    kind: ActionKind
    order_id: str
    version: int
    step: int | None = None

    @property
    def digest(self) -> str:
        """Names exactly this action on exactly this state of the order. A confirmation has to repeat it."""
        text = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def received(facts: Facts, line: int) -> int:
    return sum(receipt.quantity for receipt in facts.receipts if receipt.line == line)


def diagnose(facts: Facts, today: date) -> list[Finding]:
    """Every reason that holds, the one to clear first at the top."""
    order = facts.order
    if order.status == "cancelled":
        return [Finding(cause="cancelled")]
    if order.status == "closed":
        return [Finding(cause="closed")]
    if order.status == "rejected":
        step = next((s for s in order.release if s.state == "rejected"), None)
        return [
            Finding(
                cause="release_rejected",
                person=step.approver if step else None,
                since=step.since if step else None,
                quote=step.note if step else "",
            )
        ]

    found: list[Finding] = []
    if facts.supplier.blocked:
        found.append(Finding(cause="supplier_blocked"))
    if order.status == "in_release" and order.pending:
        found.append(Finding(cause="waiting_for_release", person=order.pending.approver, since=order.pending.since))
        return found  # nothing can be delivered or invoiced before the release

    for line in order.lines:
        missing = line.quantity - received(facts, line.no)
        if missing <= 0:
            continue
        if line.confirmed_for and line.confirmed_for >= today and line.confirmed_for > line.due:
            found.append(
                Finding(
                    cause="delivery_postponed",
                    line=line.no,
                    since=line.due,
                    until=line.confirmed_for,
                    missing=missing,
                )
            )
        elif max(line.due, line.confirmed_for or line.due) < today:
            found.append(
                Finding(
                    cause="delivery_overdue",
                    line=line.no,
                    since=max(line.due, line.confirmed_for or line.due),
                    missing=missing,
                )
            )

    prices = {line.no: line.price_cents for line in order.lines}
    for invoice in facts.invoices:
        if invoice.paid:
            continue
        if invoice.price_cents != prices.get(invoice.line):
            found.append(Finding(cause="invoice_price", line=invoice.line, invoice=invoice.id))
        else:
            invoiced = sum(i.quantity for i in facts.invoices if i.line == invoice.line)
            too_many = invoiced - received(facts, invoice.line)
            if too_many > 0:
                found.append(Finding(cause="invoice_quantity", line=invoice.line, invoice=invoice.id, missing=too_many))

    if not found:
        due = [line.confirmed_for or line.due for line in order.lines if line.quantity > received(facts, line.no)]
        found.append(Finding(cause="on_track", until=max(due) if due else None))
    return found


def propose(facts: Facts, findings: list[Finding], person: Person) -> Proposal | None:
    """The one step this person may take now. The ERP checks the same rule again, in code of its own."""
    order = facts.order
    causes = {finding.cause for finding in findings}
    if "supplier_blocked" in causes:
        return None
    if "waiting_for_release" in causes and order.pending:
        pending = order.pending
        if person.id == pending.approver:
            if person.id == order.created_by or order.total_cents > person.release_limit_cents:
                return None
            return Proposal(kind="release_order", order_id=order.id, version=order.version, step=pending.step)
        if person.id in (order.created_by, order.buyer):
            return Proposal(kind="remind_approver", order_id=order.id, version=order.version, step=pending.step)
        return None
    if "delivery_overdue" in causes and person.role == "buyer" and person.id == order.buyer:
        return Proposal(kind="remind_supplier", order_id=order.id, version=order.version)
    return None
