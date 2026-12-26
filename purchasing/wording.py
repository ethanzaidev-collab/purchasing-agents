"""What people read. Fixed sentences with the facts filled in by code, so no number or name can be made up."""

from __future__ import annotations

from datetime import date

from purchasing.diagnosis import Finding, Proposal
from purchasing.identity import PEOPLE, Person
from purchasing.orders import Facts, Match


def money(cents: int) -> str:
    return f"EUR {cents / 100:,.2f}"


def day(value: date | None) -> str:
    return f"{value.day} {value:%B %Y}" if value else "an unknown day"


def name(person_id: str | None) -> str:
    person = PEOPLE.get(person_id or "")
    return person.name if person else "somebody"


def explain(facts: Facts, finding: Finding) -> str:
    order = facts.order
    line = next((entry for entry in order.lines if entry.no == finding.line), None)
    item = line.text if line else "the goods"
    supplier = facts.supplier.name
    match finding.cause:
        case "cancelled":
            return "It was cancelled. Nothing will be delivered."
        case "closed":
            return "It is closed: everything was delivered and paid."
        case "release_rejected":
            quote = f' The note says: "{finding.quote}"' if finding.quote else ""
            return f"{name(finding.person)} rejected it on {day(finding.since)}.{quote}"
        case "waiting_for_release":
            return f"It waits for {name(finding.person)} to release it, since {day(finding.since)}."
        case "supplier_blocked":
            return f"{supplier} is blocked in the supplier records. No order can go there until purchasing lifts that."
        case "delivery_overdue":
            return f"{finding.missing} of {line.quantity if line else '?'} {item} are missing. They were due on {day(finding.since)}, and {supplier} has given no new date."
        case "delivery_postponed":
            return f"{supplier} has moved the delivery of {finding.missing} {item} from {day(finding.since)} to {day(finding.until)}."
        case "invoice_price":
            return f"Invoice {finding.invoice} is on hold: its price for {item} is not the price of the order."
        case "invoice_quantity":
            return f"Invoice {finding.invoice} is on hold: it bills {finding.missing} more {item} than were received."
        case "on_track":
            when = f" Delivery is due by {day(finding.until)}." if finding.until else ""
            return f"Nothing holds it up.{when}"


def report(facts: Facts, findings: list[Finding]) -> str:
    items = ", ".join(line.text for line in facts.order.lines)
    head = f"Order {facts.order.id} ({items}, {money(facts.order.total_cents)}):"
    return " ".join([head, *(explain(facts, finding) for finding in findings)])


def hindrance(facts: Facts, person: Person) -> str:
    """Why the person the order waits for cannot simply release it."""
    pending = facts.order.pending
    if facts.supplier.blocked or not pending or pending.approver != person.id:
        return ""
    if facts.order.created_by == person.id:
        return "You created this order, so somebody else has to release it."
    if facts.order.total_cents > person.release_limit_cents:
        return f"It is above your release limit of {money(person.release_limit_cents)}, so somebody else has to release it."
    return ""


def offer(facts: Facts, proposal: Proposal) -> str:
    pending = facts.order.pending
    match proposal.kind:
        case "release_order":
            return f"You can release it now ({money(facts.order.total_cents)}). Shall I do that in your name?"
        case "remind_approver":
            return f"Shall I send {name(pending.approver if pending else None)} a reminder in your name?"
        case "remind_supplier":
            return f"Shall I send {facts.supplier.name} a reminder in your name?"


def not_found(order_id: str) -> str:
    return f"There is no order {order_id} that you can see."


def which(matches: list[Match]) -> str:
    if not matches:
        return "I could not tell which order you mean. What is its number? It has ten digits and starts with 45."
    listed = "; ".join(f"{match.id} ({match.supplier}: {match.text})" for match in matches)
    return f"Several orders fit: {listed}. Which number do you mean?"


NOT_MY_JOB = "I can only help with purchase orders: why one does not move, and the next step to move it on."
DECLINED = "All right, I have done nothing."
CHANGED = "The order changed while I was waiting for you, so I have done nothing. Here is how it stands now."
NO_NUMBER = "I still do not know which order you mean, so I have stopped here. Please ask again with the order number."
