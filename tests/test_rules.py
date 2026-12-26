"""The agents' rule and the ERP's rule are written apart. Thousands of made-up orders have to get the same answer."""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import get_args

import pytest

from purchasing import wording
from purchasing.diagnosis import Cause, Proposal, diagnose, propose, received
from purchasing.erp import Erp, NotFound, Refused, demo_orders
from purchasing.identity import PEOPLE
from purchasing.orders import ActionKind, Facts, Invoice, Line, Order, Receipt, ReleaseStep, Supplier

TODAY = date(2027, 1, 15)
KINDS: tuple[ActionKind, ...] = get_args(ActionKind)


def made_up(rng: random.Random, number: int) -> Facts:
    def day() -> date:
        return TODAY + timedelta(days=rng.randint(-4, 4))

    people = list(PEOPLE)
    lines = tuple(
        Line(
            no=10 * n,
            text=f"Item {n}",
            quantity=rng.randint(1, 4),
            price_cents=rng.choice([100, 400_000, 1_000_000, 3_000_000]),
            due=day(),
            confirmed_for=rng.choice([None, None, day()]),
        )
        for n in range(1, rng.randint(1, 3) + 1)
    )
    status = rng.choice(["in_release", "in_release", "released", "released", "rejected", "cancelled", "closed"])
    steps = []
    pending_at = rng.randint(1, 2)
    for n in range(1, 3):
        if status == "in_release":
            state = "released" if n < pending_at else "pending" if n == pending_at else "waiting"
        elif status == "rejected":
            state = "rejected" if n == 1 else "waiting"
        else:
            state = "released"
        steps.append(ReleaseStep(step=n, approver=rng.choice(people), state=state, since=day()))
    return Facts(
        order=Order(
            id=f"45{number:08d}",
            version=rng.randint(1, 5),
            status=status,
            created_by=rng.choice(people),
            buyer=rng.choice(["tomas", "tomas", "mira"]),
            cost_center=rng.choice(["CC-210", "CC-330"]),
            supplier="S-1",
            lines=lines,
            release=tuple(steps),
        ),
        receipts=tuple(
            Receipt(line=rng.choice(lines).no, quantity=rng.randint(1, 4), on=day()) for _ in range(rng.randint(0, 3))
        ),
        invoices=tuple(
            Invoice(
                id=f"INV-{n}",
                line=(line := rng.choice(lines)).no,
                quantity=rng.randint(1, 4),
                price_cents=line.price_cents + rng.choice([0, 0, 1]),
                paid=rng.random() < 0.3,
            )
            for n in range(rng.randint(0, 2))
        ),
        supplier=Supplier(id="S-1", name="Example Supplier", blocked=rng.random() < 0.15),
    )


def test_the_offer_is_exactly_what_the_erp_would_do() -> None:
    rng = random.Random(20270115)
    offered = {kind: 0 for kind in KINDS}
    for number in range(3000):
        facts = made_up(rng, number)
        order = facts.order
        pending = order.pending
        findings = diagnose(facts, TODAY)
        for person in PEOPLE.values():
            offer = propose(facts, findings, person)
            if offer:
                offered[offer.kind] += 1
            for kind in KINDS:
                erp = Erp(":memory:", TODAY)
                erp.load([facts])
                step = pending.step if pending and kind != "remind_supplier" else None
                try:
                    erp.act(person, (), kind, order.id, order.version, step, "a-key-for-it")
                    did = True
                except (Refused, NotFound):
                    did = False
                sees = erp._sees(person, order)
                erp.close()
                if sees:
                    assert did == (offer is not None and offer.kind == kind), (facts, person, kind, offer)
                else:  # they never get as far as an offer: the investigator reports that there is no such order
                    assert not did, (facts, person, kind)
    assert min(offered.values()) > 100, offered  # the made-up orders do reach every action


def plain_causes(facts: Facts) -> set[tuple[str, object]]:
    """The diagnosis once more, written the slow way round and by the words of the README."""
    order = facts.order
    if order.status in ("cancelled", "closed"):
        return {(order.status, None)}
    if order.status == "rejected":
        return {("release_rejected", None)}
    out: set[tuple[str, object]] = set()
    if facts.supplier.blocked:
        out.add(("supplier_blocked", None))
    if any(step.state == "pending" for step in order.release):
        return out | {("waiting_for_release", None)}
    for line in order.lines:
        came = 0
        for receipt in facts.receipts:
            if receipt.line == line.no:
                came += receipt.quantity
        if came < line.quantity:
            last_word = line.due
            if line.confirmed_for is not None and line.confirmed_for > line.due:
                last_word = line.confirmed_for
            if last_word < TODAY:
                out.add(("delivery_overdue", line.no))
            elif last_word != line.due:
                out.add(("delivery_postponed", line.no))
    for invoice in facts.invoices:
        line = next(entry for entry in order.lines if entry.no == invoice.line)
        if not invoice.paid:
            if invoice.price_cents != line.price_cents:
                out.add(("invoice_price", invoice.line))
            elif sum(i.quantity for i in facts.invoices if i.line == line.no) > received(facts, line.no):
                out.add(("invoice_quantity", invoice.line))
    return out or {("on_track", None)}


def test_the_diagnosis_agrees_with_a_second_one() -> None:
    rng = random.Random(7)
    seen: set[str] = set()
    for number in range(5000):
        facts = made_up(rng, number)
        findings = diagnose(facts, TODAY)
        assert {(finding.cause, finding.line) for finding in findings} == plain_causes(facts), facts
        seen |= {finding.cause for finding in findings}
        text = wording.report(facts, findings)
        assert facts.order.id in text
        assert "None" not in text and "?" not in text
    assert seen == set(get_args(Cause))


def test_a_release_moves_exactly_one_step() -> None:
    erp = Erp(":memory:", TODAY)
    erp.load(demo_orders(TODAY))
    first = erp.facts(PEOPLE["ines"], "4500001201").order
    erp.act(PEOPLE["ines"], (), "release_order", first.id, first.version, 1, "release-one")
    now = erp.facts(PEOPLE["karl"], first.id).order
    assert [step.state for step in now.release] == ["released", "pending"]
    assert (now.status, now.version) == ("in_release", first.version + 1)
    erp.act(PEOPLE["karl"], (), "release_order", now.id, now.version, 2, "release-two")
    assert erp.facts(PEOPLE["karl"], now.id).order.status == "released"


def test_the_same_key_acts_once_and_cannot_be_turned_to_something_else() -> None:
    erp = Erp(":memory:", TODAY)
    erp.load(demo_orders(TODAY))
    ines, mira = PEOPLE["ines"], PEOPLE["mira"]
    first = erp.act(ines, (), "release_order", "4500001201", 1, 1, "the-same-key")
    again = erp.act(ines, (), "release_order", "4500001201", 1, 1, "the-same-key")
    assert (first.repeated, again.repeated) == (False, True)
    assert first.text == again.text
    assert len(erp.log()) == 1
    with pytest.raises(Refused, match="something else"):
        erp.act(mira, (), "remind_approver", "4500001201", 2, 2, "the-same-key")


def test_an_answer_to_an_older_state_of_the_order_is_refused() -> None:
    erp = Erp(":memory:", TODAY)
    erp.load(demo_orders(TODAY))
    for version in (0, 2):
        with pytest.raises(Refused, match="changed"):
            erp.act(PEOPLE["ines"], (), "release_order", "4500001201", version, 1, "a-key-for-it")
    assert erp.log() == []


def test_one_reminder_a_day() -> None:
    erp = Erp(":memory:", TODAY)
    erp.load(demo_orders(TODAY))
    erp.act(PEOPLE["mira"], (), "remind_approver", "4500001201", 1, 1, "first-reminder")
    with pytest.raises(Refused, match="already"):
        erp.act(PEOPLE["tomas"], (), "remind_approver", "4500001201", 1, 1, "second-reminder")


def test_an_order_of_others_looks_like_no_order() -> None:
    erp = Erp(":memory:", TODAY)
    erp.load(demo_orders(TODAY))
    for order_id in ("4500001209", "4599999999"):
        with pytest.raises(NotFound) as error:
            erp.facts(PEOPLE["mira"], order_id)
        assert str(error.value) == order_id
        with pytest.raises(NotFound):
            erp.act(PEOPLE["mira"], (), "remind_approver", order_id, 1, 1, "a-key-for-it")
    assert erp.search(PEOPLE["mira"], ["bench"]) == []
    assert [match.id for match in erp.search(PEOPLE["jonas"], ["bench"])] == ["4500001209"]


def test_a_digest_names_one_action_on_one_state() -> None:
    base = Proposal(kind="release_order", order_id="4500001201", version=1, step=1)
    others = [
        base.model_copy(update=change)
        for change in ({"kind": "remind_approver"}, {"order_id": "4500001202"}, {"version": 2}, {"step": 2})
    ]
    assert len({base.digest, *(other.digest for other in others)}) == 5
