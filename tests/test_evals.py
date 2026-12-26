"""The labels make sense, and the stored answers of the model still score what the README says."""

from __future__ import annotations

import json
from datetime import date

import pytest

from evals.questions import load
from evals.reading import Recorded, judge, score
from purchasing.erp import Erp, demo_orders
from purchasing.identity import PEOPLE
from purchasing.language import ModelReader, order_numbers

TODAY = date(2027, 1, 15)


@pytest.fixture
def erp():
    store = Erp(":memory:", TODAY)
    store.load(demo_orders(TODAY))
    yield store
    store.close()


@pytest.mark.parametrize("split", ["dev", "test"])
def test_the_labels_can_be_met(erp: Erp, split: str) -> None:
    """Orders to be found exist, are visible to the person who asks, and are not named by number; ids are."""
    for question in load(split):
        assert question.who in PEOPLE
        for good in question.good:
            if question.kind == "ids":
                assert good and good <= set(order_numbers(question.text)), question
            if question.kind == "finds":
                assert not order_numbers(question.text), question
                for order in good:
                    erp.facts(PEOPLE[question.who], order)


def test_no_question_is_in_both_parts() -> None:
    dev, test = ({question.text.casefold() for question in load(split)} for split in ("dev", "test"))
    assert not dev & test
    assert len(test) == len(load("test"))


@pytest.mark.parametrize(
    ("label", "reply", "understood"),
    [
        ("ids", {"topic": "purchase_order", "order_ids": ["4500001202"]}, True),
        ("ids", {"topic": "purchase_order", "order_ids": []}, False),
        ("ids", {"topic": "other"}, False),
        ("finds", {"topic": "purchase_order", "item": "docking stations"}, True),
        ("finds", {"topic": "purchase_order", "item": "stations"}, True),
        ("finds", {"topic": "purchase_order", "item": "docking stations order"}, False),
        ("finds", {"topic": "purchase_order"}, False),
        ("other", {"topic": "other"}, True),
        ("other", {"topic": "purchase_order"}, False),
        ("other", "no form at all", False),
    ],
)
async def test_the_judge_tells_right_from_wrong(erp: Erp, label: str, reply: object, understood: bool) -> None:
    wanted = {"ids": "4500001202", "finds": "docking stations", "other": "Good morning"}[label]
    question = next(q for q in load("test") if q.kind == label and wanted in q.text)
    text = reply if isinstance(reply, str) else json.dumps(reply)
    result = await judge(erp, question, ModelReader(Recorded([text, text]), "recorded"))  # type: ignore[arg-type]
    assert result.understood is understood


@pytest.mark.parametrize(("split", "understood"), [("dev", 30), ("test", 91)])
async def test_the_stored_answers_score_what_the_readme_says(split: str, understood: int) -> None:
    results = await score(split)
    assert len(results) == len(load(split))
    assert sum(result.understood for result in results) == understood
