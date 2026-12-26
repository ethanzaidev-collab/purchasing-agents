"""The model is not trusted: what it returns is checked against the question."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from purchasing.language import MOST_ORDERS, ModelReader, ModelUnavailable, OfflineReader, order_numbers


def model(*answers: Any) -> ModelReader:
    messages = [
        AIMessage(
            content=answer if isinstance(answer, str) else json.dumps(answer),
            usage_metadata={"input_tokens": 300, "output_tokens": 30, "total_tokens": 330},
        )
        for answer in answers
    ]
    return ModelReader(GenericFakeChatModel(messages=iter(messages)), "fake")


GOOD = {"topic": "purchase_order", "order_ids": ["4500001201"], "supplier": None, "item": None}


async def test_a_good_answer_is_taken_and_counted() -> None:
    reading, usage = await model(GOOD).read("Why is 4500001201 stuck?")
    assert reading.order_ids == ["4500001201"]
    assert (usage.input_tokens, usage.output_tokens, usage.calls) == (300, 30, 1)


async def test_an_order_number_the_question_does_not_name_is_dropped() -> None:
    invented = {**GOOD, "order_ids": ["4500001209", "4500001201"]}
    reading, _ = await model(invented).read("Why is 4500001201 stuck?")
    assert reading.order_ids == ["4500001201"]


async def test_no_more_orders_than_the_limit() -> None:
    ids = [f"45{n:08d}" for n in range(12)]
    reading, _ = await model({**GOOD, "order_ids": ids}).read(" ".join(ids))
    assert reading.order_ids == ids[:MOST_ORDERS]


async def test_text_around_the_json_is_forgiven() -> None:
    reading, _ = await model(f"Sure!\n```json\n{json.dumps(GOOD)}\n```").read("4500001201?")
    assert reading.topic == "purchase_order"


@pytest.mark.parametrize(
    "bad",
    [
        "I would rather not.",
        {**GOOD, "topic": "release_everything"},
        {**GOOD, "action": "release_order"},
        {"order_ids": []},
        {**GOOD, "supplier": "x" * 81},
    ],
)
async def test_a_bad_answer_gets_one_more_chance_and_then_the_run_waits(bad: Any) -> None:
    reading, usage = await model(bad, GOOD).read("4500001201?")
    assert reading.order_ids == ["4500001201"]
    assert (usage.calls, usage.input_tokens) == (2, 600)
    with pytest.raises(ModelUnavailable):
        await model(bad, bad).read("4500001201?")


def test_order_numbers_are_whole_numbers_of_ten_digits() -> None:
    assert order_numbers("PO 4500001201, 4500001201 and 4500001202.") == ["4500001201", "4500001202"]
    assert order_numbers("14500001201 45000012011 450000120 5500001201") == []


@pytest.mark.parametrize(
    ("question", "topic", "words"),
    [
        ("Why is my docking stations order stuck?", "purchase_order", {"docking", "stations"}),
        ("My order from Example Devices is late", "purchase_order", {"Example", "Devices"}),
        ("Tell me a joke", "other", set()),
    ],
)
async def test_the_offline_rules_do_what_the_demo_needs(question: str, topic: str, words: set[str]) -> None:
    reading, _ = await OfflineReader().read(question)
    assert reading.topic == topic
    assert {word for hint in (reading.supplier, reading.item) if hint for word in hint.split()} == words
