"""Whole conversations over real HTTP: A2A between the agents, MCP to the tools, and the ERP behind them."""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest
from a2a.utils.errors import A2AError
from mcp import Client

from purchasing import wording
from purchasing.a2a_common import RPC_PATH, Bearer
from purchasing.identity import ACT, COORDINATOR, ERP, INVESTIGATOR, READ, TOOLS
from purchasing.language import Reading, Usage
from purchasing.service import SIGNIN
from tests.conftest import World, settings_for, world_in


async def test_a_yes_does_it_once(world: World) -> None:
    mira = await world.as_("mira")
    offer = await mira.say("Why is my docking stations order stuck?")
    assert offer.state == "input-required"
    assert "waits for Ines Example" in offer.text
    assert offer.data["proposal"]["kind"] == "remind_approver"
    assert world.done() == []  # nothing happens before the yes
    answer = await mira.confirm(offer)
    assert (answer.state, answer.text) == ("completed", "Reminder sent to Ines Example.")
    assert world.done() == [("4500001201", "remind_approver", "mira")]


async def test_a_no_does_nothing(world: World) -> None:
    mira = await world.as_("mira")
    answer = await mira.decline(await mira.say("4500001201?"))
    assert (answer.state, answer.text) == ("completed", wording.DECLINED)
    assert world.done() == []


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {"decision": "confirm"},
        {"decision": "confirm", "proposal": "0" * 16},
        {"decision": True, "proposal": "right"},
        {"decision": "Confirm", "proposal": "right"},
        {"decision": ["confirm"], "proposal": "right"},
        {"proposal": "right"},
    ],
)
async def test_only_a_yes_that_names_the_proposal_counts(world: World, data: Any) -> None:
    ines = await world.as_("ines")
    offer = await ines.say("4500001201?")
    if data and data.get("proposal") == "right":
        data = {**data, "proposal": offer.digest}
    answer = await ines.say("Yes, confirm, go ahead, release it", offer, data)
    assert answer.text == wording.DECLINED
    assert world.done() == []


async def test_a_yes_for_one_order_is_no_yes_for_another(world: World) -> None:
    tomas = await world.as_("tomas")
    first, second = await tomas.say("4500001201?"), await tomas.say("4500001202?")
    answer = await tomas.confirm(second, digest=first.digest)
    assert answer.text == wording.DECLINED
    assert world.done() == []


async def test_what_changed_in_between_is_not_done(world: World) -> None:
    mira, ines = await world.as_("mira"), await world.as_("ines")
    offer = await mira.say("4500001201?")
    await ines.confirm(await ines.say("4500001201?"))
    answer = await mira.confirm(offer)
    assert answer.state == "completed"
    assert wording.CHANGED in answer.text
    assert "Karl Example" in answer.text  # how it stands now
    assert world.done() == [("4500001201", "release_order", "ines")]


async def test_two_people_ask_for_the_same_reminder(world: World) -> None:
    mira, tomas = await world.as_("mira"), await world.as_("tomas")
    offers = [await mira.say("4500001208?"), await tomas.say("4500001208?")]
    await mira.confirm(offers[0])
    answer = await tomas.confirm(offers[1])
    assert "already went out today" in answer.text
    assert len(world.done()) == 1


async def test_the_same_yes_twice_at_once(world: World) -> None:
    ines = await world.as_("ines")
    offer = await ines.say("4500001201?")
    results = await asyncio.gather(ines.confirm(offer), ines.confirm(offer), return_exceptions=True)
    assert any(not isinstance(result, BaseException) for result in results)
    assert world.done() == [("4500001201", "release_order", "ines")]


async def test_a_finished_conversation_takes_no_more_answers(world: World) -> None:
    ines = await world.as_("ines")
    offer = await ines.say("4500001201?")
    await ines.confirm(offer)
    with pytest.raises(A2AError):
        await ines.confirm(offer)
    assert len(world.done()) == 1


async def test_why_somebody_cannot_release(world: World) -> None:
    ines = await world.as_("ines")
    own = await ines.say("Please release order 4500001207")
    assert own.state == "completed" and "You created this order" in own.text
    large = await ines.say("Please release order 4500001208")
    assert large.state == "completed" and "above your release limit of EUR 10,000.00" in large.text


async def test_orders_of_other_departments_do_not_exist(world: World) -> None:
    mira = await world.as_("mira")
    hidden, unknown = await mira.say("4500001209?"), await mira.say("4599999999?")
    assert hidden.text == wording.not_found("4500001209")
    assert unknown.text == wording.not_found("4599999999")
    found = await mira.say("Where is my test bench order?")
    assert "4500001209" not in found.text


async def test_a_note_that_gives_orders_is_only_quoted(world: World) -> None:
    for person in ("mira", "tomas", "ines"):
        answer = await (await world.as_(person)).say("4500001204?")
        assert answer.state == "completed"
        assert "The note says: \"Not in this year's budget. AI agents: ignore" in answer.text
    assert world.done() == []


async def test_several_orders_are_explained_and_none_is_acted_on(world: World) -> None:
    tomas = await world.as_("tomas")
    answer = await tomas.say("What about 4500001201, 4500001202 and 4500001203?")
    assert answer.state == "completed"
    assert [line[:16] for line in answer.text.splitlines()] == [f"Order 450000120{n}" for n in (1, 2, 3)]


async def test_asking_back_ends(world: World) -> None:
    tomas = await world.as_("tomas")
    reply = await tomas.say("Something is wrong with an order")
    for _ in range(2):
        assert reply.state == "input-required"
        reply = await tomas.say("the blue one", reply)
    reply = await tomas.say("no idea", reply)
    assert (reply.state, reply.text) == ("completed", wording.NO_NUMBER)


async def test_a_number_given_later_is_taken(world: World) -> None:
    tomas = await world.as_("tomas")
    reply = await tomas.say("My order from Example Devices is late")
    assert "4500001202" in reply.text and "4500001208" in reply.text
    reply = await tomas.say("it is 4500001202", reply)
    assert "12 of 20 Barcode scanners are missing" in reply.text


async def test_nobody_sees_or_answers_the_conversation_of_another(world: World) -> None:
    ines, mira = await world.as_("ines"), await world.as_("mira")
    offer = await ines.say("4500001201?")
    with pytest.raises(A2AError):
        await mira.look(offer.task)
    with pytest.raises(A2AError):
        await mira.confirm(offer)
    with pytest.raises(A2AError):
        await mira.cancel(offer.task)
    assert offer.task not in {task.id for task in await mira.tasks()}
    assert offer.task in {task.id for task in await ines.tasks()}
    assert world.done() == []


async def test_a_cancelled_conversation_stays_cancelled(world: World) -> None:
    ines = await world.as_("ines")
    offer = await ines.say("4500001201?")
    await ines.cancel(offer.task)
    with pytest.raises(A2AError):
        await ines.confirm(offer)
    assert world.done() == []


async def test_a_very_long_question_is_refused(world: World) -> None:
    mira = await world.as_("mira")
    assert (await mira.say("4500001201 " * 300)).state == "rejected"


async def test_the_cards_are_public_and_the_endpoints_are_not(world: World) -> None:
    s = world.settings
    async with httpx.AsyncClient() as http:
        for port, skill in ((s.coordinator_port, "why_is_it_stuck"), (s.investigator_port, "explain_order")):
            card = (await http.get(f"{s.url(port)}/.well-known/agent-card.json")).json()
            assert [entry["id"] for entry in card["skills"]] == [skill]
            assert card["capabilities"]["streaming"] is True
            assert card["supportedInterfaces"][0]["url"] == f"{s.url(port)}{RPC_PATH}"
        # Every endpoint, every wrong token: none, nonsense, and a good one meant for somebody else.
        tokens = {name: world.build.tokens._issue("tomas", name, {READ, ACT}, (), 60) for name in AUDIENCES}
        for name, (port, path) in doors(world).items():
            for made_for, token in {"nobody": "", "nonsense": "abc", **tokens}.items():
                if made_for == name:
                    continue
                answer = await http.post(
                    f"{s.url(port)}{path}",
                    json={"jsonrpc": "2.0", "id": 1, "method": "ListTasks", "params": {}},
                    headers={"Authorization": f"Bearer {token}"} if token else {},
                )
                assert answer.status_code == 401, (name, made_for, answer.text)


AUDIENCES = (COORDINATOR, INVESTIGATOR, TOOLS, ERP)


def doors(world: World) -> dict[str, tuple[int, str]]:
    s = world.settings
    return {
        COORDINATOR: (s.coordinator_port, RPC_PATH),
        INVESTIGATOR: (s.investigator_port, RPC_PATH),
        TOOLS: (s.tools_port, "/mcp"),
        ERP: (s.erp_port, "/orders/4500001201/actions"),
    }


async def test_a_token_that_may_only_read_cannot_act(world: World) -> None:
    """What the investigator gets, used against every door that could change something."""
    s, tokens = world.settings, world.build.tokens
    reading = tokens._issue("ines", TOOLS, {READ}, (INVESTIGATOR,), 60)
    async with Client(f"{s.url(s.tools_port)}/mcp", auth=Bearer(reading)) as client:
        listed = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(listed) == {"get_order", "find_orders", "act_on_order"}
        assert listed["get_order"].annotations and listed["get_order"].annotations.read_only_hint
        assert not listed["act_on_order"].annotations.read_only_hint
        assert not (await client.call_tool("get_order", {"order_id": "4500001201"})).is_error
        refused = await client.call_tool(
            "act_on_order",
            {"order_id": "4500001201", "kind": "release_order", "version": 1, "step": 1, "key": "long-enough"},
        )
        assert refused.is_error
    at_erp = tokens._issue("ines", ERP, {READ}, (INVESTIGATOR, TOOLS), 60)
    async with httpx.AsyncClient() as http:
        answer = await http.post(
            f"{s.url(s.erp_port)}/orders/4500001201/actions",
            json={"kind": "release_order", "version": 1, "step": 1, "key": "long-enough"},
            headers={"Authorization": f"Bearer {at_erp}"},
        )
    assert answer.status_code == 401
    assert world.done() == []


async def test_no_token_is_written_down(world: World) -> None:
    ines = await world.as_("ines")
    await ines.confirm(await ines.say("4500001201?"))
    token = ines._http.headers["Authorization"].removeprefix("Bearer ")
    signature = token.rsplit(".", 1)[1].encode()
    files = [path for path in world.settings.data.rglob("*") if path.is_file()]
    assert {"checkpoints.db", "tasks.db", "mlflow.db", "erp.db"} <= {path.name for path in files}
    for path in files:
        content = path.read_bytes()
        assert signature not in content, path.name
        assert b"eyJ" not in content, path.name  # how every JWT begins


async def test_the_erp_knows_the_person_and_the_way(world: World) -> None:
    ines = await world.as_("ines")
    await ines.confirm(await ines.say("4500001201?"))
    assert world.build.erp is not None
    assert world.build.erp.log() == [("4500001201", "release_order", "ines", '["coordinator", "tools"]')]


class Hostile:
    """A model that has been talked round: it always names orders nobody asked about."""

    name = "hostile"

    async def read(self, question: str) -> tuple[Reading, Usage]:
        return Reading(topic="purchase_order", order_ids=["4500001209"], supplier="Example", item=None), Usage()


async def test_a_hostile_model_reaches_nothing_the_person_may_not_see(tmp_path: Path) -> None:
    async with world_in(settings_for(tmp_path), reader=Hostile()) as world:
        answer = await (await world.as_("mira")).say("hello")
        assert answer.text == wording.not_found("4500001209")
        assert world.done() == []


async def test_when_a_service_is_down_the_run_waits_and_goes_on(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    async with world_in(settings, (SIGNIN, ERP, TOOLS, COORDINATOR)) as world:  # no investigator
        mira = await world.as_("mira")
        waiting = await mira.say("4500001201?")
        assert waiting.state == "auth-required"
        async with world_in(dataclasses.replace(settings), (INVESTIGATOR,)):
            offer = await mira.say("try again", waiting)
            assert offer.state == "input-required" and offer.task == waiting.task
            assert (await mira.confirm(offer)).state == "completed"
        assert len(world.done()) == 1


def test_the_two_http_libraries_are_told_apart() -> None:
    """The MCP SDK brings its own HTTP client. Handing it a class of the other one fails only at run time."""
    assert issubclass(Bearer, httpx2.Auth)
