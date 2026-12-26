"""The investigator: an A2A agent that says why one order does not move. It can read and nothing else.

Seen from outside it is an agent with a card and a skill. Inside it is a lookup and a set of rules, because that is all
the job needs: no model is called here.
"""

from __future__ import annotations

from datetime import date

from a2a.helpers.proto_helpers import get_data_parts, new_data_part, new_task, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCard, AgentSkill, TaskState
from pydantic import ValidationError
from starlette.types import ASGIApp

from purchasing.a2a_common import ToolDoor, ToolRefused, Unreachable, agent_app, caller_of, card
from purchasing.diagnosis import Finding, diagnose
from purchasing.identity import INVESTIGATOR, READ, NotAllowed, Verifier
from purchasing.orders import Facts, OrderId, Shape

SKILL = "explain_order"


class Ask(Shape):
    order_id: OrderId


class Report(Shape):
    order_id: OrderId
    facts: Facts | None  # None: there is no such order, or not for this person
    findings: tuple[Finding, ...] = ()


def investigator_card(url: str) -> AgentCard:
    return card(
        "Purchase order investigator",
        "Says why a purchase order does not move. Reads only.",
        url,
        [
            AgentSkill(
                id=SKILL,
                name="Explain an order",
                description='Takes {"order_id": "45…"} and returns the facts and every reason that holds the order up.',
                tags=["purchasing", "read-only"],
                examples=['{"order_id": "4500001201"}'],
                input_modes=["application/json"],
                output_modes=["application/json"],
            )
        ],
    )


class Investigator(AgentExecutor):
    def __init__(self, tools: ToolDoor, today: date) -> None:
        self._tools = tools
        self._today = today

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        assert context.task_id and context.context_id and context.message
        await event_queue.enqueue_event(
            new_task(context.task_id, context.context_id, TaskState.TASK_STATE_SUBMITTED, history=[context.message])
        )
        updates = TaskUpdater(event_queue, context.task_id, context.context_id)

        def say(text: str):  # type: ignore[no-untyped-def]
            return updates.new_agent_message([new_text_part(text)])

        data = get_data_parts(context.message.parts)
        try:
            ask = Ask.model_validate(data[0] if len(data) == 1 else None)
        except ValidationError:
            await updates.reject(say('Send one data part: {"order_id": "45…"}.'))
            return
        await updates.start_work(say(f"Reading order {ask.order_id}"))
        try:
            async with self._tools.open(caller_of(context.call_context).token, READ) as tools:
                facts = await tools.order(ask.order_id)
        except (Unreachable, ToolRefused, NotAllowed) as error:
            await updates.failed(say(f"Could not read the order ({type(error).__name__})."))
            return
        report = Report(
            order_id=ask.order_id,
            facts=facts,
            findings=tuple(diagnose(facts, self._today)) if facts else (),
        )
        await updates.add_artifact(
            [new_data_part(report.model_dump(mode="json"), "application/json")], name="report", last_chunk=True
        )
        await updates.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        assert context.task_id and context.context_id
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def investigator_app(verifier: Verifier, tools: ToolDoor, today: date, url: str) -> ASGIApp:
    assert verifier.audience == INVESTIGATOR
    agent_card = investigator_card(url)
    handler = DefaultRequestHandler(Investigator(tools, today), InMemoryTaskStore(), agent_card)
    return agent_app(agent_card, handler, verifier)
