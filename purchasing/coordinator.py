"""The coordinator: the A2A agent people talk to. One A2A task is one LangGraph thread.

interrupt()                 ──►  TASK_STATE_INPUT_REQUIRED, with the question and the proposal as data
a message to that task      ──►  Command(resume=…)
the process died in between ──►  TASK_STATE_AUTH_REQUIRED after the restart: no token was stored, so the run waits
                                 for its owner to come back, then goes on from its last checkpoint
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from a2a.client.client import ClientConfig
from a2a.client.client_factory import create_client
from a2a.helpers.proto_helpers import (
    get_data_parts,
    get_text_parts,
    new_data_part,
    new_message,
    new_task,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import TaskUpdater
from a2a.server.tasks.database_task_store import DatabaseTaskStore
from a2a.types import AgentCard, AgentSkill, Role, SendMessageRequest, TaskState, TaskStatus
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from sqlalchemy.ext.asyncio import create_async_engine
from starlette.types import ASGIApp

from purchasing.a2a_common import (
    SignedInUser,
    ToolDoor,
    ToolRefused,
    Unreachable,
    agent_app,
    caller_of,
    card,
)
from purchasing.graph import State, Turn, build
from purchasing.identity import COORDINATOR, INVESTIGATOR, PEOPLE, READ, Caller, NotAllowed, Verifier
from purchasing.investigator import Report
from purchasing.language import LONGEST_QUESTION, ModelUnavailable, Reader
from purchasing.tracking import Tracker
from purchasing.web import Exchanger

STEPS = {
    "read": "Read the question",
    "locate": "Looked for the order",
    "investigate": "The investigator has reported",
    "recheck": "Read the order again",
    "act": "Asked the ERP to do it",
}
COME_BACK = "This was interrupted. Send any message and it goes on from where it stopped; nothing is done twice."


def coordinator_card(url: str) -> AgentCard:
    return card(
        "Purchasing assistant",
        "Says why a purchase order does not move, and moves it on when you confirm.",
        url,
        [
            AgentSkill(
                id="why_is_it_stuck",
                name="Why is my order stuck?",
                description="Explains what an order waits for. Offers the one step you may take and does it after your yes.",
                tags=["purchasing", "human-in-the-loop"],
                examples=["Why is order 4500001201 stuck?", "Where is our docking stations order?"],
            )
        ],
    )


class InvestigatorClient:
    """Calls the other agent over A2A, with a token that lets it read and nothing else."""

    def __init__(self, exchanger: Exchanger, url: str) -> None:
        self._exchanger = exchanger
        self._url = url

    async def __call__(self, token: str, order_id: str) -> Report:
        try:
            swapped = await self._exchanger.swap(token, INVESTIGATOR, [READ])
            async with httpx.AsyncClient(headers={"Authorization": f"Bearer {swapped}"}, timeout=30) as http:
                client = await create_client(self._url, ClientConfig(streaming=True, httpx_client=http))
                message = new_message([new_data_part({"order_id": order_id})], role=Role.ROLE_USER)
                async for event in client.send_message(SendMessageRequest(message=message)):
                    if event.HasField("artifact_update"):
                        data = get_data_parts(event.artifact_update.artifact.parts)
                        report = Report.model_validate_json(_json(data[0]))
                        if report.order_id == order_id:
                            return report
        except NotAllowed:
            raise
        except Exception as error:
            raise Unreachable(f"investigator: {type(error).__name__}") from error
        raise Unreachable("investigator: no report")


def _answers(data: list[Any], question: dict[str, Any]) -> bool:
    proposal = question.get("proposal")
    named = data[0].get("proposal") if len(data) == 1 and isinstance(data[0], dict) else None
    return proposal is not None and named == proposal["digest"]


def _json(value: Any) -> str:
    """Numbers in an A2A data part travel as floats. JSON has one kind of number, and 40.0 is a whole one."""

    def whole(item: Any) -> Any:
        if isinstance(item, float) and item.is_integer():
            return int(item)
        if isinstance(item, dict):
            return {key: whole(entry) for key, entry in item.items()}
        if isinstance(item, list):
            return [whole(entry) for entry in item]
        return item

    return json.dumps(whole(value))


class Runs:
    """Which tasks are under way, and whose they are. It is what a restarted process reads first."""

    def __init__(self, path: Path) -> None:
        self._db = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS runs (task TEXT PRIMARY KEY, person TEXT NOT NULL)")

    def start(self, task: str, person: str) -> None:
        self._db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?)", (task, person))

    def stop(self, task: str) -> None:
        self._db.execute("DELETE FROM runs WHERE task = ?", (task,))

    def under_way(self) -> list[tuple[str, str]]:
        return [(row[0], row[1]) for row in self._db.execute("SELECT task, person FROM runs")]

    def close(self) -> None:
        self._db.close()


class Coordinator(AgentExecutor):
    def __init__(self, reader: Reader, runs: Runs, tracker: Tracker) -> None:
        self.reader = reader
        self.runs = runs
        self.tracker = tracker
        self.graph: Any = None  # built when the server starts, because the checkpointer needs the event loop
        self.hook: Any = None  # tests only

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task, thread, message = context.task_id, context.context_id, context.message
        assert task and thread and message
        caller = caller_of(context.call_context)
        updates = TaskUpdater(event_queue, task, thread)
        if context.current_task is None:
            await event_queue.enqueue_event(new_task(task, thread, TaskState.TASK_STATE_SUBMITTED, history=[message]))

        def say(text: str, data: Any = None):  # type: ignore[no-untyped-def]
            parts = [new_text_part(text)]
            if data is not None:
                parts.append(new_data_part(data, "application/json"))
            return updates.new_agent_message(parts)

        text = context.get_user_input().strip()
        if len(text) > LONGEST_QUESTION:
            await updates.reject(say("That is too long for a question about an order."))
            return
        config = {"configurable": {"thread_id": task}}
        before = await self.graph.aget_state(config)
        # A run that was cut off before its first checkpoint starts over, with what was asked, not with "I am back".
        history = context.current_task.history if context.current_task else []
        asked = "\n".join(get_text_parts(history[0].parts)).strip() if history else text
        data = get_data_parts(message.parts)
        cut_off = context.current_task is not None and (
            context.current_task.status.state == TaskState.TASK_STATE_AUTH_REQUIRED
        )
        if cut_off and before.interrupts and not _answers(data, before.interrupts[0].value):
            # "I am back" is no answer to the question that was open when it was cut off. Ask it again.
            open_question = before.interrupts[0].value
            await updates.requires_input(say(open_question["text"], open_question))
            return
        start = self._input(before, caller, asked, text, data)
        self.runs.start(task, caller.person.id)
        await updates.start_work()

        clock = time.perf_counter()
        last = clock
        metrics: dict[str, float] = {}
        turn = Turn(caller, key=task, hook=self.hook)
        ended = "failed"
        causes: list[str] = []
        try:
            async for step in self.graph.astream(start, config, context=turn, stream_mode="updates", durability="sync"):
                now = time.perf_counter()
                for node in step:
                    metrics[f"ms_{node.strip('_')}"] = metrics.get(f"ms_{node.strip('_')}", 0) + (now - last) * 1000
                    if node in STEPS:
                        await updates.start_work(say(STEPS[node]))
                last = now
            after = await self.graph.aget_state(config)
            values: State = after.values
            causes = [
                finding["cause"] for report in values.get("reports", {}).values() for finding in report["findings"]
            ]
            old = before.values or {}
            for name in ("input_tokens", "output_tokens", "model_calls"):
                metrics[name] = values.get(name, 0) - old.get(name, 0)
            if after.interrupts:
                back = after.interrupts[0].value
                ended = f"asked_{back['kind']}"
                await updates.requires_input(say(back["text"], back))
            else:
                ended = values.get("outcome", "").partition(":")[0] or "explained"
                await updates.add_artifact([new_text_part(values["answer"])], name="answer", last_chunk=True)
                await updates.complete()
        except (Unreachable, ModelUnavailable, ToolRefused, NotAllowed) as error:
            ended = f"waiting_{type(error).__name__}"
            await updates.requires_auth(say(f"Something I need does not answer. {COME_BACK}"))
        finally:
            self.runs.stop(task)
        metrics["ms_total"] = (time.perf_counter() - clock) * 1000
        await self.tracker.turn(self.reader.name, task, ended, metrics, causes)

    @staticmethod
    def _input(before: Any, caller: Caller, asked: str, text: str, data: list[Any]) -> State | Command[Any] | None:
        if before.created_at is None:  # nothing has been written for this task yet
            return {"question": asked, "asker": caller.person.id, "asked_back": 0, "reports": {}}
        if before.values.get("asker", caller.person.id) != caller.person.id:
            raise NotAllowed(
                "This task belongs to somebody else."
            )  # the task store has already refused; twice is safer
        if before.interrupts:
            answer = data[0] if len(data) == 1 and isinstance(data[0], dict) else {}
            return Command(resume={**answer, "text": text})
        return None  # it was cut off between two steps: go on from the last checkpoint

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        assert context.task_id and context.context_id
        self.runs.stop(context.task_id)
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


async def pick_up(runs: Runs, store: DatabaseTaskStore) -> int:
    """After a crash: whatever was under way waits for its owner, who brings a new token."""
    found = 0
    for task_id, person in runs.under_way():
        owner = ServerCallContext(user=SignedInUser(Caller(PEOPLE[person], frozenset())))
        task = await store.get(task_id, owner)
        if task is not None and task.status.state in (
            TaskState.TASK_STATE_SUBMITTED,
            TaskState.TASK_STATE_WORKING,
        ):
            note = new_message([new_text_part(COME_BACK)], context_id=task.context_id, task_id=task.id)
            task.status.CopyFrom(TaskStatus(state=TaskState.TASK_STATE_AUTH_REQUIRED, message=note))
            await store.save(task, owner)
            found += 1
        runs.stop(task_id)
    return found


def coordinator_app(
    verifier: Verifier,
    reader: Reader,
    exchanger: Exchanger,
    tools: ToolDoor,
    investigator_url: str,
    url: str,
    data: Path,
    tracker: Tracker,
    hook: Any = None,
) -> ASGIApp:
    assert verifier.audience == COORDINATOR
    data.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(f"sqlite+aiosqlite:///{data / 'tasks.db'}")
    store = DatabaseTaskStore(engine)
    runs = Runs(data / "runs.db")
    executor = Coordinator(reader, runs, tracker)
    executor.hook = hook

    @asynccontextmanager
    async def lifespan(_: Any) -> AsyncIterator[None]:
        await store.initialize()
        await pick_up(runs, store)
        async with AsyncSqliteSaver.from_conn_string(str(data / "checkpoints.db")) as saver:
            executor.graph = build(reader, InvestigatorClient(exchanger, investigator_url), tools, saver)
            yield
        runs.close()
        await engine.dispose()

    agent_card = coordinator_card(url)
    handler = DefaultRequestHandler(executor, store, agent_card)
    return agent_app(agent_card, handler, verifier, lifespan)
