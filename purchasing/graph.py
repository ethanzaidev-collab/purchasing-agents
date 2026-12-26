"""The coordinator's graph: read the question, ask the investigator, offer one step, wait for a yes, act once.

    read ──► locate ──► investigate (one branch for each order) ──► propose ──► confirm ──► recheck ──► act ──► answer
      │         │                                                      │           │           │                  ▲
      │         └─ which order? ask, and read again ◄──────────────────┼───────────┼───────────┼──────────────────┤
      └─ not about an order ───────────────────────────────────────────┴─ nothing ─┴─ no ──────┴─ it has changed ─┘

`read` is the only node that calls a model. `ask_which` and `confirm` stop the graph with `interrupt()`; the run can be
picked up days later, by another process. The person's token is handed in with every turn as run context, which
LangGraph does not write into a checkpoint.
"""

from __future__ import annotations

import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from purchasing import wording
from purchasing.a2a_common import ToolDoor, ToolRefused
from purchasing.diagnosis import Proposal, propose
from purchasing.identity import ACT, READ, Caller
from purchasing.investigator import Report
from purchasing.language import Reader, order_numbers
from purchasing.orders import Match

MOST_QUESTIONS_BACK = 3
Investigate = Callable[[str, str], Awaitable[Report]]  # token, order number


@dataclass(frozen=True)
class Turn:
    """Handed in with every turn and never stored."""

    caller: Caller
    key: str  # the task: the ERP does one action for one key
    hook: Callable[[str], Awaitable[None]] | None = field(default=None, repr=False)  # tests stop the run here


def merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {**left, **right}


class State(TypedDict, total=False):
    question: str
    asker: str
    topic: Literal["purchase_order", "other"]
    order_ids: list[str]
    hints: list[str]
    matches: list[dict[str, Any]]
    asked_back: Annotated[int, operator.add]
    reports: Annotated[dict[str, Any], merge]  # filled by parallel branches
    proposal: dict[str, Any] | None
    confirmed: bool
    outcome: str
    done: dict[str, Any] | None
    answer: str
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    model_calls: Annotated[int, operator.add]


class Branch(TypedDict):
    order_id: str


def _report(state: State, order_id: str) -> Report:
    return Report.model_validate(state["reports"][order_id])


def build(
    reader: Reader, investigate: Investigate, tools: ToolDoor, saver: BaseCheckpointSaver[Any]
) -> CompiledStateGraph[State, Turn, State, State]:
    async def read(state: State, runtime: Runtime[Turn]) -> dict[str, Any]:
        reading, usage = await reader.read(state["question"])
        return {
            "topic": reading.topic,
            "order_ids": reading.order_ids,
            "hints": [text for text in (reading.supplier, reading.item) if text],
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "model_calls": usage.calls,
        }

    def after_read(state: State) -> Literal["answer", "locate"]:
        return "locate" if state["topic"] == "purchase_order" else "answer"

    async def locate(state: State, runtime: Runtime[Turn]) -> dict[str, Any]:
        """Finds the order somebody describes without its number, among those they may see."""
        if state["order_ids"] or not state["hints"]:
            return {"matches": []}
        words = [word for hint in state["hints"] for word in hint.split()]
        async with tools.open(runtime.context.caller.token, READ) as opened:
            matches = await opened.find(words[:10])
        if len(matches) == 1:
            return {"order_ids": [matches[0].id], "matches": []}
        return {"matches": [match.model_dump() for match in matches]}

    def spread(state: State) -> list[Send] | Literal["ask_which", "answer"]:
        if state["order_ids"]:
            return [Send("investigate", Branch(order_id=order_id)) for order_id in state["order_ids"]]
        return "answer" if state.get("asked_back", 0) >= MOST_QUESTIONS_BACK else "ask_which"

    async def ask_which(state: State) -> dict[str, Any]:
        text = wording.which([Match.model_validate(match) for match in state.get("matches", [])])
        said = interrupt({"kind": "which_order", "text": text})
        return {"order_ids": order_numbers(str(said.get("text", "")))[:5], "asked_back": 1}

    async def investigate_one(state: Branch, runtime: Runtime[Turn]) -> dict[str, Any]:
        report = await investigate(runtime.context.caller.token, state["order_id"])
        return {"reports": {report.order_id: report.model_dump(mode="json")}}

    def offered(state: State, caller: Caller) -> Proposal | None:
        """One order at a time: a yes must not cover something the person did not look at."""
        if len(state["order_ids"]) != 1 or ACT not in caller.scopes:
            return None
        report = _report(state, state["order_ids"][0])
        return propose(report.facts, list(report.findings), caller.person) if report.facts else None

    async def make_proposal(state: State, runtime: Runtime[Turn]) -> dict[str, Any]:
        proposal = offered(state, runtime.context.caller)
        return {"proposal": proposal.model_dump() if proposal else None}

    def after_proposal(state: State) -> Literal["confirm", "answer"]:
        return "confirm" if state["proposal"] else "answer"

    async def confirm(state: State) -> dict[str, Any]:
        proposal = Proposal.model_validate(state["proposal"])
        report = _report(state, proposal.order_id)
        assert report.facts is not None
        said = interrupt(
            {
                "kind": "confirm",
                "text": f"{wording.report(report.facts, list(report.findings))} {wording.offer(report.facts, proposal)}",
                "proposal": {**proposal.model_dump(), "digest": proposal.digest},
            }
        )
        # Free text is never taken for a yes. The answer has to be data and name the proposal it is for.
        yes = said.get("decision") == "confirm" and said.get("proposal") == proposal.digest
        return {"confirmed": yes, "outcome": "" if yes else "declined"}

    def after_confirm(state: State) -> Literal["recheck", "answer"]:
        return "recheck" if state["confirmed"] else "answer"

    async def recheck(state: State, runtime: Runtime[Turn]) -> dict[str, Any]:
        """Hours may lie between the offer and the yes, so the order is read again."""
        before = Proposal.model_validate(state["proposal"])
        report = await investigate(runtime.context.caller.token, before.order_id)
        fresh: State = {**state, "reports": {before.order_id: report.model_dump(mode="json")}}
        now = offered(fresh, runtime.context.caller)
        same = now is not None and now.digest == before.digest
        return {"reports": fresh["reports"], "outcome": "" if same else "changed"}

    def after_recheck(state: State) -> Literal["act", "answer"]:
        return "answer" if state["outcome"] == "changed" else "act"

    async def act(state: State, runtime: Runtime[Turn]) -> dict[str, Any]:
        proposal = Proposal.model_validate(state["proposal"])
        turn = runtime.context
        if turn.hook:
            await turn.hook("before the action")
        try:
            async with tools.open(turn.caller.token, READ, ACT) as opened:
                done = await opened.act(
                    proposal.kind,
                    proposal.order_id,
                    proposal.version,
                    proposal.step,
                    f"{turn.key}:{proposal.digest}",
                )
        except ToolRefused as refusal:
            return {"outcome": f"refused: {refusal}"}
        if turn.hook:
            await turn.hook("after the action")
        return {"outcome": "done" if done else "changed", "done": done.model_dump() if done else None}

    async def answer(state: State, runtime: Runtime[Turn]) -> dict[str, Any]:
        if state["topic"] == "other":
            return {"answer": wording.NOT_MY_JOB, "outcome": "not_my_job"}
        if not state["order_ids"]:
            return {"answer": wording.NO_NUMBER, "outcome": "no_number"}
        parts = []
        for order_id in state["order_ids"]:
            report = _report(state, order_id)
            if report.facts is None:
                parts.append(wording.not_found(order_id))
                continue
            text = wording.report(report.facts, list(report.findings))
            parts.append(f"{text} {wording.hindrance(report.facts, runtime.context.caller.person)}".strip())
        outcome = state.get("outcome", "")
        done = state.get("done")
        if outcome == "done" and done:
            return {"answer": str(done["text"])}
        if outcome == "declined":
            return {"answer": wording.DECLINED}
        if outcome == "changed":
            return {"answer": " ".join([wording.CHANGED, *parts])}
        if outcome.startswith("refused: "):
            return {"answer": " ".join([f"The ERP did not accept that: {outcome[9:]}", *parts])}
        return {"answer": "\n".join(parts), "outcome": "explained"}

    graph = StateGraph(State, context_schema=Turn)
    graph.add_node("read", read)
    graph.add_node("locate", locate)
    graph.add_node("ask_which", ask_which)
    graph.add_node("investigate", investigate_one)
    graph.add_node("propose", make_proposal)
    graph.add_node("confirm", confirm)
    graph.add_node("recheck", recheck)
    graph.add_node("act", act)
    graph.add_node("answer", answer)
    graph.add_edge(START, "read")
    graph.add_conditional_edges("read", after_read)
    graph.add_conditional_edges("locate", spread, ["investigate", "ask_which", "answer"])
    graph.add_conditional_edges("ask_which", spread, ["investigate", "ask_which", "answer"])
    graph.add_edge("investigate", "propose")
    graph.add_conditional_edges("propose", after_proposal)
    graph.add_conditional_edges("confirm", after_confirm)
    graph.add_conditional_edges("recheck", after_recheck)
    graph.add_edge("act", "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=saver)
