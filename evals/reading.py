"""How well does a model read the questions?

    LLM_PROVIDER=chatgpt python -m evals.reading ask --split test     asks the model; goes on where it stopped before
    python -m evals.reading score --split test                       scores the stored answers again, without a model
    python -m evals.reading score --split test --offline             the keyword rules of offline mode, for comparison

`ask` stores what the model wrote, word for word. `score` puts those answers through the same code that runs in the
coordinator: the check of the form, the check of the numbers, and the search as the person who asks.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from evals.questions import FOLDER, Question, load
from purchasing.erp import Erp, demo_orders
from purchasing.identity import PEOPLE
from purchasing.language import READ_QUESTION, ModelReader, ModelUnavailable, OfflineReader, Reader, make_reader
from purchasing.settings import Settings

TODAY = date(2027, 1, 15)


def prompt_digest() -> str:
    return sha256(READ_QUESTION.encode()).hexdigest()[:16]


def answers_file(split: str) -> Path:
    return FOLDER / "answers" / f"{split}.json"


class Recorded:
    """Stands where the model does and hands out what a real one wrote."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = iter(replies)

    async def ainvoke(self, _: Any) -> AIMessage:
        return AIMessage(next(self._replies))


class Recording:
    """Passes a request on and keeps the reply."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.replies: list[str] = []

    async def ainvoke(self, messages: Any) -> AIMessage:
        answer: AIMessage = await self._model.ainvoke(messages)
        self.replies.append(str(answer.text))
        return answer


@dataclass(frozen=True)
class Result:
    question: Question
    understood: bool
    got: str


async def judge(erp: Erp, question: Question, reader: Reader) -> Result:
    try:
        reading, _ = await reader.read(question.text)
    except ModelUnavailable:
        return Result(question, False, "no usable answer")
    if reading.topic == "other":
        return Result(question, question.kind == "other", "other")
    if reading.order_ids:
        ids = frozenset(reading.order_ids)
        return Result(question, question.kind == "ids" and ids in question.good, f"ids {' '.join(sorted(ids))}")
    # What the graph does in `locate`
    hints = [text for text in (reading.supplier, reading.item) if text]
    words = [word for hint in hints for word in hint.split()][:10]
    found = frozenset(match.id for match in erp.search(PEOPLE[question.who], words))
    shown = f"{words} finds {' '.join(sorted(found)) or 'nothing'}"
    return Result(question, question.kind == "finds" and found in question.good, shown)


async def score(split: str, offline: bool = False) -> list[Result]:
    erp = Erp(":memory:", TODAY)
    erp.load(demo_orders(TODAY))
    try:
        if offline:
            return [await judge(erp, question, OfflineReader()) for question in load(split)]
        stored = json.loads(answers_file(split).read_text(encoding="utf-8"))
        if stored["prompt"] != prompt_digest():
            raise SystemExit("The prompt has changed since these answers were given. Ask the model again.")
        results = []
        for question in load(split):
            entry = stored["answers"][question.id]
            if entry["question"] != question.text:
                raise SystemExit(f"{question.id} is not the question that was answered.")
            results.append(await judge(erp, question, ModelReader(Recorded(entry["replies"]), stored["model"])))  # type: ignore[arg-type]
        return results
    finally:
        erp.close()


async def ask(split: str) -> int:
    settings = Settings.load()
    if settings.provider == "offline":
        raise SystemExit("Set LLM_PROVIDER and what it needs, see .env.example.")
    reader = make_reader(settings.provider, settings.model, settings.api_key)
    assert isinstance(reader, ModelReader)
    path = answers_file(split)
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not stored or stored["prompt"] != prompt_digest() or stored["model"] != reader.name:
        stored = {"model": reader.name, "prompt": prompt_digest(), "answers": {}}
    questions = load(split)
    todo = [question for question in questions if question.id not in stored["answers"]]
    print(f"{len(todo)} of {len(questions)} questions to ask {reader.name}.", flush=True)
    requests = 0
    for question in todo:
        recording = Recording(reader._model)
        tokens = {}
        try:
            _, usage = await ModelReader(recording, reader.name).read(question.text)  # type: ignore[arg-type]
            tokens = {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens}
        except ModelUnavailable as error:
            if len(recording.replies) < 2:  # not an unusable answer but none at all: stop, and go on another time
                print(f"Stopped at {question.id}: {error.__cause__ or error}")
                return 1
        requests += len(recording.replies)
        stored["answers"][question.id] = {"question": question.text, "replies": recording.replies, **tokens}
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(stored, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Done, {requests} requests.")
    return 0


def report(results: list[Result]) -> None:
    kinds: dict[str, list[Result]] = defaultdict(list)
    for result in results:
        kinds[result.question.kind].append(result)
    for kind, group in kinds.items():
        print(f"{kind:6} {sum(r.understood for r in group):4} of {len(group)}")
    print(f"all    {sum(r.understood for r in results):4} of {len(results)}")
    for result in results:
        if not result.understood:
            wanted = " / ".join(" ".join(sorted(good)) or "nothing" for good in result.question.good)
            wanted = f"{result.question.kind} {wanted}" if result.question.kind != "other" else "other"
            print(f"  {result.question.id}  {result.question.text!r}\n      wanted {wanted}; got {result.got}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.reading")
    parser.add_argument("action", choices=["ask", "score"])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--offline", action="store_true", help="score the keyword rules instead of the stored answers")
    parser.add_argument("--at-least", type=int, default=0, help="end with an error if fewer were understood")
    options = parser.parse_args()
    if options.action == "ask":
        return asyncio.run(ask(options.split))
    results = asyncio.run(score(options.split, options.offline))
    report(results)
    return 0 if sum(result.understood for result in results) >= options.at_least else 1


if __name__ == "__main__":
    sys.exit(main())
