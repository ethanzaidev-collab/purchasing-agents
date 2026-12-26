"""The labelled questions, and what counts as having understood one.

A label says what the question should lead to, not what the model should write:

    other          not about a purchase order: the agents say what they are for, and nothing is looked up
    ids: a b       these order numbers, no more and no fewer
    finds: a b     no number in the question; searching for the words it gives finds these orders. "/" separates
                   answers that are equally good. "nothing" means that no order fits or the question gives no words, so
                   the person is asked which order they mean.

The search is the one of the ERP stand-in, as the person who asks, on the orders of the demo. All questions and labels
were written before a model saw any of them, by the same author as the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

FOLDER = Path(__file__).parent
KINDS = ("other", "ids", "finds")


@dataclass(frozen=True)
class Question:
    id: str
    who: str
    text: str
    kind: str
    good: tuple[frozenset[str], ...]


def load(split: str) -> list[Question]:
    found = []
    for number, line in enumerate((FOLDER / f"{split}.txt").read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        who, label, text = (part.strip() for part in line.split("|", 2))
        kind, _, rest = label.partition(":")
        if kind not in KINDS:
            raise ValueError(f"{split}.txt, line {number}: {kind!r} is not one of {KINDS}")
        good = tuple(
            frozenset() if part.strip() == "nothing" else frozenset(f"45000012{short}" for short in part.split())
            for part in rest.split("/")
        )
        found.append(Question(f"{split}-{len(found) + 1:03d}", who, text, kind, good))
    return found
