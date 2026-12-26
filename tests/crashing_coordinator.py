"""Runs the coordinator in a process of its own and kills it, SIGKILL, at the moment it is told to.

python -m tests.crashing_coordinator <settings as JSON> <moment>

A moment is "never", "before the action", "after the action", "checkpoint 7" (right after the seventh checkpoint has
been written) or "write 7" (right after the seventh time a node's result has been written).
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from datetime import date
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from purchasing.identity import COORDINATOR
from purchasing.service import Build, running
from purchasing.settings import Settings


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def die_after(name: str, count: int) -> None:
    original = getattr(AsyncSqliteSaver, name)
    seen = 0

    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal seen
        result = await original(self, *args, **kwargs)
        seen += 1
        if seen == count:
            die()
        return result

    setattr(AsyncSqliteSaver, name, wrapped)


async def main(settings: Settings, moment: str) -> None:
    kind, _, number = moment.partition(" ")
    if kind == "checkpoint":
        die_after("aput", int(number))
    elif kind == "write":
        die_after("aput_writes", int(number))

    async def hook(where: str) -> None:
        if where == moment:
            die()

    async with running(Build(settings, hook=hook), (COORDINATOR,)):
        print("up", flush=True)
        await asyncio.Event().wait()


if __name__ == "__main__":
    given = json.loads(sys.argv[1])
    given["data"] = Path(given["data"])
    given["today"] = date.fromisoformat(given["today"])
    asyncio.run(main(Settings(**given), sys.argv[2]))
