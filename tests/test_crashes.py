"""The coordinator is killed at every moment there is. The person comes back, and the order is released exactly once."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from purchasing.client import Reply
from purchasing.coordinator import COME_BACK
from purchasing.identity import ERP, INVESTIGATOR, TOOLS
from purchasing.service import SIGNIN
from purchasing.settings import ROOT, Settings
from tests.conftest import World, settings_for, world_in

# What one release writes from the question to the end. test_the_list_of_moments_is_complete checks both numbers.
CHECKPOINTS = 10
WRITES = 11
MOMENTS = [
    "before the action",
    "after the action",
    *(f"checkpoint {n}" for n in range(1, CHECKPOINTS + 1)),
    *(f"write {n}" for n in range(1, WRITES + 1)),
]


@asynccontextmanager
async def coordinator(settings: Settings, moment: str) -> AsyncIterator[asyncio.subprocess.Process]:
    given = {**dataclasses.asdict(settings), "data": str(settings.data), "today": settings.today.isoformat()}
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tests.crashing_coordinator",
        json.dumps(given),
        moment,
        cwd=ROOT,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert process.stdout is not None
    assert (await asyncio.wait_for(process.stdout.readline(), 30)).strip() == b"up"
    try:
        yield process
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()


async def carry_on(world: World, offer: Reply | None) -> str:
    """What a person does who finds the assistant gone and back again. Returns the last answer they get."""
    ines = await world.as_("ines")
    tasks = await ines.tasks()
    if not tasks:
        offer = await ines.say("4500001201?")
        return (await ines.confirm(offer)).text
    assert len(tasks) == 1
    reply = Reply(task=tasks[0].id, context=tasks[0].context_id)
    for _ in range(4):
        task = await ines.look(reply.task)
        state = task.status.state
        if state == 3:  # completed
            return str(task.artifacts[0].parts[0].text)
        if state == 8:  # auth-required
            assert task.status.message.parts[0].text == COME_BACK
            reply = await ines.say("I am back", reply)
        elif state == 6:  # input-required
            digest = offer.digest if offer else ""
            if not digest:
                data = [part.data for part in task.status.message.parts if part.HasField("data")][0]
                digest = data.struct_value["proposal"]["digest"]
            reply = await ines.confirm(reply, digest)
        else:
            raise AssertionError(f"a task is left in state {state}")
        if reply.state == "completed":
            return reply.text
    raise AssertionError("it does not come to an end")


@pytest.mark.parametrize("moment", MOMENTS)
async def test_killed_at_any_moment_it_releases_once(tmp_path: Path, moment: str) -> None:
    settings = settings_for(tmp_path)
    async with world_in(settings, (SIGNIN, ERP, TOOLS, INVESTIGATOR)) as world:
        offer = None
        async with coordinator(settings, moment) as process:
            ines = await world.as_("ines")
            with pytest.raises(Exception):  # noqa: B017 - the connection breaks, in one way or another
                offer = await ines.say("4500001201?")
                await ines.confirm(offer)
            assert await asyncio.wait_for(process.wait(), 10) == -9
        await world.close()
        async with coordinator(settings, "never"):
            # The right answer, not only the right effect: a second attempt must not be told that it was refused.
            assert await carry_on(world, offer) == "Released. The next release step is open."
        assert world.done() == [("4500001201", "release_order", "ines")]


@pytest.mark.parametrize("moment", [f"checkpoint {CHECKPOINTS + 1}", f"write {WRITES + 1}"])
async def test_the_list_of_moments_is_complete(tmp_path: Path, moment: str) -> None:
    """The first moment that is not in the list never comes: a release is through before it."""
    settings = settings_for(tmp_path)
    async with (
        world_in(settings, (SIGNIN, ERP, TOOLS, INVESTIGATOR)) as world,
        coordinator(settings, moment) as process,
    ):
        ines = await world.as_("ines")
        assert (await ines.confirm(await ines.say("4500001201?"))).state == "completed"
        assert process.returncode is None
