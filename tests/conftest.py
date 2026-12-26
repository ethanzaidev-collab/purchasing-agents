from __future__ import annotations

import itertools
import os
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from purchasing.client import Conversation
from purchasing.service import NAMES, Build, running
from purchasing.settings import Settings

TODAY = date(2027, 1, 15)
Open = Callable[[str], Awaitable[Conversation]]


# Each worker has 50 ports of its own, below those the system hands out to outgoing connections. A port that the system
# calls free can be taken by such a connection before the server gets to it.
_WORKER = int(os.environ.get("PYTEST_XDIST_WORKER", "gw0").removeprefix("gw"))
_FIRST_PORT = 20_000 + (int(os.environ.get("PURCHASING_TEST_BLOCK", "0")) + _WORKER) * 50
_next = itertools.cycle(range(50))


def free_ports(count: int) -> list[int]:
    found: list[int] = []
    for _ in range(100):
        port = _FIRST_PORT + next(_next)
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        found.append(port)
        if len(found) == count:
            return found
    raise RuntimeError("no free ports")


def settings_for(folder: Path) -> Settings:
    signin, erp, tools, investigator, coordinator = free_ports(5)
    return Settings(
        data=folder,
        signin_port=signin,
        erp_port=erp,
        tools_port=tools,
        investigator_port=investigator,
        coordinator_port=coordinator,
        today=TODAY,
    )


class World:
    def __init__(self, build: Build) -> None:
        self.build = build
        self.settings = build.settings
        self._open: dict[str, Conversation] = {}

    async def as_(self, person: str) -> Conversation:
        if person not in self._open:
            s = self.settings
            self._open[person] = await Conversation.open(person, s.url(s.signin_port), s.url(s.coordinator_port))
        return self._open[person]

    def done(self) -> list[tuple[str, str, str]]:
        assert self.build.erp is not None
        return [entry[:3] for entry in self.build.erp.log()]

    async def close(self) -> None:
        for conversation in self._open.values():
            await conversation.close()
        self._open.clear()


@asynccontextmanager
async def world_in(settings: Settings, names: tuple[str, ...] = NAMES, **more: Any) -> AsyncIterator[World]:
    async with running(Build(settings, **more), names) as build:
        world = World(build)
        try:
            yield world
        finally:
            await world.close()


@pytest.fixture
async def world(tmp_path: Path) -> AsyncIterator[World]:
    async with world_in(settings_for(tmp_path)) as made:
        yield made
