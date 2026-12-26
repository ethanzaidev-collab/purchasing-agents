from __future__ import annotations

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


def free_ports(count: int) -> list[int]:
    """Asks the system for ports nobody uses, so tests can run next to a demo and next to each other."""
    sockets = [socket.socket() for _ in range(count)]
    try:
        for entry in sockets:
            entry.bind(("127.0.0.1", 0))
        return [entry.getsockname()[1] for entry in sockets]
    finally:
        for entry in sockets:
            entry.close()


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
