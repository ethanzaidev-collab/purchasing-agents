"""Puts the five services together and runs them, all in one process or each in its own."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from starlette.types import ASGIApp

from purchasing.a2a_common import ToolDoor
from purchasing.coordinator import coordinator_app
from purchasing.erp import Erp, demo_orders
from purchasing.identity import COORDINATOR, ERP, INVESTIGATOR, TOOLS, TokenService, Verifier
from purchasing.investigator import investigator_app
from purchasing.language import Reader, make_reader
from purchasing.settings import Secrets, Settings
from purchasing.tools import tool_server
from purchasing.tracking import Tracker
from purchasing.web import Exchanger, erp_app, signin_app

SIGNIN = "signin"
NAMES = (SIGNIN, ERP, TOOLS, INVESTIGATOR, COORDINATOR)


class Build:
    """Makes the apps. Tests reach into it to change one part."""

    def __init__(self, settings: Settings, reader: Reader | None = None, hook: Any = None) -> None:
        self.settings = settings
        self.secrets = Secrets.load(settings.data)
        self.http = httpx.AsyncClient(timeout=20)
        self.tokens = TokenService(self.secrets.signing_key, self.secrets.clients)
        self._reader = reader
        self._hook = hook
        self.erp: Erp | None = None

    def _exchanger(self, client: str) -> Exchanger:
        s = self.settings
        return Exchanger(self.http, s.url(s.signin_port), client, self.secrets.clients[client])

    def _verifier(self, audience: str) -> Verifier:
        return Verifier(self.tokens.public_key, audience)

    def app(self, name: str) -> tuple[ASGIApp, int]:
        s = self.settings
        tools_url = f"{s.url(s.tools_port)}/mcp"
        if name == SIGNIN:
            return signin_app(self.tokens), s.signin_port
        if name == ERP:
            self.erp = Erp(s.data / "erp.db", s.today)
            self.erp.load(demo_orders(s.today))
            return erp_app(self.erp, self._verifier(ERP)), s.erp_port
        if name == TOOLS:
            server = tool_server(self._verifier(TOOLS), self._exchanger(TOOLS), self.http, s.url(s.erp_port), tools_url)
            return server.streamable_http_app(stateless_http=True), s.tools_port
        if name == INVESTIGATOR:
            door = ToolDoor(self._exchanger(INVESTIGATOR), tools_url)
            url = s.url(s.investigator_port)
            return investigator_app(self._verifier(INVESTIGATOR), door, s.today, url), s.investigator_port
        if name == COORDINATOR:
            app = coordinator_app(
                self._verifier(COORDINATOR),
                self._reader or make_reader(s.provider, s.model, s.api_key),
                self._exchanger(COORDINATOR),
                ToolDoor(self._exchanger(COORDINATOR), tools_url),
                s.url(s.investigator_port),
                s.url(s.coordinator_port),
                s.data,
                Tracker(s.data / "mlflow.db"),
                self._hook,
            )
            return app, s.coordinator_port
        raise SystemExit(f"There is no service {name!r}. There are {', '.join(NAMES)}.")


class Quiet(uvicorn.Server):
    """The process has one place that handles Ctrl-C, not five."""

    @contextlib.contextmanager
    def capture_signals(self) -> Any:
        yield


@asynccontextmanager
async def running(build: Build, names: Iterable[str] = NAMES) -> AsyncIterator[Build]:
    servers: list[Quiet] = []
    jobs: list[asyncio.Task[None]] = []
    try:
        for name in names:
            app, port = build.app(name)
            server = Quiet(
                uvicorn.Config(
                    app,
                    host=build.settings.host,
                    port=port,
                    log_level="warning",
                    ws="none",
                    timeout_graceful_shutdown=2,
                )
            )
            job = asyncio.create_task(server.serve(), name=name)
            while not server.started:
                if job.done():
                    job.result()
                    raise SystemExit(f"{name} did not start on port {port}.")
                await asyncio.sleep(0.01)
            servers.append(server)
            jobs.append(job)
        yield build
    finally:
        for server in reversed(servers):
            server.should_exit = True
        await asyncio.gather(*jobs, return_exceptions=True)
        await build.http.aclose()
        if build.erp:
            build.erp.close()
