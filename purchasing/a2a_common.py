"""What both agents share: the agent card, the sign-in check in front of the endpoint, and the calls to the next service."""

from __future__ import annotations

from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager
from typing import Any, TypeVar

import httpx
import httpx2
from a2a.auth.user import User
from a2a.server.context import ServerCallContext
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.common import ServerCallContextBuilder
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)
from a2a.utils.constants import VERSION_HEADER
from mcp import Client
from pydantic import BaseModel
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from purchasing.identity import READ, TOOLS, Caller, NotAllowed, Verifier
from purchasing.orders import ActionKind, Done, Facts, Match
from purchasing.tools import NOT_FOUND, Matches
from purchasing.web import Exchanger, bearer

RPC_PATH = "/a2a"
LARGEST_BODY = 64 * 1024
Model = TypeVar("Model", bound=BaseModel)


class SignedInUser(User):
    def __init__(self, caller: Caller) -> None:
        self.caller = caller

    @property
    def is_authenticated(self) -> bool:
        return True

    @property
    def user_name(self) -> str:
        """The A2A SDK files every task under this name, so one person cannot open the task of another."""
        return self.caller.person.id


class Door:
    """Nothing reaches the endpoint without a good token. The card stays public, as the protocol expects."""

    def __init__(self, app: ASGIApp, verifier: Verifier) -> None:
        self._app = app
        self._verifier = verifier

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].rstrip("/") == RPC_PATH:
            request = Request(scope)
            answer: Response | None = None
            if int(request.headers.get("content-length") or 0) > LARGEST_BODY:
                answer = JSONResponse({"detail": "Too long."}, 413)
            else:
                try:
                    scope["state"] = {
                        **scope.get("state", {}),
                        "caller": self._verifier.verify(bearer(request), READ),
                    }
                except NotAllowed as error:
                    answer = JSONResponse({"detail": str(error)}, 401, {"WWW-Authenticate": "Bearer"})
            if answer is not None:
                await answer(scope, receive, send)
                return
        await self._app(scope, receive, send)


class FromDoor(ServerCallContextBuilder):
    def build(self, request: Request) -> ServerCallContext:
        # The SDK looks up the protocol version among the headers. The other headers, the token among them, stay out.
        headers = {name: value for name, value in request.headers.items() if name == VERSION_HEADER.lower()}
        return ServerCallContext(user=SignedInUser(request.state.caller), state={"headers": headers})


def caller_of(context: ServerCallContext) -> Caller:
    user = context.user
    if not isinstance(user, SignedInUser):
        raise NotAllowed("Not signed in.")
    return user.caller


def card(name: str, description: str, url: str, skills: list[AgentSkill]) -> AgentCard:
    return AgentCard(
        name=name,
        description=description,
        version="0.1.0",
        supported_interfaces=[
            AgentInterface(url=f"{url}{RPC_PATH}", protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/plain", "application/json"],
        security_schemes={
            "bearer": SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer", bearer_format="JWT")
            )
        },
        security_requirements=[SecurityRequirement(schemes={"bearer": StringList(list=[])})],
        skills=skills,
    )


def agent_app(
    agent_card: AgentCard, handler: DefaultRequestHandler, verifier: Verifier, lifespan: Any = None
) -> ASGIApp:
    app = Starlette(
        routes=[
            *create_agent_card_routes(agent_card),
            *create_jsonrpc_routes(handler, RPC_PATH, context_builder=FromDoor()),
        ],
        lifespan=lifespan,
    )
    return Door(app, verifier)


class Bearer(httpx2.Auth):
    def __init__(self, token: str) -> None:
        self._token = token

    def auth_flow(self, request: httpx2.Request) -> Generator[httpx2.Request, httpx2.Response]:
        request.headers["Authorization"] = f"Bearer {self._token}"
        yield request


class ToolRefused(Exception):
    """The tool or the ERP behind it said no. The message is safe to show."""


class Unreachable(Exception):
    """A service did not answer. The run can go on later."""


class Tools:
    """The MCP tools, called in the name of one person."""

    def __init__(self, client: Client) -> None:
        self._client = client

    async def _call(self, tool: str, arguments: dict[str, Any], shape: type[Model]) -> Model | None:
        try:
            result = await self._client.call_tool(tool, arguments)
        except Exception as error:
            raise Unreachable(f"tool {tool}: {type(error).__name__}") from error
        if result.is_error:
            text = " ".join(getattr(part, "text", "") for part in result.content)
            if NOT_FOUND in text:
                return None
            raise ToolRefused(text.partition(": ")[2] or text)
        return shape.model_validate(result.structured_content)

    async def order(self, order_id: str) -> Facts | None:
        return await self._call("get_order", {"order_id": order_id}, Facts)

    async def find(self, words: list[str]) -> list[Match]:
        found = await self._call("find_orders", {"words": words}, Matches)
        return found.matches if found else []

    async def act(self, kind: ActionKind, order_id: str, version: int, step: int | None, key: str) -> Done | None:
        arguments = {"kind": kind, "order_id": order_id, "version": version, "step": step, "key": key}
        return await self._call("act_on_order", arguments, Done)


class ToolDoor:
    """Opens the tools with a token swapped for this one call."""

    def __init__(self, exchanger: Exchanger, url: str) -> None:
        self._exchanger = exchanger
        self._url = url

    @asynccontextmanager
    async def open(self, token: str, *scopes: str) -> AsyncIterator[Tools]:
        try:
            swapped = await self._exchanger.swap(token, TOOLS, scopes)
        except httpx.HTTPError as error:
            raise Unreachable("sign-in") from error
        entered = False
        try:
            async with Client(self._url, auth=Bearer(swapped), read_timeout_seconds=20) as client:
                entered = True
                yield Tools(client)
        except (Unreachable, ToolRefused, NotAllowed):
            raise
        except BaseExceptionGroup as group:
            known = _first(group, (Unreachable, ToolRefused, NotAllowed))
            if known is not None:
                raise known from group
            raise Unreachable("tools") from group
        except Exception as error:
            if entered:
                raise
            raise Unreachable("tools") from error


def _first(group: BaseExceptionGroup[Any], kinds: tuple[type[Exception], ...]) -> Exception | None:
    for error in group.exceptions:
        if isinstance(error, kinds):
            return error
        if isinstance(error, BaseExceptionGroup):
            inner = _first(error, kinds)
            if inner is not None:
                return inner
    return None
