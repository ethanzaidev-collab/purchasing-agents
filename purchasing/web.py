"""The two plain HTTP services (sign-in and the ERP stand-in) and what every service needs to call the next one."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from purchasing.erp import Erp, NotFound, Refused
from purchasing.identity import ACT, ERP, READ, Caller, NotAllowed, TokenService, Verifier
from purchasing.orders import ActionKind, Done, Facts, Match, OrderId


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SignIn(Body):
    person: str


class Exchange(Body):
    client: str
    secret: str
    token: str
    audience: str
    scopes: list[str]


class Act(Body):
    kind: ActionKind
    version: int
    step: int | None = None
    key: Annotated[str, Field(min_length=8, max_length=200)]


def signin_app(service: TokenService) -> FastAPI:
    app = FastAPI(title="Sign-in", docs_url=None, redoc_url=None)

    @app.post("/sign-in")
    async def sign_in(body: SignIn) -> dict[str, str]:
        try:
            return {"token": service.sign_in(body.person)}
        except NotAllowed as error:
            raise HTTPException(403, str(error)) from error

    @app.post("/exchange")
    async def exchange(body: Exchange) -> dict[str, str]:
        try:
            return {"token": service.exchange(body.client, body.secret, body.token, body.audience, body.scopes)}
        except NotAllowed as error:
            raise HTTPException(403, str(error)) from error

    return app


def bearer(request: Request) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def needs(verifier: Verifier, scope: str) -> Callable[[Request], Caller]:
    def check(request: Request) -> Caller:
        try:
            return verifier.verify(bearer(request), scope)
        except NotAllowed as error:
            raise HTTPException(401, str(error)) from error

    return check


def erp_app(erp: Erp, verifier: Verifier) -> FastAPI:
    assert verifier.audience == ERP
    app = FastAPI(title="ERP stand-in", docs_url=None, redoc_url=None)
    reader = Depends(needs(verifier, READ))
    actor = Depends(needs(verifier, ACT))

    @app.get("/orders")
    def search(word: Annotated[list[str], Query(max_length=10)], caller: Caller = reader) -> list[Match]:
        return erp.search(caller.person, word)

    @app.get("/orders/{order_id}")
    def facts(order_id: OrderId, caller: Caller = reader) -> Facts:
        try:
            return erp.facts(caller.person, order_id)
        except NotFound as error:
            raise HTTPException(404, "No such order.") from error

    @app.post("/orders/{order_id}/actions")
    def act(order_id: OrderId, body: Act, caller: Caller = actor) -> Done:
        try:
            return erp.act(caller.person, caller.through, body.kind, order_id, body.version, body.step, body.key)
        except NotFound as error:
            raise HTTPException(404, "No such order.") from error
        except Refused as error:
            raise HTTPException(409, str(error)) from error

    return app


class Exchanger:
    """Swaps the token a service was given for one that the next service accepts."""

    def __init__(self, http: httpx.AsyncClient, signin_url: str, client: str, secret: str) -> None:
        self._http = http
        self._url = signin_url
        self._client = client
        self._secret = secret

    async def swap(self, token: str, audience: str, scopes: Iterable[str]) -> str:
        answer = await self._http.post(
            f"{self._url}/exchange",
            json={
                "client": self._client,
                "secret": self._secret,
                "token": token,
                "audience": audience,
                "scopes": sorted(scopes),
            },
        )
        if answer.status_code == 403:
            raise NotAllowed(answer.json()["detail"])
        answer.raise_for_status()
        return str(answer.json()["token"])
