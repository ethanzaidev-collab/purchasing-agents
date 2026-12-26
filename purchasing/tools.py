"""The ERP as MCP tools over Streamable HTTP. An adapter: it holds no rules of its own and passes the person on."""

from __future__ import annotations

from typing import Annotated, Any

import httpx
from mcp.server import MCPServer
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import AnyHttpUrl, BaseModel, Field

from purchasing.identity import ACT, ERP, READ, TOOLS, NotAllowed, Verifier
from purchasing.orders import ActionKind, Done, Facts, Match, OrderId
from purchasing.web import Exchanger

NOT_FOUND = "not_found"


class Matches(BaseModel):
    matches: list[Match]


class SignedIn:
    """Tells the MCP server who is calling."""

    def __init__(self, verifier: Verifier, resource: str) -> None:
        assert verifier.audience == TOOLS
        self._verifier = verifier
        self._resource = resource

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            caller = self._verifier.verify(token)
        except NotAllowed:
            return None
        return AccessToken(
            token=token, client_id=caller.person.id, scopes=sorted(caller.scopes), resource=self._resource
        )


def tool_server(verifier: Verifier, exchanger: Exchanger, http: httpx.AsyncClient, erp_url: str, url: str) -> MCPServer:
    server = MCPServer(
        "purchasing",
        instructions="Purchase orders, as the signed-in person may see them.",
        token_verifier=SignedIn(verifier, url),
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(url),
            resource_server_url=AnyHttpUrl(url),
            required_scopes=[READ],
            validate_token_resource=True,
        ),
        log_level="WARNING",
    )

    async def call(method: str, path: str, scope: str, **more: Any) -> httpx.Response:
        access = get_access_token()
        if access is None or scope not in access.scopes:
            raise ToolError(f"This sign-in does not carry the right {scope}.")
        scopes = {READ, ACT} if scope == ACT else {READ}
        try:
            token = await exchanger.swap(access.token, ERP, scopes)
        except NotAllowed as error:
            raise ToolError(str(error)) from error
        answer = await http.request(method, f"{erp_url}{path}", headers={"Authorization": f"Bearer {token}"}, **more)
        if answer.status_code == 404:
            raise ToolError(NOT_FOUND)
        if answer.status_code == 409:
            raise ToolError(answer.json()["detail"])
        answer.raise_for_status()
        return answer

    look = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=look)
    async def get_order(order_id: OrderId) -> Facts:
        """One purchase order with its release steps, receipts, invoices and supplier."""
        return Facts.model_validate((await call("GET", f"/orders/{order_id}", READ)).json())

    @server.tool(annotations=look)
    async def find_orders(words: Annotated[list[str], Field(min_length=1, max_length=10)]) -> Matches:
        """Purchase orders whose supplier or item text contains every one of these words. Ten at most."""
        answer = await call("GET", "/orders", READ, params={"word": words})
        return Matches(matches=[Match.model_validate(entry) for entry in answer.json()])

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
        )
    )
    async def act_on_order(
        order_id: OrderId,
        kind: ActionKind,
        version: Annotated[int, Field(description="The version of the order that the person saw.")],
        key: Annotated[str, Field(min_length=8, max_length=200, description="Same key, same action, done once.")],
        step: int | None = None,
    ) -> Done:
        """Send a reminder or give a release, in the name of the signed-in person. Ask them first."""
        body = {"kind": kind, "version": version, "step": step, "key": key}
        return Done.model_validate((await call("POST", f"/orders/{order_id}/actions", ACT, json=body)).json())

    return server
