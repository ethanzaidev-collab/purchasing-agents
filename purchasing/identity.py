"""Who is asking, and how that travels from one agent to the next.

Nobody hands their own token on. Each service swaps the token it was given for a new one that is good for the next
service only, lives for a minute and still names the person. The swap can take rights away, never add any. That is the
idea of OAuth token exchange (RFC 8693), reduced to what this demo needs.
"""

from __future__ import annotations

import hmac
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

READ = "orders:read"
ACT = "orders:act"

COORDINATOR = "coordinator"
INVESTIGATOR = "investigator"
TOOLS = "tools"
ERP = "erp"

SESSION_SECONDS = 900
HOP_SECONDS = 60

# Which service may get a token for which, and with what rights at most. The investigator is absent from every line
# that can change something, so no bug and no text it reads can make it act.
MAY_CALL: dict[tuple[str, str], frozenset[str]] = {
    (COORDINATOR, INVESTIGATOR): frozenset({READ}),
    (COORDINATOR, TOOLS): frozenset({READ, ACT}),
    (INVESTIGATOR, TOOLS): frozenset({READ}),
    (TOOLS, ERP): frozenset({READ, ACT}),
}


class NotAllowed(Exception):
    """The token or the request for one is not good. The message is safe to show."""


@dataclass(frozen=True)
class Person:
    id: str
    name: str
    role: str  # requester, buyer or approver
    cost_centers: frozenset[str] = frozenset()
    release_limit_cents: int = 0


PEOPLE: dict[str, Person] = {
    person.id: person
    for person in (
        Person("mira", "Mira Example", "requester", frozenset({"CC-210"})),
        Person("jonas", "Jonas Example", "requester", frozenset({"CC-330"})),
        Person("tomas", "Tomas Example", "buyer"),
        Person("ines", "Ines Example", "approver", frozenset({"CC-210"}), 10_000_00),
        Person("karl", "Karl Example", "approver", frozenset({"CC-210", "CC-330"}), 100_000_00),
    )
}


@dataclass(frozen=True)
class Caller:
    """A person, as a service sees them, and the services the request came through."""

    person: Person
    scopes: frozenset[str]
    through: tuple[str, ...] = ()
    token: str = field(default="", repr=False)


class Verifier:
    """What every service has: the public key and its own name."""

    def __init__(self, public_key: Ed25519PublicKey, audience: str) -> None:
        self._key = public_key
        self.audience = audience

    def verify(self, token: str, scope: str | None = None) -> Caller:
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                self._key,
                algorithms=["EdDSA"],
                audience=self.audience,
                options={"require": ["exp", "aud", "sub", "jti"]},
            )
        except jwt.PyJWTError as error:
            raise NotAllowed("The sign-in is missing, expired or not meant for this service.") from error
        person = PEOPLE.get(claims["sub"])
        if person is None:
            raise NotAllowed("Unknown person.")
        scopes = frozenset(str(claims.get("scope", "")).split())
        if scope is not None and scope not in scopes:
            raise NotAllowed(f"This sign-in does not carry the right {scope}.")
        return Caller(person, scopes, tuple(claims.get("through", ())), token)


class TokenService:
    """Signs people in and swaps tokens. The only part that holds the private key."""

    def __init__(
        self,
        private_key: Ed25519PrivateKey,
        client_secrets: dict[str, str],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._key = private_key
        self._secrets = client_secrets
        self._clock = clock
        self.public_key = private_key.public_key()

    def sign_in(self, person_id: str) -> str:
        """The demo has no passwords. A company would put its own sign-in here."""
        if person_id not in PEOPLE:
            raise NotAllowed("Unknown person.")
        return self._issue(person_id, COORDINATOR, {READ, ACT}, (), SESSION_SECONDS)

    def exchange(self, client: str, secret: str, token: str, audience: str, scopes: Iterable[str]) -> str:
        known = self._secrets.get(client)
        if known is None or not hmac.compare_digest(known.encode(), secret.encode()):
            raise NotAllowed("Unknown service.")
        caller = Verifier(self.public_key, client).verify(token)
        asked = frozenset(scopes)
        most = MAY_CALL.get((client, audience), frozenset())
        if not asked or not asked <= most:
            raise NotAllowed(f"{client} may not get these rights for {audience}.")
        if not asked <= caller.scopes:
            raise NotAllowed("A swap cannot add rights.")
        return self._issue(caller.person.id, audience, asked, (*caller.through, client), HOP_SECONDS)

    def _issue(
        self, person_id: str, audience: str, scopes: Iterable[str], through: tuple[str, ...], seconds: int
    ) -> str:
        now = int(self._clock())
        claims = {
            "sub": person_id,
            "aud": audience,
            "scope": " ".join(sorted(scopes)),
            "through": list(through),
            "iat": now,
            "exp": now + seconds,
            "jti": uuid.uuid4().hex,
        }
        return jwt.encode(claims, self._key, algorithm="EdDSA")
