"""Tokens: every pair of services with every set of rights, and every way to bring a bad one."""

from __future__ import annotations

import itertools

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from purchasing.identity import (
    ACT,
    COORDINATOR,
    ERP,
    HOP_SECONDS,
    INVESTIGATOR,
    READ,
    TOOLS,
    NotAllowed,
    TokenService,
    Verifier,
)

SERVICES = (COORDINATOR, INVESTIGATOR, TOOLS, ERP)
SECRETS = {COORDINATOR: "secret-c", INVESTIGATOR: "secret-i", TOOLS: "secret-t"}
# Written out by hand on purpose: this is what the table in the code has to amount to.
ALLOWED = {
    (COORDINATOR, INVESTIGATOR, (READ,)),
    (COORDINATOR, TOOLS, (READ,)),
    (COORDINATOR, TOOLS, (ACT,)),
    (COORDINATOR, TOOLS, (READ, ACT)),
    (INVESTIGATOR, TOOLS, (READ,)),
    (TOOLS, ERP, (READ,)),
    (TOOLS, ERP, (ACT,)),
    (TOOLS, ERP, (READ, ACT)),
}


@pytest.fixture
def service() -> TokenService:
    return TokenService(Ed25519PrivateKey.generate(), SECRETS)


def token_for(service: TokenService, holder: str, scopes: set[str]) -> str:
    return service._issue("mira", holder, scopes, (), 60)


@pytest.mark.parametrize("client", SERVICES)
@pytest.mark.parametrize("audience", SERVICES)
@pytest.mark.parametrize("scopes", [(), (READ,), (ACT,), (READ, ACT)])
def test_only_the_listed_swaps_work(service: TokenService, client: str, audience: str, scopes: tuple[str, ...]) -> None:
    held = token_for(service, client, {READ, ACT})
    if (client, audience, scopes) in ALLOWED:
        caller = Verifier(service.public_key, audience).verify(
            service.exchange(client, SECRETS[client], held, audience, scopes)
        )
        assert caller.person.id == "mira"
        assert caller.scopes == set(scopes)
        assert caller.through == (client,)
    else:
        with pytest.raises(NotAllowed):
            service.exchange(client, SECRETS.get(client, ""), held, audience, scopes)


def test_a_swap_never_adds_rights(service: TokenService) -> None:
    held = token_for(service, COORDINATOR, {READ})
    with pytest.raises(NotAllowed, match="cannot add"):
        service.exchange(COORDINATOR, SECRETS[COORDINATOR], held, TOOLS, [READ, ACT])


def test_a_token_is_good_for_one_service_only(service: TokenService) -> None:
    for made_for, shown_to in itertools.product(SERVICES, SERVICES):
        token = token_for(service, made_for, {READ})
        verifier = Verifier(service.public_key, shown_to)
        if made_for == shown_to:
            assert verifier.verify(token).person.id == "mira"
        else:
            with pytest.raises(NotAllowed):
                verifier.verify(token)


def test_a_service_needs_its_own_secret_and_its_own_token(service: TokenService) -> None:
    held = token_for(service, COORDINATOR, {READ})
    for client, secret in [
        (COORDINATOR, ""),
        (COORDINATOR, SECRETS[TOOLS]),
        ("nobody", SECRETS[COORDINATOR]),
        (INVESTIGATOR, SECRETS[INVESTIGATOR]),  # good secret, somebody else's token
    ]:
        with pytest.raises(NotAllowed):
            service.exchange(client, secret, held, TOOLS, [READ])


def test_old_tokens_are_refused() -> None:
    long_ago = TokenService(Ed25519PrivateKey.generate(), SECRETS, clock=lambda: 1_000_000)
    with pytest.raises(NotAllowed):
        Verifier(long_ago.public_key, COORDINATOR).verify(long_ago.sign_in("mira"))


def test_a_swapped_token_lives_for_a_minute(service: TokenService) -> None:
    token = service.exchange(COORDINATOR, SECRETS[COORDINATOR], service.sign_in("mira"), TOOLS, [READ])
    claims = jwt.decode(token, options={"verify_signature": False})
    assert claims["exp"] - claims["iat"] == HOP_SECONDS == 60


def test_forged_tokens_are_refused(service: TokenService) -> None:
    claims = jwt.decode(service.sign_in("ines"), options={"verify_signature": False})
    public = service.public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    forged = [
        jwt.encode(claims, None, algorithm="none"),
        jwt.encode(claims, public, algorithm="HS256"),  # the public key used as if it were a shared secret
        jwt.encode(claims, Ed25519PrivateKey.generate(), algorithm="EdDSA"),
        "",
        "not.a.token",
    ]
    verifier = Verifier(service.public_key, COORDINATOR)
    for token in forged:
        with pytest.raises(NotAllowed):
            verifier.verify(token)


def test_nobody_unknown_can_sign_in(service: TokenService) -> None:
    with pytest.raises(NotAllowed):
        service.sign_in("root")
