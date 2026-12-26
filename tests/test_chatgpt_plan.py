"""Sign in with ChatGPT, against a stand-in for OpenAI's services on this machine. The real service was not called."""

import asyncio
import base64
import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from langchain_core.messages import HumanMessage, SystemMessage

from purchasing import chatgpt_plan as plan
from purchasing.language import READ_QUESTION, ModelReader, ModelUnavailable, make_reader
from purchasing.settings import Settings

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
READING = '{"topic": "purchase_order", "order_ids": ["4500001201"], "supplier": null, "item": null}'


class OpenAI:
    """What the sign-in and the plan route need of OpenAI, with switches to make it misbehave."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, dict]] = []  # every request: path, and its fields or body
        self.authorizations: dict[str, dict] = {}  # code -> the query of its authorize request
        self.access, self.refresh, self.number = "", "", 0
        self.claims: dict = {}  # changes to the ID token
        self.sign_with, self.algorithm = KEY, "RS256"
        self.refresh_error = ""
        self.fail_code, self.cut_off, self.status = "", False, 200
        here = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self, status: int, body: dict) -> None:
                content = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/.well-known/openid-configuration":
                    self.answer(200, here.discovery())
                elif self.path == "/jwks":
                    public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(KEY.public_key()))
                    self.answer(200, {"keys": [{**public, "kid": "k1", "use": "sig", "alg": "RS256"}]})
                elif self.path == "/v1/models":
                    here.seen.append(("/v1/models", {}))
                    if self.headers.get("Authorization") != f"Bearer {here.access}":
                        self.answer(401, {"error": {"code": "invalid_api_key"}})
                    else:
                        hidden = {"slug": "gpt-9-lab", "visibility": "hide"}
                        self.answer(200, {"models": [{"slug": "gpt-9-max"}, {"slug": "gpt-9-sol"}, hidden]})
                else:
                    self.answer(404, {})

            def do_POST(self) -> None:  # noqa: N802
                raw = self.rfile.read(int(self.headers["Content-Length"])).decode()
                if self.path == "/v1/responses":
                    body = json.loads(raw)
                    here.seen.append((self.path, body))
                    if self.headers.get("Authorization") != f"Bearer {here.access}":
                        self.answer(401, {"error": {"code": "invalid_api_key"}})
                    elif here.status != 200:
                        self.answer(here.status, {"error": {"code": here.fail_code}})
                    else:
                        self.stream(body)
                    return
                fields = {name: values[0] for name, values in urllib.parse.parse_qs(raw).items()}
                here.seen.append((self.path, fields))
                if self.path == "/revoke":
                    self.answer(200, {})
                elif fields["grant_type"] == "authorization_code":
                    asked = here.authorizations.get(fields["code"])
                    proof = hashlib.sha256(fields.get("code_verifier", "").encode()).digest()
                    challenge = base64.urlsafe_b64encode(proof).rstrip(b"=").decode()
                    if (
                        not asked
                        or asked["code_challenge"] != challenge
                        or asked["redirect_uri"] != fields["redirect_uri"]
                    ):
                        self.answer(400, {"error": "invalid_grant"})
                    else:
                        self.answer(200, here.tokens(fields["client_id"], asked["nonce"]))
                elif here.refresh_error or fields["refresh_token"] != here.refresh:
                    self.answer(400, {"error": here.refresh_error or "refresh_token_reused"})
                else:
                    time.sleep(0.05)  # long enough for a second renewal to start, were there no lock
                    self.answer(200, here.tokens(fields["client_id"], ""))

            def stream(self, body: dict) -> None:
                text = READING
                usage = {"input_tokens": 321, "output_tokens": 45}
                events = [{"type": "response.output_text.delta", "delta": piece} for piece in (text[:20], text[20:])]
                if here.fail_code:
                    events.append({"type": "response.failed", "response": {"error": {"code": here.fail_code}}})
                elif not here.cut_off:
                    events.append({"type": "response.completed", "response": {"usage": usage}})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in events:
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

            def log_message(self, *_: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.endpoints = plan.Endpoints(
            issuer=self.url,
            authorize=f"{self.url}/authorize",
            token=f"{self.url}/token",
            discovery=f"{self.url}/.well-known/openid-configuration",
            api=f"{self.url}/v1",
        )
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def discovery(self) -> dict:
        return {
            "issuer": self.url,
            "jwks_uri": f"{self.url}/jwks",
            "revocation_endpoint": f"{self.url}/revoke",
            "id_token_signing_alg_values_supported": ["RS256"],
        }

    def tokens(self, client_id: str, nonce: str) -> dict:
        self.number += 1
        self.access, self.refresh = f"access-secret-{self.number}", f"refresh-secret-{self.number}"
        now = int(time.time())
        claims = {"iss": self.url, "aud": client_id, "sub": "user-1", "email": "sam@plan.example", "nonce": nonce}
        claims |= {"iat": now, "exp": now + 600} | self.claims
        if self.algorithm == "none":
            head = base64.urlsafe_b64encode(b'{"alg":"none","kid":"k1"}').rstrip(b"=").decode()
            id_token = f"{head}.{base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b'=').decode()}."
        else:
            id_token = jwt.encode(claims, self.sign_with, algorithm="RS256", headers={"kid": "k1"})
        scope = f"openid profile email offline_access resource.invoke {plan.PLAN_SCOPE}"
        return {
            "access_token": self.access,
            "refresh_token": self.refresh,
            "id_token": id_token,
            "expires_in": 3600,
            "scope": scope,
        }

    def browser(self, change: dict | None = None, issue: str | None = "client-issued-1"):
        """What the person's browser does: OpenAI sends it back to the app's listener with a code."""

        def open_it(url: str) -> None:
            query = {
                name: values[0] for name, values in urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).items()
            }
            self.seen.append(("/authorize", query))
            self.authorizations["code-1"] = query
            back = (
                {"code": "code-1", "state": query["state"]} | ({"client_id": issue} if issue else {}) | (change or {})
            )
            back = {name: value for name, value in back.items() if value is not None}
            target = f"{query['redirect_uri']}?{urllib.parse.urlencode(back)}"
            threading.Thread(target=lambda: urllib.request.urlopen(target, timeout=10).read(), daemon=True).start()

        return open_it

    def paths(self, path: str) -> list[dict]:
        return [content for seen, content in self.seen if seen == path]


PORTS = plan.CALLBACK_PORTS


@pytest.fixture(autouse=True)
def any_port(monkeypatch):
    """The six ports the service knows are too few for tests side by side; the stand-in takes any."""
    monkeypatch.setattr(plan, "CALLBACK_PORTS", range(0, 1))


@pytest.fixture
def openai():
    service = OpenAI()
    yield service
    service.server.shutdown()
    service.server.server_close()


@pytest.fixture
def store(tmp_path):
    return plan.Store(tmp_path / "credentials")


def sign_in(openai: OpenAI, store: plan.Store, **more) -> dict:
    said: list[str] = []
    options = {"open_browser": openai.browser(), "agree": lambda _: True, "timeout_s": 10, "say": said.append} | more
    return plan.login(store, openai.endpoints, **options)


def model(openai: OpenAI, store: plan.Store) -> plan.PlanChat:
    return plan.make("", store, openai.endpoints)


QUESTION = [SystemMessage("Read the question."), HumanMessage('{"question": "Why is 4500001201 stuck?"}')]


def test_the_first_sign_in_registers_this_app_and_keeps_the_result_for_the_owner_only(openai, store):
    result = sign_in(openai, store)
    assert result == {"email": "sam@plan.example", "plan_usage": True, "registered": True}
    [asked] = openai.paths("/authorize")
    assert asked["client_id"] == "dynamic_agent_client"
    assert asked["agent_name_hint"] == "Purchasing Agents"  # its own name, nobody else's registration
    assert asked["redirect_uri"].startswith("http://127.0.0.1:")  # the address, not the name localhost
    assert (asked["code_challenge_method"], asked["resource"]) == ("S256", "https://api.openai.com/v1")
    assert plan.PLAN_SCOPE in asked["scope"].split()
    assert asked["ext_agent_host_id"].startswith("urn:uuid:")
    [exchange] = openai.paths("/token")
    assert exchange["client_id"] == "client-issued-1"  # the issued one, not the registration entry

    record = store.load()
    assert record["account"]["client_id"] == "client-issued-1"
    assert record["consent"]["background"] is True
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.folder.stat().st_mode) == 0o700
    assert plan.signed_in(store)


def test_a_later_sign_in_uses_the_registration_again(openai, store):
    sign_in(openai, store)
    host = store.load()["host_id"]
    again = sign_in(openai, store, open_browser=openai.browser(issue=None))
    assert again["registered"] is False
    second = openai.paths("/authorize")[1]
    assert second["client_id"] == "client-issued-1"
    assert "agent_name_hint" not in second
    assert second["ext_agent_host_id"] == host

    with pytest.raises(plan.PlanError, match="another registration"):
        sign_in(openai, store, open_browser=openai.browser(issue="somebody-elses-client"))


def test_without_consent_nothing_is_opened_and_nothing_is_saved(openai, store):
    shown = []

    def no(text: str) -> bool:
        shown.append(text)
        return False

    with pytest.raises(plan.PlanError, match="Not agreed"):
        sign_in(openai, store, agree=no)
    assert "works through up to 130 questions on its own" in shown[0]
    assert "count against your ChatGPT plan" in shown[0]
    assert openai.seen == []
    assert not store.path.exists()


def test_a_sign_in_without_the_consent_on_file_is_not_used(openai, store):
    sign_in(openai, store)
    record = store.load()
    del record["consent"]
    store.save(record)
    assert not plan.signed_in(store)
    with pytest.raises(plan.NotSignedIn, match="consent"):
        plan.access_token(store, openai.endpoints)
    with pytest.raises(SystemExit, match="chatgpt login"):
        model(openai, store)


@pytest.mark.parametrize(
    ("change", "issue", "said"),
    [
        ({"state": "not-the-one"}, "client-issued-1", "does not belong to this attempt"),
        ({"error": "access_denied", "code": None}, "client-issued-1", "declined"),
        ({"error": "server_error<script>", "code": None}, "client-issued-1", "failed in the browser"),
        ({}, None, "no client was issued"),
        ({}, "dynamic_agent_client", "no client was issued"),
    ],
)
def test_an_answer_from_the_browser_that_does_not_fit_saves_nothing(openai, store, change, issue, said):
    with pytest.raises(plan.PlanError, match=said) as refused:
        sign_in(openai, store, open_browser=openai.browser(change, issue))
    assert "<script>" not in str(refused.value)
    assert "tokens" not in store.load()
    assert "account" not in store.load()


@pytest.mark.parametrize(
    "forgery",
    ["another nonce", "another key", "no signature", "another audience", "another issuer", "expired", "no subject"],
)
def test_an_identity_that_cannot_be_verified_is_not_accepted(openai, store, forgery):
    now = int(time.time())
    if forgery == "another key":
        openai.sign_with = OTHER_KEY
    elif forgery == "no signature":
        openai.algorithm = "none"
    else:
        openai.claims = {
            "another nonce": {"nonce": "of-an-earlier-attempt"},
            "another audience": {"aud": "somebody-elses-client"},
            "another issuer": {"iss": "https://auth.example"},
            "expired": {"iat": now - 7200, "exp": now - 3600},
            "no subject": {"sub": None},
        }[forgery]
    with pytest.raises(plan.PlanError, match="could not be verified|does not belong") as refused:
        sign_in(openai, store)
    assert "secret" not in str(refused.value)
    assert "tokens" not in store.load()


def test_the_token_is_renewed_once_however_many_ask(openai, store):
    sign_in(openai, store)
    record = store.load()
    record["tokens"]["expires_at"] = time.time() + 10  # inside the margin
    store.save(record)
    got: list[str] = []
    threads = [
        threading.Thread(target=lambda: got.append(plan.access_token(store, openai.endpoints))) for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    renewals = [fields for fields in openai.paths("/token") if fields["grant_type"] == "refresh_token"]
    assert len(renewals) == 1
    assert renewals[0]["refresh_token"] == "refresh-secret-1"
    assert set(got) == {"access-secret-2"}
    assert store.load()["tokens"]["refresh_token"] == "refresh-secret-2"  # the new one, saved


def test_a_refresh_token_that_is_used_up_ends_the_sign_in_and_keeps_the_registration(openai, store):
    sign_in(openai, store)
    record = store.load()
    record["tokens"]["expires_at"] = 0
    store.save(record)
    openai.refresh_error = "refresh_token_reused"
    with pytest.raises(plan.NotSignedIn, match="no longer valid") as ended:
        plan.access_token(store, openai.endpoints)
    assert ended.value.status_code == 401  # not tried again
    assert "tokens" not in store.load()
    assert store.load()["account"]["client_id"] == "client-issued-1"

    openai.refresh_error = ""
    sign_in(openai, store, open_browser=openai.browser(issue=None))
    assert plan.signed_in(store)


def test_the_model_is_a_middle_tier_and_is_remembered(openai, store):
    sign_in(openai, store)
    assert model(openai, store).model_name == "gpt-9-sol"  # not the flagship listed first, and not a hidden one
    assert store.load()["model"] == "gpt-9-sol"
    assert model(openai, store).model_name == "gpt-9-sol"
    assert len(openai.paths("/v1/models")) == 1
    assert plan.make("gpt-9-max", store, openai.endpoints).model_name == "gpt-9-max"
    assert plan.default_model(["a-max", "b-terra", "c-sol"]) == "c-sol"
    assert plan.default_model(["only-one"]) == "only-one"


def test_a_question_read_on_the_plan(openai, store):
    sign_in(openai, store)
    chat = model(openai, store)
    reading, usage = asyncio.run(ModelReader(chat, chat.model_name).read("Why is 4500001201 stuck?"))
    assert reading.order_ids == ["4500001201"]
    assert (usage.input_tokens, usage.output_tokens, usage.calls) == (321, 45, 1)
    [sent] = openai.paths("/v1/responses")
    assert set(sent) == {"model", "instructions", "input", "store", "stream"}  # no sampling settings, no cap
    assert (sent["model"], sent["store"], sent["stream"]) == ("gpt-9-sol", False, True)
    assert sent["instructions"] == READ_QUESTION  # not as a system message, which this route refuses
    assert [item["role"] for item in sent["input"]] == ["user"]

    openai.status, openai.fail_code = 429, "subscription_sharing_usage_limit_exceeded"
    with pytest.raises(ModelUnavailable) as stopped:  # the run waits; it does not end, and it does not guess
        asyncio.run(ModelReader(chat, chat.model_name).read("Why is 4500001201 stuck?"))
    assert "usage limit" in str(stopped.value.__cause__)


def test_a_token_that_is_refused_is_renewed_once(openai, store):
    sign_in(openai, store)
    chat = model(openai, store)
    openai.access = "taken-back-by-openai"
    openai.seen.clear()

    answer = asyncio.run(chat.ainvoke(QUESTION))
    assert answer.text == READING
    assert [path for path, _ in openai.seen] == ["/v1/responses", "/token", "/v1/responses"]

    openai.seen.clear()
    openai.status, openai.fail_code = 401, "invalid_api_key"
    with pytest.raises(plan.PlanError):
        asyncio.run(chat.ainvoke(QUESTION))
    assert [path for path, _ in openai.seen] == ["/v1/responses", "/token", "/v1/responses"]  # once, then it stops


@pytest.mark.parametrize(
    ("status", "code", "worth_another_try"),
    [
        (200, "subscription_sharing_usage_limit_exceeded", False),
        (429, "subscription_sharing_usage_limit_exceeded", False),
        (403, "subscription_sharing_user_not_eligible", False),
        (400, "subscription_sharing_unsupported_capability", False),
        (200, "subscription_sharing_usage_unavailable", True),
        (503, "", True),
        (429, "rate_limit_exceeded", True),
    ],
)
def test_what_is_tried_again_and_what_is_not(openai, store, status, code, worth_another_try):
    sign_in(openai, store)
    chat = model(openai, store)
    openai.seen.clear()
    openai.status, openai.fail_code = status, code
    with pytest.raises(plan.PlanError) as failed:
        asyncio.run(chat.ainvoke(QUESTION))
    assert len(openai.paths("/v1/responses")) == 1  # nothing is sent twice from here
    assert (failed.value.status_code >= 500 or failed.value.status_code == 429) is worth_another_try
    assert "secret" not in str(failed.value) + str(failed.value.__cause__)


def test_a_reply_that_is_cut_off_is_no_reply(openai, store):
    sign_in(openai, store)
    chat = model(openai, store)
    openai.cut_off = True
    with pytest.raises(plan.PlanError, match="cut off"):
        asyncio.run(chat.ainvoke(QUESTION))


def test_signing_out_revokes_and_forgets(openai, store):
    sign_in(openai, store)
    assert plan.logout(store, openai.endpoints) is True
    [revoked] = openai.paths("/revoke")
    assert (revoked["token"], revoked["client_id"]) == ("refresh-secret-1", "client-issued-1")
    record = store.load()
    assert "tokens" not in record
    assert "consent" not in record
    assert record["account"]["client_id"] == "client-issued-1"
    assert not plan.signed_in(store)
    with pytest.raises(plan.NotSignedIn):
        plan.access_token(store, openai.endpoints)


def test_the_setting_needs_no_key_and_says_what_is_missing(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "chatgpt")
    monkeypatch.setenv("PURCHASING_CHATGPT_HOME", str(tmp_path / "nobody"))
    settings = Settings.load(tmp_path / "no.env")
    assert (settings.provider, settings.api_key) == ("chatgpt", "")
    with pytest.raises(SystemExit, match="python -m purchasing chatgpt login"):
        make_reader(settings.provider, settings.model, settings.api_key)
    assert not (tmp_path / "nobody").exists()  # looking is not writing


@pytest.mark.parametrize("command", ["serve", "chatgpt status"])
def test_from_the_command_line(tmp_path, command):
    env = {**os.environ, "LLM_PROVIDER": "chatgpt", "PURCHASING_CHATGPT_HOME": str(tmp_path / "nobody")}
    env = {name: value for name, value in env.items() if not name.endswith("_API_KEY")}
    done = subprocess.run(
        [sys.executable, "-m", "purchasing", *command.split()], env=env, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 1
    if command == "serve":  # the service for a team does not start on one person's plan
        assert "do not start on one" in done.stderr
    else:
        assert done.stdout.strip() == "Not signed in."


def test_the_default_place_is_outside_any_repository(monkeypatch):
    monkeypatch.delenv("PURCHASING_CHATGPT_HOME", raising=False)
    assert plan.Store().path == plan.Path.home() / ".config" / "purchasing-agents" / "chatgpt.json"


def test_the_browser_comes_back_to_a_port_the_service_knows():
    assert list(PORTS) == [1455, 1456, 1457, 1458, 1459, 1460]
