"""A small client for people and for the tests: sign in, ask, say yes or no. Everything goes over A2A."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx
from a2a.client.client import Client, ClientConfig
from a2a.client.client_factory import create_client
from a2a.helpers.proto_helpers import get_data_parts, get_text_parts, new_data_part, new_message, new_text_part
from a2a.types import CancelTaskRequest, GetTaskRequest, ListTasksRequest, Role, SendMessageRequest, Task, TaskState

STATES = {
    TaskState.TASK_STATE_COMPLETED: "completed",
    TaskState.TASK_STATE_INPUT_REQUIRED: "input-required",
    TaskState.TASK_STATE_AUTH_REQUIRED: "auth-required",
    TaskState.TASK_STATE_REJECTED: "rejected",
    TaskState.TASK_STATE_FAILED: "failed",
    TaskState.TASK_STATE_CANCELED: "canceled",
    TaskState.TASK_STATE_WORKING: "working",
    TaskState.TASK_STATE_SUBMITTED: "submitted",
}


@dataclass
class Reply:
    task: str = ""
    context: str = ""
    state: str = "submitted"
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)

    @property
    def digest(self) -> str:
        return str(self.data.get("proposal", {}).get("digest", ""))


class Conversation:
    """One signed-in person talking to the coordinator."""

    def __init__(self, person: str, http: httpx.AsyncClient, client: Client) -> None:
        self.person = person
        self._http = http
        self._client = client

    @classmethod
    async def open(cls, person: str, signin_url: str, coordinator_url: str) -> Conversation:
        http = httpx.AsyncClient(timeout=60)
        answer = await http.post(f"{signin_url}/sign-in", json={"person": person})
        answer.raise_for_status()
        http.headers["Authorization"] = f"Bearer {answer.json()['token']}"
        client = await create_client(coordinator_url, ClientConfig(streaming=True, httpx_client=http))
        return cls(person, http, client)

    async def close(self) -> None:
        await self._http.aclose()

    async def say(self, text: str, to: Reply | None = None, data: dict[str, Any] | None = None) -> Reply:
        parts = [new_text_part(text)]
        if data is not None:
            parts.append(new_data_part(data, "application/json"))
        message = new_message(
            parts,
            role=Role.ROLE_USER,
            task_id=to.task if to else None,
            context_id=to.context if to else None,
        )
        reply = Reply(task=to.task if to else "", context=to.context if to else "")
        async for event in self._client.send_message(SendMessageRequest(message=message)):
            if event.HasField("task"):
                reply.task, reply.context = event.task.id, event.task.context_id
            elif event.HasField("status_update"):
                status = event.status_update.status
                reply.state = STATES[status.state]
                texts = get_text_parts(status.message.parts)
                if reply.state == "working":
                    reply.steps += texts
                elif texts:
                    reply.text = "\n".join(texts)
                    found = get_data_parts(status.message.parts)
                    reply.data = found[0] if found else {}
            elif event.HasField("artifact_update"):
                reply.text = "\n".join(get_text_parts(event.artifact_update.artifact.parts))
        return reply

    async def confirm(self, to: Reply, digest: str | None = None) -> Reply:
        return await self.say("Yes", to, {"decision": "confirm", "proposal": digest or to.digest})

    async def decline(self, to: Reply) -> Reply:
        return await self.say("No", to, {"decision": "decline", "proposal": to.digest})

    async def look(self, task: str) -> Task:
        return await self._client.get_task(GetTaskRequest(id=task))

    async def tasks(self) -> list[Task]:
        return list((await self._client.list_tasks(ListTasksRequest())).tasks)

    async def cancel(self, task: str) -> Task:
        return await self._client.cancel_task(CancelTaskRequest(id=task))
