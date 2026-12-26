"""python -m purchasing demo | serve [service ...] | ask <person> <question> | chatgpt login|status|models|logout"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys

from purchasing.client import Conversation
from purchasing.demo import play, show
from purchasing.service import NAMES, Build, running
from purchasing.settings import Settings


async def serve(settings: Settings, names: list[str]) -> int:
    async with running(Build(settings), names or NAMES):
        print(f"Running: {', '.join(names or NAMES)}. Model: {settings.model}. Stop with Ctrl-C.", flush=True)
        await asyncio.Event().wait()
    return 0


async def ask(settings: Settings, person: str, question: str) -> int:
    signin, agent = settings.url(settings.signin_port), settings.url(settings.coordinator_port)
    conversation = await Conversation.open(person, signin, agent)
    try:
        reply = await conversation.say(question)
        show(person, question, reply)
        while reply.state in ("input-required", "auth-required"):
            said = (await asyncio.to_thread(input, "> ")).strip()
            if reply.digest and said.lower() in ("y", "yes"):
                reply = await conversation.confirm(reply)
            elif reply.digest:
                reply = await conversation.decline(reply)
            else:
                reply = await conversation.say(said or "Go on", reply)
            show(person, said, reply)
    finally:
        await conversation.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m purchasing")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="play seven conversations, then stop")
    server = commands.add_parser("serve", help="run the services until Ctrl-C")
    server.add_argument("names", nargs="*", choices=[*NAMES, []], help="all of them if none is named")
    asker = commands.add_parser("ask", help="ask a question; 'serve' has to be running")
    asker.add_argument("person")
    asker.add_argument("question")
    commands.add_parser("chatgpt", help="try the agents on your own ChatGPT plan: login, status, models, logout")
    if sys.argv[1:2] == ["chatgpt"]:
        from purchasing import chatgpt_plan

        return chatgpt_plan.main(sys.argv[2:])
    options = parser.parse_args()
    settings = Settings.load()
    if options.command == "serve" and settings.provider == "chatgpt":
        raise SystemExit(
            "A ChatGPT plan serves the person who signed in. These services answer everybody who signs in here, so they "
            "do not start on one. Use an API key, or leave LLM_PROVIDER out."
        )
    with contextlib.suppress(KeyboardInterrupt):
        if options.command == "demo":
            return asyncio.run(play(settings))
        if options.command == "serve":
            return asyncio.run(serve(settings, list(options.names)))
        return asyncio.run(ask(settings, options.person, options.question))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
