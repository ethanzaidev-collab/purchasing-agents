"""Breaks one safety check at a time, in a copy, and makes sure that a test notices.

python tools/mutations.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULES = "tests/test_rules.py"
TALKS = "tests/test_conversations.py"
CRASHES = "tests/test_crashes.py"

# what is broken, file, old text, new text, the tests that have to turn red
MUTATIONS = [
    (
        "the key is new on every attempt",
        "purchasing/graph.py",
        'f"{turn.key}:{proposal.digest}"',
        'f"{turn.key}:{proposal.digest}:{id(object())}:{__import__("time").time()}"',
        CRASHES,
    ),
    (
        "a yes need not name the proposal",
        "purchasing/graph.py",
        'said.get("decision") == "confirm" and said.get("proposal") == proposal.digest',
        'said.get("decision") == "confirm"',
        TALKS,
    ),
    (
        "free text counts as a yes",
        "purchasing/graph.py",
        'yes = said.get("decision") == "confirm" and',
        'yes = "yes" in str(said.get("text")).lower() or said.get("decision") == "confirm" and',
        TALKS,
    ),
    (
        "no second look before acting",
        "purchasing/graph.py",
        "same = now is not None and now.digest == before.digest",
        "same = True",
        TALKS,
    ),
    (
        "the investigator may get the right to act",
        "purchasing/identity.py",
        "(INVESTIGATOR, TOOLS): frozenset({READ})",
        "(INVESTIGATOR, TOOLS): frozenset({READ, ACT})",
        "tests/test_identity.py",
    ),
    (
        "a swap may add rights",
        "purchasing/identity.py",
        "if not asked <= caller.scopes:",
        "if False:",
        "tests/test_identity.py",
    ),
    (
        "made-up order numbers are kept",
        "purchasing/language.py",
        "if number in there]",
        "]",
        "tests/test_language.py",
    ),
    (
        "the door lets everybody in",
        "purchasing/a2a_common.py",
        "self._verifier.verify(bearer(request), READ)",
        'Caller(__import__("purchasing.identity").identity.PEOPLE["tomas"], frozenset({READ}))',
        TALKS,
    ),
    (
        "all tasks are filed under one name",
        "purchasing/a2a_common.py",
        "return self.caller.person.id",
        'return "everybody"',
        TALKS,
    ),
    (
        "'I am back' is taken for an answer",
        "purchasing/coordinator.py",
        "if cut_off and before.interrupts",
        "if False and before.interrupts",
        CRASHES,
    ),
    (
        "ERP: people may release their own orders",
        "purchasing/erp.py",
        "if order.created_by == person.id:",
        "if False:",
        RULES,
    ),
    (
        "agents: people may release their own orders",
        "purchasing/diagnosis.py",
        "if person.id == order.created_by or order.total_cents",
        "if order.total_cents",
        RULES,
    ),
    ("ERP: a known key acts again", "purchasing/erp.py", "        if before:\n", "        if False:\n", RULES),
    (
        "ERP: the version is not compared",
        "purchasing/erp.py",
        "if facts.order.version != version:",
        "if False:",
        RULES,
    ),
    (
        "ERP: hidden orders can be acted on",
        "purchasing/erp.py",
        "if facts is None or not self._sees(person, facts.order):\n            raise NotFound(order_id)\n        before",
        "if facts is None:\n            raise NotFound(order_id)\n        before",
        RULES,
    ),
]


def broken(number: int) -> str:
    _, file, old, new, tests = MUTATIONS[number]
    with tempfile.TemporaryDirectory(prefix="purchasing-mutation-") as folder:
        copy = Path(folder)
        for part in ("purchasing", "tests"):
            shutil.copytree(ROOT / part, copy / part, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "pyproject.toml", copy)
        target = copy / file
        text = target.read_text(encoding="utf-8")
        if text.count(old) != 1:
            return f"not applied: the text is there {text.count(old)} times"
        target.write_text(text.replace(old, new), encoding="utf-8")
        ports = {**os.environ, "PURCHASING_TEST_BLOCK": str(100 + 4 * number)}  # three of these run side by side
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-x", "-n", "4", tests],
            cwd=copy,
            capture_output=True,
            text=True,
            env=ports,
        )
        # Stopped at the first failure by several workers, pytest ends with 2, so the summary is what counts.
        return "caught" if re.search(r"\d+ failed", run.stdout) else f"SURVIVED, pytest ended with {run.returncode}"


def main() -> int:
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(broken, range(len(MUTATIONS))))
    for mutation, result in zip(MUTATIONS, results, strict=True):
        print(f"{result:<10} {mutation[0]}")
    caught = results.count("caught")
    print(f"{caught} of {len(results)} caught")
    return 0 if caught == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
