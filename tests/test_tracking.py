"""Every turn is an MLflow run, and what people wrote is not in it."""

from __future__ import annotations

from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from mlflow import MlflowClient

from purchasing.language import PROMPT_VERSION, ModelReader
from purchasing.tracking import EXPERIMENT, Tracker
from tests.conftest import settings_for, world_in

ANSWER = '{"topic": "purchase_order", "order_ids": ["4500001201"], "supplier": null, "item": null}'


async def test_tokens_steps_and_the_ending_are_logged(tmp_path: Path) -> None:
    used = {"input_tokens": 412, "output_tokens": 37, "total_tokens": 449}
    reader = ModelReader(
        GenericFakeChatModel(messages=iter([AIMessage(content=ANSWER, usage_metadata=used)])), "fake-model"
    )
    async with world_in(settings_for(tmp_path), reader=reader) as world:
        mira = await world.as_("mira")
        await mira.confirm(await mira.say("Kindly look into 4500001201 for the canteen"))
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    second, first = client.search_runs([experiment.experiment_id])
    assert first.data.params == {"model": "fake-model", "prompt_version": PROMPT_VERSION}
    assert (first.data.metrics["input_tokens"], first.data.metrics["output_tokens"]) == (412, 37)
    assert first.data.metrics["model_calls"] == 1
    assert first.data.metrics["ms_total"] >= first.data.metrics["ms_investigate"] > 0
    assert first.data.tags["ended"] == "asked_confirm"
    assert first.data.tags["causes"] == "waiting_for_release"
    # The second turn, the yes, needs no model at all.
    assert (second.data.metrics["input_tokens"], second.data.metrics["model_calls"]) == (0, 0)
    assert second.data.tags["ended"] == "done"
    assert second.data.tags["task"] == first.data.tags["task"]
    stored = (tmp_path / "mlflow.db").read_bytes()
    assert b"canteen" not in stored
    assert b"mira" not in stored.lower()


async def test_a_broken_tracker_costs_nobody_an_answer(tmp_path: Path) -> None:
    tracker = Tracker(tmp_path / "mlflow.db")
    tracker._experiment = "no such experiment"
    await tracker.turn("model", "task", "done", {"ms_total": 1.0}, [])
