"""Every turn becomes an MLflow run: which model and prompt, how many tokens, how long each step took, how it ended.

The question and the answer are not logged, and neither is the person. A tracking server that is down costs a log
entry, never an answer.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

from purchasing.language import PROMPT_VERSION

log = logging.getLogger(__name__)
EXPERIMENT = "purchasing-turns"


class Tracker:
    def __init__(self, database: Path) -> None:
        logging.getLogger("mlflow").setLevel(logging.WARNING)
        logging.getLogger("alembic").setLevel(logging.WARNING)
        self.uri = f"sqlite:///{database}"
        self._client = MlflowClient(tracking_uri=self.uri)
        found = self._client.get_experiment_by_name(EXPERIMENT)
        self._experiment = (
            found.experiment_id
            if found
            else self._client.create_experiment(EXPERIMENT, artifact_location=str(database.parent / "mlartifacts"))
        )

    def _write(self, model: str, task: str, ended: str, metrics: dict[str, float], causes: list[str]) -> None:
        run = self._client.create_run(self._experiment, run_name=task[:8])
        now = run.info.start_time
        self._client.log_batch(
            run.info.run_id,
            metrics=[Metric(key, value, now, 0) for key, value in metrics.items()],
            params=[Param("model", model), Param("prompt_version", PROMPT_VERSION)],
            tags=[RunTag("task", task), RunTag("ended", ended), RunTag("causes", ",".join(sorted(causes)))],
        )
        self._client.set_terminated(run.info.run_id)

    async def turn(self, model: str, task: str, ended: str, metrics: dict[str, float], causes: list[str]) -> None:
        try:
            await asyncio.to_thread(self._write, model, task, ended, metrics, causes)
        except Exception as error:
            log.warning("A turn was not logged: %s", type(error).__name__)
