"""Write runs and model versions to MLflow on DagsHub; with tracking off, every helper does nothing.

``MLFLOW_MODE`` (environment or ``.env``) switches tracking: ``online`` writes to
``tracking.uri``, ``disabled`` (the default) writes nothing. Moving the ``prod``
alias is a person's decision, so no code here sets it.
"""
import hashlib
import logging
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS, ErrorCode

from src.config import PROJECT_ROOT, require_settings
from src.registry import MODEL_FOLDER, mlflow_connection

logger = logging.getLogger(__name__)

MODE_VARIABLE = "MLFLOW_MODE"
MODES = ("online", "disabled")
TRACKING_SETTINGS = ("tracking.uri", "tracking.experiment", "tracking.registered_model")


def tracking_enabled() -> bool:
    """Tell whether this run should be recorded in MLflow.

    Returns:
        True when ``MLFLOW_MODE`` is ``online``; False when it is ``disabled``, empty or unset.

    Raises:
        ValueError: If ``MLFLOW_MODE`` has any other value.
    """
    mode = (os.environ.get(MODE_VARIABLE) or "disabled").strip().lower()
    if mode not in MODES:
        raise ValueError(f"{MODE_VARIABLE} must be one of {list(MODES)}, got {mode!r}")
    return mode == "online"


def git_commit() -> str:
    """Return the Git commit of the running code.

    Returns:
        The full commit hash, ending in ``-dirty`` if tracked files have
        uncommitted changes; ``"unknown"`` outside a Git checkout.
    """
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    try:
        result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        logger.warning("Git commit unknown: not a Git checkout, or git is not installed")
        return "unknown"
    return result.stdout.strip()


def file_md5(path: Path) -> str:
    """Hash a file the way DVC does, so a run can be matched to its ``.dvc`` pointer.

    Args:
        path: File to hash.

    Returns:
        The MD5 of the file's bytes as hexadecimal text.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    return hashlib.md5(Path(path).read_bytes(), usedforsecurity=False).hexdigest()


@contextmanager
def start_run(cfg: Mapping[str, Any]) -> Iterator[mlflow.ActiveRun | None]:
    """Open an MLflow run around the pipeline, or do nothing when tracking is off.

    The run ends as FINISHED, or as FAILED if the block raises (for example
    when the quality gate rejects the model); the error still propagates.

    Args:
        cfg: Loaded configuration; its ``tracking`` section is read only when tracking is on.

    Returns:
        A context manager giving the active run, or None when tracking is off.
        Pass that value to every other helper in this module.

    Raises:
        ValueError: If ``MLFLOW_MODE`` is invalid or a tracking setting is missing.
        ConnectionError: If MLflow rejects or cannot complete a call.
    """
    if not tracking_enabled():
        logger.info("Tracking is off (%s=disabled): nothing is sent to MLflow", MODE_VARIABLE)
        yield None
        return
    require_settings(cfg, TRACKING_SETTINGS)
    # MLflow prints an emoji line at the end of a run, which a Windows console may not be able to encode.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    with mlflow_connection(cfg):
        mlflow.set_experiment(cfg["tracking"]["experiment"])
        with mlflow.start_run() as run:
            logger.info("Tracking run %s in experiment %s", run.info.run_id, cfg["tracking"]["experiment"])
            yield run


def log_config(run: mlflow.ActiveRun | None, cfg: Mapping[str, Any], raw_path: Path) -> None:
    """Record every setting plus the lineage of the run: code commit and raw data hash.

    Args:
        run: Active run from :func:`start_run`; None does nothing.
        cfg: Loaded configuration, recorded with dotted names, e.g. ``split.test_size``.
        raw_path: Raw data file the run trains on.

    Returns:
        None.
    """
    if run is None:
        return
    settings = pd.json_normalize(dict(cfg)).iloc[0].to_dict()
    mlflow.log_params({**settings, "git_commit": git_commit(), "raw_data_md5": file_md5(raw_path)})


def log_metrics(run: mlflow.ActiveRun | None, metrics: Mapping[str, float], prefix: str = "") -> None:
    """Record metrics on the run.

    Args:
        run: Active run from :func:`start_run`; None does nothing.
        metrics: Metric names and values.
        prefix: Text put before every name, e.g. ``baseline_``.

    Returns:
        None.
    """
    if run is None:
        return
    mlflow.log_metrics({f"{prefix}{name}": value for name, value in metrics.items()})


def register_model(run: mlflow.ActiveRun | None, cfg: Mapping[str, Any], model_path: Path) -> str | None:
    """Upload a model that passed the quality gate and register it as a new version.

    No alias is set: a person moves ``prod`` after reviewing the version.

    Args:
        run: Active run from :func:`start_run`; None does nothing.
        cfg: Loaded configuration with ``tracking.registered_model``.
        model_path: Saved model file.

    Returns:
        The new version number as text, or None when tracking is off.

    Raises:
        mlflow.exceptions.MlflowException: If MLflow rejects a call; inside
            :func:`start_run` it becomes a ConnectionError.
    """
    if run is None:
        return None
    name, client = cfg["tracking"]["registered_model"], mlflow.MlflowClient()
    mlflow.log_artifact(str(model_path), artifact_path=MODEL_FOLDER)
    try:
        client.create_registered_model(name)
    except MlflowException as exc:
        if exc.error_code != ErrorCode.Name(RESOURCE_ALREADY_EXISTS):
            raise
    version = client.create_model_version(
        name, source=f"{run.info.artifact_uri}/{MODEL_FOLDER}", run_id=run.info.run_id,
        tags={"git_commit": git_commit()},
    )
    logger.info("Registered model %s version %s; a person moves the prod alias", name, version.version)
    return str(version.version)
