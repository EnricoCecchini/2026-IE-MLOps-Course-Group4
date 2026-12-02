"""Read the MLflow model registry on DagsHub: from the alias a person sets to the model file.

Only reads happen here; everything that writes to MLflow is in ``src/tracking.py``.
"""
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

import mlflow
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from src.config import require_settings

logger = logging.getLogger(__name__)

REGISTRY_SETTINGS = ("tracking.uri", "tracking.registered_model", "tracking.alias", "paths.model_artifact")
# Folder of the run's artifacts that holds the model file.
MODEL_FOLDER = "model"


@contextmanager
def mlflow_connection(cfg: Mapping[str, Any]) -> Iterator[None]:
    """Point MLflow at ``tracking.uri`` and turn its errors into a clear pipeline error.

    Args:
        cfg: Loaded configuration with a ``tracking`` section.

    Returns:
        A context manager; MLflow calls belong inside it.

    Raises:
        ValueError: If ``tracking.uri`` is not configured.
        ConnectionError: If MLflow rejects or cannot complete a call.
    """
    require_settings(cfg, ["tracking.uri"])
    uri = cfg["tracking"]["uri"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    try:
        yield
    except MlflowException as exc:
        raise ConnectionError(
            f"MLflow at {uri} failed: {exc}. Check the connection and the MLFLOW_TRACKING_USERNAME and "
            "MLFLOW_TRACKING_PASSWORD variables (.env.example)"
        ) from exc


def resolve_model(cfg: Mapping[str, Any]) -> ModelVersion:
    """Find the model version that the configured alias (``prod``) points to.

    Args:
        cfg: Loaded configuration with ``tracking.uri``, ``tracking.registered_model``,
            ``tracking.alias`` and ``paths.model_artifact``.

    Returns:
        The registered version, with ``version``, ``run_id`` and ``tags``.

    Raises:
        ValueError: If a setting is missing.
        ConnectionError: If MLflow cannot be read or the alias does not exist.
    """
    require_settings(cfg, REGISTRY_SETTINGS)
    tracking = cfg["tracking"]
    with mlflow_connection(cfg):
        return mlflow.MlflowClient().get_model_version_by_alias(tracking["registered_model"], tracking["alias"])


def download_model(cfg: Mapping[str, Any], folder: Path) -> Path:
    """Download the model file of the version the configured alias points to.

    Args:
        cfg: Loaded configuration, as for :func:`resolve_model`.
        folder: Destination folder, created if missing.

    Returns:
        Path of the downloaded file, loadable with :func:`src.utils.load_model`.

    Raises:
        ValueError: If a setting is missing.
        ConnectionError: If the alias does not exist or the download fails.
    """
    version = resolve_model(cfg)
    uri = f"runs:/{version.run_id}/{MODEL_FOLDER}/{Path(cfg['paths']['model_artifact']).name}"
    with mlflow_connection(cfg):
        path = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(folder)))
    logger.info("Downloaded model %s version %s to %s", version.name, version.version, path)
    return path
