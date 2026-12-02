"""Check that the registry reader fails clearly; reading a real version is tested in test_tracking.py."""
from pathlib import Path

import pytest
from mlflow.entities.model_registry import ModelVersion

from src.registry import download_model, resolve_model

UNKNOWN_VERSION = ModelVersion("test-model", "1", creation_timestamp=0, run_id="0" * 32)


def test_resolve_model_lists_missing_settings():
    """Missing registry settings are all named."""
    with pytest.raises(ValueError, match="tracking.uri.*tracking.registered_model.*tracking.alias"):
        resolve_model({})


def test_missing_alias_is_a_clear_error(tracking_cfg):
    """An alias nobody has set is named, with what to do about it."""
    with pytest.raises(ConnectionError, match="alias 'prod' of model 'test-model'.*A person must set the alias"):
        resolve_model(tracking_cfg)


def test_missing_model_file_is_a_clear_error(tracking_cfg, tmp_path: Path):
    """A version whose run does not exist names the MLflow server instead of a traceback."""
    with pytest.raises(ConnectionError, match="MLflow at file:"):
        download_model(tracking_cfg, UNKNOWN_VERSION, tmp_path)
