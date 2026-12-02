"""Check that the registry reader fails clearly; reading a real version is tested in test_tracking.py."""
from pathlib import Path

import pytest

from src.registry import download_model, resolve_model


def test_resolve_model_lists_missing_settings():
    """Missing registry settings are all named."""
    with pytest.raises(ValueError, match="tracking.uri.*tracking.registered_model.*tracking.alias"):
        resolve_model({})


@pytest.mark.parametrize("read", [resolve_model, lambda cfg: download_model(cfg, Path("unused"))])
def test_missing_alias_is_a_clear_error(tracking_cfg, read):
    """A model or alias that does not exist names the MLflow server instead of a traceback."""
    with pytest.raises(ConnectionError, match="MLflow at file:.*test-model"):
        read(tracking_cfg)
