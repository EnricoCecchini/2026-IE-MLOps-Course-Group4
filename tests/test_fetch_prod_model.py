"""Check that the release fetches exactly the model a person promoted (local MLflow store)."""
from pathlib import Path

import mlflow
import pytest
import yaml

from scripts.fetch_prod_model import main
from src import registry
from src.tracking import register_model, start_run


@pytest.fixture
def promoted(tmp_path: Path, tracking_cfg: dict, online) -> tuple[Path, list[str]]:
    """Register two versions, point prod at the first, and return the config path and CLI arguments."""
    models = tmp_path / "models"
    models.mkdir()
    model = models / "model.joblib"
    for content in (b"first", b"second"):
        model.write_bytes(content)
        with start_run(tracking_cfg) as run:
            register_model(run, tracking_cfg, model)
    mlflow.MlflowClient().set_registered_model_alias("test-model", "prod", "1")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(tracking_cfg), encoding="utf-8")
    return model, ["--config", str(config), "--root", str(tmp_path)]


# ---------- integration: registry -> fetch_prod_model ----------

def test_fetch_downloads_the_promoted_version_and_reports_it(promoted, tmp_path: Path, monkeypatch):
    """The promoted version, not the newest, replaces the model file and is the step output."""
    model, argv = promoted
    output = tmp_path / "github_output"
    output.write_text("earlier=1\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    main(argv)
    assert model.read_bytes() == b"first"
    assert output.read_text(encoding="utf-8") == "earlier=1\nMODEL_VERSION=test-model:v1\n"


def test_fetch_works_outside_github_actions(promoted, monkeypatch, caplog):
    """Without GITHUB_OUTPUT the version is only logged."""
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    with caplog.at_level("INFO"):
        main(promoted[1])
    assert "Model to ship: test-model:v1" in caplog.text


def test_download_keeps_the_resolved_version_when_prod_moves(promoted, tracking_cfg, tmp_path: Path):
    """Moving prod between resolving and downloading cannot ship a model the label does not name."""
    version = registry.resolve_model(tracking_cfg)
    mlflow.MlflowClient().set_registered_model_alias("test-model", "prod", "2")
    path = registry.download_model(tracking_cfg, version, tmp_path / "download")
    assert path.read_bytes() == b"first"


def test_fetch_without_a_promoted_model_stops(tracking_cfg, tmp_path: Path, caplog):
    """No prod alias: exit code 1 and a clear message, and no model file."""
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(tracking_cfg), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config), "--root", str(tmp_path)])
    assert exc.value.code == 1
    assert "Could not read alias 'prod'" in caplog.text
    assert not (tmp_path / "models" / "model.joblib").exists()
