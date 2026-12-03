"""Check what is written to MLflow with tracking on and off, using a local MLflow store."""
import hashlib
from pathlib import Path

import mlflow
import pytest
import yaml
from mlflow.exceptions import MlflowException

from src import tracking
from src.main import main
from src.registry import download_model, resolve_model
from src.utils import load_model


def finished_runs(cfg: dict) -> list:
    """Return every MLflow run recorded in the configured experiment.

    Args:
        cfg: Configuration with a ``tracking`` section.

    Returns:
        The recorded runs, newest first.
    """
    mlflow.set_tracking_uri(cfg["tracking"]["uri"])
    return mlflow.search_runs(
        experiment_names=[cfg["tracking"]["experiment"]], output_format="list")


def run_main(project: Path, cfg: dict, threshold: float = 1e9) -> None:
    """Write ``cfg`` plus the project's own settings to its config file and run the pipeline.

    Args:
        project: Config file of the temporary project.
        cfg: Tracking configuration merged into it.
        threshold: Quality gate threshold for mae.
    """
    settings = yaml.safe_load(project.read_text(encoding="utf-8"))
    settings["tracking"] = cfg["tracking"]
    settings["quality_gate"]["threshold"] = threshold
    project.write_text(yaml.safe_dump(settings), encoding="utf-8")
    main(["--config", str(project), "--root", str(project.parent)])


# ---------- mode ----------

@pytest.mark.parametrize("mode, expected", [
    (None, False), ("", False), ("disabled", False), ("online", True), (" ONLINE ", True),
])
def test_tracking_is_on_only_in_online_mode(monkeypatch, mode, expected):
    """Tracking is off unless MLFLOW_MODE says online."""
    monkeypatch.delenv("MLFLOW_MODE", raising=False)
    if mode is not None:
        monkeypatch.setenv("MLFLOW_MODE", mode)
    assert tracking.tracking_enabled() is expected


def test_unknown_mode_is_rejected(monkeypatch):
    """A misspelt MLFLOW_MODE stops the run instead of silently not recording it."""
    monkeypatch.setenv("MLFLOW_MODE", "onlin")
    with pytest.raises(ValueError, match="MLFLOW_MODE must be one of"):
        tracking.tracking_enabled()


def test_every_helper_does_nothing_without_a_run(tmp_path: Path):
    """With tracking off the helpers accept run=None and need no tracking settings or files."""
    with tracking.start_run({}) as run:
        assert run is None
        assert tracking.log_config(run, {}, tmp_path / "missing.csv") is None
        assert tracking.log_metrics(run, {"mae": 1.0}) is None
        assert tracking.register_model(run, {}, tmp_path / "missing.joblib") is None


def test_online_mode_requires_the_tracking_settings(monkeypatch):
    """Tracking on without a tracking section names every missing setting."""
    monkeypatch.setenv("MLFLOW_MODE", "online")
    with pytest.raises(ValueError, match="tracking.uri.*tracking.experiment.*tracking.registered_model"):
        with tracking.start_run({}):
            pass


# ---------- lineage ----------

def test_git_commit_is_a_full_hash():
    """In the repository the commit is a full hash, possibly marked dirty."""
    commit = tracking.git_commit().removesuffix("-dirty")
    assert commit == "unknown" or len(commit) == 40


def test_git_commit_is_unknown_outside_a_checkout(monkeypatch, tmp_path: Path):
    """Without a Git checkout the commit is reported as unknown instead of failing the run."""
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert tracking.git_commit() == "unknown"


# ---------- errors ----------

def test_mlflow_errors_become_a_clear_connection_error(tracking_cfg, online):
    """An MLflow failure inside a run names the server and the variables to check."""
    with pytest.raises(ConnectionError, match="MLFLOW_TRACKING_USERNAME"):
        with tracking.start_run(tracking_cfg):
            raise MlflowException("no access")


def test_register_model_reports_other_registry_errors(tracking_cfg, online, monkeypatch, tmp_path: Path):
    """Only 'already exists' is ignored when creating the registered model."""
    def refuse(*_args, **_kwargs):
        """Stand in for a registry that rejects the call."""
        raise MlflowException("registry refused")

    model = tmp_path / "model.joblib"
    model.write_bytes(b"model")
    monkeypatch.setattr(mlflow.MlflowClient, "create_registered_model", refuse)
    with pytest.raises(ConnectionError, match="registry refused"):
        with tracking.start_run(tracking_cfg) as run:
            tracking.register_model(run, tracking_cfg, model)


# ---------- integration: main -> tracking -> registry ----------

def test_disabled_tracking_records_nothing(project: Path, tracking_cfg, tmp_path: Path):
    """The pipeline runs with tracking off and creates no MLflow store."""
    run_main(project, tracking_cfg)
    assert (tmp_path / "models" / "model.joblib").is_file()
    assert not (tmp_path / "mlflow").exists()


def test_passing_run_is_recorded_and_registered_without_an_alias(project: Path, tracking_cfg, online, tmp_path: Path):
    """A passing run logs settings, lineage and metrics and registers a version; no alias is set."""
    run_main(project, tracking_cfg)
    run_main(project, tracking_cfg)
    runs = finished_runs(tracking_cfg)
    assert [run.info.status for run in runs] == ["FINISHED", "FINISHED"]
    data = runs[0].data
    raw = tmp_path / "data" / "raw" / "insurance.csv"
    assert data.params["raw_data_md5"] == hashlib.md5(raw.read_bytes()).hexdigest()
    assert data.params["git_commit"] == tracking.git_commit()
    assert data.params["split.test_size"] == "0.25"
    assert {"mae", "baseline_mae"} <= data.metrics.keys()
    client = mlflow.MlflowClient()
    versions = client.search_model_versions("name='test-model'")
    assert sorted(int(version.version) for version in versions) == [1, 2]
    assert client.get_registered_model("test-model").aliases == {}


def test_failed_gate_marks_the_run_failed_and_registers_nothing(project: Path, tracking_cfg, online, tmp_path: Path):
    """A rejected model leaves a FAILED run, with its metrics, and no registered model or file."""
    with pytest.raises(SystemExit) as exc:
        run_main(project, tracking_cfg, threshold=0.0)
    assert exc.value.code == 1
    run, = finished_runs(tracking_cfg)
    assert run.info.status == "FAILED"
    assert "mae" in run.data.metrics
    assert mlflow.MlflowClient().search_registered_models() == []
    assert not (tmp_path / "models" / "model.joblib").exists()


def test_registered_model_is_readable_through_the_alias_a_person_sets(
        project: Path, tracking_cfg, online, tmp_path: Path):
    """Once a person points prod at a version, the registry gives back the exact saved model."""
    run_main(project, tracking_cfg)
    mlflow.MlflowClient().set_registered_model_alias("test-model", "prod", "1")
    version = resolve_model(tracking_cfg)
    assert str(version.version) == "1"
    path = download_model(tracking_cfg, version, tmp_path / "download")
    assert path.read_bytes() == (tmp_path / "models" / "model.joblib").read_bytes()
    assert load_model(path)["target"] == "charges"
