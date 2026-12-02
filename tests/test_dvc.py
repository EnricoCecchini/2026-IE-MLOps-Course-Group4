"""Check that dvc.yaml describes the pipeline that main.py and config.yaml actually run."""
from pathlib import Path

import yaml
from dvc.repo import Repo

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.utils import write_csv

ROOT = DEFAULT_CONFIG_PATH.parent


def pipeline_stage() -> dict:
    """Return the ``pipeline`` stage of dvc.yaml."""
    return yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]["pipeline"]


def output_settings(stage: dict) -> dict[str, dict]:
    """Map each output path of a stage to its settings (empty when it has none).

    Args:
        stage: A parsed dvc.yaml stage.

    Returns:
        ``{"models/model.joblib": {"persist": True}, ...}``.
    """
    outs = {}
    for out in stage["outs"]:
        outs.update(out if isinstance(out, dict) else {out: {}})
    return outs


def test_stage_runs_main_and_depends_on_data_code_and_settings():
    """dvc repro runs main.py again when the raw data, the code or the settings change."""
    stage = pipeline_stage()
    assert stage["cmd"] == "python -m src.main"
    paths = load_config(DEFAULT_CONFIG_PATH)["paths"]
    assert {paths["raw_data"], "src", "config.yaml"} <= set(stage["deps"])


def test_stage_outputs_are_the_files_config_tells_main_to_write():
    """The outs match config.yaml's paths, so DVC versions exactly what main.py writes."""
    paths = load_config(DEFAULT_CONFIG_PATH)["paths"]
    expected = {paths[key] for key in ("processed_data", "inference_data", "predictions", "model_artifact")}
    assert set(output_settings(pipeline_stage())) == expected


def test_approved_model_survives_a_run_that_fails_the_gate():
    """The model persists: DVC must not delete it before a run that may fail the quality gate."""
    model = load_config(DEFAULT_CONFIG_PATH)["paths"]["model_artifact"]
    assert output_settings(pipeline_stage())[model] == {"cache": True, "persist": True}


def test_raw_data_pointer_names_the_configured_raw_file():
    """The committed .dvc pointer describes the raw file that config.yaml reads."""
    raw = load_config(DEFAULT_CONFIG_PATH)["paths"]["raw_data"]
    pointer = yaml.safe_load((ROOT / f"{raw}.dvc").read_text(encoding="utf-8"))
    assert pointer["outs"][0]["path"] == Path(raw).name


def test_csv_outputs_have_the_same_bytes_on_every_operating_system(tmp_path, raw_frame):
    """CSVs use LF line endings everywhere, so a DVC hash from Windows matches Linux."""
    path = tmp_path / "out.csv"
    write_csv(raw_frame, path)
    assert b"\r" not in path.read_bytes()


def test_dvc_finds_the_raw_data_pointer_without_naming_it():
    """Plain dvc push/pull cover the raw data: DVC must discover its pointer despite .gitignore."""
    raw = load_config(DEFAULT_CONFIG_PATH)["paths"]["raw_data"]
    with Repo(str(ROOT)) as repo:
        tracked = {Path(out.fspath).resolve() for stage in repo.index.stages for out in stage.outs}
    assert (ROOT / raw).resolve() in tracked
