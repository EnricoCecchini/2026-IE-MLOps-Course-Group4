"""Test the HTTP API, and that it predicts exactly what the pipeline's model predicts.

Integration: a model trained by ``src.main`` is served by ``src.api``, whose
answers must equal ``src.infer`` on the same customer.
"""
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from conftest import CATEGORICAL, NUMERIC, TARGET, make_raw
from src.api import build_info, create_app, request_model
from src.config import DEFAULT_CONFIG_PATH, load_config
from src.infer import infer
from src.main import main
from src.utils import load_model

CUSTOMER = {"age": 40, "sex": "female", "bmi": 35.0, "children": 1, "smoker": "yes", "region": "southeast"}
RULES = {
    "ranges": {"age": [18, 100], "bmi": [10, 70], "children": [0, 10]},
    "allowed_values": {"smoker": ["yes", "no"], "region": ["northeast", "northwest", "southeast", "southwest"]},
}


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> Path:
    """Train a model once with the full pipeline and add the API's input rules to its config.

    Returns:
        Path to the config; the model sits at ``paths.model_artifact`` next to it.
    """
    root = tmp_path_factory.mktemp("api")
    raw = root / "data" / "raw" / "insurance.csv"
    raw.parent.mkdir(parents=True)
    make_raw().to_csv(raw, index=False)
    columns = NUMERIC + CATEGORICAL + [TARGET]
    cfg = {
        "paths": {"raw_data": "data/raw/insurance.csv", "processed_data": "data/processed/processed.csv",
                  "model_artifact": "models/model.joblib", "inference_data": "data/inference/inference.csv",
                  "predictions": "reports/predictions.csv", "log_file": "logs/api.log"},
        "data": {"target": TARGET, "numeric": NUMERIC, "categorical": CATEGORICAL,
                 "required_columns": columns, "integer": ["age", "children"]},
        "validation": RULES,
        "variables": {"seed": 47},
        "split": {"reserved_size": 0.10, "test_size": 0.25},
        "model": {"objective": "absolute_error"},
        "baseline": {"group_by": ["smoker"], "bands": {"age": [30, 40, 50], "bmi": [18.5, 25, 30]}},
        "evaluation": {"metrics": ["mae"]},
        "quality_gate": {"metric": "mae", "threshold": 1e9},
    }
    config = root / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    main(["--root", str(root), "--config", str(config)])
    return config


@pytest.fixture
def client(trained: Path, monkeypatch) -> TestClient:
    """A running API (startup done, model loaded) with the build info an image would carry."""
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    monkeypatch.setenv("MODEL_VERSION", "insurance-cost-model:v7")
    with TestClient(create_app(trained, trained.parent)) as running:
        yield running


def test_health_reports_commit_and_model_version(client):
    """``/health`` says which code and which model are serving."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "commit": "abc123", "model_version": "insurance-cost-model:v7"}


def test_build_info_defaults_outside_an_image(monkeypatch):
    """Without the image's environment the API still answers, with placeholder versions."""
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    assert build_info() == {"commit": "local", "model_version": "unknown"}


def test_predict_matches_infer_on_the_trained_model(client, trained):
    """Integration api -> infer: the HTTP answer is the pipeline's prediction for the same customer."""
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    bundle = load_model(trained.parent / "models" / "model.joblib")
    expected = float(infer(bundle, pd.DataFrame([CUSTOMER]))["prediction"].iloc[0])
    assert response.json() == {"prediction": expected, "model_version": "insurance-cost-model:v7"}


def test_predict_accepts_the_range_bounds(client):
    """Bounds are inclusive, as in the pipeline's validation."""
    edge = {**CUSTOMER, "age": 18, "bmi": 70, "children": 0}
    assert client.post("/predict", json=edge).status_code == 200


@pytest.mark.parametrize("change, field", [
    ({"plan": "gold"}, "plan"),            # unknown field
    ({"age": "40"}, "age"),                # number sent as text
    ({"age": True}, "age"),                # boolean is not a number
    ({"age": 40.5}, "age"),                # whole numbers only
    ({"children": 1.5}, "children"),
    ({"age": 17}, "age"),                  # below the range
    ({"bmi": 70.1}, "bmi"),                # above the range
    ({"region": "north"}, "region"),       # not an allowed level
    ({"smoker": "Yes"}, "smoker"),         # levels are exact
    ({"sex": 1}, "sex"),                   # free-text column still needs text
])
def test_predict_rejects_bad_input_with_422(client, change, field):
    """Every broken contract is refused before the model runs, naming the field."""
    response = client.post("/predict", json={**CUSTOMER, **change})
    assert response.status_code == 422
    errors = response.json()["detail"]
    assert field in {str(part) for error in errors for part in error["loc"]}
    assert all("input" not in error for error in errors)  # the rejected values are not echoed


def test_predict_rejects_a_missing_field(client):
    """Every predictor is required."""
    body = {key: value for key, value in CUSTOMER.items() if key != "bmi"}
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "missing"


def test_predict_rejects_non_finite_numbers(client):
    """NaN and infinity are not valid inputs (sent as the JSON extension Python allows)."""
    response = client.post("/predict", content='{"age": 40, "sex": "female", "bmi": NaN, "children": 1, '
                                               '"smoker": "yes", "region": "southeast"}',
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_predict_does_not_log_the_customer(client, trained, caplog):
    """Health data is neither logged nor stored."""
    with caplog.at_level("DEBUG"):
        client.post("/predict", json={**CUSTOMER, "bmi": 33.33})
    assert "33.33" not in caplog.text
    assert "33.33" not in (trained.parent / "logs" / "api.log").read_text(encoding="utf-8")


def test_startup_fails_without_a_model(trained, tmp_path):
    """A missing model stops the service at startup instead of failing every request."""
    app = create_app(trained, tmp_path)
    with pytest.raises(FileNotFoundError, match="Model file not found: .*dvc pull"):
        with TestClient(app):
            pass


def test_create_app_needs_the_model_path(tmp_path):
    """The model location is a required setting."""
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"data": {"target": "y", "numeric": ["x"], "categorical": []}}),
                      encoding="utf-8")
    with pytest.raises(ValueError, match="paths.model_artifact"):
        create_app(config, tmp_path)


def test_request_model_rejects_an_integer_column_that_is_not_numeric():
    """``data.integer`` may only narrow numeric columns."""
    cfg = {"data": {"target": "y", "numeric": ["age"], "categorical": ["smoker"], "integer": ["smoker"]}}
    with pytest.raises(ValueError, match=r"data.integer must list numeric columns; not numeric: \['smoker'\]"):
        request_model(cfg)


def test_request_model_rejects_a_malformed_range():
    """A broken range rule is reported with the column's name."""
    cfg = {"data": {"target": "y", "numeric": ["age"], "categorical": []},
           "validation": {"ranges": {"age": [18]}}}
    with pytest.raises(ValueError, match="validation.ranges.age must be"):
        request_model(cfg)


def test_request_model_without_rules_accepts_any_value_of_the_right_type():
    """Columns without a rule are typed but unbounded; numbers are floats unless listed as integers."""
    customer = request_model({"data": {"target": "y", "numeric": ["x"], "categorical": ["c"]}})
    assert customer(x=-1e6, c="anything").model_dump() == {"x": -1e6, "c": "anything"}


def test_project_contract_matches_config_yaml():
    """The served schema is the project's: its predictors, bounds, levels and integer columns."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    schema = request_model(cfg).model_json_schema()
    predictors = cfg["data"]["numeric"] + cfg["data"]["categorical"]
    assert schema["additionalProperties"] is False
    assert sorted(schema["required"]) == sorted(predictors)
    for column, (low, high) in cfg["validation"]["ranges"].items():
        if column in predictors:
            assert (schema["properties"][column]["minimum"], schema["properties"][column]["maximum"]) == (low, high)
    for column, levels in cfg["validation"]["allowed_values"].items():
        assert schema["properties"][column]["enum"] == levels
    for column in cfg["data"]["integer"]:
        assert schema["properties"][column]["type"] == "integer"
