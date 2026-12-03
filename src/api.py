"""Serve the approved model over HTTP: ``GET /health`` and ``POST /predict``.

Run: ``uvicorn src.api:app --port 8000`` (the Docker image does this).
The request contract is built from ``config.yaml``: the predictor columns of the
``data`` section, the bounds of ``validation.ranges`` and the levels of
``validation.allowed_values``, so the API accepts exactly what the pipeline
validates. Unknown fields, wrong types and out-of-range values get a 422.
The model is loaded once at startup; ``GIT_COMMIT`` and ``MODEL_VERSION``
(set when the image is built) are reported by ``/health`` and every prediction.
"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Mapping

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import COLUMN_SETTINGS, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, require_settings
from src.infer import infer
from src.logging import setup_logging
from src.utils import load_model
from src.validate import check_range_rule, validation_rules

logger = logging.getLogger(__name__)

API_SETTINGS = (*COLUMN_SETTINGS, "paths.model_artifact")
# Strict: no type coercion ("40" is not an age), no extra fields, no NaN or infinity.
STRICT = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Health(BaseModel):
    """Answer of ``GET /health``: which code and which model this service runs."""

    status: Literal["ok"]
    commit: str
    model_version: str


class Prediction(BaseModel):
    """Answer of ``POST /predict``."""

    prediction: float = Field(description="Estimated yearly charges for the customer")
    model_version: str


def build_info() -> dict[str, str]:
    """Read the commit and model version baked into the image.

    Returns:
        ``{"commit": ..., "model_version": ...}``; ``"local"`` and ``"unknown"``
        outside an image built by the release workflow.
    """
    return {"commit": os.environ.get("GIT_COMMIT", "local"),
            "model_version": os.environ.get("MODEL_VERSION", "unknown")}


async def reject_invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Answer a request that breaks the contract with 422, without echoing its values.

    FastAPI's default answer repeats each rejected value; that would send health
    data back and fails on values JSON cannot hold, such as NaN.

    Args:
        request: The rejected request (unused; required by FastAPI's handler signature).
        exc: The validation errors.

    Returns:
        A 422 response whose ``detail`` lists each error's location, type and message.
    """
    errors = [{key: value for key, value in error.items() if key != "input"} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


def request_model(cfg: Mapping[str, Any]) -> type[BaseModel]:
    """Build the strict request model for one customer from the config.

    Numeric columns listed in ``data.integer`` must be whole numbers; other
    numeric columns accept any number. Bounds come from ``validation.ranges``
    and categorical levels from ``validation.allowed_values``; a column without
    a rule accepts any value of its type.

    Args:
        cfg: Loaded configuration with ``data.numeric`` and ``data.categorical``.

    Returns:
        A Pydantic model named ``Customer`` with one required field per predictor.

    Raises:
        ValueError: If a column setting is missing, ``data.integer`` names a
            non-numeric column or a range rule is malformed.
    """
    require_settings(cfg, COLUMN_SETTINGS)
    data, rules = cfg["data"], validation_rules(cfg)
    ranges, allowed = rules["ranges"] or {}, rules["allowed_values"] or {}
    integers = set(data.get("integer") or [])
    if not integers <= set(data["numeric"]):
        not_numeric = sorted(integers - set(data["numeric"]))
        raise ValueError(f"data.integer must list numeric columns; not numeric: {not_numeric}")
    fields: dict[str, Any] = {}
    for column in data["numeric"]:
        low, high = check_range_rule(column, ranges[column]) if column in ranges else (None, None)
        fields[column] = (int if column in integers else float, Field(ge=low, le=high))
    for column in data["categorical"]:
        fields[column] = (Literal[tuple(allowed[column])] if column in allowed else str, Field())
    return create_model("Customer", __config__=STRICT, **fields)


def create_app(config_path: Path = DEFAULT_CONFIG_PATH, root: Path = PROJECT_ROOT) -> FastAPI:
    """Create the API for the model and settings of one project folder.

    Args:
        config_path: YAML settings file (``data``, ``validation``, ``paths``, ``logging``).
        root: Folder that ``paths.model_artifact`` and ``paths.log_file`` resolve against.

    Returns:
        The FastAPI application. The model is loaded when it starts, so a
        missing model stops the service instead of failing every request.

    Raises:
        FileNotFoundError: If the config does not exist.
        ValueError: If a required setting is missing or a validation rule is malformed.
    """
    cfg = load_config(Path(config_path))
    require_settings(cfg, API_SETTINGS)
    customer_model = request_model(cfg)
    model_path = Path(root) / cfg["paths"]["model_artifact"]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Configure logging and load the model before the first request.

        Args:
            app: The application; the model bundle is kept on ``app.state.bundle``.

        Returns:
            A context manager that runs while the service is up.

        Raises:
            FileNotFoundError: If the model file does not exist.
        """
        setup_logging(cfg, root)
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}. Run dvc pull or python -m src.main first")
        app.state.bundle = load_model(model_path)
        logger.info("Serving %s (model %s, commit %s)", model_path, build_info()["model_version"],
                    build_info()["commit"])
        yield

    app = FastAPI(title="Insurance cost API", summary="Yearly medical charges for a prospective customer",
                  lifespan=lifespan)
    app.add_exception_handler(RequestValidationError, reject_invalid_request)

    @app.get("/health", response_model=Health)
    def health() -> Health:
        """Report that the model is loaded, with the code and model versions.

        Returns:
            Status ``ok``, the Git commit and the model version.
        """
        return Health(status="ok", **build_info())

    @app.post("/predict", response_model=Prediction)
    def predict(customer: customer_model, request: Request) -> Prediction:
        """Estimate one customer's yearly charges.

        Inputs are health data, so they are neither logged nor stored.

        Args:
            customer: Validated predictor values; FastAPI answers 422 before this runs if they break the contract.
            request: The incoming request, giving access to the loaded model.

        Returns:
            The prediction and the model version that made it.
        """
        frame = pd.DataFrame([customer.model_dump()])
        value = float(infer(request.app.state.bundle, frame)["prediction"].iloc[0])
        return Prediction(prediction=value, model_version=build_info()["model_version"])

    return app


app = create_app()
