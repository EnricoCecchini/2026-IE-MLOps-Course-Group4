"""Smoke test a running prediction API before and after a deploy.

Run: ``python scripts/smoke_test.py --url http://127.0.0.1:8000 [--expect-commit SHA]
[--expect-model-version insurance-cost-model:v7] [--timeout 180] [--interval 5]``.

It waits until ``GET /health`` answers, checks that the service runs the expected
commit and model, sends ``scripts/sample_request.json`` to ``POST /predict`` and
expects a finite, non-negative prediction from that same model, then sends the
sample with an unknown field and expects a 422. Exit code 0 means every check
passed; 1 means one failed, with the reason logged.

The deploy workflow runs this file with the runner's own ``python3``, where the
project is not installed, so it uses only the standard library and does not
import ``src``; its log format is the one in ``config.yaml``.
"""
import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib import error, parse, request

logger = logging.getLogger("smoke_test")

SAMPLE_PATH = Path(__file__).with_name("sample_request.json")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"  # logging.format in config.yaml
REQUEST_TIMEOUT = 30.0  # seconds one HTTP call may take
UNKNOWN_FIELD = "unexpected_field"


class SmokeTestError(Exception):
    """A check failed: the service answered, but not as a healthy release should."""


def base_url(url: str) -> str:
    """Validate the service address and drop a trailing slash.

    Args:
        url: Address such as ``http://127.0.0.1:8000`` or ``https://api.onrender.com/``.

    Returns:
        The address without a trailing slash.

    Raises:
        ValueError: If it is not an ``http`` or ``https`` address with a host.
    """
    parts = parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"--url must be an http(s) address such as http://127.0.0.1:8000, got {url!r}")
    return url.rstrip("/")


def call(url: str, payload: Mapping[str, Any] | None = None,
         timeout: float = REQUEST_TIMEOUT) -> tuple[int, Any]:
    """Send one GET (no payload) or JSON POST request.

    Args:
        url: Full endpoint address.
        payload: JSON body; ``None`` sends a GET.
        timeout: Seconds to wait for the answer.

    Returns:
        ``(status code, parsed JSON body)``; the body is ``None`` if it is not JSON.
        Error statuses (4xx, 5xx) are returned, not raised.

    Raises:
        ConnectionError: If the service cannot be reached or does not answer in time.
    """
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if payload is None else {"Content-Type": "application/json"}
    req = request.Request(url, data=data, headers=headers, method="GET" if payload is None else "POST")
    try:
        with request.urlopen(req, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except (error.URLError, TimeoutError, ConnectionError) as exc:
        raise ConnectionError(f"{url} cannot be reached: {getattr(exc, 'reason', exc)}") from exc
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, None


def wait_for_health(url: str, timeout: float, interval: float,
                    clock: Callable[[], float] = time.monotonic,
                    sleep: Callable[[float], None] = time.sleep) -> dict:
    """Poll ``GET /health`` until it answers 200, for services still starting or waking up.

    Args:
        url: Service address from :func:`base_url`.
        timeout: Seconds to keep trying.
        interval: Seconds between attempts.
        clock: Monotonic clock, replaceable in tests.
        sleep: Wait function, replaceable in tests.

    Returns:
        The health answer.

    Raises:
        ValueError: If ``timeout`` or ``interval`` is not positive.
        SmokeTestError: If the service is not healthy within ``timeout``.
    """
    if timeout <= 0 or interval <= 0:
        raise ValueError(f"--timeout and --interval must be positive, got {timeout} and {interval}")
    deadline = clock() + timeout
    while True:
        try:
            status, body = call(f"{url}/health", timeout=min(REQUEST_TIMEOUT, timeout))
            last = f"status {status}: {body}"
            if status == 200 and isinstance(body, dict):
                return body
        except ConnectionError as exc:
            last = str(exc)
        if clock() + interval > deadline:
            raise SmokeTestError(f"{url} was not healthy within {timeout:g} s; last answer: {last}")
        logger.info("Waiting for %s/health (%s)", url, last)
        sleep(interval)


def check_health(health: Mapping[str, Any], expect_commit: str | None,
                 expect_model_version: str | None) -> None:
    """Check that the service reports itself ready, with the expected code and model.

    Args:
        health: Answer of ``GET /health``.
        expect_commit: Git commit the service must run; ``None`` skips the check.
        expect_model_version: Model version it must serve; ``None`` skips the check.

    Returns:
        None.

    Raises:
        SmokeTestError: If the status is not ``ok`` or a version differs.
    """
    if health.get("status") != "ok":
        raise SmokeTestError(f"/health status is {health.get('status')!r}, expected 'ok'")
    for key, expected in (("commit", expect_commit), ("model_version", expect_model_version)):
        if expected is not None and health.get(key) != expected:
            raise SmokeTestError(f"/health reports {key} {health.get(key)!r}, expected {expected!r}: "
                                 "an older release may still be serving")


def check_prediction(url: str, sample: Mapping[str, Any], model_version: Any) -> float:
    """Predict the sample customer and check the answer is usable.

    Args:
        url: Service address from :func:`base_url`.
        sample: Request body that the contract accepts.
        model_version: Version ``/health`` reported; the prediction must come from it.

    Returns:
        The prediction.

    Raises:
        ConnectionError: If the service cannot be reached.
        SmokeTestError: If the answer is not 200 with a finite, non-negative prediction
            from ``model_version``.
    """
    status, body = call(f"{url}/predict", sample)
    if status != 200 or not isinstance(body, dict):
        raise SmokeTestError(f"/predict answered status {status}: {body}")
    prediction = body.get("prediction")
    if isinstance(prediction, bool) or not isinstance(prediction, (int, float)) \
            or not math.isfinite(prediction) or prediction < 0:
        raise SmokeTestError(f"/predict returned {prediction!r}, expected a finite non-negative number")
    if body.get("model_version") != model_version:
        raise SmokeTestError(f"/predict used model {body.get('model_version')!r}, but /health reports "
                             f"{model_version!r}")
    return float(prediction)


def check_rejects_unknown_field(url: str, sample: Mapping[str, Any]) -> None:
    """Check the contract is enforced: an unknown field must get a 422.

    Args:
        url: Service address from :func:`base_url`.
        sample: Valid request body, to which one unknown field is added.

    Returns:
        None.

    Raises:
        ConnectionError: If the service cannot be reached.
        SmokeTestError: If the answer is not 422.
    """
    status, body = call(f"{url}/predict", {**sample, UNKNOWN_FIELD: 1})
    if status != 422:
        raise SmokeTestError(f"/predict answered status {status} to an unknown field, expected 422: {body}")


def load_sample(path: Path) -> dict:
    """Read the sample request.

    Args:
        path: JSON file holding one request body.

    Returns:
        The request body.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If it is not a JSON object.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Sample request not found: {path}")
    try:
        sample = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(sample, dict):
        raise ValueError(f"{path} must hold one JSON object, got {type(sample).__name__}")
    return sample


def run(url: str, sample_path: Path = SAMPLE_PATH, expect_commit: str | None = None,
        expect_model_version: str | None = None, timeout: float = 60.0, interval: float = 2.0,
        sleep: Callable[[float], None] = time.sleep) -> float:
    """Run every check against one service.

    Args:
        url: Service address.
        sample_path: Request body to predict.
        expect_commit: Git commit the service must run; ``None`` skips the check.
        expect_model_version: Model version it must serve; ``None`` skips the check.
        timeout: Seconds to wait for the service to become healthy.
        interval: Seconds between health attempts.
        sleep: Wait function, replaceable in tests.

    Returns:
        The sample's prediction.

    Raises:
        FileNotFoundError: If the sample does not exist.
        ValueError: If the address, sample or timing is invalid.
        ConnectionError: If the service stops answering after it was healthy.
        SmokeTestError: If a check fails.
    """
    address = base_url(url)
    sample = load_sample(Path(sample_path))
    health = wait_for_health(address, timeout, interval, sleep=sleep)
    check_health(health, expect_commit, expect_model_version)
    logger.info("Healthy: commit %s, model %s", health.get("commit"), health.get("model_version"))
    prediction = check_prediction(address, sample, health.get("model_version"))
    logger.info("Sample prediction: %.2f", prediction)
    check_rejects_unknown_field(address, sample)
    logger.info("Unknown fields are rejected with 422")
    return prediction


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv: Arguments; ``None`` reads ``sys.argv``.

    Returns:
        The parsed options.

    Raises:
        SystemExit: With code 2 if an option is missing or malformed.
    """
    parser = argparse.ArgumentParser(description="Smoke test a running prediction API.")
    parser.add_argument("--url", required=True, help="Service address, e.g. http://127.0.0.1:8000")
    parser.add_argument("--expect-commit", help="Git commit /health must report")
    parser.add_argument("--expect-model-version", help="Model version /health must report")
    parser.add_argument("--sample", type=Path, default=SAMPLE_PATH, help="Request body to predict")
    parser.add_argument("--timeout", type=float, default=60.0, help="Seconds to wait for /health (default 60)")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between attempts (default 2)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the smoke test from the command line.

    Args:
        argv: Arguments; ``None`` reads ``sys.argv``.

    Returns:
        0 if every check passed, 1 otherwise.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    try:
        run(args.url, args.sample, args.expect_commit, args.expect_model_version, args.timeout, args.interval)
    except (SmokeTestError, ConnectionError, FileNotFoundError, ValueError) as exc:
        logger.error("Smoke test failed: %s", exc)
        return 1
    logger.info("Smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
