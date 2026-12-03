"""Test the release smoke test against a stand-in HTTP service, and its fit with the API contract and deploy.yml."""
import json
import re
import shlex
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from scripts import smoke_test
from scripts.smoke_test import SmokeTestError, main, run

ROOT = Path(__file__).resolve().parent.parent
HEALTH = {"status": "ok", "commit": "abc123", "model_version": "insurance-cost-model:v7"}
PREDICTION = {"prediction": 40402.62, "model_version": "insurance-cost-model:v7"}


class FakeApi:
    """A local HTTP server answering like the prediction API; tests change its answers."""

    def __init__(self):
        """Start the server on a free port with healthy answers."""
        self.health = (200, HEALTH)
        self.predict = (200, PREDICTION)
        self.unknown_field = (422, {"detail": [{"type": "extra_forbidden"}]})
        self.health_failures = 0  # answer 503 this many times first, like a service still starting
        self.bodies = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            """Route /health and /predict to the FakeApi's answers."""

            def log_message(self, *args):
                """Keep the test output quiet."""

            def answer(self, status, body):
                """Send one answer; a ``str`` body is sent as is (not JSON)."""
                raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
                self.send_response(status)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                """Answer /health."""
                if api.health_failures:
                    api.health_failures -= 1
                    return self.answer(503, {"detail": "starting"})
                return self.answer(*api.health)

            def do_POST(self):
                """Answer /predict: 422 if the unknown field is present."""
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.bodies.append(body)
                return self.answer(*(api.unknown_field if smoke_test.UNKNOWN_FIELD in body else api.predict))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        """Stop the server."""
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def api():
    """A running stand-in API."""
    server = FakeApi()
    yield server
    server.close()


def no_wait(seconds):
    """Skip the pause between health attempts."""


# ---------- passing runs ----------

def test_healthy_service_passes(api, caplog):
    """Health, versions, prediction and the 422 check all pass; the sample is sent unchanged."""
    with caplog.at_level("INFO"):
        assert main(["--url", api.url + "/", "--expect-commit", "abc123",
                     "--expect-model-version", "insurance-cost-model:v7"]) == 0
    assert "Smoke test passed" in caplog.text
    sample = json.loads(smoke_test.SAMPLE_PATH.read_text(encoding="utf-8"))
    assert api.bodies == [sample, {**sample, smoke_test.UNKNOWN_FIELD: 1}]


def test_waits_while_the_service_starts(api):
    """503 answers are retried until /health is ready."""
    api.health_failures = 2
    assert run(api.url, timeout=10, interval=0.01, sleep=no_wait) == 40402.62


def test_version_checks_are_optional(api):
    """Rollbacks have no expected model version; the check is skipped."""
    api.health = (200, {**HEALTH, "model_version": "anything"})
    api.predict = (200, {**PREDICTION, "model_version": "anything"})
    assert run(api.url, expect_commit="abc123") == 40402.62


# ---------- failing checks ----------

@pytest.mark.parametrize("health, options, message", [
    ({**HEALTH, "commit": "old"}, {"expect_commit": "abc123"}, "commit 'old', expected 'abc123'"),
    ({**HEALTH, "model_version": "m:v6"}, {"expect_model_version": "insurance-cost-model:v7"},
     "model_version 'm:v6'"),
    ({**HEALTH, "status": "degraded"}, {}, "status is 'degraded'"),
])
def test_wrong_health_fails(api, health, options, message):
    """The service must be ready and run the release's code and model."""
    api.health = (200, health)
    with pytest.raises(SmokeTestError, match=re.escape(message)):
        run(api.url, **options)


@pytest.mark.parametrize("answer, message", [
    ((500, {"detail": "boom"}), "status 500"),
    ((200, "not json"), "status 200: None"),
    ((200, {**PREDICTION, "prediction": None}), "returned None"),
    ((200, {**PREDICTION, "prediction": True}), "returned True"),
    ((200, {**PREDICTION, "prediction": -5.0}), "returned -5.0"),
    ((200, {**PREDICTION, "model_version": "m:v6"}), "used model 'm:v6'"),
])
def test_bad_prediction_fails(api, answer, message):
    """A prediction must be a finite non-negative number from the model /health reports."""
    api.predict = answer
    with pytest.raises(SmokeTestError, match=re.escape(message)):
        run(api.url)


def test_non_finite_prediction_fails(api):
    """NaN (which Python's JSON allows) is not a usable prediction."""
    api.predict = (200, '{"prediction": NaN, "model_version": "insurance-cost-model:v7"}')
    with pytest.raises(SmokeTestError, match="returned nan"):
        run(api.url)


def test_accepting_an_unknown_field_fails(api):
    """A service that ignores the contract fails the release."""
    api.unknown_field = (200, PREDICTION)
    with pytest.raises(SmokeTestError, match="status 200 to an unknown field, expected 422"):
        run(api.url)


def test_never_healthy_times_out(api):
    """A service that never becomes healthy fails after the timeout, with its last answer."""
    api.health_failures = 10**6
    with pytest.raises(SmokeTestError, match=r"not healthy within 0.05 s; last answer: status 503"):
        run(api.url, timeout=0.05, interval=0.01)


def test_unreachable_service_fails(caplog):
    """Nothing listening: the run fails with the connection error, exit code 1."""
    server = FakeApi()
    url = server.url
    server.close()
    with caplog.at_level("ERROR"):
        assert main(["--url", url, "--timeout", "0.05", "--interval", "0.01"]) == 1
    assert "cannot be reached" in caplog.text


@pytest.mark.parametrize("args, message", [
    (["--url", "localhost:8000"], "--url must be an http(s) address"),
    (["--url", "http://127.0.0.1:9", "--timeout", "0"], "--timeout and --interval must be positive"),
])
def test_invalid_options_fail(args, message, caplog):
    """Bad options are reported, not retried."""
    assert main(args) == 1
    assert message in caplog.text


@pytest.mark.parametrize("content, message", [
    (None, "Sample request not found"),
    ("{broken", "is not valid JSON"),
    ("[1, 2]", "must hold one JSON object, got list"),
])
def test_invalid_sample_fails(tmp_path, content, message, caplog):
    """The sample must be one JSON object."""
    sample = tmp_path / "sample.json"
    if content is not None:
        sample.write_text(content, encoding="utf-8")
    assert main(["--url", "http://127.0.0.1:9", "--sample", str(sample)]) == 1
    assert message in caplog.text


# ---------- integration: config.yaml contract -> sample, smoke_test -> deploy.yml ----------

def test_sample_request_follows_the_api_contract():
    """The sample has exactly the predictors, inside the ranges and allowed levels of config.yaml."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    sample = json.loads(smoke_test.SAMPLE_PATH.read_text(encoding="utf-8"))
    assert set(sample) == set(cfg["data"]["numeric"]) | set(cfg["data"]["categorical"])
    for column, (low, high) in cfg["validation"]["ranges"].items():
        if column in sample:
            assert (low is None or sample[column] >= low) and (high is None or sample[column] <= high)
    for column, levels in cfg["validation"]["allowed_values"].items():
        assert sample[column] in levels
    for column in cfg["data"].get("integer") or []:
        assert isinstance(sample[column], int)


def deploy_invocations():
    """Return the smoke test argument lists in deploy.yml, with shell variables filled in."""
    text = (ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8").replace("\\\n", " ")
    calls = re.findall(r"python3? scripts/smoke_test\.py(.*)", text)
    values = {"SHA": "abc123", "MODEL_VERSION": "m:v7", "SERVICE_URL": "https://api.example.com"}
    filled = [re.sub(r"\$\{MODEL_VERSION:\+([^}]*)\}", r"\1", call) for call in calls]
    filled = [re.sub(r'"?\$(\w+)"?', lambda match: values[match.group(1)], call) for call in filled]
    return [shlex.split(call) for call in filled]


def test_deploy_workflow_calls_match_the_options():
    """Both deploy.yml calls (container and live service) use options the script accepts."""
    invocations = deploy_invocations()
    assert len(invocations) == 2
    for argv in invocations:
        args = smoke_test.parse_args(argv)
        assert args.expect_commit == "abc123" and args.timeout > 0
