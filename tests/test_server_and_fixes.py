import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from plimsoll import TrainingRun, check_gradients, diagnose, mlp, mse, train, xor
from plimsoll.datasets import blobs, regression
from plimsoll.nn import Dense
from plimsoll.server import create_server
from plimsoll.tensor import Tensor


def _request(url: str, *, method: str = "GET", body: dict | None = None) -> tuple[int, str, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8"), dict(resp.headers)
    except HTTPError as err:
        return err.code, err.read().decode("utf-8"), dict(err.headers)


@pytest.fixture
def live_server():
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# -- Regression tests for core library fixes ---------------------------------


def test_diagnose_catches_mid_series_nan_gradient():
    run = TrainingRun(
        losses=[1.0, 0.9, 0.8, 0.7],
        gradient_norms={"layer0.weight": [0.5, float("nan"), 1.0, 1.0]},
        zero_grad_fraction={"layer0.weight": [0.0, 0.0, 0.0, 0.0]},
    )
    report = diagnose(run)
    assert report.verdict == "overload"
    exploding = next(c for c in report.checks if c.name == "exploding:layer0.weight")
    assert not exploding.ok
    assert "nan" in exploding.detail.lower()
    # Serialisation must remain strict RFC-8259 JSON (no bare NaN/Inf tokens)
    encoded = json.dumps(report.to_dict(), allow_nan=False)
    assert "verdict" in json.loads(encoded)


def test_diagnose_handles_empty_zero_grad_list_and_empty_losses():
    run = TrainingRun(
        losses=[],
        gradient_norms={"layer0.weight": []},
        zero_grad_fraction={"layer0.weight": []},
    )
    report = diagnose(run)
    assert report.verdict == "caution"
    assert any(c.name == "non_empty" and not c.ok for c in report.checks)
    assert report.to_dict()["gradient_norms"]["layer0.weight"]["zero_fraction"] == 0.0
    assert "layer0.weight" in report.text()


def test_diagnose_handles_negative_loss_plateau_correctly():
    # Loss is improving (getting more negative: -1 -> -5)
    run = TrainingRun(
        losses=[-1.0, -1.5, -2.0, -3.0, -4.0, -5.0],
        gradient_norms={"w": [0.5] * 6},
        zero_grad_fraction={"w": [0.0] * 6},
    )
    report = diagnose(run)
    plateau = next(c for c in report.checks if c.name == "no_plateau")
    assert plateau.ok and plateau.value is not None and plateau.value > 0


def test_diagnose_validates_thresholds():
    run = TrainingRun(losses=[1.0, 0.5])
    with pytest.raises(ValueError):
        diagnose(run, vanishing=10.0, exploding=1.0)
    with pytest.raises(ValueError):
        diagnose(run, dead_fraction=1.5)
    with pytest.raises(ValueError):
        diagnose(run, exploding=0.0)


def test_check_gradients_works_on_non_contiguous_tensor():
    base = np.arange(1, 7, dtype=float).reshape(2, 3).T  # non-contiguous view
    assert not base.flags["C_CONTIGUOUS"]
    param = Tensor(base, requires_grad=True)
    result = check_gradients(lambda: (param * param * 0.5).sum(), {"p": param})
    assert result.ok
    assert result.params[0].max_abs_error < 1e-6


def test_check_gradients_restores_weights_on_exception():
    param = Tensor(np.array([[2.0, 3.0]]), requires_grad=True)
    original = param.data.copy()
    calls = 0

    def flaky() -> Tensor:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom")
        return (param * param).sum()

    with pytest.raises(RuntimeError, match="boom"):
        check_gradients(flaky, {"p": param})
    assert np.array_equal(param.data, original)


def test_tensor_deep_graph_backward_does_not_hit_recursion_limit():
    x = Tensor([1.0], requires_grad=True)
    y = x
    for _ in range(1500):
        y = y + 1.0
    y.backward()
    assert x.grad[0] == pytest.approx(1.0)


def test_tensor_rtruediv_and_tuple_mean_and_pow_zero_grad():
    x = Tensor([[2.0, 4.0], [1.0, 5.0]], requires_grad=True)
    loss = (1.0 / x).mean(axis=(0, 1))
    loss.backward()
    expected = -(1.0 / (x.data**2)) / x.data.size
    assert np.allclose(x.grad, expected)

    z = Tensor([0.0, 2.0], requires_grad=True)
    out = (z**0.5) * Tensor([0.0, 1.0])
    out.sum().backward()
    assert np.isfinite(z.grad).all()
    assert z.grad[0] == 0.0


def test_clip_norm_stabilizes_aggressive_xor_training():
    features, targets = xor()
    unclipped = train(
        mlp(2, [8, 8], 1, np.random.default_rng(0)),
        mse,
        features,
        targets,
        steps=250,
        learning_rate=1.0,
    )
    assert diagnose(unclipped).verdict == "overload"
    clipped = train(
        mlp(2, [8, 8], 1, np.random.default_rng(0)),
        mse,
        features,
        targets,
        steps=400,
        learning_rate=1.0,
        clip_norm=0.5,
    )
    assert diagnose(clipped).verdict == "safe"


def test_every_ui_preset_matches_its_expected_verdict(live_server):
    status, body, _ = _request(f"{live_server}/api/meta")
    assert status == 200
    presets = json.loads(body)["presets"]
    for preset in presets:
        s, resp_body, _ = _request(f"{live_server}/api/run", method="POST", body=preset)
        assert s == 200
        actual = json.loads(resp_body)["report"]["verdict"]
        expected = preset["expected"]
        assert actual == expected, f"{preset['id']}: expected {expected}, got {actual}"


def test_input_validation_across_modules():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        Dense(0, 4, rng)
    with pytest.raises(ValueError):
        mlp(2, [0], 1, rng)
    with pytest.raises(ValueError):
        blobs(rng, per_class=0)
    with pytest.raises(ValueError):
        regression(rng, n=10, noise=-0.1)
    features, targets = xor()
    model = mlp(2, [4], 1, rng)
    with pytest.raises(ValueError):
        train(model, mse, features, targets[:2])


# -- HTTP Server & UI API tests ----------------------------------------------


def test_server_serves_static_ui_with_security_headers(live_server):
    status, body, headers = _request(f"{live_server}/")
    assert status == 200
    assert "plimsoll" in body
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert headers.get("X-Frame-Options") == "DENY"
    assert "Content-Security-Policy" in headers

    for asset in ("/styles.css", "/app.js", "/favicon.svg"):
        s, _, _ = _request(f"{live_server}{asset}")
        assert s == 200


def test_server_health_and_meta(live_server):
    status, body, _ = _request(f"{live_server}/api/health")
    assert status == 200
    assert json.loads(body)["status"] == "ok"

    status, body, _ = _request(f"{live_server}/api/meta")
    assert status == 200
    meta = json.loads(body)
    assert set(meta["datasets"]) == {"blobs", "regression", "xor"}
    assert meta["presets"]


def test_server_run_and_validation(live_server):
    status, body, _ = _request(
        f"{live_server}/api/run",
        method="POST",
        body={"dataset": "xor", "hidden": [8, 8], "steps": 400, "lr": 0.3, "seed": 0},
    )
    assert status == 200
    data = json.loads(body)
    assert data["report"]["verdict"] == "safe"
    assert len(data["series"]["losses"]) == 400

    # Diverging run must still return valid JSON
    status, body, _ = _request(
        f"{live_server}/api/run",
        method="POST",
        body={"dataset": "xor", "hidden": [8, 8], "steps": 40, "lr": 20.0, "seed": 0},
    )
    assert status == 200
    bad = json.loads(body)
    assert bad["report"]["verdict"] == "overload"

    # Invalid dataset returns 400
    status, body, _ = _request(
        f"{live_server}/api/run",
        method="POST",
        body={"dataset": "not-real"},
    )
    assert status == 400
    assert "error" in json.loads(body)


def test_server_gradcheck_and_simulated_bug(live_server):
    status, body, _ = _request(
        f"{live_server}/api/gradcheck",
        method="POST",
        body={"dataset": "xor", "hidden": [4], "simulate_bug": False},
    )
    assert status == 200
    assert json.loads(body)["result"]["ok"] is True

    status, body, _ = _request(
        f"{live_server}/api/gradcheck",
        method="POST",
        body={"dataset": "xor", "hidden": [4], "simulate_bug": True},
    )
    assert status == 200
    assert json.loads(body)["result"]["ok"] is False


def test_server_diagnose_custom_json_with_nan(live_server):
    status, body, _ = _request(
        f"{live_server}/api/diagnose",
        method="POST",
        body={
            "losses": [1.0, 0.9, "NaN"],
            "gradient_norms": {"layer0.weight": [0.1, 2.0, "Infinity"]},
            "zero_grad_fraction": {"layer0.weight": [0.0, 0.0, 0.0]},
        },
    )
    assert status == 200
    data = json.loads(body)
    assert data["report"]["verdict"] == "overload"
    assert data["meta"]["non_finite_step"] == 2
    assert data["series"]["loss_tags"][2] == "nan"
    assert data["series"]["gradient_tags"]["layer0.weight"][2] == "inf"


def test_server_blocks_path_traversal_and_unknown_routes(live_server):
    status, _, _ = _request(f"{live_server}/../../pyproject.toml")
    assert status == 404
    status, _, _ = _request(f"{live_server}/api/does-not-exist", method="POST", body={})
    assert status == 404


def test_head_requests_match_get_headers_without_a_body(live_server):
    for path in ("/", "/api/meta", "/api/health", "/styles.css"):
        status, body, headers = _request(f"{live_server}{path}")
        head_status, head_body, head_headers = _request(f"{live_server}{path}", method="HEAD")
        assert status == head_status == 200
        assert body
        assert head_body == ""
        assert head_headers.get("Content-Type") == headers.get("Content-Type")
        assert head_headers.get("Content-Length") == headers.get("Content-Length")
        assert head_headers.get("X-Content-Type-Options") == "nosniff"

    status, body, headers = _request(f"{live_server}/api/missing")
    head_status, head_body, head_headers = _request(f"{live_server}/api/missing", method="HEAD")
    assert status == head_status == 404
    assert head_body == ""
    assert head_headers.get("Content-Length") == headers.get("Content-Length")
    status, head_body, _ = _request(f"{live_server}/static-missing.js", method="HEAD")
    assert status == 404
    assert head_body == ""
