"""Local HTTP server for the interactive plimsoll UI.

Zero external dependencies: built strictly on Python's standard library so
``plimsoll ui`` works in any environment where plimsoll is installed.
"""

from __future__ import annotations

import json
import math
import mimetypes
import os
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import __version__
from .cli import build
from .datasets import DATASETS
from .diagnostics import VERDICTS, _json_safe, check_gradients, diagnose
from .tensor import Tensor, as_tensor
from .train import TrainingRun, train

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_FILES: dict[str, str] = {
    "/": "index.html",
    "/index.html": "index.html",
    "/styles.css": "styles.css",
    "/app.js": "app.js",
    "/favicon.svg": "favicon.svg",
}

MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_STEPS = 5000
MAX_LAYERS = 12
MAX_LAYER_WIDTH = 128

PRESETS: list[dict[str, Any]] = [
    {
        "id": "healthy_xor",
        "label": "Healthy XOR",
        "expected": "safe",
        "description": "Balanced learning rate converges cleanly to ~2.8e-6.",
        "dataset": "xor",
        "hidden": [8, 8],
        "steps": 400,
        "lr": 0.3,
        "momentum": 0.0,
        "clip_norm": None,
        "seed": 0,
    },
    {
        "id": "diverging_overload",
        "label": "Diverging LR",
        "expected": "overload",
        "description": "High learning rate causes exploding loss and non-finite failure.",
        "dataset": "xor",
        "hidden": [8, 8],
        "steps": 40,
        "lr": 20.0,
        "momentum": 0.0,
        "clip_norm": None,
        "seed": 0,
    },
    {
        "id": "clipped_recovery",
        "label": "Clipped Recovery",
        "expected": "safe",
        "description": "Without clipping lr=1.0 overloads; clip_norm=0.5 keeps it safe.",
        "dataset": "xor",
        "hidden": [8, 8],
        "steps": 400,
        "lr": 1.0,
        "momentum": 0.0,
        "clip_norm": 0.5,
        "seed": 0,
    },
    {
        "id": "dead_relu",
        "label": "Dead ReLUs",
        "expected": "caution",
        "description": "Oversized clipped steps knock ReLUs permanently to zero gradient.",
        "dataset": "xor",
        "hidden": [8, 8],
        "steps": 250,
        "lr": 2.0,
        "momentum": 0.0,
        "clip_norm": 1.0,
        "seed": 0,
    },
    {
        "id": "stuck_plateau",
        "label": "Stalled / Plateau",
        "expected": "caution",
        "description": "Tiny learning rate stalls progress and triggers plateau caution.",
        "dataset": "xor",
        "hidden": [8, 8],
        "steps": 200,
        "lr": 1e-6,
        "momentum": 0.0,
        "clip_norm": None,
        "seed": 0,
    },
    {
        "id": "blobs_ce",
        "label": "Blobs (Cross-Entropy)",
        "expected": "safe",
        "description": "3-class Gaussian clusters trained with shifted softmax cross-entropy.",
        "dataset": "blobs",
        "hidden": [10],
        "steps": 200,
        "lr": 0.2,
        "momentum": 0.0,
        "clip_norm": None,
        "seed": 1,
    },
    {
        "id": "noisy_regression",
        "label": "Noisy Regression",
        "expected": "safe",
        "description": "Fits y = 2x - 1 with Gaussian noise using MSE loss.",
        "dataset": "regression",
        "hidden": [8],
        "steps": 150,
        "lr": 0.05,
        "momentum": 0.0,
        "clip_norm": None,
        "seed": 0,
    },
]

MODULES: list[dict[str, str]] = [
    {
        "name": "tensor.py",
        "role": "Reverse-mode autodiff over NumPy with iterative topological backprop.",
    },
    {
        "name": "nn.py",
        "role": "Seeded Dense layers (linear, relu, tanh), Sequential stack, and mlp builder.",
    },
    {
        "name": "train.py",
        "role": "Full-batch training loop with momentum and optional global-norm clipping.",
    },
    {
        "name": "diagnostics.py",
        "role": "7 health checks, 3 verdicts, finite-difference gradcheck, JSON-safe reports.",
    },
    {
        "name": "datasets.py",
        "role": "Built-in reproducible datasets: xor, blobs, and regression.",
    },
    {
        "name": "cli.py",
        "role": "Commands: plimsoll check, plimsoll gradcheck, and plimsoll ui.",
    },
    {
        "name": "server.py",
        "role": "Stdlib HTTP server powering this interactive diagnostic dashboard.",
    },
]


def _parse_int(
    payload: dict[str, Any], key: str, default: int, *, low: int, high: int
) -> int:
    raw = payload.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{key} must be an integer")
    value = int(raw)
    if value != raw:
        raise ValueError(f"{key} must be an integer")
    if value < low or value > high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return value


def _parse_float(
    payload: dict[str, Any],
    key: str,
    default: float,
    *,
    low: float | None = None,
    high: float | None = None,
    strict_low: bool = False,
) -> float:
    raw = payload.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{key} must be a number")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    if low is not None:
        if strict_low and value <= low:
            raise ValueError(f"{key} must be greater than {low}")
        if not strict_low and value < low:
            raise ValueError(f"{key} must be at least {low}")
    if high is not None and value > high:
        raise ValueError(f"{key} must be at most {high}")
    return value


def _parse_hidden(raw: Any, default: list[int]) -> list[int]:
    if raw is None:
        return list(default)
    if not isinstance(raw, list) or not raw:
        raise ValueError("hidden must be a non-empty list of positive integers")
    if len(raw) > MAX_LAYERS:
        raise ValueError(f"hidden may contain at most {MAX_LAYERS} layers")
    parsed: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or int(item) != item:
            raise ValueError("hidden layer sizes must be integers")
        width = int(item)
        if width < 1 or width > MAX_LAYER_WIDTH:
            raise ValueError(f"hidden layer widths must be between 1 and {MAX_LAYER_WIDTH}")
        parsed.append(width)
    return parsed


def _parse_thresholds(raw: Any) -> dict[str, float]:
    if raw is None:
        return {
            "vanishing": 1e-7,
            "exploding": 1e3,
            "dead_fraction": 0.9,
            "plateau_tolerance": 1e-3,
        }
    if not isinstance(raw, dict):
        raise ValueError("thresholds must be an object")
    vanishing = _parse_float(raw, "vanishing", 1e-7, low=0.0)
    exploding = _parse_float(raw, "exploding", 1e3, low=0.0, strict_low=True)
    if vanishing > exploding:
        raise ValueError("vanishing threshold must not exceed exploding threshold")
    dead_fraction = _parse_float(raw, "dead_fraction", 0.9, low=0.0, high=1.0)
    plateau_tolerance = _parse_float(raw, "plateau_tolerance", 1e-3, low=0.0)
    return {
        "vanishing": vanishing,
        "exploding": exploding,
        "dead_fraction": dead_fraction,
        "plateau_tolerance": plateau_tolerance,
    }


def _to_run_float(value: Any) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, bool):
        raise ValueError("series values must be numeric")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"nan", "null", ""}:
            return float("nan")
        if token in {"inf", "+inf", "infinity", "+infinity"}:
            return float("inf")
        if token in {"-inf", "-infinity"}:
            return float("-inf")
        return float(value)
    raise ValueError("series values must be numeric or NaN/Infinity strings")


def _encode_series(values: list[float]) -> tuple[list[float | None], list[str | None]]:
    clean: list[float | None] = []
    tags: list[str | None] = []
    for value in values:
        number = float(value)
        if math.isfinite(number):
            clean.append(number)
            tags.append(None)
        elif math.isnan(number):
            clean.append(None)
            tags.append("nan")
        elif number > 0:
            clean.append(None)
            tags.append("inf")
        else:
            clean.append(None)
            tags.append("-inf")
    return clean, tags


def _build_check_cli(
    dataset: str,
    hidden: list[int],
    steps: int,
    lr: float,
    momentum: float,
    clip_norm: float | None,
    seed: int,
    thresholds: dict[str, float],
) -> str:
    hidden_str = " ".join(str(width) for width in hidden)
    parts = [
        "plimsoll check",
        f"--dataset {dataset}",
        f"--hidden {hidden_str}",
        f"--steps {steps}",
        f"--lr {lr:g}",
    ]
    if momentum:
        parts.append(f"--momentum {momentum:g}")
    if clip_norm is not None:
        parts.append(f"--clip-norm {clip_norm:g}")
    if seed:
        parts.append(f"--seed {seed}")
    if thresholds["vanishing"] != 1e-7:
        parts.append(f"--vanishing {thresholds['vanishing']:g}")
    if thresholds["exploding"] != 1e3:
        parts.append(f"--exploding {thresholds['exploding']:g}")
    if thresholds["dead_fraction"] != 0.9:
        parts.append(f"--dead-fraction {thresholds['dead_fraction']:g}")
    if thresholds["plateau_tolerance"] != 1e-3:
        parts.append(f"--plateau-tolerance {thresholds['plateau_tolerance']:g}")
    return " ".join(parts)


def _format_report_response(
    report: Any,
    meta: dict[str, Any],
) -> dict[str, Any]:
    losses_clean, loss_tags = _encode_series(report.losses)
    finite_losses = [v for v in report.losses if math.isfinite(v)]
    first_bad = next((i for i, tag in enumerate(loss_tags) if tag is not None), None)
    grad_clean: dict[str, list[float | None]] = {}
    grad_tags: dict[str, list[str | None]] = {}
    for name, values in sorted(report.gradient_norms.items()):
        c, t = _encode_series(values)
        grad_clean[name] = c
        grad_tags[name] = t
    dead_clean: dict[str, list[float | None]] = {}
    for name, values in sorted(report.zero_grad_fraction.items()):
        c, _ = _encode_series(values)
        dead_clean[name] = c
    return {
        "report": report.to_dict(),
        "text": report.text(),
        "series": {
            "losses": losses_clean,
            "loss_tags": loss_tags,
            "gradient_norms": grad_clean,
            "gradient_tags": grad_tags,
            "zero_grad_fraction": dead_clean,
        },
        "meta": {
            **meta,
            "best_loss": _json_safe(min(finite_losses)) if finite_losses else None,
            "non_finite_step": first_bad,
        },
    }


def handle_meta() -> dict[str, Any]:
    return {
        "version": __version__,
        "datasets": sorted(DATASETS),
        "verdicts": list(VERDICTS),
        "defaults": {
            "dataset": "xor",
            "hidden": [8, 8],
            "steps": 400,
            "lr": 0.3,
            "momentum": 0.0,
            "clip_norm": None,
            "seed": 0,
            "thresholds": {
                "vanishing": 1e-7,
                "exploding": 1e3,
                "dead_fraction": 0.9,
                "plateau_tolerance": 1e-3,
            },
        },
        "limits": {
            "max_steps": MAX_STEPS,
            "max_layers": MAX_LAYERS,
            "max_layer_width": MAX_LAYER_WIDTH,
        },
        "presets": PRESETS,
        "modules": MODULES,
    }


def handle_run(payload: dict[str, Any]) -> dict[str, Any]:
    dataset = str(payload.get("dataset", "xor"))
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    hidden = _parse_hidden(payload.get("hidden"), [8, 8])
    steps = _parse_int(payload, "steps", 400, low=0, high=MAX_STEPS)
    lr = _parse_float(payload, "lr", 0.3, low=0.0, high=1e4)
    momentum = _parse_float(payload, "momentum", 0.0, low=0.0, high=1.0)
    seed = _parse_int(payload, "seed", 0, low=0, high=2**31 - 1)
    clip_raw = payload.get("clip_norm")
    clip_norm = (
        None
        if clip_raw is None or clip_raw == ""
        else _parse_float({"clip_norm": clip_raw}, "clip_norm", 1.0, low=0.0, strict_low=True)
    )
    thresholds = _parse_thresholds(payload.get("thresholds"))

    started = time.perf_counter()
    model, loss_fn, features, targets = build(dataset, hidden, seed)
    run = train(
        model,
        loss_fn,
        features,
        targets,
        steps=steps,
        learning_rate=lr,
        momentum=momentum,
        clip_norm=clip_norm,
    )
    report = diagnose(run, **thresholds)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return _format_report_response(
        report,
        {
            "dataset": dataset,
            "hidden": hidden,
            "steps": steps,
            "lr": lr,
            "momentum": momentum,
            "clip_norm": clip_norm,
            "seed": seed,
            "parameter_count": model.parameter_count(),
            "loss_name": "softmax_cross_entropy" if dataset == "blobs" else "mse",
            "duration_ms": elapsed_ms,
            "thresholds": thresholds,
            "cli_command": _build_check_cli(
                dataset, hidden, steps, lr, momentum, clip_norm, seed, thresholds
            ),
        },
    )


def handle_gradcheck(payload: dict[str, Any]) -> dict[str, Any]:
    dataset = str(payload.get("dataset", "xor"))
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    hidden = _parse_hidden(payload.get("hidden"), [4])
    seed = _parse_int(payload, "seed", 0, low=0, high=2**31 - 1)
    eps = _parse_float(payload, "eps", 1e-6, low=0.0, high=1.0, strict_low=True)
    atol = _parse_float(payload, "atol", 1e-6, low=0.0, high=1.0)
    rtol = _parse_float(payload, "rtol", 1e-4, low=0.0, high=1.0)
    max_elements = _parse_int(payload, "max_elements", 8, low=1, high=64)
    simulate_bug = bool(payload.get("simulate_bug", False))

    started = time.perf_counter()
    model, loss_fn, features, targets = build(dataset, hidden, seed)
    inputs = as_tensor(features)
    expected = as_tensor(targets)

    def loss() -> Tensor:
        out = loss_fn(model(inputs), expected)
        if simulate_bug:
            # Detaches the graph from layer0 so analytic gradients vanish to zero.
            return Tensor(out.data.copy())
        return out

    result = check_gradients(
        loss,
        model.parameters(),
        eps=eps,
        atol=atol,
        rtol=rtol,
        max_elements=max_elements,
        seed=seed,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    hidden_str = " ".join(str(width) for width in hidden)
    cli_command = f"plimsoll gradcheck --dataset {dataset} --hidden {hidden_str} --eps {eps:g}"
    if seed:
        cli_command += f" --seed {seed}"

    return {
        "result": result.to_dict(),
        "text": result.text(),
        "meta": {
            "dataset": dataset,
            "hidden": hidden,
            "seed": seed,
            "eps": eps,
            "atol": atol,
            "rtol": rtol,
            "max_elements": max_elements,
            "simulate_bug": simulate_bug,
            "duration_ms": elapsed_ms,
            "cli_command": cli_command,
        },
    }


def handle_diagnose(payload: dict[str, Any]) -> dict[str, Any]:
    raw_losses = payload.get("losses")
    if not isinstance(raw_losses, list):
        raise ValueError("losses must be a JSON array of numbers")
    if len(raw_losses) > 20_000:
        raise ValueError("losses array exceeds maximum supported length (20000)")
    losses = [_to_run_float(v) for v in raw_losses]

    raw_norms = payload.get("gradient_norms", {})
    if not isinstance(raw_norms, dict):
        raise ValueError("gradient_norms must be an object mapping parameter names to arrays")
    gradient_norms: dict[str, list[float]] = {}
    for name, values in raw_norms.items():
        if not isinstance(values, list):
            raise ValueError(f"gradient_norms[{name!r}] must be an array")
        gradient_norms[str(name)] = [_to_run_float(v) for v in values]

    raw_dead = payload.get("zero_grad_fraction", {})
    if not isinstance(raw_dead, dict):
        raise ValueError("zero_grad_fraction must be an object mapping parameter names to arrays")
    zero_grad_fraction: dict[str, list[float]] = {}
    for name, values in raw_dead.items():
        if not isinstance(values, list):
            raise ValueError(f"zero_grad_fraction[{name!r}] must be an array")
        zero_grad_fraction[str(name)] = [_to_run_float(v) for v in values]

    thresholds = _parse_thresholds(payload.get("thresholds"))
    started = time.perf_counter()
    run = TrainingRun(
        losses=losses,
        gradient_norms=gradient_norms,
        zero_grad_fraction=zero_grad_fraction,
        steps=len(losses),
    )
    report = diagnose(run, **thresholds)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return _format_report_response(
        report,
        {
            "source": "custom",
            "steps": len(losses),
            "duration_ms": elapsed_ms,
            "thresholds": thresholds,
        },
    )


class PlimsollRequestHandler(BaseHTTPRequestHandler):
    """Serve static assets and JSON diagnostic API endpoints."""

    server_version = f"plimsoll/{__version__}"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
        )

    def _send_json(self, status: int, body: dict[str, Any], *, head: bool = False) -> None:
        raw = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.end_headers()
        if not head:
            self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            return {}
        try:
            length = int(length_header)
        except ValueError as error:
            raise ValueError("invalid Content-Length header") from error
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"request body exceeds {MAX_BODY_BYTES} bytes")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid JSON payload: {error}") from error
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _serve_get(self, *, head: bool = False) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "version": __version__}, head=head)
            return
        if path == "/api/meta":
            self._send_json(HTTPStatus.OK, handle_meta(), head=head)
            return
        filename = STATIC_FILES.get(path)
        if filename is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"}, head=head)
            return
        target = (STATIC_DIR / filename).resolve()
        if target.parent != STATIC_DIR.resolve() or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "static asset missing"}, head=head)
            return
        data = target.read_bytes()
        content_type, _ = mimetypes.guess_type(target.name)
        if target.suffix == ".svg":
            content_type = "image/svg+xml"
        elif target.suffix == ".js":
            content_type = "application/javascript; charset=utf-8"
        elif target.suffix in {".html", ".css"}:
            content_type = f"{content_type or 'text/plain'}; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self._send_security_headers()
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        self._serve_get()

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve_get(head=True)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        routes = {
            "/api/run": handle_run,
            "/api/gradcheck": handle_gradcheck,
            "/api/diagnose": handle_diagnose,
        }
        handler = routes.get(path)
        if handler is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"})
            return
        try:
            payload = self._read_json()
            result = handler(payload)
        except ValueError as error:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        except Exception:  # pragma: no cover - defensive fallback
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "internal error while running diagnostics"},
            )
            return
        self._send_json(HTTPStatus.OK, result)


class _PlimsollHTTPServer(ThreadingHTTPServer):
    """Prevent silent port-hijacking on Windows where SO_REUSEADDR shares live ports."""

    allow_reuse_address = os.name != "nt"


def create_server(host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to ``(host, port)``."""
    return _PlimsollHTTPServer((host, port), PlimsollRequestHandler)


def serve(host: str = "127.0.0.1", port: int = 8787, *, open_browser: bool = True) -> None:
    """Start the local plimsoll UI server and block until interrupted."""
    server = create_server(host, port)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"plimsoll UI running at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down plimsoll UI", flush=True)
    finally:
        server.server_close()
