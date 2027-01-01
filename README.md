# plimsoll

**A training run that diverges at step 8,000 has usually been telling you since step 200.** `plimsoll` reads the loss curve, the per-layer gradient norms and the zero-gradient share, and returns a verdict before you spend another hour of compute: `SAFE`, `CAUTION` or `OVERLOAD`.

The finite-difference check agrees with the analytic gradients to **1.3e-09 relative error** on a two-layer MLP, in one command, and the same run produces the verdict:

```console
pip install plimsoll-loadline
plimsoll gradcheck
plimsoll check --json
```

`plimsoll` monitors the numbers a training run produces — the loss curve, per-layer gradient norms, and zero-gradient share — and returns an actionable verdict (`SAFE`, `CAUTION`, or `OVERLOAD`) before you spend another hour of compute.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-163042.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-0b8a62.svg)](https://github.com/Tuhin-SnapD/plimsoll/blob/main/LICENSE)
[![Runtime: NumPy only](https://img.shields.io/badge/runtime-NumPy%20only-1f6fb2.svg)](https://github.com/Tuhin-SnapD/plimsoll/blob/main/pyproject.toml)
[![CI](https://github.com/Tuhin-SnapD/plimsoll/actions/workflows/ci.yml/badge.svg)](https://github.com/Tuhin-SnapD/plimsoll/actions/workflows/ci.yml)

Named after the load line painted on a ship's hull: one mark you can read at a glance that says how much load the structure is carrying, and when it is too much.

![plimsoll interactive web UI showing the Hull Load Line gauge, presets, configuration controls, KPIs, and loss curve](https://raw.githubusercontent.com/Tuhin-SnapD/plimsoll/main/docs/assets/ui-overview.png)

---

## Highlights

- **Interactive local web UI (`plimsoll ui`)** — zero extra dependencies, zero CDN assets, works completely offline with inline SVG charts, light/dark themes, and one-click failure scenarios.
- **7 concrete health checks & 3 verdicts** — distinguishes numerical failures (`OVERLOAD`) from learning problems (`CAUTION`) and healthy runs (`SAFE`), while suppressing false gradient alarms once a run has converged.
- **Finite-difference gradient checker** — verifies analytic `backward()` gradients against central finite differences on non-contiguous or contiguous tensors without corrupting weights on failure.
- **Bring your own training run** — diagnose metrics from PyTorch, JAX, or any custom loop via Python (`TrainingRun`) or the UI's JSON importer (including `"NaN"` and `"Infinity"` strings).
- **CI-ready CLI** — `--strict` exits `1` whenever the verdict is not `safe`; `--json` always emits strict RFC-8259 JSON (`NaN`/`Inf` serialized as `null`).
- **Tiny, readable core** — built strictly on Python stdlib + NumPy with iterative topological backprop (no recursion limit issues on deep graphs) and optional global-norm gradient clipping.

---

## Quickstart

Requires **Python 3.10+**. No GPU, no PyTorch, no Node build step.

```console
git clone https://github.com/Tuhin-SnapD/plimsoll.git
cd plimsoll
pip install -e ".[dev]"
```

Launch the interactive diagnostic UI:

```console
plimsoll ui
# plimsoll UI running at http://127.0.0.1:8787/ (Ctrl+C to stop)
```

Or run directly from the CLI:

```console
plimsoll check --dataset xor --steps 400 --lr 0.3
```

```console
plimsoll: numerical health - SAFE
  loss      2.806e-01 -> 2.827e-06 over 400 steps
  grad      layer0.bias: last 2.15e-03, max 5.23e-01, zero 25%
  grad      layer0.weight: last 2.13e-03, max 5.18e-01, zero 50%
  ...
  ok        finite: loss stayed finite
  ok        not_diverging: last 2.827e-06 against best 2.827e-06
  ok        converging: 2.806e-01 -> 2.827e-06
  ok        no_plateau: flat because the loss has already converged
  ...
```

---

## Interactive Web UI

`plimsoll ui` starts a hardened local `ThreadingHTTPServer` bound to `127.0.0.1:8787` with security headers (`CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`), strict body/parameter validation, and Windows port-sharing protection (`allow_reuse_address = os.name != "nt"`).

| Tab | What you can do |
| --- | --- |
| **Training Lab** | Run seeded experiments across `xor`, `blobs`, and `regression`; tune layers, steps, learning rate, momentum, optional `clip_norm`, and diagnostic thresholds; inspect interactive loss, per-layer gradient norm, and zero-gradient charts; filter the check matrix; copy CLI commands, Python snippets, or download RFC-8259 JSON reports. |
| **Gradient Check** | Run central finite-difference verification per parameter tensor (`eps`, `atol`, `rtol`, sample count, seed) with error bars, or toggle **Simulate broken backward()** to see a detached computation graph caught immediately. |
| **Diagnose JSON** | Paste metrics from any external training loop (`losses`, `gradient_norms`, `zero_grad_fraction`, optional `thresholds`) or load one-click samples (`Healthy`, `NaN Loss`, `Exploding Grad`, `Dead ReLU`). |
| **How It Works** | Browse every check, severity level, repository module, scope limitation, and CI smoke-test command. |

### Built-in Scenarios

Each preset in the Training Lab is verified by the test suite to match its expected verdict:

| Preset | Config | Verdict | What it demonstrates |
| --- | --- | --- | --- |
| **Healthy XOR** | `xor`, `[8, 8]`, `steps=400`, `lr=0.3` | `SAFE` | Converges cleanly to `~2.83e-6`. |
| **Diverging LR** | `xor`, `[8, 8]`, `steps=40`, `lr=20` | `OVERLOAD` | Loss blows up past `1e+129`. |
| **Clipped Recovery** | `xor`, `[8, 8]`, `steps=400`, `lr=1.0`, `clip_norm=0.5` | `SAFE` | Same `lr=1.0` overloads without clipping; clipping stabilizes updates. |
| **Dead ReLUs** | `xor`, `[8, 8]`, `steps=250`, `lr=2.0`, `clip_norm=1.0` | `CAUTION` | Aggressive steps push ReLUs permanently to zero gradient. |
| **Stalled / Plateau** | `xor`, `[8, 8]`, `steps=200`, `lr=1e-6` | `CAUTION` | Negligible updates trigger `no_plateau`. |
| **Blobs (Cross-Entropy)** | `blobs`, `[10]`, `steps=200`, `lr=0.2`, `seed=1` | `SAFE` | 3-class clusters trained with shifted softmax cross-entropy. |
| **Noisy Regression** | `regression`, `[8]`, `steps=150`, `lr=0.05` | `SAFE` | Fits `y = 2x - 1` with Gaussian noise using MSE loss. |

---

## A run it actually did

The first real run was PricePilot's price-ratio model: seven features per product — cost, selling
price, stock, units sold, rating, category code, demand forecast — predicting the selling-to-cost
ratio that a price optimiser should charge.

The model it replaced was not a fit. `MLPriceOptimizer` trained a fallback regressor whose `predict`
returns the mean of the feature row, through a scaler that averaged all seven columns into one
number. On a held-out sample of 24 products that scores **R² -133.25** — worse than answering with
the average — and for the repo's own sample product it produces a ratio of **-0.56**, a price of
-28.12 on a cost of 50.

The replacement is a gradient-descent least-squares fit, standardised per column, instrumented with
`plimsoll.train` and `plimsoll.diagnose`:

```text
plimsoll: numerical health - SAFE
  loss      3.811e+00 -> 1.667e-03 over 600 steps
  grad      demand.bias: last 1.85e-15, max 3.70e+00, zero 0%
  grad      demand.weight: last 1.17e-03, max 1.27e+00, zero 0%
  ok        no_plateau: flat because the loss has already converged
  ok        vanishing:demand.bias: mean gradient 1.86e-15, small because the loss has converged
```

96 products, 600 epochs, R² 0.945 on the 24 held out.

What it flagged, and why the wording matters: three checks came back `ok` *because the loss had
converged* rather than because they were measured inside their limits. The bias gradient had fallen
to 1.86e-15 and the last fifth of the loss curve was flat — the two things that also describe a
collapsed model. The report says which one it is by looking at the loss, and here it was convergence:
3.81 down to 0.00167, still falling, nothing near the 1e3 ceiling. Without that distinction a
converged run and a dead one print the same small numbers.

What it does not tell you: 0.945 is not 1.0 because the ratio is roughly a log function of cost and a
linear model cannot bend. The verdict says the fit is healthy; it does not say the model is the right
shape. Those are different questions, and only the first one is a load line.

## What It Catches

| Check | Severity | Meaning |
| --- | --- | --- |
| `finite` | `OVERLOAD` | The loss became `NaN` or `Inf`, reporting the exact step index. |
| `not_diverging` | `OVERLOAD` | The final loss is far above its best value and above its initial value. |
| `exploding:<param>` | `OVERLOAD` | A parameter's gradient norm exceeded the ceiling or became non-finite. |
| `converging` | `CAUTION` | The final loss is not lower than the initial loss. |
| `no_plateau` | `CAUTION` | The loss stopped improving well before the end (ignored once converged). |
| `vanishing:<param>` | `CAUTION` | Mean gradient norm over the last tenth fell below the floor (ignored once converged). |
| `dead:<param>` | `CAUTION` | Share of exactly-zero gradient entries exceeded the threshold (ignored once converged). |
| `non_empty` | `CAUTION` | No training steps were recorded. |

A run is `SAFE` when all checks pass, `CAUTION` for learning issues only, and `OVERLOAD` if any of `finite`, `not_diverging`, or `exploding` fails.

---

## CLI Reference

```console
# Diagnose a training run
plimsoll check --dataset xor --hidden 8 8 --steps 400 --lr 0.3
plimsoll check --dataset blobs --json
plimsoll check --lr 20 --strict                         # exits 1 when verdict != safe
plimsoll check --lr 1 --clip-norm 0.5 --steps 400 --strict
plimsoll check --vanishing 1e-5 --exploding 100 --dead-fraction 0.8 --plateau-tolerance 1e-4

# Verify autodiff gradients against central finite differences
plimsoll gradcheck --dataset regression --hidden 4 --eps 1e-6
plimsoll gradcheck --dataset xor --json

# Launch the interactive web UI
plimsoll ui --host 127.0.0.1 --port 8787
plimsoll ui --port 8787 --no-browser
```

`plimsoll check --strict` makes training smoke tests fail CI immediately on divergence, non-finite losses, or exploding gradients. Invalid arguments exit cleanly with code `2`.

---

## Python API

### Train and diagnose

```python
import numpy as np
from plimsoll import diagnose, mlp, mse, train, xor

features, targets = xor()
model = mlp(2, [8, 8], 1, np.random.default_rng(0))
run = train(
    model,
    mse,
    features,
    targets,
    steps=400,
    learning_rate=0.3,
    momentum=0.0,
    clip_norm=None,  # optional global-norm gradient clipping
)

report = diagnose(
    run,
    vanishing=1e-7,
    exploding=1e3,
    dead_fraction=0.9,
    plateau_tolerance=1e-3,
)
print(report.verdict)            # "safe" | "caution" | "overload"
print(report.converged)          # True
print(report.text())             # formatted CLI report
print(report.to_dict()["loss"])  # JSON-safe dict (NaN/Inf -> None)
```

### Diagnose your own training loop

Any framework works — construct a `TrainingRun` with `losses`, `gradient_norms`, and `zero_grad_fraction`:

```python
from plimsoll import TrainingRun, diagnose

run = TrainingRun(
    losses=[1.0, 0.7, 0.4, 0.15, 0.03],
    gradient_norms={"encoder.weight": [0.8, 0.6, 0.4, 0.2, 0.08]},
    zero_grad_fraction={"encoder.weight": [0.05, 0.08, 0.1, 0.12, 0.15]},
)
report = diagnose(run)
```

### Verify gradients

```python
import numpy as np
from plimsoll import as_tensor, check_gradients, mlp, mse, xor

features, targets = xor()
model = mlp(2, [4], 1, np.random.default_rng(0))
inputs, expected = as_tensor(features), as_tensor(targets)

result = check_gradients(
    lambda: mse(model(inputs), expected),
    model.parameters(),
    eps=1e-6,
    atol=1e-6,
    rtol=1e-4,
    max_elements=8,
)
print(result.ok)      # True
print(result.text())
```

---

## Local HTTP API

When `plimsoll ui` is running, the server exposes these JSON endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness check returning `{"status": "ok", "version": ...}`. |
| `GET` | `/api/meta` | Version, datasets, verdicts, defaults, limits, presets, and module map. |
| `POST` | `/api/run` | Train a seeded MLP, diagnose it, and return report, text, series, and CLI command. |
| `POST` | `/api/gradcheck` | Run finite-difference gradient checking (supports `simulate_bug: true`). |
| `POST` | `/api/diagnose` | Diagnose a custom JSON `TrainingRun` (accepts `"NaN"` / `"Infinity"` strings). |

---

## Scope & Limitations

- Not a deep-learning framework — the included NumPy autodiff exists so diagnostics and demos work with zero framework install.
- Does not profile throughput, latency, or GPU memory; those are different load lines.
- Vanishing and dead-gradient checks inspect the final tenth / last step of the run. Transient failures that recovered earlier are captured in peak gradient and loss checks.

---

## Project Layout

```text
src/plimsoll/
  tensor.py          reverse-mode autodiff over NumPy (iterative backprop)
  nn.py              seeded Dense layers, Sequential stack, mlp builder
  train.py           full-batch training loop with momentum and clip_norm
  diagnostics.py     7 checks, verdicts, finite-difference gradcheck, JSON-safe reports
  datasets.py        built-in reproducible datasets: xor, blobs, regression
  cli.py             check, gradcheck, and ui commands
  server.py          dependency-free local HTTP API server
  static/            offline-first HTML, CSS, JS, and inline SVG chart UI
docs/assets/         README screenshots
tests/               autodiff, training, verdicts, CLI, fixes, and HTTP server tests
examples/            standalone diagnosed run script
```

---

## Development & Testing

```console
ruff check .
pytest
node --check src/plimsoll/static/app.js   # optional JS syntax check
python examples/diagnose_run.py
python examples/diagnose_run.py 20        # diverging run (exits 1)
```

CI runs `ruff check .` and `pytest` across Python 3.10, 3.11, 3.12, and 3.13 (see [.github/workflows/ci.yml](.github/workflows/ci.yml)). See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

MIT. See [LICENSE](https://github.com/Tuhin-SnapD/plimsoll/blob/main/LICENSE).
