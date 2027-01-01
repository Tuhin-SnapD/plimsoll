# API

Everything public is exported from `plimsoll`. NumPy is the only dependency.

## Training a model

```python
import numpy as np
from plimsoll import mlp, mse, train

rng = np.random.default_rng(0)
model = mlp(2, [8, 8], 1, rng)
run = train(model, mse, features, targets, steps=300, learning_rate=0.5)
```

`mlp(inputs, hidden, outputs, rng)` builds a `Sequential` of `Dense` layers. `train` returns a
`TrainingRun`, which carries the loss history and the per-layer gradient norms recorded during
training.

| Object | What it is |
| --- | --- |
| `Tensor` / `as_tensor` | A small autodiff tensor with `backward()`. |
| `Dense` / `Sequential` / `mlp` | Layers and a container, enough for a small model. |
| `mse` / `softmax_cross_entropy` | Losses. |
| `TrainingRun` | The numbers a run produced: losses, gradient norms, step count. |
| `DATASETS` / `blobs` / `regression` / `xor` / `load` | Deterministic toy data, so an example runs without a download. |

## Diagnosing a run

```python
from plimsoll import diagnose

report = diagnose(run)
print(report.verdict)      # SAFE, CAUTION or OVERLOAD
print(report.text())       # the same thing a human reads in the terminal
print(report.to_dict())    # JSON-ready
```

`diagnose` runs seven checks over the run: non-finite losses, a loss that climbs, vanishing
gradients, exploding gradients, layers whose gradient is entirely zero, a loss that never moved, and
a run that has converged. `HealthReport` holds the verdict, the individual `Check` results, and the
evidence behind each one.

`verdict` is `OVERLOAD` when the run is numerically broken, `CAUTION` when it is learning badly, and
`SAFE` when it is healthy. Gradient alarms are suppressed once a run has converged, which is the
false positive that makes people turn these tools off.

## Gradient checking

```python
from plimsoll import check_gradients

result = check_gradients(model, loss, features, targets)
for check in result.checks:
    print(check.name, check.ok, check.relative_error)
```

`check_gradients` compares each analytic gradient with a central finite difference. It restores the
weights whether it passes or fails, so a failed check does not leave the model corrupted.

## CLI

```console
plimsoll check [--strict] [--json] [--dataset blobs|xor|regression]
plimsoll gradcheck
plimsoll ui [--host 127.0.0.1] [--port 8765]
```

`--strict` exits 1 whenever the verdict is not `SAFE`. `--json` always emits strict RFC-8259 JSON,
with `NaN` and `Infinity` written as `null`.
