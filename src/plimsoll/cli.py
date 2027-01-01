"""plimsoll command line: train a small model, then read its numbers."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

import numpy as np

from . import __version__
from .datasets import DATASETS, load
from .diagnostics import check_gradients, diagnose
from .nn import mlp
from .tensor import Tensor, as_tensor
from .train import mse, softmax_cross_entropy, train


def build(dataset: str, hidden: Sequence[int], seed: int):
    rng = np.random.default_rng(seed)
    features, targets = load(dataset, rng)
    n_in = features.shape[1]
    n_out = targets.shape[1]
    model = mlp(n_in, list(hidden), n_out, rng)
    loss_fn = softmax_cross_entropy if dataset == "blobs" else mse
    return model, loss_fn, features, targets


def _cmd_check(args: argparse.Namespace) -> int:
    model, loss_fn, features, targets = build(args.dataset, args.hidden, args.seed)
    run = train(
        model,
        loss_fn,
        features,
        targets,
        steps=args.steps,
        learning_rate=args.lr,
        momentum=args.momentum,
        clip_norm=args.clip_norm,
    )
    report = diagnose(
        run,
        vanishing=args.vanishing,
        exploding=args.exploding,
        dead_fraction=args.dead_fraction,
        plateau_tolerance=args.plateau_tolerance,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    else:
        print(report.text())
    if args.strict and report.verdict != "safe":
        return 1
    return 0


def _cmd_gradcheck(args: argparse.Namespace) -> int:
    model, loss_fn, features, targets = build(args.dataset, args.hidden, args.seed)
    inputs = as_tensor(features)
    expected = as_tensor(targets)

    def loss() -> Tensor:
        return loss_fn(model(inputs), expected)

    result = check_gradients(loss, model.parameters(), eps=args.eps, seed=args.seed)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    else:
        print(result.text())
    return 0 if result.ok else 1


def _cmd_ui(args: argparse.Namespace) -> int:
    from .server import serve

    serve(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plimsoll", description="Read the numerical health of a training run."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    check = sub.add_parser("check", help="train a small model and diagnose the run")
    check.add_argument("--dataset", choices=sorted(DATASETS), default="xor")
    check.add_argument("--hidden", type=int, nargs="+", default=[8, 8])
    check.add_argument("--steps", type=int, default=300)
    check.add_argument("--lr", type=float, default=0.5)
    check.add_argument("--momentum", type=float, default=0.0)
    check.add_argument("--clip-norm", type=float, default=None)
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--vanishing", type=float, default=1e-7)
    check.add_argument("--exploding", type=float, default=1e3)
    check.add_argument("--dead-fraction", type=float, default=0.9)
    check.add_argument("--plateau-tolerance", type=float, default=1e-3)
    check.add_argument("--json", action="store_true")
    check.add_argument("--strict", action="store_true", help="exit 1 unless the verdict is safe")
    check.set_defaults(func=_cmd_check)

    gradcheck = sub.add_parser(
        "gradcheck", help="compare autodiff gradients with finite differences"
    )
    gradcheck.add_argument("--dataset", choices=sorted(DATASETS), default="xor")
    gradcheck.add_argument("--hidden", type=int, nargs="+", default=[4])
    gradcheck.add_argument("--seed", type=int, default=0)
    gradcheck.add_argument("--eps", type=float, default=1e-6)
    gradcheck.add_argument("--json", action="store_true")
    gradcheck.set_defaults(func=_cmd_gradcheck)

    ui = sub.add_parser("ui", help="launch the interactive web UI")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8787)
    ui.add_argument("--no-browser", action="store_true")
    ui.set_defaults(func=_cmd_ui)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
