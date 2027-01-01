import json
import os
import subprocess
import sys
from pathlib import Path

from plimsoll import __version__


def run(*args, cwd):
    env = {"PYTHONPATH": str(Path(cwd) / "src")}
    for key in ("PATH", "SYSTEMROOT", "TEMP", "TMP"):
        if key in os.environ:
            env[key] = os.environ[key]
    return subprocess.run(
        [sys.executable, "-m", "plimsoll", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )


def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    pkg = root / "src" / "plimsoll"
    pkg.mkdir(parents=True)
    for item in Path("src/plimsoll").glob("*.py"):
        (pkg / item.name).write_text(item.read_text(encoding="utf-8"), encoding="utf-8")
    return root


def test_version_without_subcommand(tmp_path):
    result = run("--version", cwd=project(tmp_path))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"plimsoll {__version__}"


def test_check_prints_a_report(tmp_path):
    root = project(tmp_path)
    result = run("check", "--steps", "200", "--lr", "0.3", "--json", cwd=root)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["verdict"] in {"safe", "caution", "overload"}
    assert payload["loss"]["steps"] == 200


def test_check_text_mode_mentions_the_verdict(tmp_path):
    root = project(tmp_path)
    result = run("check", "--steps", "100", "--lr", "0.3", cwd=root)
    assert result.returncode == 0, result.stderr
    assert "numerical health" in result.stdout


def test_strict_mode_fails_a_diverging_run(tmp_path):
    root = project(tmp_path)
    result = run("check", "--steps", "40", "--lr", "20", "--strict", cwd=root)
    assert result.returncode == 1
    assert "OVERLOAD" in result.stdout


def test_gradcheck_exits_zero_when_gradients_agree(tmp_path):
    root = project(tmp_path)
    result = run("gradcheck", "--json", cwd=root)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["params"]


def test_strict_json_mode_outputs_valid_rfc8259_json_on_overload(tmp_path):
    root = project(tmp_path)
    result = run("check", "--steps", "40", "--lr", "20", "--json", "--strict", cwd=root)
    assert result.returncode == 1
    payload = json.loads(
        result.stdout,
        parse_constant=lambda token: (_ for _ in ()).throw(AssertionError(f"bad JSON: {token}")),
    )
    assert payload["verdict"] == "overload"


def test_invalid_cli_arguments_exit_nonzero_cleanly(tmp_path):
    root = project(tmp_path)
    result = run("check", "--steps", "-5", cwd=root)
    assert result.returncode == 2
    assert "non-negative" in result.stderr
