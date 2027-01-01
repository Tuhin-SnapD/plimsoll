# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.2] - 2027-01-01

### Changed

- Publishing is now a version tag and nothing else. Pushing a tag like `v1.0.2` runs
  `.github/workflows/release.yml`, which checks the tag against the version in `pyproject.toml`,
  runs ruff and the test suite, builds the sdist and wheel, and uploads with PyPI trusted
  publishing over OIDC. No API token is stored in the repository or in its secrets. A push to
  main never publishes, and a tag that does not match the manifest fails the workflow instead of
  uploading something mislabelled.

## [1.0.1] - 2027-01-01

### Changed

- The README that ships on PyPI now opens with the problem and the measured gradient-check
  agreement (1.3e-09 relative error), and gives `pip install plimsoll-loadline` as the install
  line instead of the development install from a clone. No code changed.

## [1.0.0] - 2027-01-01

### Added

- `TrainingRun` and `diagnose()`: seven health checks over a run, three verdicts (`SAFE`,
  `CAUTION`, `OVERLOAD`), and a machine-readable report.
- `check_gradients()`: finite-difference gradient checking that leaves the weights untouched when
  it fails.
- `mlp`, `Dense`, `Sequential`, `Tensor` and `as_tensor`, enough to train a small model without a
  framework.
- `plimsoll check`, `plimsoll gradcheck` and `plimsoll ui`, the last one an offline console with
  inline SVG charts.
- `--strict` to exit 1 whenever the verdict is not safe, and `--json` with strict RFC-8259 output.
- Published on PyPI as `plimsoll-loadline`; the import and the command are `plimsoll`.
