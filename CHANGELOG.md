# Changelog

One entry per release tag, newest first. Versions follow `vMAJOR.MINOR.PATCH`.

## v1.0.4 (2026-12-03)

### Changed

- Quality gate back to MAE 2,181.2 (0.90 x the sales team's method), the threshold the business case and README
  justify; `config.yaml` and `dvc.lock` are again as in `v1.0.0`. The model and its predictions are unchanged

### Added

- The README links the business video, and its module and test counts and API status are up to date

## v1.0.3 and v1.0.2 (2026-12-03)

Test releases of the model update and rollback process. Both redeployed the code of `v1.0.1` (commit `0a601e1`);
nothing changed.

## v1.0.1 (2026-12-03)

### Changed

- Quality gate tightened from MAE 2,181.2 to 1,502 (`quality_gate.threshold`); the model and its predictions are
  unchanged (MAE 1,501.5). This release exists to exercise a release and a rollback to `v1.0.0`

## v1.0.0 (2026-12-03)

First release: the prediction API on Render, serving `insurance-cost-model` v1 (MLflow alias `prod`).

### Added

- Pipeline `python -m src.main`: clean, validate, train, evaluate and save, with settings in `config.yaml`
- Quality gate: a model whose reserved-sample MAE is above 2,181.2 is neither saved nor registered
- BMI and smoker interaction features; MAE is now 1,501.5, against 2,423.5 for the baseline
- Data and model versioning with DVC, stored on DagsHub
- Run tracking and model registry with MLflow on DagsHub, off by default
- Release smoke test `scripts/smoke_test.py`: health, versions, a sample prediction and the 422 contract
- Continuous integration on every pull request; a release on `main` builds, smoke tests and deploys the image
- Console and file logging for every module
- Prediction API: `GET /health` and `POST /predict`, with a strict request contract built from `config.yaml`
- Docker image for the prediction API, from the locked environment `conda-lock.yml`; it loads the model `prod` points
  to from MLflow when it starts, so moving `prod` and restarting changes the model without a new image

### Changed

- Runs on Python 3.12.14 (was 3.10.6)
- Trains on absolute error, the metric the business case judges
- `sex` is no longer used
- The saved model holds only rounded coefficients, so Windows and Linux write the same file

### Known limitations

- 53.0% of customers are underestimated, against a target of 20.9%
