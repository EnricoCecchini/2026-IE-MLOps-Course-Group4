# Changelog

One entry per release tag, newest first. Versions follow `vMAJOR.MINOR.PATCH`. Nothing has been released yet.

## Unreleased

### Added

- Pipeline `python -m src.main`: clean, validate, train, evaluate and save, with settings in `config.yaml`
- Quality gate: a model whose reserved-sample MAE is above 2,181.2 is neither saved nor registered
- BMI and smoker interaction features; MAE is now 1,501.5, against 2,423.5 for the baseline
- Data and model versioning with DVC, stored on DagsHub
- Run tracking and model registry with MLflow on DagsHub, off by default
- Release smoke test `scripts/smoke_test.py`: health, versions, a sample prediction and the 422 contract
- Continuous integration on every pull request; release guard and deploy workflow (deploy not usable yet)
- Console and file logging for every module
- Prediction API: `GET /health` and `POST /predict`, with a strict request contract built from `config.yaml`
- Docker image for the prediction API, from the locked environment `conda-lock.yml`

### Changed

- Runs on Python 3.12.14 (was 3.10.6)
- Trains on absolute error, the metric the business case judges
- `sex` is no longer used
- The saved model holds only rounded coefficients, so Windows and Linux write the same file

### Known limitations

- 53.0% of customers are underestimated, against a target of 20.9%
