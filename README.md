# Insurance Cost Prediction

**Business video:** [Why the business should pay for MLOps](https://drive.google.com/file/d/1R8KcBLQqG4Tm4OCwC55IevqStTEtP44C/view?usp=drive_link)
(10 minutes at most: the stakeholder pain, the release path, risk, traceability, cost and a live demo).

## Setup

You need [Git](https://git-scm.com/) and [Miniconda or Anaconda](https://docs.conda.io/en/latest/miniconda.html).
Run every command from the repository root.

1. **Clone the repository**

   ```bash
   git clone https://github.com/EnricoCecchini/2026-IE-MLOps-Course-Group4.git
   cd 2026-IE-MLOps-Course-Group4
   ```

2. **Create and activate the environment** (Python 3.12.14, pinned packages, test and style tools)

   ```bash
   conda env create -f environment.yml
   conda activate insurance-mlops
   ```

   To update an existing environment after the requirements change, run
   `conda env update -f environment.yml --prune`.

   Without conda: use Python 3.12.14 (the version in `.python-version`), then
   `uv venv .venv --python 3.12.14`, activate it, and run `uv pip install -r requirements-dev.txt`
   ([uv](https://docs.astral.sh/uv/) is the project's installer; add new packages with `uv pip install`).

   Package versions are set in one place: `requirements.txt` lists what the pipeline needs
   to run, and `requirements-dev.txt` adds notebooks, tests and flake8. `environment.yml`
   only provides Python and pip, then installs `requirements-dev.txt`.
   `tests/test_dependencies.py` fails if an import is missing from these files or a
   version is not pinned with `==`.

3. **Turn on commit attribution** (once per clone). Every commit then ends with an
   `Implemented-by: <name> <email>` line taken from your git config. Use the email on your
   GitHub account, so GitHub also links the commit to your profile.

   ```bash
   git config core.hooksPath .githooks
   git config user.name "Your Name"
   git config user.email "the-email-on-your-github-account"
   ```

4. **Get the data with DVC.** The raw data and the approved model are stored on DagsHub; Git holds only
   their pointers. Set your own DagsHub username and
   [access token](https://dagshub.com/user/settings/tokens) once (they go to `.dvc/config.local`, which
   Git ignores; never commit them), then pull. You need access to the DagsHub repository in `.dvc/config`.

   ```bash
   dvc remote modify --local dagshub auth basic
   dvc remote modify --local dagshub user YOUR_USERNAME
   dvc remote modify --local dagshub password YOUR_TOKEN
   dvc pull
   ```

   `dvc pull` restores `data/raw/insurance.csv` and `models/model.joblib`; `dvc repro` recreates the
   other outputs. The dataset's original source is
   [Kaggle](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset).

5. **Secrets.** Running the pipeline needs only the DagsHub token above. To record runs in MLflow, copy
   `.env.example` to `.env` and fill it in (see [Experiment tracking](#experiment-tracking)). Never commit `.env`.

6. **Check the setup.** Both commands should finish without errors:

   ```bash
   python -m pytest --cov=src --cov-branch
   python -m flake8 src tests          # settings in .flake8: 120-character lines, nothing ignored
   ```

## Running the pipeline

```bash
python -m src.main                                     # uses data/raw/insurance.csv
python -m src.main --data "C:\path\to\insurance.csv"   # or any local copy
```

The command cleans and validates the data, trains a linear model that minimises absolute error
(median regression, `model.objective` in `config.yaml`), and scores the
final model in memory on the reserved sample (10% of rows, never used for fitting). It writes
the cleaned CSV and `paths.inference_data` (the reserved rows without `charges`; every run overwrites
it), then applies the **quality gate** (`quality_gate` in `config.yaml`). **Only if the
gate passes** does it score the rows in `paths.inference_data`, save the model bundle and
write the predictions to `paths.predictions` (`reports/predictions.csv`): if the
reserved-sample MAE is above the threshold, it logs `Quality gate failed`, exits with code 1 and
writes no model or predictions, so `paths.model_artifact` keeps the last approved model (if any). With the current
threshold (0.90 × the measured baseline MAE, see [Goal and success metrics](#goal-and-success-metrics))
the current model **passes the gate** (MAE 1,501.5 against 2,181.2).

To score new records with the saved model, without training, use `python -m src.infer`; it reads
`paths.inference_data` unless you pass `--data <new-records.csv>`. Each step can also run on its own:
`python -m src.load_data`, `src.clean_data`, `src.validate`, `src.train`, `src.baseline` and
`python -m src.evaluate --data <held-out.csv>`. Raw data and generated outputs remain untracked.
Every command logs to the console and appends to `logs/pipeline.log` (never overwrites it).
Logging is set up once by `src/logging.py`, called from `main.py` (and from each stage's own
command), with the file from `paths.log_file` and the level and format from the `logging` section of
`config.yaml`; every
module gets its logger with `logging.getLogger(__name__)`, so its messages share those settings
and are tagged with the module name. The log file is git-ignored.

`dvc repro` runs the same command through DVC (`dvc.yaml`): it reruns only when the raw data, `src/`,
`config.yaml` or `requirements.txt` change, and records the result in `dvc.lock`. If the quality gate
fails, `dvc repro` fails too and `dvc.lock` is not updated. Run it with the project environment active.
The raw data is tracked by `data/raw/insurance.csv.dvc`; the CSV itself never goes to Git. After a run
that changes the data or the model, commit `dvc.lock` and the pointers, and run `dvc push`.

### Experiment tracking

Runs are recorded in MLflow on DagsHub (`tracking` section of `config.yaml`). Tracking is **off by default**:
the pipeline behaves the same without it and needs no account. To turn it on, set these in `.env` (names in
`.env.example`):

- `MLFLOW_MODE`: `online`
- `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`: your DagsHub username and access token

Each run then records all settings, the Git commit and raw-data MD5 it used (commits marked `-dirty` had
uncommitted changes), and the model's and baseline's metrics. After the quality gate passes, the model file is
uploaded and registered as a new version of `insurance-cost-model`. A failed gate marks the run FAILED and
registers nothing. If tracking is on but DagsHub cannot be reached, the command stops with a clear error.

**A person moves the `prod` alias** on DagsHub after reviewing a version; no code does. `src/tracking.py`
does all the writing and `src/registry.py` all the reading (the alias, then its model file). CI runs with tracking disabled.

`src/features.py` defines the shared feature recipe. Training selects the categorical
reference levels on the training split, fits median imputation on the appropriate fit
data, and saves the fitted recipe with the model, so inference repeats exactly
what training did.

> The insurance company should invest in an MLOps cost-prediction solution to reduce operational costs and improve accuracy over manual historical comparisons.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request to `dev` and `main` (and on pushes to them). `lint` runs
flake8 and a secret scan; `test-and-build` pulls the data from DagsHub, runs the pipeline with its quality
gate, fails if the run does not reproduce the committed `dvc.lock`, and runs the tests (95% branch coverage). The run keeps its log, predictions, coverage and `dvc.lock` as
the `pipeline-evidence` artifact, never the model. CI needs `DAGSHUB_USER` as a repository
variable and `DAGSHUB_TOKEN` as a repository secret; branch protection should require both jobs.

## Prediction API

`src/api.py` serves the model `models/model.joblib` (after `dvc pull` or `python -m src.main`), or the one the MLflow
alias `prod` points to when `MODEL_SOURCE=registry` (see below):

```bash
uvicorn src.api:app --port 8000
```

| Endpoint | Answer |
| --- | --- |
| `GET /health` | `{"status": "ok", "commit": ..., "model_version": ...}`: the code and model the service runs |
| `POST /predict` | `{"prediction": 40402.62, "model_version": ...}`: estimated yearly charges for one customer |
| `GET /docs` | Interactive documentation with the request schema |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"age": 40, "bmi": 35, "children": 1, "smoker": "yes", "region": "southeast"}'
```

**The request contract comes from `config.yaml`**, so the API accepts exactly what the pipeline validates: one field per
predictor in `data.numeric` and `data.categorical`, the bounds of `validation.ranges`, the levels of
`validation.allowed_values`, and whole numbers for the columns in `data.integer`. Anything else gets a **422** naming
the field: an unknown field, a missing one, a number sent as text, `40.5` years, `NaN`, or `"north"` as region.
Error answers do not repeat the values sent, and requests are never logged, because they are health data.

**Where the model comes from** is set by `MODEL_SOURCE`, and the model is loaded once, at startup:

| `MODEL_SOURCE` | Model | `model_version` |
| --- | --- | --- |
| `local` (default) | `paths.model_artifact` | `MODEL_VERSION` if set, else `unknown` |
| `registry` (the Docker image) | The version the alias `prod` points to on DagsHub, downloaded to a temporary folder | e.g. `insurance-cost-model:v1` |

`registry` reads `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` (the environment, or `.env` locally). If the
model cannot be loaded (missing file, alias not set, DagsHub unreachable), the service does not start. `commit` comes from
`GIT_COMMIT`, which the release workflow bakes into the image (`local` otherwise).

## Docker image

The `Dockerfile` packages the prediction API (`src/api.py`) and `config.yaml`, never the model, training code or data.
The container downloads the model `prod` points to when it starts (`MODEL_SOURCE=registry`), so moving `prod` and
restarting the service changes the model without a new image.

- **Environment:** installed from `conda-lock.yml` (linux-64, every package version and checksum fixed), then trimmed to
  what the API imports (`mlflow-skinny` stays, to read the registry); DVC, tests and notebooks are left out.
- **Files:** `.dockerignore` excludes everything, then adds back only the lock, the settings and the modules
  the API imports. `tests/test_docker.py` fails if the API imports a module that is not let in, or if the
  lock and `requirements*.txt` disagree.
- **Runs** as a non-root user on `$PORT` (default 8000), with a health check on `/health`; it may write only `logs/`.

Build and run it locally (the DagsHub credentials come from `.env`):

```bash
docker build --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t insurance-api:local .
docker run --rm -p 8000:8000 --env-file .env insurance-api:local
```

**After changing `requirements*.txt` or `environment.yml`, update the lock.** conda-lock cannot read the
`-r requirements-dev.txt` line, so the pins are written into a temporary copy first (Linux, macOS or Git Bash, with
conda-lock installed; Docker works too: see the `builder` stage):

```bash
{ sed '/- -r /d' environment.yml; grep -hE '^[a-z].*==' requirements.txt requirements-dev.txt | sed 's/^/      - /'; } > lock-input.yml
conda-lock -p linux-64 -f lock-input.yml --lockfile conda-lock.yml
rm lock-input.yml
```

## Releases and rollback

**One-time setup.** A Render web service running the image `ghcr.io/<owner>/<repo>:<version>` (health check path
`/health`; Render sets `PORT`), the repository secret `RENDER_DEPLOY_HOOK_URL` and the variable `RENDER_SERVICE_URL`.
Render can pull the image only if the GitHub package is public or Render has a registry credential with
`read:packages`. In the service's environment, set `MLFLOW_TRACKING_USERNAME` (DagsHub user) and
`MLFLOW_TRACKING_PASSWORD` (DagsHub token), so the container can download the model.

**Release.** A person decides what ships and when; the workflow does the rest:

1. Move the MLflow alias `prod` on DagsHub to the reviewed version (not one marked `-dirty`).
2. Merge `dev` into `main` through a pull request, and add the version to [CHANGELOG.md](CHANGELOG.md) in it.
3. Publish a GitHub Release from `main` with a tag such as `v1.0.0`.

`release-guard.yml` accepts only `vMAJOR.MINOR.PATCH` tags that are on `main`. CI then runs on the tag; the image is
built and started with `DAGSHUB_USER` and `DAGSHUB_TOKEN`, and the smoke test checks it loaded the version `prod` points
to (found with `python -m scripts.fetch_prod_model`, which run locally also replaces `models/model.joblib`). The image is
then pushed and deployed, and Render's container loads `prod` the same way.

**Smoke test.** `scripts/smoke_test.py` checks the container before it is pushed and the live service after the deploy.
It waits for `/health`, checks the service runs the release's commit and model, predicts
`scripts/sample_request.json` and expects a 422 when an unknown field is added. It uses only the Python standard
library, so any machine can run it against a running API:

```bash
python scripts/smoke_test.py --url http://127.0.0.1:8000 --expect-commit "$(git rev-parse HEAD)"
```

**Rollback.** Code and model roll back separately, because the image holds no model:

- **Model:** move `prod` back to the previous version on DagsHub, then restart the Render service (Manual Deploy >
  Restart). The container loads that version when it starts; check `model_version` on `/health`.
- **Code**, to an older tag such as `v1.0.0`: in GitHub, open Actions > "CD - Deploy to Render" > Run workflow, and
  enter the tag. The workflow redeploys that tag's existing image and smoke tests it; it serves whatever `prod` points
  to, so move `prod` back first if the model must go back too.

## Model card

| | |
| --- | --- |
| **Model** | `insurance-cost-model` (MLflow on DagsHub): median regression (statsmodels `QuantReg`, `model.objective: absolute_error`) with a BMI ≥ 30 flag and smoker interactions with age, BMI and that flag. Saved coefficients are rounded to cents, so every operating system writes the same file |
| **Intended use** | Estimate a prospect's yearly medical charges, to help the sales team choose insurance plans. A person makes the final decision |
| **Not for** | Deciding whether to insure someone, medical decisions, or people outside the training ranges (age 18–64, BMI 15.96–53.13, 0–5 children, the four regions in the data) |
| **Inputs and output** | `age`, `bmi`, `children`, `smoker`, `region`; one yearly `charges` estimate. `sex` is not used |
| **Data** | 1,338 rows from Kaggle: 1,204 for development and 134 reserved for the gate (seed 47). Licence, and whether the data is simulated, are to be confirmed |

Metrics on the 134 reserved customers (no model trains on them):

| Metric | Model | Similar-customers baseline | Required |
| --- | --- | --- | --- |
| `mae` (quality gate) | **1,501.5** | 2,423.5 | 2,181.2 or lower: passes |
| `underestimation_rate` (business KPI) | 53.0% | **26.1%** | 20.9% or lower: **missed** |
| `rmse` | **3,658.6** | 3,854.4 | none |
| `r2` | **0.923** | 0.914 | none |

- **Limitations:** it underestimates about half of customers, by design of a median model; whether to judge the KPI in
  the gate is an open team decision. The data is small, has one historical source, and errors per customer group have
  not been measured. Units of `charges` are as in the dataset.
- **Ethics and personal data:** inputs include health data (`bmi`, `smoker`). A legal basis and an impact assessment are
  needed before real use (see [Personal data](#personal-data)). `region` is under review.
- **Monitoring:** not implemented yet. Real charges are known only about a year after a quote.

## 1. Business case

### Context

- **Client:** Sad Insurers Associated, health insurance industry, analytics department
- **Maturity:**
  - Data: LOW, because the dataset contains approximately 1,300 rows only
  - Tools: LOW, because the client does not provide stronger hardware, so we are limited to personal devices
  - Processes: LOW, because we are currently building the workflow structure for delivery and responsibility assignment
  - People: MEDIUM, because the analytics department consists of a limited number of employees with experience in the area
- **Owner after delivery:** internal analytics team (us)

### Problem and baseline

The sales team wants to predict how much it will cost the company to provide coverage to a prospective client based on their personal context.

Today they determine this based on previous costs for customers with similar contexts.

**Baseline (similar-customers method), measured:** each customer's cost is estimated as the
mean `charges` of past customers with the same smoker status, age band (under 30, 30–39,
40–49, 50+) and BMI band (WHO: under 18.5, 18.5–25, 25–30, 30+). Past customers are the
development rows; the estimate is scored on the reserved sample (134 customers, seed 47),
the same rows the model's quality gate uses. The method is implemented in `src/baseline.py`
(settings in the `baseline` section of `config.yaml`): `python -m src.baseline` reproduces the
numbers below, and every `python -m src.main` run logs it next to the model.

| Measure (reserved sample, n = 134) | Similar-customers baseline | Current model (median, with interactions) | Median without interactions | Previous model (OLS) |
| --- | --- | --- | --- | --- |
| `mae` (in `charges` units per customer per year) | 2,423.5 | **1,501.5** | 2,806.4 | 4,035.4 |
| Cost-underestimation rate (`underestimation_rate`) | **26.1%** | 53.0% | 57.5% | 41.0% |
| Average amount underestimated per customer per year | **1,098** | 1,263 | 1,628 | 2,275 |
| For reference: `mae` of predicting the overall mean | 9,932.0 | n/a | n/a | n/a |

The current model beats the baseline on MAE (38% lower) but **not** on the business KPI: it
underestimates twice as many customers, and by more on average. Every group in the baseline had matching past customers, so
no fallback was needed. These values come from the historical dataset; the live rate must be
re-measured on real sales quotes.

### Goal and success metrics

| Type | Metric (exact name) | Baseline | Target or threshold |
| --- | --- | --- | --- |
| Business KPI | Customer cost-underestimation rate (percentage of customers whose actual medical charges exceed the estimated coverage cost) | 26.1% (historical data) | At least 20% below the baseline rate, i.e. 20.9% or lower, within 6 months of deployment (proposed target). Computed on every run as `underestimation_rate` |
| ML metric (quality gate) | `mae` on the reserved sample | 2,423.5 (similar-customers method) | `model_mae <= 0.90 * baseline_mae` = **2,181.2**, enforced as `quality_gate` in `config.yaml` |
| Limit | Response time | 7.4 ms median per prediction (measured on a laptop) | Under 1 second, enforced by `tests/test_infer.py` |
| Limit | Cost per prediction | Not measured yet | Under $0.01 |

- Both `mae` values are calculated on the same reserved sample, so the comparison is fair
- Every `python -m src.main` run checks the gate and stops with `Quality gate failed` when the
  model misses it, so a run always says whether the model meets the MAE target
- The 10% and 20% improvements are proposed targets, not measured company results

#### Training loss = evaluation metric

The case is judged on **MAE**, the average absolute error in `charges` units per customer,
because that is the money the sales team gets wrong on a typical quote. So the model is trained
to minimise **absolute** error: median (least absolute deviation) regression, set as
`model.objective: "absolute_error"` in `config.yaml`. Training, the quality gate and this README
now use the same metric (`mae`), threshold (2,181.2) and direction (lower is better).
`python -m src.main` logs a warning if the objective and the gate metric ever disagree, and
`tests/test_train.py` fails if the project config does.

The notebook's ordinary least squares (OLS) minimised **squared** error instead, so a few very
expensive customers (mostly smokers with high BMI) pulled the fit. Switching the objective cut
the reserved-sample MAE from 4,035.4 to 2,806.4 (−30%), with the same features. Adding a BMI ≥ 30
flag and smoker interactions with age, BMI and that flag (`features` in `config.yaml`) cut it to
1,501.5. They were chosen on the train/test split (test MAE 3,484 to 1,978), not on the reserved sample.

**Trade-off the team must weigh:** a median model is too low for about half of all customers
by design, so the business KPI got worse than OLS (53.0% underestimated, from 41.0%). MAE and the
underestimation rate pull in opposite directions. If the KPI matters more than MAE, the gate
should judge `underestimation_rate` (supported) and the model should predict a higher quantile;
that is a business decision, not a technical one. Any
replacement must pass the same gate.

### Solution

The sales team receives an estimate of what will be billed yearly for the person, to determine available insurance plans for the customer (in the future it could also be used to classify whether to provide coverage or not).

The model predicts the amount billed from `age`, `bmi`, `children`, `smoker` and `region`, on request. `sex` is not used (see Personal data).

If the model is unavailable or unsure: fall back to generic plan options.

### Data

- **Source:** open-source dataset obtained from Kaggle ([link](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset)), 1,338 rows, 7 columns. One row represents one person who bought insurance
- **Target:** `charges`, the medical insurance cost billed to the individual, yearly
- **Availability:** input data will be captured on demand during meetings with the client
- **Refresh:** data will be refreshed using new historical data captured throughout the year
- **Data safety:** everything is encrypted, and devices format themselves after more than 10 wrong password attempts in a row

#### Personal data

**Yes, this is personal data, and part of it is health data.** In production every input row
describes a real, identifiable prospect captured during a sales meeting. `bmi` and `smoker`
reveal health information, which the GDPR treats as a special category (Art. 9): it needs an
explicit legal basis (for example explicit consent), a data protection impact assessment
before go-live, and only the fields the model really needs. The Kaggle training data has no
names or IDs, but it holds the same health fields.

Which fields we really need, based on the median-regression fit on all development rows
(effects on the median cost; smoking, BMI and age act together, so read them as a group):

| Field | Sensitivity | Effect on `charges` (coefficient, p-value) | Decision |
| --- | --- | --- | --- |
| `smoker` | Health data | About +33,500 for a smoker aged 40 with BMI 35, +13,600 with BMI 25 (largest effect) | Needed |
| `age` | Personal | +264 per year, p < 0.001 | Needed |
| `bmi` | Health data | For smokers: +490 per BMI point and +14,923 from BMI 30, both p < 0.001; none for non-smokers (p = 0.95) | Needed |
| `children` | Personal | +416 per child, p < 0.001 | Needed (small effect, low sensitivity) |
| `region` | Personal | −153 to −615 versus northeast (northwest p = 0.052, others p < 0.001) | Under review; drop if a model without it passes the gate |
| `sex` | Personal, protected characteristic | Measured before the interactions: −405 for men, p < 0.001; removing it raised MAE by only 30 (about 1%) | **Not used.** Removed from `config.yaml`: protected characteristic, tiny accuracy gain |

What we do **not** collect or keep: names, contact details, ID or policy numbers, and any
other health data. The model needs none of them. Inputs are used to produce a quote and are
not stored next to an identifier. The saved model drops its training rows (`remove_data()` in
`src/train.py`), and raw data and outputs stay out of Git (`.gitignore`). Device encryption
protects the data at rest, but minimisation is the main safeguard: the less we collect, the
less can leak.

### Value, cost and risks

- **Target benefit over a non-AI approach (not achieved yet, see the evidence below):** more accurate cost estimates than manually selecting customers with similar characteristics, reducing financial losses from underestimating coverage costs. Measured by a 20% reduction in the customer cost-underestimation rate
- **Rough cost:** 1 data scientist or ML engineer, 1 data engineer and 1 sales stakeholder; Python, scikit-learn and existing company infrastructure; approximately 6 to 8 weeks
- **Scales to:** other insurance products, geographical regions, customer segments and claims-cost forecasting

#### Is the MLOps investment worth it? Evidence so far

All figures are measured on the same reserved sample (134 customers) and reproduced by
`python -m src.baseline` and `python -m src.main`.

| Question | Evidence |
| --- | --- |
| Does the model beat the current method? | **On MAE, yes; on the KPI, no.** MAE 1,501.5 vs. 2,423.5, but 53.0% vs. 26.1% of customers underestimated |
| What is at stake per customer? | The current method underestimates by 1,098 per customer per year on average; the current model by 1,263 (OLS: 2,275) |
| What does it cost to run? | A full training run takes about 3 seconds and one prediction about 7 ms on a laptop; no paid infrastructure is used yet |
| How much complexity does it add? | 15 Python modules, 462 automated tests, 3 GitHub workflows, Docker, DVC and MLflow, maintained by the team |
| What does the pipeline give even before the model wins? | A reproducible baseline, data validation, and a quality gate that stops any model that does not beat the current method by 10% |

**What this means:** the model is now clearly more accurate on a typical quote and passes the
quality gate, but it underestimates twice as many customers as the current method. Since the case's
business KPI is that underestimation rate (target 20.9% or lower), passing the gate alone is not
enough to replace the current method. **Decision needed (team):** whether to judge the model on
`underestimation_rate` as well, and predict a higher quantile than the median.

| Risk | Mitigation |
| --- | --- |
| Biased predictions | Evaluate errors across customer segments |
| Inaccurate predictions | Monitor `mae` and flag high-risk estimates for human review |
| Poor generalisation | Validate on unseen data and monitor model performance |

### Open gaps

- **Context:** realistic target level (manual, pipeline or automated delivery) not chosen
- **Problem:** pain point (what goes wrong with the current method) not stated; the baseline is measured on historical data only
- **Model:** it passes the MAE quality gate (1,501.5 vs. 2,181.2 required) but misses the business KPI (53.0% underestimated vs. a 20.9% target); `sex` and `region` have not been re-tested with the interactions
- **Metrics:** `mae` does not measure the direction of errors; training on it makes the model underestimate 53.0% of customers. Whether the gate should judge `mae` or `underestimation_rate` is not decided
- **Solution:** legal or policy basis for using `bmi` not documented; future coverage decisions in or out of scope not decided; person responsible for the final decision not named; no rule for what triggers the fallback; the API runs on Render's free tier, which sleeps when idle, so always-on hosting must be decided before real use
- **Data:** owner, licence and whether the data is simulated To be confirmed; label source not stated; retraining frequency not set, and labels only arrive after a full year of coverage; self-reported `smoker` and `bmi` not addressed; legal basis for processing health data and the impact assessment not yet done; the raw and processed CSVs still contain `sex` (the model ignores it), so ingestion should drop unused fields
- **Risks:** no data quality or operational risk listed; `mae` monitoring is delayed by about a year with no early-warning monitor; infrastructure cost conflicts with tools rated LOW and is not labelled as an estimate
- **Key takeaway:** no reproducibility, testing or monitoring benefit named; mentions operating costs, which the KPI does not measure
- **Limits and operations:** cost per prediction not measured; `mae` and KPI monitoring and the fallback rule are not implemented yet (the prediction API is live, see [Prediction API](#prediction-api))
