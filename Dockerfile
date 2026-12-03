# --------------------------------------------------------
# Serving container only
# Packages the FastAPI inference service (src/api.py), NOT training code.
#
# Release image = code + ONE promoted model ("promote with a label, ship with a release")
#   deploy.yml runs `python -m scripts.fetch_prod_model` (MLflow alias prod on DagsHub -> e.g. insurance-cost-model:v7),
#   then builds with:
#     docker build --build-arg MODEL_VERSION=insurance-cost-model:v7 \
#                  --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t insurance-api:local .
#   Locally, `dvc pull` (or `python -m src.main`) provides models/model.joblib instead
#   Rollback = redeploy the previous release image: code and model roll back together
#
# Two stages keep the image small
#   1. builder: conda + conda-lock install the exact environment from conda-lock.yml
#   2. runtime: a slim Debian base receives ONLY the finished environment, config.yaml, the serving
#      modules of src/ and the model (no conda, no package cache, no compilers, no training data)
# --------------------------------------------------------

# ===== Stage 1: builder =====
# Pin exact base image tags: "latest" can change under you and break a build that worked yesterday
FROM condaforge/miniforge3:25.9.1-0 AS builder

# The lockfile alone, so this slow layer is cached until conda-lock.yml changes. It locks environment.yml with the
# pins of requirements*.txt written in, because conda-lock cannot read `-r` (README, "Docker image")
COPY conda-lock.yml /tmp/conda-lock.yml

# Install conda-lock, then the exact frozen environment at a fixed prefix
# (conda environments hard-code their path, so the runtime stage uses the same one)
RUN conda install -n base -c conda-forge conda-lock -y && \
    conda-lock install -p /opt/conda/envs/mlops /tmp/conda-lock.yml

# Keep only what the API imports: these runtime roots plus every package they need (read from each package's
# metadata, so versions stay exactly as locked). Notebook, test, DVC and MLflow tooling is removed: it is needed on
# laptops and in CI, never in the serving image. Conda packages (Python and its system libraries) all stay
ARG RUNTIME_ROOTS="fastapi uvicorn pydantic pandas numpy scikit-learn statsmodels joblib pyyaml python-dotenv"
RUN /opt/conda/envs/mlops/bin/python - <<'PY' > /tmp/unneeded.txt
import os
import re
from importlib.metadata import distributions

from packaging.requirements import Requirement


def key(name):
    return re.sub(r"[-_.]+", "-", name).lower()


dists = {key(d.metadata["Name"]): d for d in distributions()}
keep, todo = set(), [key(root) for root in os.environ["RUNTIME_ROOTS"].split()]
while todo:
    name = todo.pop()
    if name in dists and name not in keep:
        keep.add(name)
        for spec in dists[name].requires or []:
            req = Requirement(spec)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                todo.append(key(req.name))
pip_installed = {name for name, d in dists.items() if (d.read_text("INSTALLER") or "").strip() == "pip"}
print("\n".join(sorted(pip_installed - keep)))
PY
# numpy keeps its test folders: numpy.testing, which scipy imports, reads one of them
RUN /opt/conda/envs/mlops/bin/python -m pip uninstall -y $(cat /tmp/unneeded.txt) && \
    conda clean -afy && \
    cd /opt/conda/envs/mlops && \
    find . -name "__pycache__" -type d -prune -exec rm -rf {} + && \
    find . -name "*.a" -type f -delete && \
    find lib/python3.12/site-packages -path "*/numpy" -prune -o -type d \( -name tests -o -name test \) -prune \
        -exec rm -rf {} + && \
    rm -rf include share/doc share/man share/jupyter/lab/staging conda-meta/*.json.bak

# ===== Stage 2: runtime =====
FROM debian:12.12-slim

WORKDIR /app

# PYTHONUNBUFFERED: logs reach Render immediately; PYTHONDONTWRITEBYTECODE: no .pyc files at runtime
# PYTHONPATH: "import src.api" works from /app; PATH: the locked environment comes first
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PATH=/opt/conda/envs/mlops/bin:$PATH

COPY --from=builder /opt/conda/envs/mlops /opt/conda/envs/mlops

# Explicit runtime files only. .dockerignore narrows src/ to the API and the modules prediction imports
# (infer, train, features, clean_data, load_data, config, utils, logging); main.py, evaluate.py, tracking.py,
# registry.py, ... are not in the context
COPY config.yaml ./
COPY src/ ./src/
COPY models/model.joblib ./models/

# Traceability, baked in at build time: /health reports both values
# MODEL_VERSION: the registry version the model came from; GIT_COMMIT: the commit the code came from
ARG MODEL_VERSION=unknown
ARG GIT_COMMIT=local
ENV MODEL_VERSION=${MODEL_VERSION} \
    GIT_COMMIT=${GIT_COMMIT} \
    MODEL_SOURCE=local
LABEL org.opencontainers.image.revision=${GIT_COMMIT} \
      org.opencontainers.image.title="insurance-cost-api" \
      io.github.mlops.model-version=${MODEL_VERSION}

# Fail the build (not the deploy) if the trimmed environment misses anything the API imports
RUN python -c "import src.api"

# Do not run the API as root; it may write only its log folder (paths.log_file)
RUN useradd --create-home --uid 1000 app && mkdir -p logs && chown app logs
USER app

# Expose a default port (mostly for local documentation; Render sets $PORT)
EXPOSE 8000

# Readiness: /health returns 200 only when the model is loaded (Python, so the slim base needs no curl)
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.environ.get('PORT', '8000') + '/health', timeout=5)" || exit 1

# Start the FastAPI server using uvicorn
# 'sh -c' expands Render's dynamic $PORT
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
