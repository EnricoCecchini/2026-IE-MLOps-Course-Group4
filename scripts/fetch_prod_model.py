"""Download the model version that the MLflow alias ``prod`` points to, for the release image.

Run: ``python -m scripts.fetch_prod_model [--config config.yaml] [--root .]``.
The file replaces ``paths.model_artifact``. In GitHub Actions the version is
also written as the step output ``MODEL_VERSION``, e.g. ``insurance-cost-model:v7``.
"""
import argparse
import logging
import os
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.registry import download_model, resolve_model, version_label
from src.utils import run_command

logger = logging.getLogger(__name__)


def fetch(config_path: Path, root: Path) -> str:
    """Resolve the alias once and download exactly that version.

    Args:
        config_path: YAML settings file with the ``tracking`` section.
        root: Folder that ``paths.model_artifact`` and ``.env`` resolve against.

    Returns:
        The version label, e.g. ``insurance-cost-model:v7``.

    Raises:
        FileNotFoundError: If the config does not exist.
        ValueError: If a registry setting is missing.
        ConnectionError: If the alias does not exist or MLflow cannot be read.
    """
    load_dotenv(root / ".env")
    cfg = load_config(config_path)
    version = resolve_model(cfg)
    download_model(cfg, version, (root / cfg["paths"]["model_artifact"]).parent)
    label = version_label(version)
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"MODEL_VERSION={label}\n")
    logger.info("Model to ship: %s", label)
    return label


def main(argv: Sequence[str] | None = None) -> None:
    """Fetch the promoted model from the command line.

    Args:
        argv: Command line arguments; ``None`` reads them from ``sys.argv``.

    Returns:
        None. The model is written to ``paths.model_artifact``.

    Raises:
        SystemExit: With code 1 if a setting is missing or the model cannot be fetched.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args(argv)
    run_command(lambda: fetch(args.config, args.root), args.config, args.root, logger)


if __name__ == "__main__":
    main()
