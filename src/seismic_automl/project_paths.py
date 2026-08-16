from __future__ import annotations

import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent
REPO_ROOT = SRC_ROOT.parent

DEFAULT_AUTOML_OUTPUT_DIR = Path(
    os.environ.get(
        "SEISMIC_AUTOML_OUTPUT_DIR",
        REPO_ROOT / "outputs" / "automl",
    )
).resolve()

DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_CONFIGS_DIR = REPO_ROOT / "configs"
DEFAULT_NOTEBOOK_OUTPUT_DIR = REPO_ROOT / "outputs" / "prediction_results"
