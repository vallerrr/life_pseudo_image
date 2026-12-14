"""The path registry: every directory and shared file named once, in one place.

Before this module existed the project addressed the same directory two ways --
``outputs/reports/`` written by the diagnostics script and ``outputs/`` assumed by
the documentation -- and the drift was silent, because each spelling was correct on
its own screen. The rule this file now enforces: two modules referring to the same
location refer to the same constant, and every constant is anchored on the repo root
rather than on the working directory, so the project runs identically from the repo
root, from a notebook two levels down, or from a cluster scratch directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Anchored on this file, never on the cwd: src/utils/shared_paths.py -> parents[2].
PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"

# --- settings -------------------------------------------------------------
UNIVERSAL_SETTINGS = PROJECT_ROOT / "universal_settings.yml"
# The DGP's structural parameters, deliberately kept beside the module that reads
# them (see doc/conventions.md) rather than in universal_settings.yml, which owns
# plotting style only.
DGP_CONFIG = SRC_DIR / "utils" / "shared_dgp_config.yaml"
# The pseudo-image CNN's architecture, search grid and run profiles; same reasoning.
PSEUDO_IMAGE_CNN_CONFIG = SRC_DIR / "utils" / "data_analysis_02_pseudo_image_cnn_config.yaml"
# Analysis 04 (HRS chronic disease CNN): conditions, architecture, grid, profiles.
HRS_CHRONIC_CNN_CONFIG = SRC_DIR / "utils" / "data_analysis_04_hrs_chronic_cnn_config.yaml"

# --- data -----------------------------------------------------------------
# D60: on a cluster the data sit outside the checkout, in ``pseudo_image_data/`` beside the repository's folder
# (the same layout as ``data/``: hrs/, bcs70/, analysis/), so restricted rows and the run's out-of-fold predictions
# never enter the checkout. ``PSEUDO_IMAGE_DATA`` names another folder; with neither, ``data/`` in the repository.
DATA_ENV = "PSEUDO_IMAGE_DATA"
SIBLING_DATA_DIR = PROJECT_ROOT.parent / "pseudo_image_data"


def _data_dir() -> Path:
    if os.environ.get(DATA_ENV):
        return Path(os.environ[DATA_ENV]).expanduser().resolve()
    return SIBLING_DATA_DIR if SIBLING_DATA_DIR.is_dir() else PROJECT_ROOT / "data"


DATA_DIR = _data_dir()
HRS_DIR = DATA_DIR / "hrs"  # source pull; immutable, never edited in place
RAND_HRS_FILE = HRS_DIR / "randhrs1992_2022v2_STATA" / "randhrs1992_2022v2.dta"  # blind (D07); v1: --rand-file
# BCS70 source pull: one UKDA-<SN>-stata/ directory per study; blind (D49), immutable.
BCS70_DIR = DATA_DIR / "bcs70"
ANALYSIS_DATA_DIR = DATA_DIR / "analysis"
DGP_DIAGNOSTICS_DATA_DIR = ANALYSIS_DATA_DIR / "dgp_diagnostics"
# Model-input arrays, one .npz per (scenario, N, replicate); written by 00_data_creation
# and by any model job that asks for a dataset not yet on disk. Every model reads here.
MODEL_INPUT_DIR = ANALYSIS_DATA_DIR / "data_creation"
PSEUDO_IMAGE_CNN_DATA_DIR = ANALYSIS_DATA_DIR / "pseudo_image_cnn"
ORACLE_CHECKS_DATA_DIR = ANALYSIS_DATA_DIR / "oracle_checks"
# HRS model input, written by shared_hrs_ingest. Derived from a blind source, so blind
# itself (conventions §7).
HRS_MODEL_INPUT_DIR = ANALYSIS_DATA_DIR / "hrs"
# BCS70 model input; blind as its source (D49).
BCS70_MODEL_INPUT_DIR = ANALYSIS_DATA_DIR / "bcs70"

# --- output ---------------------------------------------------------------
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
DGP_DIAGNOSTICS_FIGURE_DIR = FIGURE_DIR / "data_analysis" / "01_dgp_diagnostics"
LIFE_IMAGE_FIGURE_DIR = FIGURE_DIR / "data_creation" / "00_data_creation"
PSEUDO_IMAGE_CNN_FIGURE_DIR = FIGURE_DIR / "data_analysis" / "02_pseudo_image_cnn"
HRS_CHRONIC_CNN_FIGURE_DIR = FIGURE_DIR / "data_analysis" / "04_hrs_chronic_cnn"

# Aggregate reports from runs on blind sources: the only output of such a run an
# assistant reads (doc/conventions.md, "Blind sources: run and report").
SECURE_REPORT_DIR = OUTPUT_DIR / "reports" / "blind"

LOG_DIR = PROJECT_ROOT / "logs"

# Matplotlib writes a font cache on first import; point it inside the repo so a
# read-only or shared HOME on a cluster cannot fail the import.
MPL_CACHE_DIR = PROJECT_ROOT / "tmp" / "matplotlib"

# Directories that code writes into. Read-only locations are deliberately absent:
# ensure_dirs() must never conjure an empty data source that then reads as "no rows".
_WRITABLE_DIRS = (
    ANALYSIS_DATA_DIR,
    FIGURE_DIR,
    TABLE_DIR,
    DGP_DIAGNOSTICS_FIGURE_DIR,
    LIFE_IMAGE_FIGURE_DIR,
    MODEL_INPUT_DIR,
    PSEUDO_IMAGE_CNN_DATA_DIR,
    PSEUDO_IMAGE_CNN_FIGURE_DIR,
    HRS_CHRONIC_CNN_FIGURE_DIR,
    ORACLE_CHECKS_DATA_DIR,
    HRS_MODEL_INPUT_DIR,
    BCS70_MODEL_INPUT_DIR,
    SECURE_REPORT_DIR,
    LOG_DIR,
    MPL_CACHE_DIR,
)

_BOOTSTRAPPED = False


def bootstrap() -> Path:
    """Put ``src`` on ``sys.path``, chdir to the repo root, create writable dirs.

    Idempotent: safe to call from every notebook cell, module, and test.
    """
    global _BOOTSTRAPPED
    src = str(SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)
    if Path.cwd() != PROJECT_ROOT:
        os.chdir(PROJECT_ROOT)
    os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
    if not _BOOTSTRAPPED:
        ensure_dirs()
        _BOOTSTRAPPED = True
    return PROJECT_ROOT


def ensure_dirs() -> None:
    """Create every directory the project writes into."""
    for directory in _WRITABLE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def relative(path: Path) -> str:
    """Render a path relative to the repo root, for logs and manifests."""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)
