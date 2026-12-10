"""Single source of truth for project paths and season windows.

Values come from ``configs/default.toml``; set ``WDS_CONFIG`` to use another file.
Never hard-code years or ``Path("data/...")`` elsewhere: import from here.
"""

from __future__ import annotations

import os
from pathlib import Path
import tomllib
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("WDS_CONFIG", PROJECT_ROOT / "configs" / "default.toml"))

_DEFAULTS: dict[str, Any] = {
    "years": {
        "train_first": 2018,
        "train_last": 2024,
        "eval": [2025, 2026],
        "walk_forward_start": 2021,
    },
    "paths": {
        "raw": "data/raw-training-data",
        "api_cache": "data/api_cache",
        "raw_api": "data/raw-api",
        "cleaned": "data/cleaned-training-data",
        "priors": "data/processed_priors",
        "datasets": "data/datasets",
        "models": "models",
    },
}


def _load() -> dict[str, Any]:
    cfg = {section: dict(values) for section, values in _DEFAULTS.items()}
    if CONFIG_PATH.is_file():
        with CONFIG_PATH.open("rb") as fh:
            user = tomllib.load(fh)
        for section, values in user.items():
            cfg.setdefault(section, {}).update(values)
    return cfg


_CFG = _load()


def _path(key: str) -> Path:
    p = Path(_CFG["paths"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p


# --- Seasons -----------------------------------------------------------------
TRAIN_FIRST_YEAR: int = int(_CFG["years"]["train_first"])
TRAIN_LAST_YEAR: int = int(_CFG["years"]["train_last"])
TRAIN_YEARS: tuple[int, ...] = tuple(range(TRAIN_FIRST_YEAR, TRAIN_LAST_YEAR + 1))
EVAL_YEARS: tuple[int, ...] = tuple(int(y) for y in _CFG["years"]["eval"])
WALK_FORWARD_START_YEAR: int = int(_CFG["years"]["walk_forward_start"])
TRAIN_TAG: str = f"{TRAIN_FIRST_YEAR}_{TRAIN_LAST_YEAR}"  # used in cache / dataset file names

# Seasons that come from the F1Archive API instead of the static export.
API_YEARS: tuple[int, ...] = tuple(y for y in EVAL_YEARS if y > TRAIN_LAST_YEAR)

# --- Directories -------------------------------------------------------------
RAW_DIR: Path = _path("raw")
API_CACHE_DIR: Path = _path("api_cache")
RAW_API_DIR: Path = _path("raw_api")
CLEANED_DIR: Path = _path("cleaned")
PRIORS_DIR: Path = _path("priors")
DATASETS_DIR: Path = _path("datasets")
MODELS_DIR: Path = _path("models")
MODEL_C_CACHE_DIR: Path = MODELS_DIR / "model_c_cache"


def is_train_year(year: int) -> bool:
    return TRAIN_FIRST_YEAR <= int(year) <= TRAIN_LAST_YEAR


def years_up_to(year: int) -> tuple[int, ...]:
    """All seasons from the first training season through ``year`` (inclusive)."""
    return tuple(range(TRAIN_FIRST_YEAR, int(year) + 1))


def api_raw_year_dirs(years: tuple[int, ...] | list[int] | None = None) -> list[Path]:
    """Converted API season directories that exist on disk (sorted by year).

    When ``years`` is None, discovers every numeric year subdirectory under ``RAW_API_DIR``
    so future seasons (2027+) are automatically picked up without editing ``default.toml``.
    """
    if years is not None:
        return [RAW_API_DIR / str(y) for y in sorted(set(int(y) for y in years)) if (RAW_API_DIR / str(y) / "sessions.parquet").is_file()]
    if not RAW_API_DIR.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in RAW_API_DIR.iterdir():
        if child.is_dir() and child.name.isdigit() and (child / "sessions.parquet").is_file():
            found.append((int(child.name), child))
    found.sort(key=lambda pair: pair[0])
    return [path for _, path in found]
