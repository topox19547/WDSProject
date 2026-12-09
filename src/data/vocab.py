"""Single source of truth for constructor / driver vocabularies.

Used by the cleaning pipeline (stable ``constructor_id`` slugs), by the feature code
(model-facing categorical labels) and by the legacy Model A.

Two different names exist for every constructor on purpose:

* ``id``    - stable slug written to the cleaned parquet files (``sauber_audi``, ``rb`` ...).
* ``label`` - categorical value the *trained bundles* know (``ALFA ROMEO``, ``ALPHATAURI`` ...).
  The labels are historical and misleading (Audi is the Sauber lineage, Racing Bulls the
  Toro Rosso / AlphaTauri lineage) but are kept so existing bundles stay valid. Changing a
  label requires retraining every model.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Any, Iterable

import pandas as pd


@dataclass(frozen=True)
class Constructor:
    id: str
    label: str
    names: tuple[str, ...]  # team names as published by the data sources (any case)


CONSTRUCTORS: tuple[Constructor, ...] = (
    Constructor("alpine", "ALPINE", ("Renault", "Alpine", "Alpine F1 Team")),
    Constructor(
        "aston_martin",
        "ASTON MARTIN",
        ("Force India", "Racing Point", "Aston Martin", "Aston Martin Aramco"),
    ),
    Constructor("ferrari", "FERRARI", ("Ferrari", "Scuderia Ferrari")),
    Constructor("haas", "HAAS F1 TEAM", ("Haas F1 Team", "Haas")),
    Constructor("mclaren", "MCLAREN", ("McLaren",)),
    Constructor("mercedes", "MERCEDES", ("Mercedes",)),
    Constructor(
        "rb",
        "ALPHATAURI",
        ("Toro Rosso", "Scuderia Toro Rosso", "AlphaTauri", "RB", "Racing Bulls", "Visa Cash App RB"),
    ),
    Constructor("red_bull", "RED BULL RACING", ("Red Bull Racing", "Red Bull")),
    Constructor(
        "sauber_audi",
        "ALFA ROMEO",
        ("Sauber", "Alfa Romeo Racing", "Alfa Romeo", "Kick Sauber", "Audi", "Audi F1 Team"),
    ),
    Constructor("williams", "WILLIAMS", ("Williams",)),
    # New 2026 entrant: no lineage, so the label is its own (unseen by bundles trained <= 2024).
    Constructor("cadillac", "CADILLAC", ("Cadillac", "Cadillac F1 Team")),
)

# Ids written by earlier versions of the cleaning pipeline (kept so old cleaned parquet still resolves).
_LEGACY_IDS: dict[str, str] = {"sauber": "sauber_audi"}


def _key(value: Any) -> str:
    """Case / punctuation-insensitive lookup key."""
    return re.sub(r"[^A-Z0-9]+", " ", str(value).upper()).strip()


def _build_lookup() -> dict[str, Constructor]:
    lookup: dict[str, Constructor] = {}
    for c in CONSTRUCTORS:
        for token in (c.id, c.label, *c.names):
            lookup[_key(token)] = c
    for legacy, current in _LEGACY_IDS.items():
        lookup[_key(legacy)] = next(c for c in CONSTRUCTORS if c.id == current)
    return lookup


_LOOKUP = _build_lookup()
_BY_ID = {c.id: c for c in CONSTRUCTORS}


def resolve_constructor(value: Any) -> Constructor | None:
    """Resolve a team name, cleaned slug or model label to a known constructor (or None)."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return _LOOKUP.get(_key(value))


def constructor_slug(name: Any) -> str:
    """Stable ``constructor_id`` for a team name; unseen teams fall back to a slug of their name."""
    c = resolve_constructor(name)
    if c is not None:
        return c.id
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def constructor_names_by_id() -> dict[str, list[str]]:
    return {c.id: list(c.names) for c in CONSTRUCTORS}


def name_to_constructor_id() -> dict[str, str]:
    """Exact team name -> constructor id for all known names (used by the cleaning pipeline)."""
    return {name: c.id for c in CONSTRUCTORS for name in c.names}


def to_model_label(series: pd.Series) -> pd.Series:
    """Map team names, cleaned slugs or labels to the categorical label used by the models.

    Unknown teams keep their (upper-cased) name, i.e. they appear as an unseen category.
    """

    def _label(val: Any) -> str:
        if pd.isna(val):
            return "UNKNOWN"
        c = _LOOKUP.get(_key(val))
        if c is not None:
            return c.label
        text = str(val).strip().upper()
        return text or "UNKNOWN"

    return series.map(_label).astype("string")


# --- Drivers -----------------------------------------------------------------
# Canonical upper-case full names, preventing mid-season driver splits (e.g. Antonelli 2025).
DRIVER_NAME_ALIASES: dict[str, str] = {
    "ANDREA KIMI ANTONELLI": "KIMI ANTONELLI",
    "ALEX ALBON": "ALEXANDER ALBON",
    "CARLOS SAINZ JR": "CARLOS SAINZ",
    "CARLOS SAINZ JR.": "CARLOS SAINZ",
    "GUANYU ZHOU": "ZHOU GUANYU",
}


def normalize_driver_name(series: pd.Series) -> pd.Series:
    """Strip diacritics, normalize whitespace/case, and unify known driver name aliases."""

    def _clean(val: Any) -> str:
        if pd.isna(val):
            return "UNKNOWN"
        text = str(val).strip()
        if not text:
            return "UNKNOWN"
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
        text = " ".join(text.upper().split())
        return DRIVER_NAME_ALIASES.get(text, text)

    return series.map(_clean).astype("string")


def driver_slug(name: Any) -> str:
    """Stable fallback driver id (lower snake case) when the source gives no Jolpica id."""
    cleaned = normalize_driver_name(pd.Series([name])).iloc[0]
    return re.sub(r"[^a-z0-9]+", "_", cleaned.lower()).strip("_")


def known_constructor_ids() -> Iterable[str]:
    return _BY_ID.keys()
