"""Coding rules for the LPS-2 outcome and the core covariates (issue #17).

Each function applies one written rule and refuses values the rule does not cover,
so an unexpected label can never be guessed or dropped silently.
"""

from __future__ import annotations

import re

import pandas as pd

from lemon_connectivity.identifiers import (
    clean_participant_ids,
    validate_canonical_participant_ids,
)

LPS_MAX_SCORE = 40
AGE_COLUMN = "Age"
SEX_COLUMN = "Gender_ 1=female_2=male"
EDUCATION_COLUMN = "Education"
LPS_SCORE_COLUMN = "LPS_1"
LPS_COMMENT_COLUMN = "LPS_2"

# The first category is the reference group in the regression model.
AGE_GROUPS = ["young", "elderly"]
SEX_CATEGORIES = ["female", "male"]
EDUCATION_GROUPS = ["gymnasium", "below_gymnasium"]

YOUNG_MAX_AGE = 40
ELDERLY_MIN_AGE = 55
SEX_CODES = {"1": "female", "2": "male"}
EDUCATION_LEVELS = {
    "Gymnasium": "gymnasium",
    "Gymansium": "gymnasium",  # spelling error in the source file
    "Realschule": "realschule",
    "Hauptschule": "hauptschule",
    "none (Hauptschule not finished)": "no_certificate",
}
MISSING_TEXT = ("", "NA")


def _clean_text(values: pd.Series) -> pd.Series:
    """Trim spaces and convert blank or ``NA`` text to missing."""
    text = values.astype("string").str.strip()
    return text.mask(text.isin(MISSING_TEXT))


def _categorical(values: pd.Series, categories: list[str]) -> pd.Series:
    return values.astype(pd.CategoricalDtype(categories))


def code_lps_score(values: pd.Series) -> pd.Series:
    """Return LPS-2 raw scores as whole numbers from 0 to 40."""
    text = _clean_text(values)
    valid = text.str.fullmatch(r"[0-9]+").fillna(True).astype(bool)
    if not valid.all():
        raise ValueError(
            f"{int((~valid).sum())} LPS score(s) are not whole numbers; "
            "check that the score column was used, not the comment column"
        )
    scores = text.astype("Int64")
    if (scores > LPS_MAX_SCORE).any():
        raise ValueError(f"LPS scores must be between 0 and {LPS_MAX_SCORE}")
    return scores


def code_age_group(age_bins: pd.Series) -> pd.Series:
    """Convert five-year age bins such as ``20-25`` to young or elderly."""

    def assign(age_bin: str) -> str:
        match = re.fullmatch(r"(\d+)-(\d+)", age_bin)
        if match:
            lower, upper = int(match.group(1)), int(match.group(2))
            if lower < upper <= YOUNG_MAX_AGE:
                return "young"
            if ELDERLY_MIN_AGE <= lower < upper:
                return "elderly"
        raise ValueError(f"Age bin is outside the two age groups: {age_bin!r}")

    return _categorical(
        _clean_text(age_bins).map(assign, na_action="ignore"), AGE_GROUPS
    )


def code_sex(codes: pd.Series) -> pd.Series:
    """Convert the documented codes, 1 = female and 2 = male, to labels."""
    text = _clean_text(codes)
    unexpected = set(text.dropna()) - set(SEX_CODES)
    if unexpected:
        raise ValueError(f"Unexpected sex codes: {sorted(unexpected)}")
    return _categorical(text.map(SEX_CODES), SEX_CATEGORIES)


def code_education(levels: pd.Series) -> pd.DataFrame:
    """Return the cleaned school level, two-level group, and coding status.

    Text that is not a known school level becomes missing with the status
    ``unrecognized``, which keeps it separate from a cell that was blank.
    """
    text = _clean_text(levels)
    level = text.map(EDUCATION_LEVELS).astype("string")

    group = pd.Series("below_gymnasium", index=text.index, dtype="string")
    group = group.mask(level.eq("gymnasium").fillna(False), "gymnasium")
    group = group.mask(level.isna())

    status = pd.Series("valid", index=text.index, dtype="string")
    status = status.mask(level.isna(), "unrecognized").mask(text.isna(), "missing")

    return pd.DataFrame(
        {
            "education_level": level,
            "education_group": _categorical(group, EDUCATION_GROUPS),
            "education_status": status,
        }
    )


def build_participant_table(metadata: pd.DataFrame, lps: pd.DataFrame) -> pd.DataFrame:
    """Return one coded row per participant from the metadata and LPS tables."""
    required = {
        "metadata": (metadata, ["ID", AGE_COLUMN, SEX_COLUMN, EDUCATION_COLUMN]),
        "lps": (lps, ["ID", LPS_SCORE_COLUMN, LPS_COMMENT_COLUMN]),
    }
    for name, (frame, columns) in required.items():
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        report = validate_canonical_participant_ids(frame["ID"])
        if not report["all_match_canonical_format"]:
            raise ValueError(f"{name} contains missing or invalid participant IDs")
        if report["duplicate_canonical_ids"]:
            raise ValueError(f"{name} contains duplicate participant IDs")

    metadata = metadata.assign(ID=clean_participant_ids(metadata["ID"]))
    lps = lps.assign(ID=clean_participant_ids(lps["ID"]))
    if set(metadata["ID"]) != set(lps["ID"]):
        raise ValueError("metadata and lps do not contain the same participants")

    merged = metadata[["ID", AGE_COLUMN, SEX_COLUMN, EDUCATION_COLUMN]].merge(
        lps[["ID", LPS_SCORE_COLUMN, LPS_COMMENT_COLUMN]],
        on="ID",
        validate="one_to_one",
    )
    table = pd.DataFrame(
        {
            "behavioral_id": merged["ID"],
            "lps2_score": code_lps_score(merged[LPS_SCORE_COLUMN]),
            "lps2_comment_flag": _clean_text(merged[LPS_COMMENT_COLUMN]).notna(),
            "age_bin": _clean_text(merged[AGE_COLUMN]),
            "age_group": code_age_group(merged[AGE_COLUMN]),
            "sex": code_sex(merged[SEX_COLUMN]),
        }
    ).join(code_education(merged[EDUCATION_COLUMN]))
    return table.sort_values("behavioral_id", ignore_index=True)
