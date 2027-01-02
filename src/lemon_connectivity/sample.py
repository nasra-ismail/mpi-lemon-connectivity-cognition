"""Link behavioral IDs to INDI matrix IDs and account for first exclusions."""

import numpy as np
import pandas as pd

from .behavior import AGE_GROUPS, EDUCATION_GROUPS, SEX_CATEGORIES, code_lps_score
from .identifiers import clean_participant_ids, validate_canonical_participant_ids

STEPS = {
    "has_matrix": "Behavior only (no matrix record)",
    "has_behavior": "Matrix only (no behavioral record)",
    "passes_qc": "Matrix QC failed or not retained",
    "has_connectivity": "Missing or invalid system segregation",
    "has_outcome": "Missing LPS-2 score",
    "has_age": "Missing age group",
    "has_sex": "Missing sex",
    "has_education": "Missing education group",
}


def _keyed(frame, key):
    ids = clean_participant_ids(frame[key])
    report = validate_canonical_participant_ids(ids)
    if not report["all_match_canonical_format"] or report["duplicate_canonical_ids"]:
        raise ValueError(f"Missing, malformed or duplicate {key}")
    return frame.assign(**{key: ids})


def build_sample(behavior, lookup, qc, features):
    """Return the local union audit and aggregate sequential flow.

    QC is the matrix inventory. A feature without an inventory row indicates
    inconsistent upstream files. Lookup-only rows are outside both cohorts.
    """
    links = _keyed(_keyed(lookup, "Initial_ID"), "INDI_ID")[
        ["Initial_ID", "INDI_ID"]
    ].rename(columns={"Initial_ID": "behavioral_id", "INDI_ID": "canonical_id"})
    people = _keyed(behavior, "behavioral_id").merge(
        links, on="behavioral_id", how="left", validate="one_to_one"
    )
    people["lps2_score"] = code_lps_score(people.lps2_score)
    matrices = _keyed(qc, "canonical_id")[
        ["canonical_id", "qc_passed", "retained_for_analysis"]
    ]
    scores = _keyed(features, "canonical_id")[
        ["canonical_id", "system_segregation", "calculation_status"]
    ]
    if not scores.canonical_id.isin(matrices.canonical_id).all():
        raise ValueError("Segregation results without QC records")
    matrices = matrices.merge(
        scores, on="canonical_id", how="left", validate="one_to_one"
    )
    matrices["has_matrix"] = True
    # Never match null keys, even if several behavioral IDs lack a lookup.
    mapped = people.canonical_id.notna()
    joined = people.loc[mapped].merge(
        matrices, on="canonical_id", how="outer", validate="one_to_one"
    )
    audit = pd.concat([joined, people.loc[~mapped]], ignore_index=True)
    audit["has_matrix"] = audit.has_matrix.notna()
    audit["has_behavior"] = audit.behavioral_id.notna()
    audit["passes_qc"] = (
        audit.qc_passed.eq(True) & audit.retained_for_analysis.eq(True)
    ).fillna(False)
    values = pd.to_numeric(audit.system_segregation, errors="coerce")
    audit["system_segregation"] = values
    audit["has_connectivity"] = (
        audit.calculation_status.eq("calculated") & np.isfinite(values)
    ).fillna(False)
    audit["has_outcome"] = audit.lps2_score.notna()
    audit["has_age"] = audit.age_group.isin(AGE_GROUPS)
    audit["has_sex"] = audit.sex.isin(SEX_CATEGORIES)
    audit["has_education"] = audit.education_group.isin(EDUCATION_GROUPS)
    audit["has_covariates"] = audit[["has_age", "has_sex", "has_education"]].all(axis=1)

    rows = [("Union of both sources", 0, len(audit))]
    audit["included"] = True
    audit["exclusion_reason"] = pd.Series(pd.NA, index=audit.index, dtype="string")
    for flag, reason in STEPS.items():
        excluded = audit.included & ~audit[flag]
        audit.loc[excluded, "exclusion_reason"] = reason
        audit.loc[excluded, "included"] = False
        rows.append((reason, excluded.sum(), audit.included.sum()))
    return audit, pd.DataFrame(
        rows, columns=["step_or_reason", "excluded", "remaining"]
    )
