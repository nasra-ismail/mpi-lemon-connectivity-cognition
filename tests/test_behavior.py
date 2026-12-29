import pandas as pd
import pytest

from lemon_connectivity.behavior import (
    AGE_COLUMN,
    EDUCATION_COLUMN,
    SEX_COLUMN,
    build_participant_table,
    code_age_group,
    code_education,
    code_lps_score,
    code_sex,
)


def _metadata() -> pd.DataFrame:
    """Return artificial participants; none of these rows are real."""
    return pd.DataFrame(
        {
            "ID": ["sub-900003", "sub-900001", "sub-900002"],
            AGE_COLUMN: ["20-25", "65-70", "35-40"],
            SEX_COLUMN: ["1", "2", "2"],
            EDUCATION_COLUMN: ["Gymansium", "Realschule", "pasted note"],
        }
    )


def _lps() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": ["sub-900001", "sub-900002", "sub-900003"],
            "LPS_1": ["11", "22", "33"],
            "LPS_2": ["a comment", " ", ""],
        }
    )


def test_lps_score_accepts_limits_and_keeps_missing() -> None:
    scores = code_lps_score(pd.Series(["0", " 40 ", "NA", "", None]))
    assert scores.iloc[:2].tolist() == [0, 40]
    assert scores.iloc[2:].isna().all()


@pytest.mark.parametrize("value", ["41", "-1", "19.5", "forgot glasses"])
def test_lps_score_rejects_impossible_values(value: str) -> None:
    with pytest.raises(ValueError, match="LPS score"):
        code_lps_score(pd.Series(["20", value]))


def test_age_group_uses_young_as_first_category() -> None:
    groups = code_age_group(pd.Series(["20-25", "35-40", "55-60", "75-80", "NA"]))
    assert groups.iloc[:4].tolist() == ["young", "young", "elderly", "elderly"]
    assert pd.isna(groups.iloc[4])
    assert groups.cat.categories.tolist() == ["young", "elderly"]


@pytest.mark.parametrize("value", ["40-45", "50-55", "25-20", "23", "old"])
def test_age_group_rejects_uncovered_bins(value: str) -> None:
    with pytest.raises(ValueError, match="outside the two age groups"):
        code_age_group(pd.Series([value]))


def test_sex_uses_documented_codes_and_female_first() -> None:
    sex = code_sex(pd.Series(["1", "2", ""]))
    assert sex.iloc[:2].tolist() == ["female", "male"]
    assert pd.isna(sex.iloc[2])
    assert sex.cat.categories.tolist() == ["female", "male"]


def test_sex_rejects_unknown_code() -> None:
    with pytest.raises(ValueError, match="Unexpected sex codes"):
        code_sex(pd.Series(["1", "3"]))


def test_education_groups_levels_and_separates_missing_reasons() -> None:
    coded = code_education(
        pd.Series(
            [
                "Gymnasium",
                "Gymansium",
                "Realschule",
                "Hauptschule",
                "none (Hauptschule not finished)",
                "pasted note",
                "NA",
            ]
        )
    )
    assert coded["education_group"].iloc[:5].tolist() == [
        "gymnasium",
        "gymnasium",
        "below_gymnasium",
        "below_gymnasium",
        "below_gymnasium",
    ]
    assert coded["education_group"].iloc[5:].isna().all()
    assert coded["education_level"].iloc[5:].isna().all()
    assert coded["education_status"].tolist() == ["valid"] * 5 + [
        "unrecognized",
        "missing",
    ]
    assert coded["education_group"].cat.categories[0] == "gymnasium"


def test_participant_table_matches_rows_by_id() -> None:
    table = build_participant_table(_metadata(), _lps())
    assert table["behavioral_id"].tolist() == [
        "sub-900001",
        "sub-900002",
        "sub-900003",
    ]
    assert table["lps2_score"].tolist() == [11, 22, 33]
    assert table["age_group"].tolist() == ["elderly", "young", "young"]
    assert table["lps2_comment_flag"].tolist() == [True, False, False]
    assert table["education_status"].tolist() == ["valid", "unrecognized", "valid"]


def test_participant_table_rejects_duplicate_ids() -> None:
    lps = pd.concat([_lps(), _lps().iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate participant IDs"):
        build_participant_table(_metadata(), lps)


def test_participant_table_rejects_different_participants() -> None:
    with pytest.raises(ValueError, match="same participants"):
        build_participant_table(_metadata(), _lps().iloc[:2])


def test_participant_table_rejects_invalid_ids_and_missing_columns() -> None:
    with pytest.raises(ValueError, match="invalid participant IDs"):
        build_participant_table(_metadata().assign(ID=["1", "2", "3"]), _lps())
    with pytest.raises(ValueError, match="missing columns"):
        build_participant_table(_metadata(), _lps().drop(columns="LPS_1"))
