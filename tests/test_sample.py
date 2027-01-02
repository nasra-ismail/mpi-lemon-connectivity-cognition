import pandas as pd
import pytest

from lemon_connectivity.sample import build_sample


@pytest.fixture
def inputs():
    ids = [f"sub-{i:06}" for i in range(10)]
    behavior = pd.DataFrame(
        {
            "behavioral_id": ids[:4],
            "lps2_score": "0",
            "age_group": "young",
            "sex": "female",
            "education_group": "gymnasium",
        }
    )
    lookup = pd.DataFrame({"Initial_ID": ids[:4], "INDI_ID": ids[4:8]})
    qc = pd.DataFrame(
        {"canonical_id": ids[5:9], "qc_passed": True, "retained_for_analysis": True}
    )
    scores = pd.DataFrame(
        {
            "canonical_id": ids[5:9],
            "system_segregation": 0.2,
            "calculation_status": "calculated",
        }
    )
    return behavior, lookup, qc, scores


def test_union_and_first_failure(inputs):
    behavior, lookup, qc, scores = inputs
    lookup.loc[1, "INDI_ID"] = " sub-000005 "
    qc.loc[1, "qc_passed"] = False
    behavior.loc[2:3, "education_group"] = None
    audit, flow = build_sample(behavior, lookup.iloc[::-1], qc, scores)
    assert flow.excluded.tolist() == [0, 1, 1, 1, 0, 0, 0, 0, 1]
    assert flow.remaining.iloc[-1] == 1
    assert audit.loc[audit.included, "behavioral_id"].tolist() == ["sub-000001"]
    assert audit.exclusion_reason.notna().sum() == 4


@pytest.mark.parametrize(
    "source,key",
    [
        (0, "behavioral_id"),
        (1, "Initial_ID"),
        (1, "INDI_ID"),
        (2, "canonical_id"),
        (3, "canonical_id"),
    ],
)
@pytest.mark.parametrize("bad", [None, "12345", "duplicate"])
def test_invalid_keys(inputs, source, key, bad):
    table = inputs[source]
    table.loc[1, key] = " " + table.loc[0, key] if bad == "duplicate" else bad
    with pytest.raises(ValueError, match=key):
        build_sample(*inputs)


def test_missing_links_scores_and_features(inputs):
    behavior, lookup, qc, scores = inputs
    behavior.loc[2, "lps2_score"] = None
    scores.loc[2, "system_segregation"] = float("inf")
    audit, flow = build_sample(behavior, lookup.iloc[2:], qc, scores)
    assert flow.excluded.tolist() == [0, 2, 2, 0, 1, 1, 0, 0, 0]
    assert not audit.included.any()
