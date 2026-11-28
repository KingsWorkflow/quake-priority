import pandas as pd
import pytest

from app.batch import validate_batch
from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _sample_frame():
    row = {
        "count_floors_pre_eq": 2,
        "age_building": 15,
        "plinth_area_sq_ft": 400,
        "height_ft_pre_eq": 18,
    }
    row.update({feature: "example" for feature in CATEGORICAL_FEATURES})
    return pd.DataFrame([row])


def test_validate_batch_allows_optional_district_and_ignores_leaky_fields():
    frame = _sample_frame()
    frame["height_ft_post_eq"] = 20
    frame["damage_grade"] = "Grade 5"

    result, warnings = validate_batch(frame.to_csv(index=False).encode())

    assert result.loc[0, "district_id"] == "Not provided"
    assert any("district_id" in warning for warning in warnings)
    assert any("not used" in warning for warning in warnings)


def test_validate_batch_rejects_non_numeric_model_input():
    frame = _sample_frame()
    frame[NUMERIC_FEATURES[0]] = frame[NUMERIC_FEATURES[0]].astype(object)
    frame.loc[0, NUMERIC_FEATURES[0]] = "two"

    with pytest.raises(ValueError, match="non-numeric"):
        validate_batch(frame.to_csv(index=False).encode())
