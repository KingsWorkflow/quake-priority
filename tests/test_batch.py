import pandas as pd
import numpy as np
import pytest

from app.batch import paginate_inspections, rank_inspections, validate_batch
from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SAMPLE_BUILDINGS_PATH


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


def test_rank_inspections_keeps_house_location_and_sorts_by_risk():
    frame = pd.concat([_sample_frame(), _sample_frame()], ignore_index=True)
    frame["building_id"] = ["HOUSE-LOW", "HOUSE-HIGH"]
    frame["district_id"] = [12, 13]
    frame["ward_id"] = [1, 4]

    class FixedRiskModel:
        def predict_proba(self, features):
            severe_probability = np.array([0.2, 0.9])
            return np.column_stack((1 - severe_probability, severe_probability))

    ranked = rank_inspections(frame, model=FixedRiskModel())

    assert ranked["building_id"].tolist() == ["HOUSE-HIGH", "HOUSE-LOW"]
    assert ranked["ward_id"].tolist() == [4, 1]
    assert ranked["rank"].tolist() == [1, 2]


def test_sample_building_file_matches_upload_format():
    frame, warnings = validate_batch(SAMPLE_BUILDINGS_PATH.read_bytes())
    legacy_path = SAMPLE_BUILDINGS_PATH.with_name("sample_buildings.csv")
    legacy_frame, _ = validate_batch(legacy_path.read_bytes())

    assert len(frame) == 100
    assert {"building_id", "district_id", "ward_id", "address"} <= set(frame.columns)
    assert not warnings
    assert legacy_frame.equals(frame)


def test_sample_building_file_can_be_ranked():
    frame, _ = validate_batch(SAMPLE_BUILDINGS_PATH.read_bytes())

    class AgeRiskModel:
        def predict_proba(self, features):
            severe_probability = features["age_building"].to_numpy() / 100
            return np.column_stack((1 - severe_probability, severe_probability))

    ranked = rank_inspections(frame, model=AgeRiskModel())

    assert len(ranked) == 100
    assert ranked["rank"].tolist() == list(range(1, 101))
    assert ranked["probability"].is_monotonic_decreasing
    assert ranked["building_id"].str.startswith("SAMPLE-HOUSE-").all()


def test_paginate_inspections_returns_five_rows_per_page():
    frame = pd.DataFrame({"rank": range(1, 13)})

    second_page, page_count = paginate_inspections(frame, page=2, page_size=5)

    assert second_page["rank"].tolist() == [6, 7, 8, 9, 10]
    assert page_count == 3
