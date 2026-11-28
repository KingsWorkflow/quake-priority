

def test_priority_boundaries():
    assert priority_tier(0.64) == "Medium"
    assert priority_tier(0.65) == "High"
    assert priority_tier(0.35) == "Medium"
    assert priority_tier(0.34) == "Low"


def test_predict_single_keys():
    record = {
        "district_id": 1,
        "count_floors_pre_eq": 2,
        "age_building": 15,
        "plinth_area_sq_ft": 400,
        "height_ft_pre_eq": 18,
        "land_surface_condition": "Flat",
        "foundation_type": "Mud mortar-Stone/Brick",
        "roof_type": "Bamboo/Timber-Light roof",
        "ground_floor_type": "Mud",
        "other_floor_type": "Timber/Bamboo-Mud",
        "position": "Not attached",
        "plan_configuration": "Rectangular",
    }
    result = predict_single(record)
    assert set(result.keys()) == {"severe_probability", "prediction", "priority", "model_version"}
from src.predict import predict_single, priority_tier
