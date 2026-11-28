from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"


def test_model_info():
    client = TestClient(app)
    r = client.get("/model-info")
    assert r.status_code == 200
    data = r.json()
    assert "model_path" in data
    assert "version" in data
    assert data["version"] == "1.0.0"


def test_predict():
    payload = {
        "district_id": 23,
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
    try:
        r = client.post("/predict", json=payload)
    except Exception:
        raise AssertionError("POST /predict raised an exception")
    assert r.status_code == 200, f"expected 200, got {r.status_code}: {r.text}"
    data = r.json()
    assert set(data.keys()) >= {"severe_probability", "prediction", "priority", "model_version"}


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
