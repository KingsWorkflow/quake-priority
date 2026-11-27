from src.data import (
    load_raw,
    build_target,
    drop_leaky,
    grouped_split,
    assert_no_leakage,
)


def _make_df():
    return pd.DataFrame({
        "building_id": [1],
        "district_id": [1],
        "count_floors_pre_eq": [2],
        "age_building": [15],
        "plinth_area_sq_ft": [400],
        "height_ft_pre_eq": [18],
        "land_surface_condition": ["Flat"],
        "foundation_type": ["Mud mortar-Stone/Brick"],
        "roof_type": ["Bamboo/Timber-Light roof"],
        "ground_floor_type": ["Mud"],
        "other_floor_type": ["Timber/Bamboo-Mud"],
        "position": ["Not attached"],
        "plan_configuration": ["Rectangular"],
        "damage_grade": [0],
    })


def test_load_raw():
    p = tempfile.mktemp(suffix=".csv")
    df = _make_df()
    df.to_csv(p, index=False)
    loaded = load_raw(p)
    assert "severe" not in loaded.columns


def test_build_target():
    df = _make_df()
    df = build_target(df)
    assert "severe" in df.columns
    assert "damage_grade" not in df.columns


def test_drop_leaky():
    df = _make_df()
    df = build_target(df)
    df = drop_leaky(df)
    assert "count_floors_post_eq" not in df.columns
    assert "height_ft_post_eq" not in df.columns
    assert "building_id" not in df.columns


def test_grouped_split():
    df = _make_df()
    df = build_target(df)
    df = drop_leaky(df)
    train, test = grouped_split(df)
    assert len(train) > 0 and len(test) > 0
