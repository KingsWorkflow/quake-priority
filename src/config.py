from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
SAMPLE_BUILDINGS_PATH = ROOT / "data" / "sample_building_register.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
FIGURES_DIR = ROOT / "reports" / "figures"

SEED = 42
TEST_SIZE = 0.2
GROUP_COL = "district_id"

TARGET_RAW = "damage_grade"

LEAKY_COLS = ["count_floors_post_eq", "height_ft_post_eq"]

ID_COLS = ["building_id"]

NUMERIC_FEATURES = [
    "count_floors_pre_eq",
    "age_building",
    "plinth_area_sq_ft",
    "height_ft_pre_eq",
]

CATEGORICAL_FEATURES = [
    "land_surface_condition",
    "foundation_type",
    "roof_type",
    "ground_floor_type",
    "other_floor_type",
    "position",
    "plan_configuration",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES  # district_id EXCLUDED

PRIORITY_CUTOFFS = {"high": 0.65, "medium": 0.35}

DECISION_THRESHOLD = 0.5

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "class_weight": "balanced",
}
