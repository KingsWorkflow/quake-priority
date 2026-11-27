
import logging

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.data import (
    grouped_split,
    load_raw,
    build_target,
    drop_leaky,
    assert_no_leakage,
)
from src.config import (
    FEATURES,
    MODEL_PATH,
    DATA_RAW,
    TEST_SIZE,
    SEED,
    CATEGORICAL_FEATURES,
    LGBM_PARAMS,
)
from src.evaluate import evaluate
from src.predict import predict_single

logger = get_logger("kilo")


def build_preprocessor():
    """Build the ColumnTransformer pipeline for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def train():
    raw_path = DATA_RAW / "earthquake_damage_nepal.csv"
    df = load_raw(raw_path)
    df = build_target(df)
    df = drop_leaky(df)
    train_df, test_df = grouped_split(df)
    X_train, y_train = train_df[FEATURES], (train_df["severe"]).values
    X_test, y_test = test_df[FEATURES], (test_df["severe"]).values
    preprocessor = build_preprocessor()
    model = LGBMClassifier(class_weight="balanced", **LGBM_PARAMS).fit(preprocessor.fit_transform(X_train), y_train)
    mlflow.set_tracking_uri("./mlruns")
    logger.info(f"trained model on {len(X_train)} rows")
    joblib.dump(model, MODEL_PATH)
    return MODEL_PATH

