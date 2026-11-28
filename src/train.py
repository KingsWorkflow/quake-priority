
import joblib
import mlflow
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import grouped_split, load_raw, build_target, drop_leaky
from src.config import (
    FEATURES,
    MODEL_PATH,
    DATA_RAW,
    LGBM_PARAMS,
)
from src.evaluate import evaluate
from src.features import build_preprocessor
from src.utils import get_logger, set_seed

logger = get_logger("kilo")


def train():
    set_seed(42)
    raw_path = DATA_RAW / "NepalEarthquakeDamage2015.csv"
    df = load_raw(raw_path)
    df = build_target(df)
    df = drop_leaky(df)
    train_df, test_df = grouped_split(df)
    X_train = train_df[FEATURES]
    y_train = train_df["severe"].values
    X_test = test_df[FEATURES]
    y_test = test_df["severe"].values

    preprocessor = build_preprocessor()
    mlflow.set_tracking_uri("./mlruns")
    mlflow.set_experiment("quake-priority")

    with mlflow.start_run(run_name="baseline-and-lightgbm"):
        mlflow.log_params({"seed": 42, "test_size": 0.2, "split": "district_group"})

        majority = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]).fit(X_train, y_train)
        mlflow.log_metrics({f"majority_{k}": v for k, v in evaluate(majority, X_test, y_test).items()})

        logistic = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]).fit(X_train, y_train)
        mlflow.log_metrics({f"logistic_{k}": v for k, v in evaluate(logistic, X_test, y_test).items()})

        lightgbm_params = dict(LGBM_PARAMS)
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LGBMClassifier(**lightgbm_params)),
        ]).fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        mlflow.log_params(lightgbm_params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH), "saved_models")

    logger.info(
        "trained model on %d rows; test rows=%d; metrics=%s",
        len(X_train),
        len(X_test),
        metrics,
    )
    return MODEL_PATH


if __name__ == "__main__":
    print(train())

