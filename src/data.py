
import pandas as pd
from src.utils import get_logger
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.config import (
    FEATURES,
    LEAKY_COLS,
    ID_COLS,
    GROUP_COL,
    TEST_SIZE,
    SEED,
)

logger = get_logger("kilo")


def load_raw(path):
    """Load raw CSV into a DataFrame and validate expected columns are present."""
    df = pd.read_csv(path)
    for col in ("building_id", "district_id", "damage_grade"):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {path}")
    for col in FEATURES:
        if col not in df.columns:
            raise ValueError(f"Missing required feature '{col}' in {path}")
    logger.info(f"load_raw({path}) shape={df.shape}")
    return df


def build_target(df):
    """Add 'severe' (1 if damage_grade >= 4 else 0) and drop 'damage_grade'."""
    df = df.copy()
    if "damage_grade" in df.columns:
        numeric_grade = pd.to_numeric(df["damage_grade"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        df["severe"] = (numeric_grade >= 4).astype(int)
        if numeric_grade.isna().all():
            raise ValueError("No valid damage_grade values found")
        df.drop(columns=["damage_grade"], inplace=True)
    else:
        df["severe"] = 0
    logger.info(f"build_target rows={len(df)} severe_sum={int(df['severe'].sum())}")
    return df


def drop_leaky(df):
    """Drop LEAKY_COLS and ID_COLS if present."""
    df = df.copy()
    for col in LEAKY_COLS:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
    for col in ID_COLS:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
    logger.info(f"drop_leaky removed {LEAKY_COLS + ID_COLS}")
    return df


def grouped_split(df):
    """GroupShuffleSplit on district_id, test_size=TEST_SIZE, seed=SEED."""
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=SEED,
    )
    train_indices, test_indices = next(gss.split(df, groups=df[GROUP_COL]))
    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()
    logger.info(f"grouped_split train={len(train_df)} test={len(test_df)}")
    return train_df, test_df


def assert_no_leakage(feature_list):
    """Raise if any column in feature_list is a leakage column (district_id or leaky)."""
    bad = [col for col in feature_list if col in LEAKY_COLS or col in ID_COLS or col == GROUP_COL]
    if bad:
        raise AssertionError(f"feature list contains leakage columns: {bad}")
