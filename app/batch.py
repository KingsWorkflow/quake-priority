from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd

from src.config import FEATURES, NUMERIC_FEATURES


def validate_batch(file_bytes: bytes) -> tuple[pd.DataFrame, list[str]]:
    try:
        frame = pd.read_csv(BytesIO(file_bytes), low_memory=False)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read the CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("The uploaded CSV has no data rows.")
    missing = [feature for feature in FEATURES if feature not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing required model features: {', '.join(missing)}")

    warnings: list[str] = []
    ignored = {"damage_grade", "count_floors_post_eq", "height_ft_post_eq"} & set(frame.columns)
    if ignored:
        warnings.append(
            "Post-earthquake/target columns are not used for predictions: "
            + ", ".join(sorted(ignored))
        )
    if "district_id" not in frame.columns:
        frame["district_id"] = "Not provided"
        warnings.append("No district_id column found; results will show 'Not provided'.")

    for feature in NUMERIC_FEATURES:
        original = frame[feature]
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & converted.isna()
        if invalid.any():
            raise ValueError(
                f"Column '{feature}' contains {int(invalid.sum())} non-numeric value(s)."
            )
        if np.isinf(converted.dropna().to_numpy()).any():
            raise ValueError(f"Column '{feature}' contains infinite values.")
        frame[feature] = converted
    if frame[FEATURES].isna().any().any():
        warnings.append("Missing feature values will be imputed by the trained pipeline.")
    return frame, warnings
