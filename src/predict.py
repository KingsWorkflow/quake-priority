import joblib
import pandas as pd
from src.config import MODEL_PATH, FEATURES, PRIORITY_CUTOFFS, DECISION_THRESHOLD


def load_model():
    """Load cached joblib model."""
    return joblib.load(MODEL_PATH)


def priority_tier(p):
    if p >= PRIORITY_CUTOFFS["high"]:
        return "High"
    elif p >= PRIORITY_CUTOFFS["medium"]:
        return "Medium"
    elif p >= DECISION_THRESHOLD:
        return "Low"
    else:
        return "Low"


def predict_single(record, model=None):
    """Predict severe probability, label, priority tier, model version for one record dict."""
    if model is None:
        model = load_model()
    df = pd.DataFrame([record])
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    proba = model.predict_proba(df[FEATURES])[0][1]
    tier = priority_tier(proba)
    return {
        "severe_probability": float(proba),
        "prediction": int(proba > 0.5),
        "priority": tier,
        "model_version": "1.0.0",
    }


def predict_batch(df, model=None):
    """Return DataFrame sorted by probability descending."""
    if model is None:
        model = load_model()
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    probs = model.predict_proba(df[FEATURES])[:, 1]
    rows = []
    for idx, row in enumerate(df.itertuples()):
        rows.append({
            "district_id": row.district_id,
            "probability": float(probs[idx]),
            "prediction": int(probs[idx] > 0.5),
            "priority": priority_tier(float(probs[idx])),
        })
    return pd.DataFrame(rows).sort_values("probability", ascending=False)
