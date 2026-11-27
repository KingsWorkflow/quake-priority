
import joblib

from src.data import FEATURES
from src.predict import load_model, priority_tier, predict_single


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


def predict_single(record):
    """Predict severe probability, label, priority tier, model version for one record dict."""
    model = load_model()
    proba = model.predict_proba([record])[0][1]
    tier = priority_tier(proba)
    return {
        "severe_probability": float(proba),
        "prediction": int(proba > 0.5),
        "priority": tier,
        "model_version": "1.0.0",
    }


def predict_batch(df):
    """Return DataFrame sorted by probability descending."""
    model = load_model()
    probs = model.predict_proba(df)[:, 1]
    rows = []
    for idx, row in enumerate(df.itertuples()):
        rows.append({
            "district_id": row.district_id,
            "probability": float(probs[idx]),
            "prediction": int(probs[idx] > 0.5),
            "priority": priority_tier(float(probs[idx])),
        })
    return pd.DataFrame(rows).sort_values("probability", ascending=False)
