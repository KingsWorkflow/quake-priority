from __future__ import annotations

import hashlib
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_RAW,
    DECISION_THRESHOLD,
    FEATURES,
    MODEL_PATH,
    ROOT,
)
from app.batch import validate_batch
from src.predict import predict_batch, predict_single


st.set_page_config(
    page_title="Quake Priority | Building Triage",
    page_icon="🏚️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #172b4d;
        --muted: #64748b;
        --accent: #e85d3f;
        --surface: #ffffff;
        --line: #e7edf4;
    }
    .stApp,
    [data-testid="stAppViewContainer"] {
        background: #f5f7fb !important;
        color: var(--ink) !important;
    }
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4,
    [data-testid="stAppViewContainer"] h5,
    [data-testid="stAppViewContainer"] h6 {
        color: #172b4d !important;
    }
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] * {
        color: #475569 !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10243d 0%, #173657 100%);
    }
    [data-testid="stSidebar"] * { color: #eef5ff !important; }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label { color: #d7e5f2 !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #ffffff !important; }
    [data-testid="stSidebar"] [data-baseweb="radio"] label {
        border-radius: 10px;
        padding: 8px 10px;
    }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        background-color: #ffffff !important;
        color: #172b4d !important;
    }
    .hero {
        background: linear-gradient(115deg, #10243d 0%, #244c70 68%, #2f7180 100%);
        border-radius: 18px;
        padding: 28px 32px;
        color: #ffffff;
        margin: 0 0 22px;
        box-shadow: 0 12px 30px rgba(16, 36, 61, .14);
    }
    .hero h1 { margin: 0 0 6px; font-size: 2rem; color: #ffffff !important; }
    .hero p { margin: 0; color: #d7e5f2 !important; font-size: 1rem; }
    .eyebrow {
        color: #ffc9a9 !important;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .section-label {
        color: var(--muted);
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .08em;
        text-transform: uppercase;
        margin: 8px 0 2px;
    }
    div[data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 4px 14px rgba(25, 45, 70, .04);
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] *,
    div[data-testid="stMetricLabel"] p {
        color: #64748b !important;
        opacity: 1 !important;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        color: #172b4d !important;
        opacity: 1 !important;
    }
    .note {
        background: #fff8ec;
        border-left: 4px solid #e8a43a;
        border-radius: 8px;
        padding: 12px 15px;
        color: #684b19;
        margin: 12px 0 18px;
    }
    .stButton > button,
    .stDownloadButton > button {
        color: #172b4d !important;
        background-color: #ffffff;
        border-color: #cbd5e1;
    }
    .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"] {
        background: var(--accent);
        border-color: var(--accent);
        color: #ffffff !important;
        border-radius: 10px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the trained damage model…")
def get_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train the model with `make train` first."
        )
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=300, show_spinner=False)
def get_latest_metrics() -> dict[str, float]:
    tracking_uri = (ROOT / "mlruns").resolve().as_uri()
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        experiment = client.get_experiment_by_name("quake-priority")
        if experiment is None:
            return {}
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
    except MlflowException:
        return {}
    if not runs:
        return {}
    return {key: float(value) for key, value in runs[0].data.metrics.items()}


@st.cache_data(show_spinner="Loading survey data…")
def read_dataset(file_bytes: bytes | None, source_path: str, modified_at: float) -> pd.DataFrame:
    if file_bytes is not None:
        return pd.read_csv(BytesIO(file_bytes), low_memory=False)
    del modified_at
    return pd.read_csv(source_path, low_memory=False)


def category_options(model, feature: str) -> list[str]:
    try:
        categories = (
            model.named_steps["preprocessor"]
            .named_transformers_["cat"]
            .named_steps["encoder"]
            .categories_
        )
        index = CATEGORICAL_FEATURES.index(feature)
        return [str(value) for value in categories[index]]
    except (AttributeError, KeyError, IndexError, ValueError):
        return ["Unknown"]


def batch_template(model) -> bytes:
    example: dict[str, object] = {
        "district_id": 12,
        "count_floors_pre_eq": 2,
        "age_building": 15,
        "plinth_area_sq_ft": 400,
        "height_ft_pre_eq": 18,
    }
    for feature in CATEGORICAL_FEATURES:
        choices = category_options(model, feature)
        example[feature] = choices[0] if choices else "Unknown"
    return pd.DataFrame([example], columns=["district_id", *FEATURES]).to_csv(index=False).encode("utf-8")


def show_hero(title: str, subtitle: str, section: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">{section}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(model) -> None:
    show_hero(
        "Building damage triage",
        "A practical decision-support workspace for prioritising earthquake inspections.",
        "Quake Priority · Operations",
    )
    metrics = get_latest_metrics()
    model_time = pd.Timestamp(MODEL_PATH.stat().st_mtime, unit="s").strftime("%d %b %Y")
    data_path = DATA_RAW / "NepalEarthquakeDamage2015.csv"
    cols = st.columns(4)
    cols[0].metric("Model status", "Ready", help=f"Saved pipeline: {MODEL_PATH.name}")
    cols[1].metric("Model version", "1.0.0")
    cols[2].metric("Input features", len(FEATURES))
    cols[3].metric("Model artifact", model_time, help=f"{MODEL_PATH.stat().st_size / 1024:.0f} KB")

    st.markdown('<div class="section-label">Validation snapshot · held-out districts</div>', unsafe_allow_html=True)
    if metrics:
        metric_cols = st.columns(4)
        for column, key, label, help_text in zip(
            metric_cols,
            ("pr_auc", "recall_severe", "precision_severe", "precision_at_top_k"),
            ("PR-AUC", "Severe recall", "Severe precision", "Precision · top 20%"),
            (
                "Average precision on the held-out district test set.",
                "Share of severe buildings identified at the default threshold.",
                "Share of flagged buildings that were severe.",
                "Severe share among the highest-risk 20% of buildings.",
            ),
        ):
            value = metrics.get(key)
            column.metric(label, f"{value:.3f}" if value is not None else "—", help=help_text)
        baseline_rows = [
            {"Model": "Majority class", "PR-AUC": metrics.get("majority_pr_auc"), "Recall": metrics.get("majority_recall_severe"), "Precision": metrics.get("majority_precision_severe")},
            {"Model": "Logistic regression", "PR-AUC": metrics.get("logistic_pr_auc"), "Recall": metrics.get("logistic_recall_severe"), "Precision": metrics.get("logistic_precision_severe")},
            {"Model": "LightGBM", "PR-AUC": metrics.get("pr_auc"), "Recall": metrics.get("recall_severe"), "Precision": metrics.get("precision_severe")},
        ]
        st.dataframe(pd.DataFrame(baseline_rows).set_index("Model").style.format("{:.3f}", na_rep="—"), use_container_width=True)
    else:
        st.info("No MLflow validation run is available here yet. Train the model with `make train` to populate experiment metrics.")

    st.markdown('<div class="section-label">Model and data at a glance</div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("What the model uses")
        st.write(
            "Pre-earthquake floor count, building age, plinth area, height, "
            "land surface, foundation, roof, floor types, position, and plan configuration."
        )
        st.caption("District is retained for batch reporting but is not a model feature.")
        if (ROOT / "reports" / "figures" / "shap_summary.png").is_file():
            st.image(ROOT / "reports" / "figures" / "shap_summary.png", caption="Global SHAP feature importance")
    with right:
        st.subheader("Reference survey")
        if data_path.is_file():
            st.success(f"Available · {data_path.name}")
            st.caption("Open Data explorer to review distributions, missingness, and sample records.")
        else:
            st.warning("Reference CSV is not installed. Prediction and CSV triage still work.")
        classifier = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
        st.write(
            {
                "Estimator": type(classifier).__name__,
                "Trees": getattr(classifier, "n_estimators", "—"),
                "Default severe threshold": f"{DECISION_THRESHOLD:.0%}",
            }
        )
    st.markdown(
        '<div class="note"><strong>Safety:</strong> Scores support triage only. '
        "They do not replace qualified structural assessment or emergency-response protocols.</div>",
        unsafe_allow_html=True,
    )


def render_assessment(model) -> None:
    show_hero(
        "Assess one building",
        "Enter pre-earthquake structural details to estimate severe-damage risk.",
        "Risk assessment · Single building",
    )
    st.info("The model estimates the likelihood of damage grade 4–5. Use the result as a prioritisation aid, not a safety certification.")
    with st.form("building_assessment"):
        st.markdown("#### Structural profile")
        numeric_columns = st.columns(4)
        district_id = numeric_columns[0].number_input("District ID", min_value=0, max_value=999, value=12, step=1)
        floors = numeric_columns[1].number_input("Pre-earthquake floors", min_value=1, max_value=50, value=2, step=1)
        age = numeric_columns[2].number_input("Building age (years)", min_value=0, max_value=500, value=15, step=1)
        area = numeric_columns[3].number_input("Plinth area (sq ft)", min_value=1, max_value=100000, value=400, step=25)
        height = st.number_input("Pre-earthquake height (ft)", min_value=1, max_value=500, value=18, step=1)

        st.markdown("#### Building configuration")
        category_columns = st.columns(3)
        values: dict[str, object] = {
            "district_id": district_id,
            "count_floors_pre_eq": floors,
            "age_building": age,
            "plinth_area_sq_ft": area,
            "height_ft_pre_eq": height,
        }
        labels = {
            "land_surface_condition": "Land surface",
            "foundation_type": "Foundation",
            "roof_type": "Roof type",
            "ground_floor_type": "Ground floor",
            "other_floor_type": "Other floors",
            "position": "Building position",
            "plan_configuration": "Plan configuration",
        }
        for index, feature in enumerate(CATEGORICAL_FEATURES):
            choices = category_options(model, feature)
            values[feature] = category_columns[index % 3].selectbox(
                labels[feature],
                options=choices,
                key=f"assessment_{feature}",
            )
        submitted = st.form_submit_button("Estimate damage risk", type="primary", use_container_width=True)

    if not submitted:
        st.caption("Complete the profile and submit to calculate a building-level risk estimate.")
        return
    try:
        result = predict_single(values, model=model)
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Prediction could not be completed: {exc}")
        return

    probability = result["severe_probability"]
    st.markdown("---")
    st.markdown("### Assessment result")
    result_cols = st.columns([1.1, 1, 1])
    result_cols[0].metric("Severe damage probability", f"{probability:.1%}")
    result_cols[1].metric("Priority tier", result["priority"])
    result_cols[2].metric(
        "Model decision",
        "Severe" if result["prediction"] else "Not severe",
        help=f"Severe class threshold: {DECISION_THRESHOLD:.0%}",
    )
    st.progress(probability, text=f"Estimated severe-damage risk · {probability:.1%}")
    if result["priority"] == "High":
        st.error("High priority: arrange an early professional inspection.")
    elif result["priority"] == "Medium":
        st.warning("Medium priority: include in the next suitable inspection round.")
    else:
        st.success("Low priority relative to the model's other risk tiers; this does not imply the building is safe.")
    st.caption(f"Model version {result['model_version']} · District {district_id} is metadata only and is not used by the model.")


def render_batch(model) -> None:
    show_hero(
        "Prioritise a building list",
        "Upload a CSV to score every row and return a highest-risk-first inspection queue.",
        "Batch triage · Ranked inspections",
    )
    st.download_button(
        "Download CSV template",
        data=batch_template(model),
        file_name="quake_priority_template.csv",
        mime="text/csv",
    )
    st.caption("Required columns: all pre-earthquake model features. `district_id` is optional; post-earthquake and target columns are ignored.")
    uploaded = st.file_uploader("Upload building records", type=["csv"], accept_multiple_files=False)
    if uploaded is None:
        st.info("Upload a UTF-8 CSV to see risk scores and a ranked inspection queue.")
        return

    upload_bytes = uploaded.getvalue()
    upload_id = hashlib.sha256(upload_bytes).hexdigest()
    if st.session_state.get("quake_priority_upload_id") != upload_id:
        st.session_state.pop("quake_priority_batch", None)
        st.session_state["quake_priority_upload_id"] = upload_id

    try:
        frame, warnings = validate_batch(upload_bytes)
    except ValueError as exc:
        st.error(str(exc))
        return
    for message in warnings:
        st.warning(message)

    if st.button(f"Rank {len(frame):,} buildings", type="primary"):
        with st.spinner("Scoring the uploaded buildings…"):
            try:
                ranked = predict_batch(frame, model=model)
            except (FileNotFoundError, ValueError) as exc:
                st.error(f"Batch scoring failed: {exc}")
                return
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
        ranked.insert(1, "source_row", ranked.index + 1)
        if "building_id" in frame.columns:
            ranked.insert(2, "building_id", frame.iloc[ranked["source_row"].to_numpy() - 1]["building_id"].to_numpy())
        ranked["probability"] = ranked["probability"].map(lambda value: f"{value:.1%}")
        st.session_state["quake_priority_batch"] = ranked

    ranked = st.session_state.get("quake_priority_batch")
    if ranked is None:
        return
    counts = ranked["priority"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    summary = st.columns(4)
    summary[0].metric("Buildings scored", f"{len(ranked):,}")
    summary[1].metric("High priority", f"{counts['High']:,}")
    summary[2].metric("Medium priority", f"{counts['Medium']:,}")
    summary[3].metric("Low priority", f"{counts['Low']:,}")
    chart, table = st.columns([0.75, 1.6])
    with chart:
        st.subheader("Queue by priority")
        st.bar_chart(counts, color="#e85d3f")
    with table:
        st.subheader("Highest-risk buildings")
        st.dataframe(ranked.head(100), hide_index=True, use_container_width=True)
    st.download_button(
        "Download ranked results",
        data=ranked.to_csv(index=False).encode("utf-8"),
        file_name="quake_priority_ranked.csv",
        mime="text/csv",
        type="primary",
    )


def render_data_explorer() -> None:
    show_hero(
        "Explore survey data",
        "Review data quality and building-damage patterns before planning an inspection campaign.",
        "Data workspace · Survey explorer",
    )
    default_path = DATA_RAW / "NepalEarthquakeDamage2015.csv"
    uploaded = st.file_uploader("Optional: explore a different survey CSV", type=["csv"], key="explorer_upload")
    file_bytes = uploaded.getvalue() if uploaded is not None else None
    if file_bytes is None and not default_path.is_file():
        st.warning(f"Reference survey not found at `{default_path}`. Upload a CSV to use the explorer.")
        return
    modified_at = default_path.stat().st_mtime if file_bytes is None else 0.0
    source = "Uploaded file" if file_bytes is not None else str(default_path)
    try:
        data = read_dataset(file_bytes, source, modified_at)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Could not load survey data: {exc}")
        return
    if data.empty:
        st.warning("The selected CSV contains no rows.")
        return

    severe_share: float | None = None
    if "damage_grade" in data:
        grades = pd.to_numeric(data["damage_grade"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        valid = grades.notna()
        if valid.any():
            severe_share = float((grades[valid] >= 4).mean())
    missing_share = float(data.isna().to_numpy().mean())
    columns = st.columns(4)
    columns[0].metric("Survey rows", f"{len(data):,}")
    columns[1].metric("Columns", f"{len(data.columns):,}")
    columns[2].metric("Missing cells", f"{missing_share:.1%}")
    columns[3].metric("Severe labels", f"{severe_share:.1%}" if severe_share is not None else "Not available")

    filtered = data
    if "district_id" in data.columns:
        districts = sorted(data["district_id"].dropna().unique().tolist(), key=str)
        chosen = st.multiselect("Filter districts", districts, default=[])
        if chosen:
            filtered = data[data["district_id"].isin(chosen)]
    left, right = st.columns(2)
    with left:
        st.subheader("Damage-grade distribution")
        if "damage_grade" in filtered.columns:
            st.bar_chart(filtered["damage_grade"].fillna("Missing").astype(str).value_counts().sort_index(), color="#e85d3f")
        else:
            st.info("This file has no `damage_grade` column.")
    with right:
        st.subheader("Feature distribution")
        candidates = [column for column in FEATURES if column in filtered.columns]
        if candidates:
            feature = st.selectbox("Choose a feature", candidates)
            if pd.api.types.is_numeric_dtype(filtered[feature]):
                st.bar_chart(filtered[feature].dropna().value_counts(bins=20, sort=False).sort_index(), color="#2f7180")
            else:
                st.bar_chart(filtered[feature].fillna("Missing").astype(str).value_counts().head(15), color="#2f7180")
        else:
            st.info("No model features are present in this dataset.")

    st.subheader("Data quality")
    missing = data.isna().mean().sort_values(ascending=False)
    st.dataframe(
        missing.rename("Missing rate").to_frame().query("`Missing rate` > 0").head(20).style.format("{:.1%}"),
        use_container_width=True,
    )
    st.subheader("Sample records")
    st.dataframe(filtered.head(100), hide_index=True, use_container_width=True)
    st.download_button(
        "Download filtered rows",
        data=filtered.head(10000).to_csv(index=False).encode("utf-8"),
        file_name="quake_priority_survey_sample.csv",
        mime="text/csv",
    )


try:
    model = get_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.markdown("## 🏚️ Quake Priority")
    st.caption("Earthquake building triage")
    st.markdown("---")
    page = st.radio(
        "Workspace",
        ["Overview", "Assess a building", "Batch triage", "Data explorer"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Model v1.0.0 · District-aware validation")
    st.caption("Human inspection remains essential.")

if page == "Overview":
    render_overview(model)
elif page == "Assess a building":
    render_assessment(model)
elif page == "Batch triage":
    render_batch(model)
else:
    render_data_explorer()
