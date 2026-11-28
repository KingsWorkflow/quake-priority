from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CATEGORICAL_FEATURES,
    DECISION_THRESHOLD,
    MODEL_PATH,
    ROOT,
    SAMPLE_BUILDINGS_PATH,
)
from app.batch import paginate_inspections, rank_inspections, validate_batch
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


def format_inspection_rows(rows: pd.DataFrame) -> pd.DataFrame:
    displayed = rows.copy()
    displayed["probability"] = displayed["probability"].map(
        lambda value: value if isinstance(value, str) else f"{value:.0%}"
    )
    displayed = displayed.rename(
        columns={
            "rank": "Visit order",
            "building_id": "Building ID",
            "district_id": "District",
            "municipality": "Municipality",
            "ward": "Ward",
            "address": "Address",
            "probability": "Estimated risk",
            "prediction": "Severe damage likely",
            "priority": "Inspection group",
        }
    )
    display_columns = (
        "Visit order",
        "Building ID",
        "District",
        "Municipality",
        "Ward",
        "Address",
        "Estimated risk",
        "Severe damage likely",
        "Inspection group",
    )
    return displayed[[column for column in display_columns if column in displayed.columns]]


def render_priority_chart(priorities: pd.Series) -> None:
    chart_data = priorities.rename_axis("Priority").rename("Buildings").reset_index()
    st.bar_chart(chart_data, x="Priority", y="Buildings", color="#e85d3f")


def render_inspection_table(ranked: pd.DataFrame, key_prefix: str) -> None:
    page_size = st.selectbox(
        "Houses per page",
        [5, 10, 25, 50],
        index=0,
        key=f"{key_prefix}_page_size",
    )
    page_count = max(1, (len(ranked) + page_size - 1) // page_size)
    page_key = f"{key_prefix}_page_{page_size}"
    saved_page = int(st.session_state.get(page_key, 1))
    page = min(saved_page, page_count)
    st.session_state[page_key] = page
    start = (page - 1) * page_size
    displayed, _ = paginate_inspections(ranked, page, page_size)
    end = start + len(displayed)

    previous, page_status, next_page = st.columns([1, 2, 1])
    with previous:
        if st.button("← Previous", key=f"{key_prefix}_previous", disabled=page <= 1):
            st.session_state[page_key] = page - 1
            st.rerun()
    with page_status:
        st.caption(f"Page {page} of {page_count} · Showing {start + 1}–{end} of {len(ranked)} houses")
    with next_page:
        if st.button("Next →", key=f"{key_prefix}_next", disabled=page >= page_count):
            st.session_state[page_key] = page + 1
            st.rerun()

    st.dataframe(format_inspection_rows(displayed), hide_index=True, use_container_width=True)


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


def render_overview() -> None:
    show_hero(
        "Inspection dashboard",
        "A quick view of the latest building scan and the inspections that should happen first.",
        "Quake Priority · Operations overview",
    )
    ranked = st.session_state.get("latest_scan_ranked")
    scan_name = st.session_state.get("latest_scan_name")
    if ranked is None:
        ranked = st.session_state.get("quake_priority_batch")
    if ranked is None:
        ranked = st.session_state.get("overview_ranked_list")

    if ranked is None:
        st.info(
            "No building scan is available yet. Open Batch triage to upload a building register and create an inspection order."
        )
        st.download_button(
            "Download 100-house sample input CSV",
            data=SAMPLE_BUILDINGS_PATH.read_bytes(),
            file_name="sample_building_register.csv",
            mime="text/csv",
        )
        return

    priorities = ranked["priority"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    summary = st.columns(4)
    summary[0].metric("Buildings scanned", f"{len(ranked):,}")
    summary[1].metric("High priority", f"{priorities['High']:,}")
    summary[2].metric("Medium priority", f"{priorities['Medium']:,}")
    summary[3].metric("Low priority", f"{priorities['Low']:,}")

    if scan_name:
        st.caption(f"Latest scan: {scan_name} · Results remain available while you switch pages.")

    st.subheader("Buildings by inspection priority")
    render_priority_chart(priorities)

    st.subheader("Highest-risk buildings")
    st.caption("The list is ordered from highest to lowest estimated risk. Use the page controls to review all scanned buildings.")
    scan_id = (
        st.session_state.get("latest_scan_id")
        or st.session_state.get("quake_priority_upload_id")
        or st.session_state.get("overview_upload_id")
        or "latest"
    )
    render_inspection_table(ranked, f"overview_scan_{scan_id[:12]}")
    st.download_button(
        "Download complete inspection list",
        data=ranked.to_csv(index=False).encode("utf-8"),
        file_name="quake_priority_inspection_list.csv",
        mime="text/csv",
        type="primary",
    )
    st.caption("Risk estimates help teams plan visits; they do not confirm whether a building is safe.")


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
        "Download 100-house sample input CSV",
        data=SAMPLE_BUILDINGS_PATH.read_bytes(),
        file_name="sample_building_register.csv",
        mime="text/csv",
    )
    st.caption("Required columns: all pre-earthquake model features. `district_id` is optional; post-earthquake and target columns are ignored.")
    uploaded = st.file_uploader(
        "Upload building records",
        type=["csv"],
        accept_multiple_files=False,
        key="batch_building_register",
    )
    if uploaded is not None:
        upload_bytes = uploaded.getvalue()
        st.session_state["batch_upload_bytes"] = upload_bytes
        st.session_state["batch_upload_name"] = uploaded.name
    else:
        upload_bytes = st.session_state.get("batch_upload_bytes")

    if upload_bytes is None:
        st.info("Upload a UTF-8 CSV to see risk scores and a ranked inspection queue.")
        return
    if uploaded is None:
        st.info(
            f"Using the previously uploaded register: "
            f"{st.session_state.get('batch_upload_name', 'building register')}. "
            "Your scan results are retained while you move between pages."
        )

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

    if st.button(f"Scan and rank {len(frame):,} buildings", type="primary"):
        with st.spinner("Scoring the uploaded buildings…"):
            try:
                ranked = rank_inspections(frame, model=model)
            except (FileNotFoundError, ValueError) as exc:
                st.error(f"Batch scoring failed: {exc}")
                return
        st.session_state["quake_priority_batch"] = ranked
        st.session_state["latest_scan_ranked"] = ranked
        st.session_state["latest_scan_id"] = upload_id
        st.session_state["latest_scan_name"] = st.session_state.get(
            "batch_upload_name", "building register"
        )

    ranked = st.session_state.get("quake_priority_batch")
    if ranked is None:
        st.caption(f"{len(frame):,} buildings ready to be ranked.")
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
        render_priority_chart(counts)
    with table:
        st.subheader("Highest-risk buildings")
        st.dataframe(
            format_inspection_rows(ranked.head(100)),
            hide_index=True,
            use_container_width=True,
        )
    st.download_button(
        "Download ranked results",
        data=ranked.to_csv(index=False).encode("utf-8"),
        file_name="quake_priority_ranked.csv",
        mime="text/csv",
        type="primary",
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
        ["Overview", "Assess a building", "Batch triage"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Ready to plan inspections")
    st.caption("On-site checks are always required.")

if page == "Overview":
    render_overview()
elif page == "Assess a building":
    render_assessment(model)
elif page == "Batch triage":
    render_batch(model)
