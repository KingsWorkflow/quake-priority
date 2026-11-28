import hashlib
from pathlib import Path

import joblib
from streamlit.testing.v1 import AppTest

from app.batch import rank_inspections, validate_batch
from src.config import MODEL_PATH, SAMPLE_BUILDINGS_PATH


def test_dashboard_renders_and_single_assessment_runs():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    overview_copy = "\n".join(element.value for element in app.markdown)
    assert "Inspection dashboard" in overview_copy
    assert "PR-AUC" not in overview_copy
    assert len(app.get("file_uploader")) == 0
    assert "Data explorer" not in app.radio[0].options
    assert "Download 100-house sample input CSV" in [
        button.label for button in app.get("download_button")
    ]
    assert not app.dataframe

    app.radio[0].set_value("Assess a building").run()
    assert any(button.label == "Estimate damage risk" for button in app.button)

    app.button[0].click().run()
    assert not app.exception
    assert any(metric.label == "Severe damage probability" for metric in app.metric)


def test_latest_scan_dashboard_and_batch_results_survive_navigation():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    upload_bytes = SAMPLE_BUILDINGS_PATH.read_bytes()
    frame, _ = validate_batch(upload_bytes)
    ranked = rank_inspections(frame, model=joblib.load(MODEL_PATH))
    upload_id = hashlib.sha256(upload_bytes).hexdigest()

    app = AppTest.from_file(str(app_path), default_timeout=30)
    app.session_state["batch_upload_bytes"] = upload_bytes
    app.session_state["batch_upload_name"] = "building_register.csv"
    app.session_state["quake_priority_upload_id"] = upload_id
    app.session_state["quake_priority_batch"] = ranked
    app.session_state["latest_scan_ranked"] = ranked
    app.session_state["latest_scan_id"] = upload_id
    app.session_state["latest_scan_name"] = "building_register.csv"
    app.run()

    assert not app.exception
    overview_table = app.dataframe[0].value
    assert len(overview_table) == 5
    assert {"Register row", "Municipality ID", "Ward ID"}.isdisjoint(overview_table.columns)
    assert overview_table.iloc[0]["Visit order"] == 1

    next_page = next(button for button in app.button if button.label == "Next →")
    next_page.click().run()
    overview_table = app.dataframe[0].value
    assert len(overview_table) == 5
    assert overview_table.iloc[0]["Visit order"] == 6
    second_page_building_id = overview_table.iloc[0]["Building ID"]

    app.radio[0].set_value("Batch triage").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 100
    assert {"source_row", "vdcmun_id", "ward_id"}.isdisjoint(app.dataframe[0].value.columns)
    assert any("previously uploaded register" in info.value for info in app.info)

    app.radio[0].set_value("Assess a building").run()
    app.radio[0].set_value("Overview").run()

    assert not app.exception
    assert len(app.dataframe[0].value) == 5
    assert app.dataframe[0].value.iloc[0]["Visit order"] == 6
    assert app.dataframe[0].value.iloc[0]["Building ID"] == second_page_building_id
    assert any(metric.label == "Buildings scanned" for metric in app.metric)
