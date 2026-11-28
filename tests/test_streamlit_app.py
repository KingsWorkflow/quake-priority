from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_renders_and_single_assessment_runs():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    overview_copy = "\n".join(element.value for element in app.markdown)
    assert "Inspection priority list" in overview_copy
    assert "PR-AUC" not in overview_copy
    assert "Required building details" in overview_copy
    assert "Download 100-house sample input CSV" in [
        button.label for button in app.get("download_button")
    ]
    assert not app.dataframe

    app.radio[0].set_value("Assess a building").run()
    assert any(button.label == "Estimate damage risk" for button in app.button)

    app.button[0].click().run()
    assert not app.exception
    assert any(metric.label == "Severe damage probability" for metric in app.metric)
