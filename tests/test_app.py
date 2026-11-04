"""Run the real app through the Streamlit test tool."""
from streamlit.testing.v1 import AppTest


def test_app_runs_a_comparison_without_errors():
    app = AppTest.from_file("app.py", default_timeout=120).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any("ratio" in header.value or "leader" in header.value for header in app.subheader)
