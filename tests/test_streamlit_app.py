"""Smoke test for the Streamlit application using Streamlit's AppTest harness."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_streamlit_app_renders_tabs_and_disclaimer() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    titles = [t.value for t in at.title]
    assert any("XRay Intelligence" in title for title in titles)
    assert len(at.tabs) == 3
    assert len(at.warning) >= 1
