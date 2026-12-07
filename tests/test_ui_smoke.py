"""Smoke test for `ui.py` using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_ui_renders_without_exception() -> None:
    """Streamlit UI loads, renders input/buttons, and handles empty submit cleanly."""
    ui_path = Path(__file__).resolve().parent.parent / "ui.py"
    at = AppTest.from_file(ui_path)
    at.run(timeout=15)
    assert not at.exception
    assert len(at.text_area) == 1
    assert any(btn.label == "Resolve Ticket" for btn in at.button)

    resolve_btn = next(btn for btn in at.button if btn.label == "Resolve Ticket")
    resolve_btn.click().run(timeout=15)
    assert not at.exception
    assert any("Please enter a complaint." in w.value for w in at.warning)
