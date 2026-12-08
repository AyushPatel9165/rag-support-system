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


def test_streamlit_ui_displays_escalation_warning(monkeypatch: object) -> None:
    """Escalated API response displays the human-forward warning banner and AI draft heading."""
    from types import SimpleNamespace

    import requests

    def _mock_post(*args: object, **kwargs: object) -> SimpleNamespace:
        payload = {
            "analysis": {
                "summary": "Laptop keyboard hardware failure.",
                "category": "Technical",
                "priority": "Medium",
            },
            "retrieved_tickets": [],
            "suggested_solution": "escalate to human\n\nNo matching ticket found.",
            "confidence": "low",
            "escalate": True,
            "note": "No matching KB ticket",
        }
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: payload,
        )

    monkeypatch.setattr(requests, "post", _mock_post)  # type: ignore[attr-defined]

    ui_path = Path(__file__).resolve().parent.parent / "ui.py"
    at = AppTest.from_file(ui_path)
    at.run(timeout=15)
    at.text_area[0].set_value("Mera laptop ka keyboard kaam nahi kar raha hai.").run(timeout=15)
    resolve_btn = next(btn for btn in at.button if btn.label == "Resolve Ticket")
    resolve_btn.click().run(timeout=15)

    assert not at.exception
    assert any(
        "Is case ko human support agent ko forward karna chahiye." in w.value
        for w in at.warning
    )
    assert any("AI draft (agent review required)" in h.value for h in at.subheader)
