"""Streamlit app smoke tests using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_home_page_renders() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "Home.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Fire & Smoke Detection System" in t.value for t in at.title)


def test_all_pages_render_without_exception() -> None:
    pages = sorted((PROJECT_ROOT / "app" / "pages").glob("*.py"))
    assert len(pages) == 5
    for page_path in pages:
        at = AppTest.from_file(str(page_path), default_timeout=30)
        at.run()
        assert not at.exception, f"Page {page_path.name} raised exception: {at.exception}"
