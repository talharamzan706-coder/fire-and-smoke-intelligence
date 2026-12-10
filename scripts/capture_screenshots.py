"""Capture genuine screenshots of the running Streamlit app using headless Chrome."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCREENSHOTS_DIR = PROJECT_ROOT / "docs" / "screenshots"


def _wait_for_server(url: str, timeout: float = 45.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Streamlit server did not become ready at {url}")


def _wait_streamlit_idle(page, extra_wait: float = 2.0) -> None:
    page.wait_for_load_state("networkidle")
    try:
        page.wait_for_selector("h1", timeout=45000)
    except Exception:
        pass
    for sel in ('[data-testid="stStatusWidget"]', 'button:has-text("Stop")'):
        try:
            page.wait_for_selector(sel, state="detached", timeout=45000)
        except Exception:
            pass
    time.sleep(extra_wait)


def main() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    port = 8519
    base_url = f"http://127.0.0.1:{port}"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "app" / "Home.py"),
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        _wait_for_server(base_url)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 960})

            # 1. Home Dashboard
            page.goto(base_url, wait_until="domcontentloaded")
            _wait_streamlit_idle(page, 2.5)
            page.screenshot(path=str(SCREENSHOTS_DIR / "01_home_dashboard.png"), full_page=True)

            # 2. Image Detection (default sample_01 -> fire example)
            page.goto(f"{base_url}/Image_Detection", wait_until="domcontentloaded")
            _wait_streamlit_idle(page, 3.0)
            page.screenshot(path=str(SCREENSHOTS_DIR / "02_image_detection_fire.png"), full_page=True)

            # 3. Image Detection with smoke sample uploaded via file uploader
            smoke_sample = PROJECT_ROOT / "assets" / "samples" / "sample_03.jpg"
            if smoke_sample.exists():
                file_input = page.locator('input[type="file"]').first
                file_input.set_input_files(str(smoke_sample))
                _wait_streamlit_idle(page, 3.0)
                page.screenshot(path=str(SCREENSHOTS_DIR / "03_image_detection_smoke.png"), full_page=True)

            # 4. Video Detection (click Run Video Analysis on bundled demo clip)
            page.goto(f"{base_url}/Video_Detection", wait_until="domcontentloaded")
            _wait_streamlit_idle(page, 2.0)
            run_btn = page.get_by_role("button", name="Run Video Analysis")
            if run_btn.count() > 0:
                run_btn.click()
                _wait_streamlit_idle(page, 5.0)
            page.screenshot(path=str(SCREENSHOTS_DIR / "04_video_detection.png"), full_page=True)

            # 5. Live Detection
            page.goto(f"{base_url}/Live_Detection", wait_until="domcontentloaded")
            _wait_streamlit_idle(page, 2.0)
            page.screenshot(path=str(SCREENSHOTS_DIR / "05_live_detection.png"), full_page=True)

            # 6. Model Performance
            page.goto(f"{base_url}/Model_Performance", wait_until="domcontentloaded")
            _wait_streamlit_idle(page, 2.5)
            page.screenshot(path=str(SCREENSHOTS_DIR / "06_model_performance.png"), full_page=True)

            # 7. About & Docs
            page.goto(f"{base_url}/About", wait_until="domcontentloaded")
            _wait_streamlit_idle(page, 2.0)
            page.screenshot(path=str(SCREENSHOTS_DIR / "07_about_docs.png"), full_page=True)

            browser.close()
        print("Screenshots captured successfully in", SCREENSHOTS_DIR)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
