"""Compile report/report.html into report/CSC487_CCP_Telecom_Churn_Report.pdf via Chromium."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

REPORT_DIR = Path(__file__).resolve().parent
HTML_PATH = REPORT_DIR / "report.html"
PDF_PATH = REPORT_DIR / "CSC487_CCP_Telecom_Churn_Report.pdf"


def build_pdf() -> Path:
    chromium = shutil.which("chromium") or shutil.which("google-chrome")
    if not chromium:
        raise RuntimeError("Neither chromium nor google-chrome was found in PATH.")

    with tempfile.TemporaryDirectory(prefix="chromium_pdf_") as tmp_dir:
        cmd = [
            chromium,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            f"--user-data-dir={tmp_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            HTML_PATH.as_uri(),
        ]
        env = os.environ.copy()
        env["HOME"] = tmp_dir
        env["XDG_CONFIG_HOME"] = tmp_dir
        env["XDG_CACHE_HOME"] = tmp_dir
        subprocess.run(cmd, check=True, env=env)
    print(f"Generated PDF: {PDF_PATH}")
    return PDF_PATH


if __name__ == "__main__":
    build_pdf()
