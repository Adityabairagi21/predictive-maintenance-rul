"""Capture screenshots of the running app (http://127.0.0.1:5050) with Playwright + installed Edge.

Usage: <python with playwright> scripts/capture_screenshots.py <analyst_email> <analyst_pw> <admin_email> <admin_pw> [--width 1440]
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "screenshots"
BASE = "http://127.0.0.1:5050"
ue, up, ae, ap = sys.argv[1:5]
width = int(sys.argv[sys.argv.index("--width") + 1]) if "--width" in sys.argv else 1440
suffix = "" if width == 1440 else f"_{width}"
OUT.mkdir(parents=True, exist_ok=True)


def shot(page, name, full=True):
    page.wait_for_timeout(900)
    page.screenshot(path=str(OUT / f"{name}{suffix}.png"), full_page=full)


def login(page, e, p):
    page.goto(BASE + "/login")
    page.fill("#email", e); page.fill("#password", p)
    page.click("button:has-text('Sign in')"); page.wait_for_load_state("networkidle")


with sync_playwright() as pw:
    b = pw.chromium.launch(channel="msedge")
    page = b.new_page(viewport={"width": width, "height": 900})
    page.goto(BASE + "/login"); shot(page, "01_login", full=False)
    page.goto(BASE + "/register"); shot(page, "02_register", full=False)
    login(page, ue, up)
    page.goto(BASE + "/datasets")
    if page.locator("table.table-x a.strong").count() == 0:
        page.set_input_files("input[type=file]", str(ROOT / "artifacts" / "sample" / "sample_input.csv"))
        page.click("button:has-text('Upload and validate')"); page.wait_for_load_state("networkidle")
    page.goto(BASE + "/datasets"); shot(page, "03_datasets")
    href = page.locator("table.table-x a.strong").first.get_attribute("href")
    page.goto(BASE + href); shot(page, "04_dataset_fleet")
    page.click("button:has-text('Records preview')"); shot(page, "05_dataset_preview", full=False)
    page.goto(BASE + "/predict")
    page.click("button:has-text('Estimate remaining useful life')"); page.wait_for_load_state("networkidle")
    shot(page, "06_predict_result")
    ds_id = href.rstrip("/").split("/")[-1]
    page.goto(f"{BASE}/predict?dataset_id={ds_id}&engine_id=34&cycle=20&model=gru")
    page.click("button:has-text('Estimate remaining useful life')"); page.wait_for_load_state("networkidle")
    shot(page, "07_predict_padded_gru", full=False)
    page.goto(BASE + "/"); shot(page, "08_user_dashboard")
    page.goto(BASE + "/history"); shot(page, "09_history")
    page.goto(BASE + "/insights"); shot(page, "10_insights")
    page.goto(BASE + "/admin/"); shot(page, "11_admin_denied_for_user", full=False)
    page.click("button.btn-signout") if width >= 992 else page.goto(BASE + "/login")
    page.context.clear_cookies()
    login(page, ae, ap)
    page.goto(BASE + "/admin/"); shot(page, "12_admin_dashboard")
    page.goto(BASE + "/admin/users"); shot(page, "13_admin_users")
    page.goto(BASE + "/admin/predictions"); shot(page, "14_admin_predictions")
    b.close()
print("saved to", OUT)
