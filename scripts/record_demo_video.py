"""Record a captioned walkthrough video of the running Lifespan app (http://127.0.0.1:5050).

Uses Playwright + installed Edge, captures frames with the Chrome DevTools screencast,
then encodes an H.264 MP4 with ffmpeg.

Usage: <python with playwright> scripts/record_demo_video.py <analyst_email> <analyst_pw> <admin_email> <admin_pw> <ffmpeg_exe>
"""
import base64
import shutil
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "video"
FRAMES = OUT_DIR / "_frames"
BASE = "http://127.0.0.1:5050"
W, H = 1920, 1080
ue, up, ae, ap, FFMPEG = sys.argv[1:6]

OVERLAY_JS = r"""
(() => {
  const css = `
  #__cap{position:fixed;left:50%;bottom:34px;transform:translateX(-50%);max-width:1250px;z-index:2147483646;
    background:rgba(36,61,53,.94);color:#F5F3EE;font:500 22px/1.45 Inter,Segoe UI,sans-serif;padding:16px 28px;
    border-radius:14px;border-left:5px solid #AD9161;box-shadow:0 12px 40px rgba(0,0,0,.28);transition:opacity .35s;}
  #__cap b{color:#D9C08F;font-weight:600}
  #__cap .t{display:block;font-size:13px;letter-spacing:.16em;text-transform:uppercase;color:#AD9161;margin-bottom:4px;font-weight:700}
  #__cur{position:fixed;left:0;top:0;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;
    background:rgba(173,145,97,.55);border:2px solid #243D35;z-index:2147483647;pointer-events:none;transition:transform .12s}
  #__cur.down{transform:scale(.7);background:rgba(173,145,97,.9)}
  #__card{position:fixed;inset:0;z-index:2147483645;background:#243D35;color:#F5F3EE;display:flex;flex-direction:column;
    justify-content:center;padding:0 180px;font-family:Inter,Segoe UI,sans-serif;transition:opacity .6s}
  #__card .k{color:#AD9161;letter-spacing:.2em;font-size:18px;font-weight:700;text-transform:uppercase}
  #__card .bar{width:90px;height:5px;background:#AD9161;margin:26px 0 34px}
  #__card h1{font-size:92px;font-weight:700;margin:0 0 18px;color:#F5F3EE}
  #__card p{font-size:30px;margin:0;opacity:.92;max-width:1300px;line-height:1.45}
  #__card ul{font-size:26px;line-height:1.7;margin:30px 0 0;padding-left:28px;opacity:.92}`;
  function ensure() {
    if (!document.body) return;
    if (!document.getElementById('__style')) {
      const s = document.createElement('style'); s.id = '__style'; s.textContent = css; document.head.appendChild(s);
    }
    if (!document.getElementById('__cur')) {
      const c = document.createElement('div'); c.id = '__cur'; document.body.appendChild(c);
      const p = sessionStorage.getItem('__curpos');
      if (p) { const [x, y] = p.split(','); c.style.left = x + 'px'; c.style.top = y + 'px'; }
    }
    window.__cap(sessionStorage.getItem('__captxt') || '', sessionStorage.getItem('__captitle') || '');
  }
  window.__cap = (html, title) => {
    sessionStorage.setItem('__captxt', html || ''); sessionStorage.setItem('__captitle', title || '');
    let el = document.getElementById('__cap');
    if (!html) { if (el) el.remove(); return; }
    if (!el) { el = document.createElement('div'); el.id = '__cap'; document.body.appendChild(el); }
    el.innerHTML = (title ? '<span class="t">' + title + '</span>' : '') + html;
  };
  window.__card = (html) => {
    let el = document.getElementById('__card');
    if (!html) { if (el) { el.style.opacity = 0; setTimeout(() => el.remove(), 650); } return; }
    if (!el) { el = document.createElement('div'); el.id = '__card'; document.body.appendChild(el); }
    el.innerHTML = html;
  };
  document.addEventListener('mousemove', e => {
    const c = document.getElementById('__cur'); if (!c) return;
    c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px';
    sessionStorage.setItem('__curpos', e.clientX + ',' + e.clientY);
  }, true);
  document.addEventListener('mousedown', () => { const c = document.getElementById('__cur'); if (c) c.classList.add('down'); }, true);
  document.addEventListener('mouseup', () => { const c = document.getElementById('__cur'); if (c) c.classList.remove('down'); }, true);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', ensure); else ensure();
})();
"""

frames = []  # (timestamp, path)


def main():
    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    FRAMES.mkdir(parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1)
        ctx.add_init_script(OVERLAY_JS)
        page = ctx.new_page()
        cdp = ctx.new_cdp_session(page)

        def on_frame(params):
            n = len(frames)
            p = FRAMES / f"f{n:06d}.jpg"
            p.write_bytes(base64.b64decode(params["data"]))
            frames.append((params["metadata"]["timestamp"], p))
            try:
                cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
            except Exception:
                pass

        cdp.on("Page.screencastFrame", on_frame)
        page.goto(BASE + "/login")
        page.mouse.move(W - 300, H - 200)
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 88, "maxWidth": W, "maxHeight": H})
        run_script(page)
        cdp.send("Page.stopScreencast")
        browser.close()
    encode()


# ---------------------------------------------------------------- helpers
def wait(page, s):
    # keep the screencast ticking even on static screens
    end = time.time() + s
    while time.time() < end:
        page.wait_for_timeout(100)


def cap(page, html, title="", hold=None):
    page.evaluate("([h,t]) => window.__cap(h,t)", [html, title])
    if hold is None:
        words = len(html.replace("<b>", "").replace("</b>", "").split())
        hold = max(3.5, words / 2.6 + 1.2)
    wait(page, hold)


def card(page, html, hold):
    page.evaluate("h => window.__card(h)", html)
    wait(page, hold)
    page.evaluate("() => window.__card('')")
    wait(page, 0.8)


def move_to(page, loc, steps=28):
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y, steps=steps)
    page.wait_for_timeout(250)
    return x, y


def click(page, loc, nav=False):
    move_to(page, loc)
    if nav:
        with page.expect_navigation():
            loc.click()
        page.wait_for_load_state("networkidle")
    else:
        loc.click()
    page.wait_for_timeout(400)


def scroll(page, total, step=60):
    done = 0
    while done < abs(total):
        page.mouse.wheel(0, step if total > 0 else -step)
        page.wait_for_timeout(28)
        done += step
    page.wait_for_timeout(400)


def go(page, path):
    page.goto(BASE + path)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(500)


def nav_click(page, text):
    click(page, page.locator("a.nav-link-x", has_text=text), nav=True)


def type_slow(page, sel, text):
    loc = page.locator(sel)
    click(page, loc)
    loc.press_sequentially(text, delay=55)


def login(page, email, pw):
    type_slow(page, "#email", email)
    type_slow(page, "#password", pw)
    click(page, page.locator("button", has_text="Sign in"), nav=True)


# ---------------------------------------------------------------- the walkthrough
def run_script(page):
    card(page, """<div class="k">Project demonstration</div><div class="bar"></div>
      <h1>Lifespan</h1>
      <p>Predictive Maintenance &amp; Remaining Useful Life (RUL) estimation for aircraft turbofan engines</p>
      <ul><li>NASA C-MAPSS FD001 dataset</li><li>Four models: Random Forest, XGBoost, CNN-LSTM, GRU</li>
      <li>Flask web application with user and admin roles</li></ul>""", 7)

    cap(page, "Engines wear out slowly. Repair too early and we waste money; repair too late and the engine can fail.",
        "The problem")
    cap(page, "Lifespan answers one question: <b>how many more cycles (flights) can this engine safely run?</b>",
        "The problem")
    cap(page, "It reads engine sensor data, predicts the remaining life, and turns it into a maintenance alert: "
              "<b>Normal, Warning or Critical</b>.", "The solution")
    cap(page, "Signing in as a normal user (maintenance analyst).", "Live demo · user", hold=1.5)
    login(page, ue, up)

    cap(page, "The <b>Fleet dashboard</b> summarises every engine the user has uploaded, with health status at a glance.",
        "Fleet dashboard")
    scroll(page, 700)
    wait(page, 2)
    scroll(page, -700)

    nav_click(page, "Sensor datasets")
    cap(page, "Engineers upload a CSV of engine sensor readings here. A <b>sample file</b> of real NASA test engines "
              "(answers removed) is provided.", "Sensor datasets")
    move_to(page, page.locator("a", has_text="Sample CSV"))
    wait(page, 1.5)
    page.set_input_files("input[type=file]", str(ROOT / "artifacts" / "sample" / "sample_input.csv"))
    move_to(page, page.locator("label.dropzone"))
    cap(page, "On upload the file is <b>validated</b>: required columns, data types, duplicates and empty values. "
              "Bad files are rejected.", "Upload and validate")
    click(page, page.locator("button", has_text="Upload and validate"), nav=True)

    cap(page, "Every engine in the file is predicted and the fleet is <b>ranked</b>, closest to failure first, "
              "with colour-coded health status.", "Fleet ranking")
    move_to(page, page.locator(".js-plotly-plot").first)
    wait(page, 2)
    scroll(page, 520)
    first_row = page.locator("#tab-fleet table tbody tr").first
    move_to(page, first_row)
    cap(page, "Engine 34 is <b>Critical</b>, only a few cycles left, so the app recommends scheduling maintenance immediately.",
        "Maintenance priority table")
    scroll(page, -520)
    click(page, page.locator("button", has_text="Records preview"))
    cap(page, "The raw sensor records can also be previewed: 3 operating settings and 21 sensors per cycle.",
        "Records preview")
    click(page, page.locator("button", has_text="Latest predictions"))
    scroll(page, 520)
    click(page, page.locator("#tab-fleet a", has_text="Inspect").first, nav=True)

    cap(page, "The <b>Prediction workspace</b>: choose an engine, a cycle and a model, and get the predicted "
              "remaining useful life.", "Prediction workspace")
    click(page, page.locator("button", has_text="Estimate remaining useful life"), nav=True)
    move_to(page, page.locator("text=Predicted remaining useful life").first)
    cap(page, "Here is the predicted RUL in cycles, the health status, and a recommended maintenance action.",
        "Prediction result")
    scroll(page, 380)
    cap(page, "All four models are compared side by side at the same cycle.", "Model comparison")
    scroll(page, 600)
    cap(page, "This chart shows how the prediction changed over the engine's history, using only data available at each cycle.",
        "Historical RUL")
    scroll(page, 700)
    wait(page, 2.5)
    scroll(page, -1700)

    cap(page, "Default model is CNN-LSTM (as the brief asked), but the user can switch. Let's try <b>XGBoost</b> "
              "on an earlier engine.", "Switch model")
    engine_sel = page.locator("select[name=engine_id]")
    move_to(page, engine_sel)
    engine_sel.select_option("4")
    page.wait_for_timeout(1200)
    click(page, page.locator("label[for=m-xgboost]"))
    click(page, page.locator("button", has_text="Estimate remaining useful life"), nav=True)
    move_to(page, page.locator("text=Predicted remaining useful life").first)
    cap(page, "Engine 4 is healthy: <b>Normal</b>, with plenty of cycles left. Each estimate is saved to the user's history.",
        "Prediction result")

    nav_click(page, "Prediction history")
    cap(page, "<b>Prediction history</b> lists every saved estimate, can be filtered by status, and exported as CSV.",
        "Prediction history")
    move_to(page, page.locator("a", has_text="Export CSV"))
    wait(page, 1.5)

    nav_click(page, "Model insights")
    cap(page, "Results on NASA's <b>100 test engines</b>. XGBoost is best overall: RMSE 22.5 cycles, MAE about 17, R² 0.71.",
        "Model insights")
    cap(page, "The NASA score punishes late predictions most. XGBoost scored about 2,000; the neural networks above 11,000.",
        "Model insights")
    scroll(page, 560)
    cap(page, "But close to failure (30 cycles or less) the neural networks are the most precise: an error of only "
              "<b>2 to 3 cycles</b>.", "Key finding")
    scroll(page, 650)
    cap(page, "Feature importance and <b>SHAP</b> show which sensors the model relied on, so predictions are explainable, "
              "not a black box.", "Explainability")
    scroll(page, 900)
    wait(page, 2.5)

    cap(page, "Roles are enforced on the server: a normal user opening an admin page is refused.", "Security", hold=1.5)
    go(page, "/admin/")
    wait(page, 3.5)

    cap(page, "Now signing in as the <b>administrator</b>.", "Live demo · admin", hold=1.5)
    go(page, "/")
    click(page, page.locator("button.btn-signout"), nav=True)
    login(page, ae, ap)
    go(page, "/admin/")
    cap(page, "The <b>Admin overview</b> shows users, datasets and predictions across the whole system.", "Admin overview")
    move_to(page, page.locator("#thresholds"))
    cap(page, "Admins set the <b>maintenance thresholds</b>: 15 cycles or less is Critical, 30 or less is Warning. "
              "Every status in the app follows these rules.", "Thresholds")
    scroll(page, 700)
    cap(page, "Saved model metrics and explainability are also available to the admin.", "Model analytics")
    nav_click(page, "Users")
    cap(page, "Admins manage users and their roles.", "Users")
    nav_click(page, "Prediction records")
    cap(page, "And can audit every prediction made by any user.", "Prediction records")

    cap(page, "", hold=0.3)
    card(page, """<div class="k">Summary</div><div class="bar"></div>
      <h1 style="font-size:64px">Lifespan</h1>
      <ul><li>Best model: <b>XGBoost</b>, RMSE 22.5 cycles, R² 0.71 on 100 NASA test engines</li>
      <li>Neural networks most precise near failure (error 2–3 cycles)</li>
      <li>Leakage-safe pipeline; the app and notebook give identical predictions</li>
      <li>80 automated tests passing · Flask · SQLite · TensorFlow · XGBoost · SHAP</li>
      <li>Limitation: simulated data (one condition, one fault), RUL left uncapped as specified</li></ul>
      <p style="margin-top:40px;color:#AD9161">Thank you for watching</p>""", 11)


def encode():
    if not frames:
        raise SystemExit("no frames captured")
    lst = FRAMES / "list.txt"
    with lst.open("w") as f:
        for i, (ts, p) in enumerate(frames):
            nxt = frames[i + 1][0] if i + 1 < len(frames) else ts + 1.0
            f.write(f"file '{p.name}'\nduration {max(nxt - ts, 0.001):.4f}\n")
        f.write(f"file '{frames[-1][1].name}'\n")
    out = OUT_DIR / "Lifespan_Demo.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0xF5F3EE,fps=30,format=yuv420p",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-tune", "stillimage",
                    "-movflags", "+faststart", str(out)], check=True, cwd=FRAMES)
    print(f"frames={len(frames)} span={frames[-1][0] - frames[0][0]:.1f}s -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
