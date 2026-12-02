"""Record the end-to-end (raw input -> final output) demo video on a throwaway database.

Usage: <python with playwright> scripts/record_input_to_output_video.py <ffmpeg_exe> <work_dir>
The app must be running on http://127.0.0.1:5051 with an EMPTY database.
Output: reports/video/Lifespan_Input_to_Output_Demo.mp4
"""
import base64
import csv
import subprocess
import sys
from pathlib import Path

FFMPEG_EXE, WORK = sys.argv[1], Path(sys.argv[2])
sys.argv = [sys.argv[0], "", "", "", "", FFMPEG_EXE]
sys.path.insert(0, str(Path(__file__).parent))
import record_demo_video as R  # noqa: E402
from record_demo_video import cap, go, move_to, nav_click, scroll, type_slow, wait  # noqa: E402

R.BASE = "http://127.0.0.1:5051"
R.FRAMES = WORK / "frames"
OUT_NAME = "Lifespan_Input_to_Output_Demo.mp4"
SAMPLE = R.ROOT / "artifacts" / "sample" / "sample_input.csv"
GOLD = "#D9C08F"
TD = "padding:7px 22px;border-bottom:1px solid rgba(245,243,238,.16)"


_click = R.click


def click(page, loc, nav=False):
    if nav:
        cap(page, "", hold=0.1)      # never carry a caption over to the next page
    _click(page, loc, nav)


R.click = click                      # nav_click uses it too


def card(page, html, hold):
    """Show a full-screen card; the next card replaces it, so the page behind never flashes."""
    page.evaluate("h => window.__card(h)", html)
    wait(page, hold)


def step_card(page, k, title, text, hold=5):
    cap(page, "", hold=0.1)
    card(page, f'<div class="k">{k}</div><div class="bar"></div><h1 style="font-size:66px">{title}</h1><p>{text}</p>', hold)


def table(rows, head, size=24):
    h = "".join(f'<th style="{TD};text-align:left;color:{GOLD}">{c}</th>' for c in head)
    b = "".join("<tr>" + "".join(f'<td style="{TD}">{c}</td>' for c in r) + "</tr>" for r in rows)
    return f'<table style="font-size:{size}px;border-collapse:collapse;margin-top:8px;color:#F5F3EE"><tr>{h}</tr>{b}</table>'


def figure(page, k, title, name, hold=7):
    cap(page, "", hold=0.1)
    src = base64.b64encode((R.ROOT / "reports" / "figures" / name).read_bytes()).decode()
    card(page, f'<div class="k">{k}</div><p style="margin:12px 0 24px;font-size:34px">{title}</p>'
               f'<img src="data:image/png;base64,{src}" style="max-width:1560px;max-height:780px;object-fit:contain;'
               f'align-self:flex-start;border-radius:12px;background:#fff">', hold)


def result_of(page):
    return (page.locator(".result .rul").inner_text().replace("cycles", "").strip(),
            page.locator(".result .pill").first.inner_text().strip())


def estimate(page):
    click(page, page.locator("button", has_text="Estimate remaining useful life"), nav=True)
    move_to(page, page.locator(".result .rul"))
    return result_of(page)


def run_script(page):
    rows = list(csv.DictReader(SAMPLE.open()))
    engines = sorted({int(r["engine_id"]) for r in rows})
    card(page, """<div class="k">End-to-end demonstration</div><div class="bar"></div><h1>Lifespan</h1>
      <p>From raw engine sensor data to a maintenance decision</p>
      <ul><li>Input: sensor readings (CSV)</li><li>Process: validate, scale, 30-cycle window, predict with 4 models</li>
      <li>Output: remaining useful life, health status and recommendation</li></ul>""", 7)

    # 1 input
    step_card(page, "Step 1 · Input", "The raw sensor data",
              "NASA C-MAPSS FD001: simulated turbofan engines, one row per engine per flight cycle.")
    cols = ["engine_id", "cycle", "sensor2", "sensor3", "sensor4", "sensor7", "sensor11", "sensor12", "sensor15"]
    card(page, '<div class="k">Step 1 · Input</div><p style="margin:12px 0 18px">sample_input.csv</p>'
         + table([[r[c] for c in cols] for r in rows[:9]], cols)
         + f'<p style="margin-top:26px;font-size:26px">{len(rows):,} rows · {len(engines)} engines · {len(rows[0])} columns '
           '(9 shown). The answers (true RUL) are <b>not</b> in this file.</p>', 10)

    # 2 how the models were built
    step_card(page, "Step 2 · Processing", "How the models learned",
              "100 training engines run to failure: 80 used for training, 20 for validation, kept separate by engine.")
    figure(page, "Step 2 · Processing", "Sensors drift as an engine wears out. This is the pattern the models learn.",
           "eda_degradation_patterns.png")
    card(page, """<div class="k">Step 2 · Processing</div><div class="bar"></div>
      <h1 style="font-size:58px">The same pipeline runs in the app</h1>
      <ul><li>Keep the 14 informative sensors, drop the constant ones</li>
      <li>Scale with a Min-Max scaler fitted on training engines only</li>
      <li>Take the last 30 cycles of the engine as one window</li>
      <li>Random Forest and XGBoost: 56 summary features (last, mean, std, slope)</li>
      <li>CNN-LSTM and GRU: the 30 × 14 sequence itself</li></ul>""", 10)

    # 3 app, from a new account
    step_card(page, "Step 3 · Application", "Starting from zero", "A brand new account with no data.", 4)
    go(page, "/register")
    cap(page, "First, create a new account.", "Register", hold=2)
    type_slow(page, "#name", "Demo Engineer")
    type_slow(page, "#email", "engineer@demo.example.com")
    type_slow(page, "#password", "DemoVideo2026")
    type_slow(page, "#confirm", "DemoVideo2026")
    click(page, page.locator("button", has_text="Create account"), nav=True)
    cap(page, "The dashboard is empty. Everything that follows comes from our input file.", "Empty dashboard")

    # 4 upload
    nav_click(page, "Sensor datasets")
    cap(page, "The app lists the columns it needs. First, a <b>bad file</b> with one sensor column missing.", "Validation test")
    bad = WORK / "bad_input.csv"
    with bad.open("w", newline="") as f:
        w = csv.DictWriter(f, [c for c in rows[0] if c != "sensor11"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows[:100])
    page.set_input_files("input[type=file]", str(bad))
    click(page, page.locator("button", has_text="Upload and validate"), nav=True)
    cap(page, "Rejected with a clear reason, so wrong data never reaches a model.", "Validation test", hold=5)
    page.set_input_files("input[type=file]", str(SAMPLE))
    move_to(page, page.locator("label.dropzone"))
    cap(page, "Now the <b>correct input file</b>.", "Upload input", hold=2.5)
    click(page, page.locator("button", has_text="Upload and validate"), nav=True)
    cap(page, f"Accepted: {len(rows):,} rows and {len(engines)} engines. Every engine is predicted straight away.", "Upload input")

    # 5 fleet output
    click(page, page.locator("button", has_text="Records preview"))
    cap(page, "The input, as the app stored it.", "Records preview")
    click(page, page.locator("button", has_text="Latest predictions"))
    move_to(page, page.locator(".js-plotly-plot").first)
    cap(page, "<b>Fleet output:</b> predicted remaining cycles per engine, coloured by health status.", "Output · fleet")
    scroll(page, 520)
    cap(page, "Engines are ranked with the most urgent first, each with a <b>recommended action</b>.", "Output · priority table")
    top = page.locator("#tab-fleet tbody tr .engine-chip").first.inner_text().split()[-1]
    click(page, page.locator("#tab-fleet a", has_text="Inspect").first, nav=True)

    # 6 single engine
    cap(page, f"Engine {top} is the most urgent. Choose engine, cycle and model, then run the estimate.", "Single engine")
    rul, status = estimate(page)
    print("ENGINE", top, rul, status)
    cap(page, f"<b>Output:</b> {rul} cycles remaining, status <b>{status}</b>, and a maintenance recommendation.",
        "Output · single engine")
    scroll(page, 300)
    cap(page, "All four models are run on the same input for comparison.", "Output · four models")
    scroll(page, 560)
    cap(page, "How the estimate changed over the engine's life, using only data available at each cycle.", "Output · history chart")
    scroll(page, 700)
    cap(page, "And the sensor readings behind it.", "Sensor readings")
    scroll(page, -1800)
    cap(page, "The same engine <b>earlier in its life</b>: going back to cycle 60.", "Change the input")
    sel = page.locator("select[name=cycle]")
    move_to(page, sel)
    sel.select_option("60")
    page.wait_for_timeout(800)
    rul2, st2 = estimate(page)
    print("CYCLE60", rul2, st2)
    cap(page, f"Different input, different output: {rul2} cycles, status <b>{st2}</b>.", "Change the input")
    nav_click(page, "Prediction history")
    cap(page, "Both estimates were saved automatically.", "Saved output")

    # 7 final output file
    nav_click(page, "Sensor datasets")
    click(page, page.locator("a.btn", has_text="Open").first, nav=True)
    scroll(page, 520)
    btn = page.locator("#tab-fleet a", has_text="Download CSV")
    move_to(page, btn)
    cap(page, "Finally, download the <b>output file</b>.", "Final output", hold=2.5)
    with page.expect_download() as d:
        btn.click()
    out = WORK / "output.csv"
    d.value.save_as(out)
    res = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    wait(page, 1)
    truth = [int(x) for x in (R.ROOT / "data" / "raw" / "RUL_FD001.txt").read_text().split()]
    cap(page, "", hold=0.1)
    card(page, f'<div class="k">Final output</div><p style="margin:12px 0 18px">{d.value.suggested_filename}</p>'
         + table([[r["engine_id"], r["cycle"], r["predicted_rul"], r["health_status"], r["recommendation"]] for r in res],
                 ["Engine", "Last cycle", "Predicted RUL", "Status", "Recommendation"], 21), 10)
    body, errs = [], []
    for r in res:
        t, p = truth[int(r["engine_id"]) - 1], float(r["predicted_rul"])
        errs.append(abs(p - t))
        body.append([r["engine_id"], f"{p:.1f}", t, f"{abs(p - t):.1f}", r["health_status"]])
    mae = sum(errs) / len(errs)
    print("CHECK", body, "MAE", round(mae, 2))
    card(page, '<div class="k">Was it right?</div><p style="margin:12px 0 18px">Compared with NASA\'s true answers, '
         'which were not in the input</p>'
         + table(body, ["Engine", "Predicted RUL", "True RUL", "Error (cycles)", "Status given"], 23)
         + f'<p style="margin-top:22px;font-size:26px">Average error on these {len(res)} engines: '
           f'<b style="color:{GOLD}">{mae:.1f} cycles</b> (CNN-LSTM). On all 100 test engines: 18.65.</p>', 12)

    page.evaluate("() => window.__card('')")
    wait(page, 0.8)
    nav_click(page, "Model insights")
    cap(page, "Over all 100 test engines, <b>XGBoost</b> is best: RMSE 22.5 cycles, R² 0.71.", "Model results")
    cap(page, "Near failure (30 cycles or less), CNN-LSTM is closest, with an average error of 2 cycles.", "Model results")
    scroll(page, 560)
    wait(page, 2.5)
    cap(page, "", hold=0.2)
    card(page, """<div class="k">Summary</div><div class="bar"></div><h1 style="font-size:60px">Input to output</h1>
      <ul><li>Input: sensor CSV, validated on upload</li><li>Process: 14 sensors, scaling, 30-cycle window, 4 models</li>
      <li>Output: RUL, health status, recommendation, CSV report</li>
      <li>Limits: simulated data, one operating condition and one fault mode; early-life estimates are less certain</li></ul>
      <p style="margin-top:40px;color:#D9C08F">Thank you for watching</p>""", 9)


def encode():
    fr = R.frames
    lst = R.FRAMES / "list.txt"
    with lst.open("w") as f:
        for i, (ts, p) in enumerate(fr):
            nxt = fr[i + 1][0] if i + 1 < len(fr) else ts + 1
            f.write(f"file '{p.name}'\nduration {max(nxt - ts, .001):.4f}\n")
        f.write(f"file '{fr[-1][1].name}'\n")
    out = R.OUT_DIR / OUT_NAME
    vf = f"scale={R.W}:{R.H}:force_original_aspect_ratio=decrease,pad={R.W}:{R.H}:(ow-iw)/2:(oh-ih)/2,fps=30,format=yuv420p"
    subprocess.run([FFMPEG_EXE, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf", vf,
                    "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-movflags", "+faststart", str(out)],
                   check=True, cwd=R.FRAMES)
    print(f"frames={len(fr)} span={fr[-1][0] - fr[0][0]:.1f}s -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


R.run_script = run_script
R.encode = encode
if __name__ == "__main__":
    R.main()
