"""Optional browser smoke: mock API, real uploads, timeline, desktop/mobile layout."""

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import cv2
import numpy as np
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--browser",
        type=Path,
        default=Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/_work/ui")
    args = parser.parse_args()
    if not args.browser.is_file():
        raise SystemExit("Supply --browser with an installed Chromium executable")
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "MOCK": "1"}
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError("Mock API failed to start")
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError("Mock API did not become ready")
        with (
            tempfile.TemporaryDirectory() as directory,
            sync_playwright() as playwright,
        ):
            image = Path(directory) / "frame.png"
            cv2.imwrite(
                str(image),
                np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8),
            )
            video = Path(directory) / "clip.avi"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64)
            )
            if not writer.isOpened():
                raise RuntimeError("No MJPG encoder")
            try:
                for value in [80, 90, 100, 110, 120, 130]:
                    writer.write(np.full((64, 64, 3), value, np.uint8))
            finally:
                writer.release()
            browser = playwright.chromium.launch(
                executable_path=str(args.browser), headless=True
            )
            page = browser.new_page(viewport={"width": 1200, "height": 950})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            # Prove the installed dashboard needs no external CDN requests.
            page.route(
                "**/*",
                lambda route: (
                    route.continue_()
                    if route.request.url.startswith(url + "/")
                    else route.abort()
                ),
            )
            page.goto(url)
            tiles = page.locator(".scenario-tile")
            expect(tiles).to_have_count(47, timeout=30000)
            expect(tiles.first).to_contain_text("NORMAL")
            page.get_by_role("button", name="Corridors (23)").click()
            prediction = page.get_by_label("Filter by prediction")
            for label, count in (("Normal", 6), ("Caution", 2), ("Anomalous", 15)):
                prediction.select_option(label)
                expect(tiles).to_have_count(count)
                tiles.first.click()
                expect(page.locator(".badge .big")).to_have_text(label.upper())
            expect(page.locator(".badge .cmd")).to_contain_text("HALT")
            panels = page.locator(".selected-scene, .stack > .card").first
            assert panels.evaluate("""el => {
                const left = el.closest(".card");
                const right = document.querySelector(".stack > .card");
                return left.offsetHeight === right.offsetHeight;
            }""")
            expect(page.get_by_label("Upload images")).not_to_be_visible()
            for group in (
                "Corridors",
                "Bottle",
                "Cable",
                "Carpet",
                "Errors & warnings",
            ):
                page.locator(".scene-library button").filter(
                    has_text=group + " ("
                ).first.click()
                tiles.first.click()
                expect(page.locator("canvas.heat")).to_be_visible()
                expect(page.locator(".image-pair img")).to_be_visible()
                expect(tiles.first).to_have_attribute("aria-pressed", "true")
                expect(page.get_by_text("How this model works")).to_be_visible()
            page.get_by_role("button", name="Upload photo", exact=True).click()
            model = page.get_by_label("Live prediction model")
            model.select_option("mvtec_bottle")
            expect(
                page.get_by_text("Analyse a video clip", exact=True)
            ).not_to_be_visible()
            model.select_option("robot_dino_0")
            model.select_option("")
            page.get_by_label("Upload images").set_input_files(str(image))
            expect(page.get_by_text("Raw anomaly score", exact=True)).to_be_visible(
                timeout=30000
            )
            expect(page.locator("canvas.heat")).to_be_visible()
            page.get_by_text("Analyse a video clip", exact=True).click()
            page.get_by_label("Smoothing", exact=True).select_option("mean")
            page.get_by_label("Every Nth frame", exact=True).fill("1")
            page.get_by_label("Upload video clip").set_input_files(str(video))
            expect(page.locator(".timeline button")).to_have_count(6, timeout=30000)
            page.locator(".timeline button").nth(3).click()
            expect(page.locator(".timeline button").nth(3)).to_have_attribute(
                "aria-pressed", "true"
            )
            expect(page.get_by_text("Source frame 3", exact=False)).to_be_visible()
            expect(page.get_by_text("FSM state", exact=True)).to_be_visible()
            page.screenshot(path=str(args.output / "desktop.png"), full_page=True)
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            ), "Mobile horizontal overflow"
            page.screenshot(path=str(args.output / "mobile.png"), full_page=True)
            page.get_by_role("button", name="Research findings", exact=True).click()
            expect(
                page.locator(".research-shell").get_by_text("17,971", exact=True)
            ).to_be_visible(timeout=30000)
            expect(page.locator(".model-comparison")).to_contain_text(
                "Adapted autoencoder"
            )
            expect(page.locator(".evaluation-review")).to_contain_text(
                "Published S8 autoencoder"
            )
            overview = page.locator(".results-overview")
            expect(overview).to_contain_text("86.26%")
            expect(overview).to_contain_text("6.62%")
            page.get_by_text("What do the metrics mean?", exact=True).click()
            expect(page.locator(".metric-guide")).to_contain_text("It is not accuracy")
            page.get_by_text("What do the metrics mean?", exact=True).click()
            expect(page.locator(".seed-alarm-budget")).to_contain_text("551")
            page.get_by_label("Seed comparison false-alarm ceiling").select_option(
                "0.01"
            )
            expect(page.locator(".seed-alarm-budget")).to_contain_text("5703")
            page.get_by_label("Seed comparison false-alarm ceiling").select_option(
                "0.05"
            )
            expect(page.locator(".confirmation-seeds")).to_contain_text("95.63%")
            expect(page.locator(".confirmation-seeds")).to_contain_text("6.62%")
            expect(page.locator(".evaluation-review")).to_contain_text("74.0%")
            page.get_by_label("Improvement metric").select_option("false_positive_rate")
            expect(page.locator(".evaluation-review")).to_contain_text("+1.95 pp")
            expect(page.locator(".evaluation-review")).to_contain_text("1181")
            expect(page.locator(".deployed-temporal")).to_contain_text("61.0%")
            expect(page.locator(".deployed-temporal")).to_contain_text("Five of six")
            expect(page.locator(".deployed-temporal")).to_contain_text("median 1.17 s")
            expect(page.locator(".final-calibration")).to_contain_text("not adopted")
            expect(page.locator(".growth-findings")).to_contain_text("654 additional")
            expect(page.locator(".appearance-controls")).to_contain_text(
                "Colour histogram nearest normal"
            )
            expect(page.locator(".alarm-budget")).to_contain_text("479 versus 479")
            page.get_by_role("combobox", name="Test false-alarm ceiling").select_option(
                "0.01"
            )
            expect(page.locator(".alarm-budget")).to_contain_text("95 versus 95")
            page.get_by_label("Comparison group").select_option("all")
            expect(page.locator(".alarm-budget")).to_contain_text("DINOv2 / seed 2")
            page.get_by_label("Comparison group").select_option("patchcore")
            page.get_by_role("combobox", name="Test false-alarm ceiling").select_option(
                "0.05"
            )
            expect(page.locator(".all-hazard-classes tbody tr")).to_have_count(8)
            expect(page.locator(".all-hazard-classes")).to_contain_text("New misses")
            expect(page.locator(".all-hazard-classes")).to_contain_text("Class 2")
            page.get_by_label("Inspect hazard group").select_option("Screws")
            expect(page.locator(".growth-chart")).to_contain_text("95.2%")
            page.get_by_label("Recorded growth scenario").select_option("2")
            expect(page.locator(".growth-example")).to_contain_text(
                "Dataset label: Hazard"
            )
            page.locator(".growth-example img").scroll_into_view_if_needed()
            page.wait_for_function(
                "() => {const img=document.querySelector('.growth-example img');return img && img.complete && img.naturalWidth > 0;}"
            )
            page.get_by_label("Recorded growth scenario").select_option("3")
            expect(page.locator(".growth-example")).to_contain_text(
                "Dataset label: Normal"
            )
            page.get_by_text(
                "Which datasets and models are being compared?", exact=True
            ).click()
            expect(page.locator(".dataset-map")).to_contain_text("Not evaluated")
            expect(page.locator(".scene-buttons button")).to_have_count(4)
            page.get_by_role(
                "button", name="Hanging cable: persistent miss", exact=True
            ).click()
            expect(
                page.get_by_text("Missed labelled anomaly", exact=True)
            ).to_be_visible()
            page.get_by_label("Show metric").select_option("precision")
            expect(
                page.locator(".bar-chart").get_by_text("93.8%", exact=True)
            ).to_be_visible()
            expect(page.get_by_text("Candidate p90", exact=True)).to_be_visible()
            page.get_by_label("Show metric").select_option("false_positive_rate")
            expect(
                page.locator(".bar-chart").get_by_text("13.7%", exact=True)
            ).to_be_visible()
            page.get_by_label("Hazard category").select_option("Water")
            expect(page.get_by_text("56.7%", exact=True)).to_be_visible()
            page.screenshot(
                path=str(args.output / "research-desktop.png"), full_page=True
            )
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            ), "Research mobile overflow"
            page.screenshot(
                path=str(args.output / "research-mobile.png"), full_page=True
            )
            page.set_viewport_size({"width": 1200, "height": 950})
            page.get_by_role("button", name="Industrial defects", exact=False).click()
            industrial = page.locator(".industrial-findings")
            expect(industrial).to_contain_text("MVTec: detect defects")
            industrial.get_by_label("Industrial category").select_option("bottle")
            expect(industrial).to_contain_text("63 / 0 / 0 / 20")
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            ), "Industrial mobile overflow"
            page.get_by_role("button", name="Factory and tunnel", exact=False).click()
            expect(
                page.get_by_text("Does learning one corridor transfer?", exact=True)
            ).to_be_visible()
            expect(page.locator(".study-content")).to_contain_text("100%")
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            ), "Transfer mobile overflow"
            page.get_by_role(
                "button", name="Video and camera changes", exact=False
            ).click()
            expect(
                page.get_by_text("Earlier-model temporal study", exact=True)
            ).to_be_visible()
            confirmation = page.locator(".confirmation-temporal")
            expect(confirmation).to_contain_text("17 to 5")
            expect(confirmation).to_contain_text("Not accepted for deployment")
            page.get_by_label("Confirmation corruption schedule").select_option("burst")
            page.get_by_label("Confirmation scoring rule").select_option("median/5/1")
            expect(confirmation).to_contain_text("occlusion_25")
            gpu = page.locator(".final-gpu")
            expect(gpu).to_contain_text("Candidate rejected")
            expect(gpu).to_contain_text("558 of 600")
            expect(gpu.locator(".gpu-ranking-row")).to_have_count(9)
            expect(gpu).to_contain_text("51.3%")
            page.get_by_label("Final-model policy").select_option(
                "v3_normal_validation"
            )
            expect(gpu).to_contain_text("0.33%")
            page.get_by_label("Final-model smoothing").select_option("mean/5/1")
            page.get_by_label("Final-model schedule").select_option("burst")
            expect(gpu.locator(".gpu-ranking-row")).to_have_count(9)
            expect(gpu.locator("table").nth(1).locator("tbody tr")).to_have_count(9)
            page.get_by_label("Final-model smoothing").select_option("raw/1/1")
            page.locator(".study-content").get_by_label(
                "Corruption schedule"
            ).select_option("burst")
            expect(page.locator(".study-content")).to_contain_text("occlusion_25")
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            ), "Temporal mobile overflow"
            page.screenshot(
                path=str(args.output / "temporal-mobile.png"), full_page=True
            )
            page.set_viewport_size({"width": 1200, "height": 950})
            page.get_by_role("button", name="Industrial defects", exact=False).click()
            expect(page.locator(".industrial-findings")).to_contain_text(
                "MVTec: detect defects"
            )
            expect(page.locator(".localisation-findings")).to_contain_text("Up to 1%")
            expect(page.locator(".spatial-focus")).to_contain_text("22 / 34")
            expect(page.locator(".spatial-focus")).to_contain_text(
                "Uniform-point reference"
            )
            expect(page.locator(".localization-refinement")).to_contain_text(
                "Fixed p99.9 candidate"
            )
            page.locator(".localisation-image").scroll_into_view_if_needed()
            page.wait_for_function(
                "() => {const img=document.querySelector('.localisation-image');return img && img.complete && img.naturalWidth > 0;}"
            )
            page.get_by_label("Industrial category").select_option("cable")
            expect(page.locator(".pooling-findings")).to_contain_text("90 / 4 / 2 / 54")
            expect(page.locator(".localisation-findings")).to_contain_text(
                "Recorded flag: Normal"
            )
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            ), "Industrial evidence mobile overflow"
            page.set_viewport_size({"width": 1200, "height": 950})
            page.screenshot(
                path=str(args.output / "industrial-desktop.png"), full_page=True
            )
            page.get_by_role("button", name="Robot study (v3.1)", exact=False).click()
            expect(
                page.get_by_text(
                    "More hazards detected on matched v3.1 data", exact=True
                )
            ).to_be_visible()
            expect(page.locator(".study-content")).to_contain_text(
                "Primary criterion NOT met"
            )
            page.screenshot(
                path=str(args.output / "matched-v3-desktop.png"), full_page=True
            )
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            ), "Matched v3 mobile overflow"
            assert not errors, errors
            browser.close()
            print(
                "Browser smoke passed: image upload, mean-smoothed clip, six frames, timeline selection, desktop/mobile, external requests blocked, no JavaScript errors."
            )
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    main()
