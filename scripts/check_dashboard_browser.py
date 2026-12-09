"""Optional browser smoke: mock API, real uploads, timeline, desktop/mobile layout.

Requires playwright and an installed Chromium browser. No model or dataset needed.
"""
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

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser",type=Path,default=Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"))
    parser.add_argument("--output",type=Path,default=ROOT/"results/_work/ui")
    args=parser.parse_args()
    if not args.browser.is_file():
        raise SystemExit("Supply --browser with an installed Chromium executable")
    args.output.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
    env={**os.environ,"MOCK":"1"}
    server=subprocess.Popen([sys.executable,"-m","uvicorn","app.main:app","--host","127.0.0.1","--port",str(port)],
        cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
    try:
        url=f"http://127.0.0.1:{port}"
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError("Mock API failed to start")
            try:
                with urllib.request.urlopen(url+"/health",timeout=1) as response:
                    if response.status==200: break
            except OSError:
                time.sleep(.2)
        else:
            raise RuntimeError("Mock API did not become ready")
        with tempfile.TemporaryDirectory() as directory, sync_playwright() as playwright:
            image=Path(directory)/"frame.png"
            cv2.imwrite(str(image),np.random.default_rng(0).integers(0,256,(64,64,3),dtype=np.uint8))
            video=Path(directory)/"clip.avi"
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),10,(64,64))
            if not writer.isOpened(): raise RuntimeError("No MJPG encoder")
            try:
                for value in [80,90,100,110,120,130]:
                    writer.write(np.full((64,64,3),value,np.uint8))
            finally: writer.release()
            browser=playwright.chromium.launch(executable_path=str(args.browser),headless=True)
            page=browser.new_page(viewport={"width":1200,"height":950})
            errors=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            # Prove the installed dashboard needs no external CDN requests.
            page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url + "/") else route.abort())
            page.goto(url)
            expect(page.get_by_text("WAITING",exact=True)).to_be_visible(timeout=30000)
            page.get_by_role("button",name="Research findings",exact=True).click()
            expect(page.get_by_text("17,971",exact=True)).to_be_visible(timeout=30000)
            expect(page.locator(".scene-buttons button")).to_have_count(4)
            page.locator(".scene-buttons button").nth(3).click()
            expect(page.get_by_text("Missed labelled anomaly",exact=True)).to_be_visible()
            page.get_by_label("Show metric").select_option("precision")
            expect(page.locator(".bar-chart").get_by_text("93.8%",exact=True)).to_be_visible()
            expect(page.get_by_text("Candidate p90",exact=True)).to_be_visible()
            page.get_by_label("Show metric").select_option("false_positive_rate")
            expect(page.get_by_text("13.7%",exact=True)).to_be_visible()
            page.get_by_label("Hazard category").select_option("Water")
            expect(page.get_by_text("56.7%",exact=True)).to_be_visible()
            page.screenshot(path=str(args.output/"research-desktop.png"),full_page=True)
            page.set_viewport_size({"width":390,"height":844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "Research mobile overflow"
            page.screenshot(path=str(args.output/"research-mobile.png"),full_page=True)
            page.set_viewport_size({"width":1200,"height":950})
            page.get_by_role("button",name="Live inspection",exact=True).click()
            expect(page.locator(".example-button")).to_have_count(4)
            page.locator(".example-button").nth(3).click()
            expect(page.locator("canvas.heat")).to_be_visible(timeout=30000)
            page.locator(".example-button").nth(1).click()
            expect(page.locator("canvas.heat")).to_be_visible(timeout=30000)
            page.get_by_label("Upload images").set_input_files(str(image))
            expect(page.get_by_text("Raw anomaly score",exact=True)).to_be_visible(timeout=30000)
            expect(page.locator("canvas.heat")).to_be_visible()
            page.get_by_text("Analyse a video clip",exact=True).click()
            page.get_by_label("Smoothing",exact=True).select_option("mean")
            page.get_by_label("Every Nth frame",exact=True).fill("1")
            page.get_by_label("Upload video clip").set_input_files(str(video))
            expect(page.locator(".timeline button")).to_have_count(6,timeout=30000)
            page.locator(".timeline button").nth(3).click()
            expect(page.locator(".timeline button").nth(3)).to_have_attribute("aria-pressed","true")
            expect(page.get_by_text("Source frame 3",exact=False)).to_be_visible()
            expect(page.get_by_text("FSM state",exact=True)).to_be_visible()
            page.screenshot(path=str(args.output/"desktop.png"),full_page=True)
            page.set_viewport_size({"width":390,"height":844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "Mobile horizontal overflow"
            page.screenshot(path=str(args.output/"mobile.png"),full_page=True)
            assert not errors, errors
            browser.close()
            print("Browser smoke passed: image upload, mean-smoothed clip, six frames, timeline selection, desktop/mobile, external requests blocked, no JavaScript errors.")
    finally:
        server.terminate()
        try: server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill(); server.wait()


if __name__=="__main__":
    main()
