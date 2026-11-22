"""Measure the actual frame-serving path without concurrent project experiments."""
import argparse
import os
import platform
import threading
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil

from experiments.artifacts import sha256, write_csv, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,default=Path("results/temporal/manifest.csv"))
    parser.add_argument("--output",type=Path,default=Path("results/runtime"))
    parser.add_argument("--samples",type=int,default=30)
    parser.add_argument("--warmup",type=int,default=3)
    args=parser.parse_args()
    if args.samples<2 or args.warmup<1:
        parser.error("Need at least two samples and one warmup")
    busy=[]
    for process in psutil.process_iter(["pid","cmdline"]):
        try:
            command=" ".join(process.info["cmdline"] or [])
            if process.pid!=os.getpid() and any(f"-m experiments.{name}" in command for name in
                ["run_robustness","run_mvtec","run_transfer","run_transfer_clip"]):
                busy.append(process.pid)
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            continue
    if busy:
        raise SystemExit(f"Wait for concurrent model experiments before benchmarking: {busy}")
    manifest=pd.read_csv(args.manifest)
    if len(manifest)<args.samples:
        raise ValueError("Not enough distinct benchmark frames")
    selected=manifest.iloc[np.linspace(0,len(manifest)-1,args.samples).round().astype(int)]
    images=[cv2.imread(str(args.dest/p)) for p in selected.path]
    if any(image is None for image in images):
        raise ValueError("Unreadable benchmark images")
    process=psutil.Process()
    rss=[]
    stop=threading.Event()
    def monitor():
        while not stop.is_set():
            rss.append(process.memory_info().rss)
            stop.wait(.02)
    worker=threading.Thread(target=monitor,daemon=True)
    worker.start()
    os.environ.pop("MOCK",None)
    try:
        import torch
        import app.main as api
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        from app.detectors import PatchcoreDetector
        api.detector=PatchcoreDetector(os.environ.get("PATCHCORE_CKPT") or api.CONFIG["ckpt"], api.HERE / "_work")
        initialization_ms=(time.perf_counter()-start)*1000
        start=time.perf_counter()
        api.analyse_frame(images[0])
        first_frame_ms=(time.perf_counter()-start)*1000
        for i in range(args.warmup):
            api.analyse_frame(images[i%len(images)])
        rows=[]
        for row,image in zip(selected.itertuples(),images):
            start=time.perf_counter()
            result=api.analyse_frame(image)
            elapsed=(time.perf_counter()-start)*1000
            rows.append(dict(frame_id=int(row.frame_id),frame_pipeline_ms=elapsed,
                             model_call_ms=result["latency_ms"]))
        measurements=pd.DataFrame(rows)
        model=api.detector.model
        memory=process.memory_info()
        peak=max(rss+[memory.rss])
        report={"samples":len(rows),"warmup_calls":args.warmup,
            "initialization_ms":initialization_ms,"first_frame_including_checkpoint_load_ms":first_frame_ms,
            "timings":{key:{"mean":float(measurements[key].mean()),
                "p50":float(measurements[key].quantile(.5)),"p95":float(measurements[key].quantile(.95)),
                "max":float(measurements[key].max())} for key in ["frame_pipeline_ms","model_call_ms"]},
            "peak_sampled_process_rss_bytes":peak,"rss_sample_interval_ms":20,
            "os_peak_working_set_bytes":getattr(memory,"peak_wset",None),
            "model_parameters_bytes":sum(p.numel()*p.element_size() for p in model.parameters()),
            "model_buffers_bytes":sum(b.numel()*b.element_size() for b in model.buffers()),
            "gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "device":str(next(model.parameters()).device),"torch_threads":torch.get_num_threads(),
            "platform":platform.platform(),"processor":platform.processor(),
            "logical_cpus":psutil.cpu_count(),"physical_cpus":psutil.cpu_count(logical=False),
            "versions":{name:version(name) for name in ["torch","anomalib","numpy","psutil"]},
            "checkpoint_sha256":sha256(api.detector.ckpt),"config_sha256":sha256(api.cfg_path),
            "manifest_sha256":sha256(args.manifest),
            "implementation_sha256":sha256(Path(__file__)),
            "api_implementation_sha256":sha256(Path(api.__file__)),
            "runtime_source_sha256":{p.name:sha256(p) for p in sorted(api.HERE.glob("*.py"))},
            "scope":"Single-process sequential frame pipeline, includes temp-file model adapter, heatmap encoding and health/FSM response. Excludes HTTP transport and upload decode. No concurrent project model experiments detected; other machine activity is not controlled."}
        write_csv(args.output/"timings.csv",measurements)
        write_json(args.output/"summary.json",report)
        print(measurements.describe().to_string())
    finally:
        stop.set(); worker.join()


if __name__=="__main__":
    main()
