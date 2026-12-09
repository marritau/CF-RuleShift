"""Independent jobs on separate GPUs; never merge their VRAM or alter data."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

from .contracts import file_sha256
from .prepare import ROOT
from .run_interaction import atomic_json
from .sources import ensure_source


METHODS = ("tabicl", "tabdpt", "tabprobe", "interaction_tabdistill")
DATASETS = ("online_shoppers", "hotel_booking", "ieee_cis")


def build_jobs(methods, datasets, bundle, output, phase):
    jobs = []
    for method in methods:
        for dataset in datasets:
            if method == "tabprobe" and dataset == "online_shoppers":
                continue  # Completed locally; not a missing experiment.
            directory = output / method / dataset
            module = {"tabprobe": "run_tabprobe", "interaction_tabdistill": "run_interaction"}.get(method, "run_foundation")
            command = [sys.executable, "-u", "-m", f"cf_ruleshift.benchmarks.{module}",
                       "--dataset", dataset, "--bundle", str(bundle), "--output", str(directory), "--device", "cuda:0"]
            if method in ("tabicl", "tabdpt"):
                command += ["--method", method]
            if method == "tabprobe":
                command += ["--query-batch-size", "256"]
            if phase == "pilot" and method in ("tabprobe", "interaction_tabdistill"):
                command += ["--stop-after-features" if method == "tabprobe" else "--stop-after-rows", "1"]
            jobs.append({"id": f"{method}/{dataset}", "method": method, "dataset": dataset,
                         "directory": directory, "command": command})
    return jobs


def source_fingerprint():
    digest = hashlib.sha256()
    for path in sorted([*(ROOT / "src/cf_ruleshift").rglob("*.py"), *(ROOT / "configs/benchmarks").glob("*")]):
        if path.is_file():
            digest.update(path.relative_to(ROOT).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Kaggle GPU queue for the required missing comparisons")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    bundle, output = args.bundle.resolve(), args.output.resolve()
    jobs = build_jobs(args.methods, args.datasets, bundle, output, args.phase)
    if args.dry_run:
        print(json.dumps([{**job, "directory": str(job["directory"])} for job in jobs], indent=2))
        return
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"Requested {args.gpus} CUDA GPUs, found {torch.cuda.device_count()}")
    if any(job["method"] in ("tabprobe", "interaction_tabdistill") for job in jobs) and not os.environ.get("TABPFN_TOKEN"):
        raise RuntimeError("Set the TABPFN_TOKEN Kaggle secret for licensed local TabPFN weights; never put it in code")
    # Clone once before workers start: two jobs must not race to create the
    # same vendor directory. Hugging Face handles model-cache locking itself.
    for source in ("tabprobe", "interaction_tabdistill"):
        if any(job["method"] == source for job in jobs):
            ensure_source(source)
    output.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "torch", "tabpfn", "tabicl", "tabdpt", "interpret-core"):
        versions[package] = importlib.metadata.version(package)
    provenance = {"code_sha256": source_fingerprint(), "packages": versions,
                  "gpu_models": [torch.cuda.get_device_name(i) for i in range(args.gpus)],
                  "bundle_manifests": {name: file_sha256(bundle / name / "manifest.json") for name in DATASETS}}
    launch_path = output / "launch_signature.json"
    if launch_path.exists() and json.loads(launch_path.read_text()) != provenance:
        raise ValueError("Output belongs to different code, inputs or runtime; choose a fresh output directory")
    atomic_json(launch_path, provenance)
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)
    status_path = output / "jobs_status.json"
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    guard = threading.Lock()

    def update(job, status, **fields):
        with guard:
            statuses[job["id"]] = {"status": status, **fields}
            atomic_json(output / "jobs_status.json", statuses)
            print(json.dumps({"job": job["id"], **statuses[job["id"]]}), flush=True)

    def worker(gpu):
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            directory = job["directory"]
            complete = directory / "metrics_test_by_calibration.json"
            metadata = directory / "metadata.json"
            control = directory / "ebm_control/metrics_test_by_calibration.json"
            control_ready = job["method"] != "interaction_tabdistill" or control.exists()
            if complete.exists() and metadata.exists() and control_ready and json.loads(metadata.read_text()).get("status") == "complete":
                update(job, "already_complete")
                continue
            # FM references are not checkpointable during a forward pass. A
            # failed attempt remains preserved; retry uses a NEW directory.
            if job["method"] in ("tabicl", "tabdpt") and directory.exists():
                update(job, "failed_previous_attempt_choose_fresh_output")
                continue
            log = output / f"{job['method']}_{job['dataset']}.log"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "TABPFN_NO_BROWSER": "1",
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
            update(job, "running", gpu=gpu, log=log.name)
            with log.open("a", encoding="utf-8") as stream:
                result = subprocess.run(job["command"], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                update(job, "failed", exit_code=result.returncode, log=log.name)
            elif complete.exists():
                update(job, "complete", log=log.name)
            else:
                update(job, "pilot_complete_no_student_metrics", log=log.name)

    with ThreadPoolExecutor(max_workers=args.gpus) as pool:
        list(pool.map(worker, range(args.gpus)))
    if any(row["status"].startswith("failed") for row in statuses.values()):
        raise SystemExit("Some jobs failed; inspect jobs_status.json and the corresponding log. Successful outputs are preserved.")


if __name__ == "__main__":
    main()
