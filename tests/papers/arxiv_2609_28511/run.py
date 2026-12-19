# SPDX-License-Identifier: Apache-2.0
"""Run all paper experiments on an explicitly selected CPU or GPU backend."""

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from .experiments import EXPERIMENTS, Engine

PAPER_SHA256 = "80e8724a0e25b78d6d207cd59fbaa4307c7c64e68f7f1fc541dd8d8e9938f6ec"


def git_state(root):
    def git(*args):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    return {"root": str(root), "head": git("rev-parse", "HEAD"), "status": git("status", "--short")}


def provenance(paper):
    root = Path(__file__).resolve().parents[3]
    kernel = Path(ck.__file__).resolve().parent
    paths = list(Path(__file__).parent.glob("*.py")) + list(kernel.glob("*.py"))
    paths += [
        root / "tests/__init__.py",
        root / "tests/conftest.py",
        root / "tests/support/gpu_support.py",
        root / "pyproject.toml",
    ]
    for name in ("cayley_kernel_rust",):
        spec = importlib.util.find_spec(name)
        if spec and spec.origin:
            paths.append(Path(spec.origin))
    library = getattr(ck, "_library_path", None)
    if library and Path(library).is_file():
        paths.append(Path(library))
    hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(paths))
        if p.is_file()
    }
    return {
        "validation": git_state(root),
        "kernel": git_state(kernel.parent),
        "source_sha256": hashes,
        "paper_sha256": hashlib.sha256(paper.read_bytes()).hexdigest() if paper else None,
        "expected_paper_sha256": PAPER_SHA256,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("cpu", "gpu"))
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--seed", type=int, default=260928511)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--sizes", type=int, nargs="+", default=[5, 9])
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--paper", type=Path, help="Optional supplied v1 PDF; verify SHA-256")
    args = parser.parse_args(argv)
    if args.samples < 1 or any(n < 3 for n in args.sizes):
        parser.error("samples must be positive; every operator size must be >=3")
    if args.output.exists():
        parser.error("output already exists; choose a fresh directory")
    if args.backend == "cpu" and args.dtype != "float64":
        parser.error("CPU multiplication computes float64; use --dtype float64")
    metadata = provenance(args.paper)
    if args.paper and metadata["paper_sha256"] != PAPER_SHA256:
        parser.error("PDF differs from the reviewed 2609.28511v1 source")
    args.output.mkdir(parents=True)
    report = {
        "schema_version": 1,
        "paper": "2609.28511v1",
        "backend": args.backend,
        "dtype": args.dtype,
        "seed": args.seed,
        "samples": args.samples,
        "sizes": args.sizes,
        "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cpu_backend": ck.cpu_backend(),
        "environment": {
            k: os.environ.get(k) for k in ("CAYLEY_KERNEL_CPU_BACKEND", "CUDA_VISIBLE_DEVICES")
        },
        "provenance": metadata,
        "experiments": [],
        "scope": "Finite experimental evidence; GPU must execute trusted CK products; no CPU fallback.",
    }
    start = time.perf_counter()
    try:
        engine = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
            cp = engine.xp
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            name = props.get("name")
            report["gpu"] = {
                "cupy": cp.__version__,
                "device_id": cp.cuda.Device().id,
                "name": name.decode() if isinstance(name, bytes) else name,
                "runtime_version": cp.cuda.runtime.runtimeGetVersion(),
                "driver_version": cp.cuda.runtime.driverGetVersion(),
            }
        for name, experiment in EXPERIMENTS.items():
            case_start = time.perf_counter()
            first_check = len(engine.checks)
            try:
                metrics = experiment(engine, args.seed, args.samples, args.sizes)
                record = {"id": name, "status": "completed", "metrics": metrics}
            except Exception:
                record = {"id": name, "status": "error", "traceback": traceback.format_exc()}
            record["identity_checks"] = engine.checks[first_check:]
            record["elapsed_seconds"] = time.perf_counter() - case_start
            report["experiments"].append(record)
            print(f"{name}: {record['status']}", flush=True)
        report["engine_product_calls"] = engine.calls
    except Exception:
        report["setup_error"] = traceback.format_exc()
    report["elapsed_seconds"] = time.perf_counter() - start
    report["successful_execution"] = "setup_error" not in report and all(
        v["status"] == "completed" for v in report["experiments"]
    )
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Report: {args.output / 'results.json'}")
    if "setup_error" in report:
        print(report["setup_error"], file=sys.stderr)
    return 0 if report["successful_execution"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
