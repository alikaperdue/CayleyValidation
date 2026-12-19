# SPDX-License-Identifier: Apache-2.0
"""Save a fresh, portable Barnes-Wall experiment report (no GPU fallback)."""

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path

import CayleyKernel as ck
import numpy as np
import sympy

from .experiments import Engine, run_level

PAPER_SHA256 = "c3e653f4778e6a0b3285e37097a0254aa93147a09af7725468ec9bc6f32b58c8"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_identity(root):
    def git(*args):
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def provenance():
    root = Path(__file__).resolve().parents[3]
    kernel = Path(ck.__file__).resolve().parent
    files = {}
    for prefix, directory in (("validation", Path(__file__).parent), ("kernel", kernel)):
        for p in sorted(directory.glob("*.py")):
            files[prefix + "/" + p.name] = digest(p)
    for name in ("pyproject.toml", "tests/support/gpu_support.py", "tests/conftest.py"):
        files["validation/" + name] = digest(root / name)
    for p in sorted((root / "docs/papers/2611.20105v1").glob("*.md")):
        files["documentation/" + p.name] = digest(p)
    for directory, suffixes in (
        ("cuda", {".cu", ".h", ".cuh"}),
        ("rust", {".rs", ".toml", ".lock"}),
    ):
        for p in sorted((kernel.parent / directory).rglob("*")):
            if p.is_file() and p.suffix in suffixes and "target" not in p.parts:
                files["kernel-source/" + p.relative_to(kernel.parent).as_posix()] = digest(p)
    for name in ("Makefile", "pyproject.toml", "setup.py"):
        p = kernel.parent / name
        if p.is_file():
            files["kernel-source/" + name] = digest(p)
    spec = importlib.util.find_spec("cayley_kernel_rust")
    if spec and spec.origin and Path(spec.origin).is_file():
        files["kernel/cpu_native_binary"] = digest(Path(spec.origin))
    library = getattr(ck, "_library_path", None)
    if library and Path(library).is_file():
        files["kernel/compiled_library"] = digest(Path(library))
    return {
        "validation": git_identity(root),
        "kernel": git_identity(kernel.parent),
        "sha256": files,
        "reviewed_pdf_sha256": PAPER_SHA256,
    }


def json_scalar(value):
    """Normalize NumPy measurement scalars without stringifying unknown objects."""
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return float(value) if isinstance(value, np.floating) else value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_report(output, report):
    # Only this newly-created run directory is modified. Atomic replace is for checkpoints.
    temporary = output / "report.partial.json"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False, default=json_scalar) + "\n")
    temporary.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=261120105)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paper", type=Path)
    args = parser.parse_args(argv)
    if (
        not args.levels
        or len(set(args.levels)) != len(args.levels)
        or any(n < 1 or n > 6 for n in args.levels)
    ):
        parser.error("levels must be unique integers in [1,6]")
    if args.samples < 1 or args.seed < 0:
        parser.error("samples must be positive and seed nonnegative")
    if args.backend == "cpu" and args.dtype != "float64":
        parser.error("CPU lattice arithmetic is exact; dtype float32 applies only to GPU replay")
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("output exists; choose a fresh directory")
    report = {
        "schema_version": 1,
        "paper": "2611.20105v1",
        "state": "running",
        "parameters": {
            "backend": args.backend,
            "dtype": args.dtype,
            "levels": args.levels,
            "seed": args.seed,
            "samples": args.samples,
            "coefficient_range": [-3, 3],
        },
        "arithmetic": {
            "lattice_decisions": "exact integers and rationals on CPU",
            "gpu": "compiled CK Cartesian products of scaled integer lattice generators; host exact reference and HNF",
            "balanced": "formal rational and sqrt(2) components; no rounded irrational coefficients",
            "parenthesization": "binary products only; no reassociation",
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sympy": sympy.__version__,
            "cpu_backend": ck.cpu_backend(),
        },
        "provenance": {},
        "levels": [],
        "gpu_replays": [],
        "failures": [],
    }
    start = time.perf_counter()
    write_report(args.output, report)
    engine = None
    try:
        report["provenance"] = provenance()
        if args.paper:
            report["provenance"]["supplied_pdf_sha256"] = digest(args.paper)
            if report["provenance"]["supplied_pdf_sha256"] != PAPER_SHA256:
                report["failures"].append(
                    {"case": "paper", "error": "PDF hash differs from reviewed version"}
                )
                raise ValueError("paper mismatch")
        engine = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
            cp = engine.cp
            properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            name = properties["name"]
            report["gpu"] = {
                "model": name.decode() if isinstance(name, bytes) else name,
                "cupy": cp.__version__,
                "runtime": cp.cuda.runtime.runtimeGetVersion(),
                "driver": cp.cuda.runtime.driverGetVersion(),
            }
        write_report(args.output, report)
        for n in args.levels:
            try:
                record = run_level(engine, n, args.seed, args.samples)
                report["levels"].append(record)
                for claim, passed in record["claim_checks"].items():
                    if not passed:
                        report["failures"].append(
                            {"level": n, "case": claim, "error": "claim expectation failed"}
                        )
                print(f"n={n}: completed", flush=True)
            except Exception as exc:
                report["failures"].append(
                    {
                        "level": n,
                        "error_type": type(exc).__name__,
                        "error": "level execution failed",
                    }
                )
                print(f"n={n}: {type(exc).__name__}", flush=True)
            report["gpu_replays"] = engine.replays
            write_report(args.output, report)
    except BaseException as exc:
        # Exception messages/tracebacks may contain local paths or environment details.
        report["failures"].append(
            {
                "case": "setup_or_interruption",
                "error_type": type(exc).__name__,
                "error": "execution could not finish; inspect prerequisites in reproduction guide",
            }
        )
    finally:
        if engine:
            report["gpu_replays"] = engine.replays
            report["compiled_gpu_calls"] = engine.calls
            for replay in engine.replays:
                if not replay["passed"]:
                    report["failures"].append(
                        {"case": replay["label"], "error": "GPU residual exceeds tolerance"}
                    )
        complete = len(report["levels"]) == len(args.levels)
        report["state"] = "passed" if complete and not report["failures"] else "failed"
        report["elapsed_seconds"] = time.perf_counter() - start
        write_report(args.output, report)
    print(f"{report['state']}: {args.output / 'report.json'}", flush=True)
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
