# SPDX-License-Identifier: Apache-2.0
"""Save fresh, sanitized Stage 1 measurements for 1505.01670v1."""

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

from .experiments import (
    PAPER,
    PAPER_SHA256,
    WEIGHTS,
    Engine,
    angle_discrepancies,
    conditioning,
    exact_classification,
    gelfand,
    roots,
    weighted,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_identity(root):
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def provenance():
    root = Path(__file__).resolve().parents[3]
    kernel = Path(ck.__file__).resolve().parent
    files = {}
    for label, directory in (("campaign", Path(__file__).parent), ("kernel-python", kernel)):
        for p in sorted(directory.glob("*.py")):
            files[f"{label}/{p.name}"] = digest(p)
    for name in ("pyproject.toml", "tests/support/gpu_support.py", "tests/conftest.py"):
        files[f"validation/{name}"] = digest(root / name)
    for p in sorted((root / "docs/papers" / PAPER).glob("*.md")):
        files[f"documentation/{p.name}"] = digest(p)
    for directory, suffixes in (
        ("cuda", {".cu", ".cuh", ".h"}),
        ("rust", {".rs", ".toml", ".lock"}),
    ):
        for p in sorted((kernel.parent / directory).rglob("*")):
            if p.is_file() and p.suffix in suffixes and "target" not in p.parts:
                files["kernel-source/" + p.relative_to(kernel.parent).as_posix()] = digest(p)
    for name in ("Makefile", "pyproject.toml", "setup.py"):
        p = kernel.parent / name
        if p.is_file():
            files[f"kernel-source/{name}"] = digest(p)
    binary = ck.library_path()
    if binary and Path(binary).is_file():
        files["kernel-binary/compiled-gpu"] = digest(binary)
    spec = importlib.util.find_spec("cayley_kernel_rust")
    if spec and spec.origin and Path(spec.origin).is_file():
        files["kernel-binary/native-cpu"] = digest(spec.origin)
    return {
        "validation": git_identity(root),
        "kernel": git_identity(kernel.parent),
        "sha256": files,
        "reviewed_pdf_sha256": PAPER_SHA256,
    }


def write_report(output, report):
    temporary = output / "report.partial.json"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--dtype", choices=("float64", "float32", "longdouble"), default="float64")
    parser.add_argument("--dimensions", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--cutoff", type=int, default=128)
    parser.add_argument("--seed", type=int, default=150501670)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paper", type=Path)
    args = parser.parse_args(argv)
    if args.samples < 1 or args.seed < 0 or not 4 <= args.cutoff <= 4096:
        parser.error("samples must be positive, seed nonnegative, and cutoff in [4,4096]")
    if len(set(args.dimensions)) != len(args.dimensions) or any(
        d < 2 or d > 128 or d & (d - 1) for d in args.dimensions
    ):
        parser.error("dimensions must be unique powers of two in [2,128]")
    if (args.backend == "gpu" and args.dtype == "longdouble") or (
        args.backend == "cpu" and args.dtype == "float32"
    ):
        parser.error("CPU supports float64/longdouble; GPU supports float32/float64")
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("output exists; choose a fresh directory")
    info = np.finfo(args.dtype)
    expected = 4 * len(args.dimensions) + 2
    report = {
        "schema_version": 1,
        "protocol": "radius-subnorm-v1",
        "paper": PAPER,
        "state": "running",
        "parameters": {
            "backend": args.backend,
            "dtype": args.dtype,
            "dimensions": args.dimensions,
            "samples": args.samples,
            "cutoff": args.cutoff,
            "seed": args.seed,
            "weights": WEIGHTS,
        },
        "precision": {
            "bits": info.bits,
            "mantissa_bits": info.nmant + 1,
            "epsilon": str(info.eps),
            "host_transcendentals": "Python math float64 for angle branches; NumPy selected dtype for roots and subnorms",
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cayleykernel": ck.__version__,
            "cpu_backend": ck.cpu_backend(),
        },
        "arithmetic": {
            "products": "CK.cpu_multiply in CPU float64; trusted CK.twist bilinear extension in CPU longdouble; CK.multiply in GPU",
            "parenthesization": "main cases: binary squares (p*p), low-to-high left-fold set bits; conditioning: p1=a, p(j+1)=(p(j)*a); roots: (b*b)",
            "host_work_in_gpu_mode": "input generation, selected-precision root formulas, subnorms, logs, branch selection, rational phi, classification, and float64 eigensolver/SVD; every algebra product runs on GPU",
            "normalization": "inputs normalized once where specified; no intermediate power rescaling",
            "discrepancies": "passing regressions reproduce stated defects, not agreement with the printed claim",
        },
        "provenance": {},
        "expected_cases": expected,
        "cases": [],
        "failures": [],
    }
    start = time.perf_counter()
    write_report(args.output, report)
    engine = None
    try:
        report["provenance"] = provenance()
        if args.paper:
            supplied = digest(args.paper)
            report["provenance"]["supplied_pdf_sha256"] = supplied
            if supplied != PAPER_SHA256:
                raise ValueError("paper identity mismatch")
        engine = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
            cp = engine.cp
            name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
            report["gpu"] = {
                "model": name.decode() if isinstance(name, bytes) else name,
                "cupy": cp.__version__,
                "runtime": cp.cuda.runtime.runtimeGetVersion(),
                "driver": cp.cuda.runtime.driverGetVersion(),
                "kernel_abi": ck.abi_version(),
            }
        jobs = [
            ("exact_classification", lambda: exact_classification()),
            ("angle_discrepancies", lambda: angle_discrepancies(engine, args.cutoff)),
        ]
        for d in args.dimensions:
            jobs.extend(
                [
                    (
                        f"gelfand_d{d}",
                        lambda d=d: gelfand(engine, d, args.seed, args.samples, args.cutoff),
                    ),
                    (
                        f"weighted_d{d}",
                        lambda d=d: weighted(engine, d, args.seed, args.samples, args.cutoff),
                    ),
                    (f"roots_d{d}", lambda d=d: roots(engine, d, args.seed, args.samples)),
                    (
                        f"conditioning_d{d}",
                        lambda d=d: conditioning(engine, d, args.seed, args.samples, args.cutoff),
                    ),
                ]
            )
        for name, job in jobs:
            try:
                result = job()
                result["id"] = name
                report["cases"].append(result)
                if not result["passed"]:
                    report["failures"].append(
                        {"case": name, "kind": "regression_or_numerical_budget"}
                    )
                print(f"{name}: {'passed' if result['passed'] else 'failed'}", flush=True)
            except Exception as exc:
                # Never serialize exception messages or tracebacks containing local metadata.
                report["failures"].append(
                    {"case": name, "kind": "execution", "error_type": type(exc).__name__}
                )
                print(f"{name}: {type(exc).__name__}", flush=True)
            report["product_calls"] = engine.calls
            write_report(args.output, report)
    except BaseException as exc:
        report["failures"].append(
            {"case": "setup_or_interruption", "kind": "execution", "error_type": type(exc).__name__}
        )
    finally:
        report["product_calls"] = engine.calls if engine else 0
        complete = len(report["cases"]) == expected
        report["state"] = (
            "passed"
            if complete and report["product_calls"] > 0 and not report["failures"]
            else "failed"
        )
        report["elapsed_seconds"] = time.perf_counter() - start
        write_report(args.output, report)
    print(f"{report['state']}: {args.output / 'report.json'}", flush=True)
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
