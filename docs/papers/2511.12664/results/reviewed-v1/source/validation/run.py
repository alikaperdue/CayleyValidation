# SPDX-License-Identifier: Apache-2.0
"""Save a fresh, checkpointed QHDC scientific report, including failures."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import subprocess
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from .experiments import CASES, FUNCTIONS, Engine

ROOT = Path(__file__).resolve().parents[3]
PAPER_SHA256 = "061790fe29f739209fc2cc18a3ee9c3cb4ce4bd7fb1dfa8ddbe7f11d673d8f4b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(root):
    if not (root / ".git").exists():
        return {"head": None, "dirty": None}

    def command(*args):
        p = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None

    return {"head": command("rev-parse", "HEAD"), "dirty": bool(command("status", "--porcelain"))}


def provenance(output, backend):
    kernel = Path(ck.__file__).resolve().parent
    hashes = {}
    sources = []
    for label, directory in (
        ("validation", Path(__file__).parent),
        ("kernel/CayleyKernel", kernel),
    ):
        sources.extend((label + "/" + p.name, p) for p in sorted(directory.glob("*.py")))
    for name in ("tests/__init__.py", "tests/support/gpu_support.py", "pyproject.toml"):
        sources.append(("validation/" + name, ROOT / name))
    for directory, suffixes in (
        ("cuda", {".cu", ".cuh", ".h"}),
        ("rust", {".rs", ".toml", ".lock"}),
    ):
        sources.extend(
            ("kernel/" + p.relative_to(kernel.parent).as_posix(), p)
            for p in sorted((kernel.parent / directory).rglob("*"))
            if p.is_file() and p.suffix in suffixes and "target" not in p.parts
        )
    for name in ("Makefile", "pyproject.toml", "setup.py"):
        p = kernel.parent / name
        if p.is_file():
            sources.append(("kernel/" + name, p))
    for label, p in sources:
        dest = output / "source" / label
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
        hashes[label] = sha(dest)
    binaries = {}
    if backend == "gpu" and ck.library_path():
        binaries["compiled_gpu_library"] = sha(Path(ck.library_path()))
    if ck.cpu_backend() == "rust":
        spec = importlib.util.find_spec("cayley_kernel_rust")
        if spec and spec.origin:
            binaries["cpu_native_module"] = sha(Path(spec.origin))
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for package in ("cayley-kernel", "cupy-cuda12x", "cupy-cuda13x", "cupy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "validation": git(ROOT),
        "kernel": git(kernel.parent),
        "source_sha256": hashes,
        "binary_sha256": binaries,
        "versions": versions,
        "cpu_backend": ck.cpu_backend(),
    }


def save(output, report):
    p = output / "report.partial.json"
    p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    p.replace(output / "report.json")
    files = sorted(p for p in output.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (output / "SHA256SUMS").write_text(
        "".join(sha(p) + "  " + p.relative_to(output).as_posix() + "\n" for p in files)
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--seed", type=int, default=251112664)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--shots", type=int, default=10000)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.backend == "cpu" and args.dtype != "float64":
        parser.error("CPU mode uses float64")
    if args.trials < 4 or args.rounds < 6 or args.shots < 1 or args.seed < 0:
        parser.error("trials>=4, rounds>=6, shots>=1, seed>=0 required")
    if any(d < 16 or d > 4096 or d & (d - 1) for d in args.dimensions):
        parser.error("dimensions must be powers of two in [16,4096]")
    if len(set(args.dimensions)) != len(args.dimensions) or len(set(args.cases)) != len(args.cases):
        parser.error("duplicate dimensions/cases are not allowed")
    output = args.output.resolve()
    if (
        not output.is_relative_to((ROOT / "validation-output").resolve())
        or output == (ROOT / "validation-output").resolve()
    ):
        parser.error("output must be a fresh child directory of validation-output/")
    output.mkdir(parents=True, exist_ok=False)
    parameters = {k: v for k, v in vars(args).items() if k not in ("output", "paper")}
    report = {
        "schema": "qhdc-1",
        "paper_id": "2511.12664",
        "reviewed_pdf_sha256": PAPER_SHA256,
        "parameters": parameters,
        "status": "initializing",
        "records": [],
        "failures": [],
        "arithmetic": {
            "ck_algebra_dimension": 2,
            "ck_role": "complex pointwise multiplication",
            "host": [
                "RNG",
                "transcendentals",
                "FFT",
                "Walsh",
                "LCU ancilla mixing",
                "reflections",
                "normalization",
                "reductions",
                "sampling",
                "metrics",
            ],
        },
    }
    save(output, report)
    try:
        report["provenance"] = provenance(output, args.backend)
        if args.paper:
            report["supplied_pdf_sha256"] = sha(args.paper)
            if report["supplied_pdf_sha256"] != PAPER_SHA256:
                raise ValueError("PDF identity mismatch")
        engine = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
            report["gpu_runtime"] = {
                "cuda_runtime_version": ck.cp.cuda.runtime.runtimeGetVersion(),
                "cuda_driver_version": ck.cp.cuda.runtime.driverGetVersion(),
            }
        report["status"] = "running"
        save(output, report)
        for case in args.cases:
            dimensions = (
                [16]
                if case == "printed_table"
                else [d for d in args.dimensions if case != "lcu" or d <= 32]
            )
            if not dimensions:
                raise ValueError("LCU needs at least one dimension <=32")
            for d in dimensions:
                trials = 1 if case == "printed_table" else args.trials
                for trial in range(trials):
                    # Inputs are independent of case selection, order, precision and device.
                    rng = np.random.default_rng(
                        np.random.SeedSequence([args.seed, CASES.index(case), d, trial])
                    )
                    record = {"case": case, "dimension": d, "trial": trial}
                    try:
                        record.update(FUNCTIONS[case](engine, rng, d, trial, args))
                        record["passed"] = bool(record.get("checks")) and all(
                            record["checks"].values()
                        )
                        if not record["passed"]:
                            report["failures"].append(
                                {
                                    "case": case,
                                    "dimension": d,
                                    "trial": trial,
                                    "failed_checks": [
                                        k for k, v in record.get("checks", {}).items() if not v
                                    ],
                                }
                            )
                    except Exception as exc:
                        record.update(passed=False, error_type=type(exc).__name__)
                        report["failures"].append(
                            {
                                "case": case,
                                "dimension": d,
                                "trial": trial,
                                "error_type": type(exc).__name__,
                            }
                        )
                    report["records"].append(record)
                    report["ck_usage"] = {
                        "calls": engine.calls,
                        "scalar_complex_products": engine.products,
                    }
                    save(output, report)
        report["status"] = "failed" if report["failures"] else "complete"
    except Exception as exc:
        # Exception strings and tracebacks can contain local paths or environment data.
        report["failures"].append({"stage": report["status"], "error_type": type(exc).__name__})
        report["status"] = "failed"
    save(output, report)
    print(
        f"{report['status']}: {len(report['records'])} records; {len(report['failures'])} failures"
    )
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
