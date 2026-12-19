# SPDX-License-Identifier: Apache-2.0
"""Run paper experiments in a fresh ignored directory; GPU mode never falls back."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import CayleyKernel as ck

from .experiments import CASES, Engine, run_case

PAPER_ID = "10.3390_math12070996"
PAPER_SHA256 = "89b8d1d0594436eaf8cc62710c3abb1e07bc0fc6854964ddc81e2f0cf4c25c53"
ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "validation-output"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity(root):
    if not (root / ".git").exists():
        return {"head": None, "dirty": None}

    def git(*args):
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None

    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def provenance(output):
    kernel = Path(ck.__file__).resolve().parent
    files = {}
    sources = [("validation/" + p.name, p) for p in sorted(Path(__file__).parent.glob("*.py"))]
    sources.extend(
        ("kernel/" + p.relative_to(kernel).as_posix(), p) for p in sorted(kernel.rglob("*.py"))
    )
    sources.extend(
        ("validation/" + name, ROOT / name)
        for name in (
            "tests/__init__.py",
            "tests/papers/__init__.py",
            "tests/support/__init__.py",
            "tests/support/gpu_support.py",
            "pyproject.toml",
        )
    )
    sources.extend(
        ("documentation/" + p.name, p)
        for p in sorted((ROOT / "docs/papers" / PAPER_ID).glob("*.md"))
    )
    for directory, suffixes in (
        ("cuda", {".cu", ".cuh", ".h"}),
        ("rust", {".rs", ".toml", ".lock"}),
    ):
        for p in sorted((kernel.parent / directory).rglob("*")):
            if p.is_file() and p.suffix in suffixes and "target" not in p.parts:
                sources.append(("kernel-source/" + p.relative_to(kernel.parent).as_posix(), p))
    for name in ("Makefile", "pyproject.toml", "setup.py"):
        if (kernel.parent / name).is_file():
            sources.append(("kernel-source/" + name, kernel.parent / name))
    for label, p in sources:
        files[label] = digest(p)
        target = output / "source" / label
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    # Hash binaries actually eligible for execution; do not publish binary paths.
    if ck.cpu_backend() == "rust":
        spec = importlib.util.find_spec("cayley_kernel_rust")
        if spec and spec.origin:
            files["binary/cpu_native"] = digest(Path(spec.origin))
    if ck.library_path():
        files["binary/compiled_gpu"] = digest(Path(ck.library_path()))
    return {
        "validation": git_identity(ROOT),
        "kernel": git_identity(kernel.parent),
        "source_sha256": files,
        "reviewed_pdf_sha256": PAPER_SHA256,
    }


def checkpoint(output, report):
    temp = output / "report.partial.json"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(output / "report.json")
    paths = [output / "report.json", *sorted((output / "source").rglob("*"))]
    (output / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(output).as_posix()}\n" for p in paths if p.is_file())
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--seed", type=int, default=12070996)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument(
        "--paper", type=Path, help="Optional reviewed PDF; only its checksum is recorded"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.backend == "cpu" and args.dtype != "float64":
        parser.error("CPU mode requires float64")
    if args.seed < 0 or args.samples < 1:
        parser.error("seed >= 0 and samples >= 1 required")
    if len(set(args.dimensions)) != len(args.dimensions) or any(
        d not in (1, 2, 4, 8, 16, 32, 64) for d in args.dimensions
    ):
        parser.error("dimensions must be unique choices from 1,2,4,8,16,32,64")
    if len(set(args.cutoffs)) != len(args.cutoffs) or any(n < 1 or n > 4096 for n in args.cutoffs):
        parser.error("cutoffs must be unique integers in 1..4096")
    if len(set(args.cases)) != len(args.cases):
        parser.error("cases must be unique")
    output = args.output.resolve()
    if output == OUTPUT_ROOT.resolve() or not output.is_relative_to(OUTPUT_ROOT.resolve()):
        parser.error("output must be a fresh child of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("output exists; earlier runs will not be overwritten")
    report = {
        "schema_version": 1,
        "paper_id": PAPER_ID,
        "state": "running",
        "parameters": {
            "backend": args.backend,
            "dtype": args.dtype,
            "seed": args.seed,
            "samples": args.samples,
            "dimensions": args.dimensions,
            "cutoffs": args.cutoffs,
            "cases": args.cases,
            "rng": "NumPy PCG64; SeedSequence([seed, canonical_case_index])",
            "distributions": "classical: integers [-2,2]; vectors: normal(0,1), scalars uniform[-2,2]; partitions: integers[-5,5]",
        },
        "arithmetic": {
            "products": "CK cpu_multiply float64"
            if args.backend == "cpu"
            else "compiled CK multiply on GPU; required device; no fallback",
            "host": "all sums, conjugations, norms, fractions, divisions, modular reduction, RNG, generalized-product assembly and report logic; GPU offloads CK base products only; complex closure witnesses and partitions entirely host-side; three-dimensional extension uses CK products",
            "tolerance": "0 for bounded integral/rational witnesses; otherwise 512*eps(dtype)*output_size*max(1,abs(lhs),abs(rhs))",
            "parentheses": "(term1+term2)+(term3+term4) in both components of eq13; see source general_product; no reassociation",
            "limits": "finite base dimensions and samples; constant singleton eq34 cutoffs count N terms per axis, no spatial discretization; finite piecewise-constant partitions are exact functions on C",
            "precision": "CK base products in requested dtype; GPU inputs quantized to dtype; all subsequent host operations use float64; exact Fraction closure witnesses host-only",
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
            "CayleyKernel": ck.__version__,
            "cpu_backend": ck.cpu_backend(),
        },
        "provenance": {},
        "cases": [],
        "failures": [],
    }
    start = time.perf_counter()
    checkpoint(output, report)
    engine = None
    code = 0
    stage = "provenance"
    try:
        report["provenance"] = provenance(output)
        if args.paper:
            stage = "pdf_identity"
            actual = digest(args.paper)
            report["provenance"]["supplied_pdf_sha256"] = actual
            if actual != PAPER_SHA256:
                raise ValueError("PDF identity mismatch")
        stage = "backend_initialization"
        if args.backend == "gpu":
            report["gpu_prerequisites"] = {
                "cupy_imported": ck.cp is not None,
                "compiled_library_loaded": ck.loaded(),
            }
        engine = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
            stage = "gpu_metadata"
            cp = engine.cp
            prop = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            name = prop["name"]
            report["gpu"] = {
                "model": name.decode() if isinstance(name, bytes) else name,
                "cupy": cp.__version__,
                "runtime": cp.cuda.runtime.runtimeGetVersion(),
                "driver": cp.cuda.runtime.driverGetVersion(),
                "kernel_abi": ck.abi_version(),
            }
        checkpoint(output, report)
        stage = "case_execution"
        for case in args.cases:
            try:
                result = run_case(
                    case, engine, args.seed, args.samples, args.dimensions, args.cutoffs
                )
                report["cases"].append(result)
                for index, r in enumerate(result["rows"]):
                    if not r["passed"]:
                        report["failures"].append(
                            {
                                "case": case,
                                "row_index": index,
                                "label": r["label"],
                                "code": "expectation_failed",
                            }
                        )
            except Exception as exc:
                report["failures"].append(
                    {"case": case, "code": "case_exception", "exception_type": type(exc).__name__}
                )
            checkpoint(output, report)
        report["state"] = "failed" if report["failures"] else "complete"
        code = int(bool(report["failures"]))
    except BaseException as exc:
        report["state"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["failures"].append(
            {
                "code": "initialization_or_run_exception",
                "stage": stage,
                "exception_type": type(exc).__name__,
            }
        )
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        report["ck_products"] = engine.products if engine else 0
        report["completed_cases"] = [r["case"] for r in report["cases"]]
        checkpoint(output, report)
    print(
        json.dumps(
            {
                "state": report["state"],
                "completed_cases": report["completed_cases"],
                "failures": report["failures"],
            }
        )
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
