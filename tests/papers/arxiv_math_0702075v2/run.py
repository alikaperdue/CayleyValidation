# SPDX-License-Identifier: Apache-2.0
"""Run a fresh, resumeless campaign and checkpoint every measured row."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path

import CayleyKernel as ck

from .experiments import CASES, Engine, run_case

PAPER_ID = "math-0702075v2"
PAPER_SHA256 = "8a13b3b2ae6a2c0cf1b6f086400d0b50eeebcdde9be861e68012224a51c95f8c"
ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity(root):
    if not (root / ".git").exists():
        return {"head": None, "dirty": None}

    def git(*args):
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None

    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def provenance():
    kernel = Path(ck.__file__).resolve().parent
    sources = {}
    for label, directory in (("validation", Path(__file__).parent), ("kernel", kernel)):
        for file in sorted(directory.glob("*.py")):
            sources[label + "/" + file.name] = digest(file)
    for name in (
        "tests/__init__.py",
        "tests/papers/__init__.py",
        "tests/support/__init__.py",
        "tests/support/gpu_support.py",
        "pyproject.toml",
    ):
        sources["validation/" + name] = digest(ROOT / name)
    for file in sorted((ROOT / "docs/papers" / PAPER_ID).glob("*.md")):
        sources["documentation/" + file.name] = digest(file)
    for directory, extensions in (
        ("cuda", {".cu", ".cuh", ".h"}),
        ("rust", {".rs", ".toml", ".lock"}),
    ):
        for file in sorted((kernel.parent / directory).rglob("*")):
            if file.is_file() and file.suffix in extensions and "target" not in file.parts:
                sources["kernel-source/" + file.relative_to(kernel.parent).as_posix()] = digest(
                    file
                )
    for name in ("Makefile", "setup.py", "pyproject.toml"):
        file = kernel.parent / name
        if file.is_file():
            sources["kernel-source/" + name] = digest(file)
    if ck.cpu_backend() == "rust":
        spec = importlib.util.find_spec("cayley_kernel_rust")
        if spec and spec.origin:
            sources["kernel/native_cpu_binary"] = digest(Path(spec.origin))
    if ck.library_path():
        sources["kernel/compiled_gpu_binary"] = digest(Path(ck.library_path()))
    return {
        "validation": git_identity(ROOT),
        "kernel": git_identity(kernel.parent),
        "source_sha256": sources,
        "reviewed_pdf_sha256": PAPER_SHA256,
    }


def checkpoint(output, report):
    temp = output / "report.partial.json"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5, 6])
    parser.add_argument("--seed", type=int, default=702075)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--powers", type=int, nargs="+", default=[4, 12, 20, 30, 40])
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument(
        "--paper", type=Path, help="Optional local PDF identity check; no path is saved"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Fresh child of validation-output/"
    )
    args = parser.parse_args(argv)
    if args.backend == "cpu" and args.dtype != "float64":
        parser.error("CPU products are float64")
    if args.seed < 0 or args.samples < 1:
        parser.error("seed >= 0 and samples >= 1 required")
    for values, low, high, label in (
        (args.levels, 3, 7, "levels"),
        (args.powers, 1, 100, "powers"),
    ):
        if len(set(values)) != len(values) or any(x < low or x > high for x in values):
            parser.error(f"{label} must be unique integers in [{low},{high}]")
    if len(set(args.cases)) != len(args.cases):
        parser.error("cases must be unique")
    output = args.output.resolve()
    base = (ROOT / "validation-output").resolve()
    if output == base or not output.is_relative_to(base):
        parser.error("output must be a fresh child of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("output exists; refusing to overwrite")
    parameters = {
        k: getattr(args, k)
        for k in ("backend", "dtype", "levels", "seed", "samples", "powers", "cases")
    }
    report = {
        "schema_version": 1,
        "paper_id": PAPER_ID,
        "state": "running",
        "parameters": parameters,
        "rng": "NumPy PCG64; SeedSequence([seed, canonical_case_index, source_level])",
        "versions": {
            "python": platform.python_version(),
            "CayleyKernel": ck.__version__,
            "cpu_backend": ck.cpu_backend(),
            **{name: importlib.metadata.version(name) for name in ("numpy", "sympy")},
        },
        "arithmetic": {
            "products": "CK.cpu_multiply float64"
            if args.backend == "cpu"
            else "compiled CK.multiply on GPU; no CPU fallback",
            "host": "inputs, coordinate sums, projections, operator transposition, NumPy float64 SVD, SymPy rational kernels, rank, reductions and JSON",
            "coordinates": "e0=1; i_n=e_(2^(n-1)); B(a,b)=(a+b, i_n*(-a+b))=sqrt(2)*paper braces",
            "parentheses": "left action a*x; formula term3=(tilde(pc((a*y)-(x*b))))*J; no reassociation",
            "tolerance": "32*eps(product dtype)*operator dimension*max(1,largest singular value); also record factors .1,1,10",
            "exact": "Only bounded integral measured matrices, without rounding; SymPy rational nullspace. Sensitivity spectra are numerical.",
            "sensitivity": "Algebraic prediction is separate from SVD rank. Near-zero singular values can be unresolved.",
        },
        "provenance": {},
        "jobs_requested": [[case, n] for case in args.cases for n in args.levels],
        "jobs_completed": [],
        "expected_row_counts": {
            case: sum(
                (args.samples + 2)
                if case == "formula"
                else (5 + int(n >= 4))
                if case == "d_locus"
                else (len(args.powers) + 1)
                if case == "sensitivity"
                else 3
                if case == "large"
                else 2
                if case == "discrepancies"
                else 1
                for n in args.levels
            )
            for case in args.cases
        },
        "rows": [],
        "failures": [],
    }
    started = time.perf_counter()
    engine = None
    checkpoint(output, report)
    try:
        report["provenance"] = provenance()
        if args.paper:
            report["provenance"]["supplied_pdf_sha256"] = digest(args.paper)
            if digest(args.paper) != PAPER_SHA256:
                raise ValueError("PDF mismatch")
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
        checkpoint(output, report)
        for case, n in report["jobs_requested"]:
            try:
                for row in run_case(case, engine, n, args.seed, args.samples, args.powers):
                    report["rows"].append(row)
                    for name, passed in row["checks"].items():
                        if not passed:
                            report["failures"].append(
                                {
                                    "case": case,
                                    "level": n,
                                    "label": row["label"],
                                    "check": name,
                                    "code": "check_failed",
                                }
                            )
                    checkpoint(output, report)
                report["jobs_completed"].append([case, n])
                print(f"{case} A{n}: measured", flush=True)
            except Exception as exc:
                report["failures"].append(
                    {"case": case, "level": n, "code": "case_exception", "type": type(exc).__name__}
                )
                print(f"{case} A{n}: {type(exc).__name__}; report preserved", flush=True)
            checkpoint(output, report)
        for case, expected in report["expected_row_counts"].items():
            if sum(row["case"] == case for row in report["rows"]) != expected:
                report["failures"].append(
                    {"case": case, "code": "incomplete_rows", "expected": expected}
                )
        report["state"] = "failed" if report["failures"] else "complete"
    except KeyboardInterrupt:
        report["state"] = "interrupted"
        report["failures"].append({"code": "interrupted"})
    except Exception as exc:
        report["state"] = "failed"
        report["failures"].append({"code": "setup_exception", "type": type(exc).__name__})
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        report["product_counts"] = (
            {"products": engine.products, "compiled_gpu_calls": engine.gpu_calls}
            if engine
            else {"products": 0, "compiled_gpu_calls": 0}
        )
        checkpoint(output, report)
    print(
        f"{report['state']}: {len(report['rows'])} rows, {len(report['failures'])} failures",
        flush=True,
    )
    return 0 if report["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
