# SPDX-License-Identifier: Apache-2.0
"""Save fresh CPU or strictly required compiled-GPU involution reports."""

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

from .experiments import CASES, Engine, run_case, scientific_digest

PAPER_ID = "2606.27798v3"
PAPER_SHA256 = "fc737919d2d8a792c56cabd9d466b87474d53b5656445f598e6a3633a15a228f"
ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "validation-output"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity(root):
    def git(*args):
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None

    # Do not mistake a containing environment's repository for an installed wheel.
    if not (root / ".git").exists():
        return {"head": None, "dirty": None}
    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def provenance():
    kernel = Path(ck.__file__).resolve().parent
    files = {}
    for label, directory in (("validation", Path(__file__).parent), ("kernel", kernel)):
        for p in sorted(directory.glob("*.py")):
            files[label + "/" + p.name] = digest(p)
    for name in ("tests/__init__.py", "tests/support/gpu_support.py", "pyproject.toml"):
        files["validation/" + name] = digest(ROOT / name)
    for p in sorted((ROOT / "docs/papers" / PAPER_ID).glob("*.md")):
        files["documentation/" + p.name] = digest(p)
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
            files["kernel-source/" + name] = digest(p)
    if ck.cpu_backend() == "rust":
        spec = importlib.util.find_spec("cayley_kernel_rust")
        if spec and spec.origin:
            files["kernel/cpu_native_binary"] = digest(Path(spec.origin))
    if ck.library_path():
        files["kernel/compiled_library"] = digest(Path(ck.library_path()))
    return {
        "validation": git_identity(ROOT),
        "kernel": git_identity(kernel.parent),
        "source_sha256": files,
        "reviewed_pdf_sha256": PAPER_SHA256,
    }


def write_report(output, report):
    # Checkpoint replacements are confined to the new, exclusively created directory.
    temp = output / "report.partial.json"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--seed", type=int, default=260627798)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--base-dimensions", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--paper", type=Path, help="Optional local PDF; its path is never recorded")
    p.add_argument(
        "--output", type=Path, required=True, help="Fresh directory under validation-output/"
    )
    args = p.parse_args(argv)
    if args.backend == "cpu" and args.dtype != "float64":
        p.error("CPU multiplication uses float64; float32 is a GPU option")
    if args.samples < 2 or args.seed < 0:
        p.error("samples >= 2 and seed >= 0 required")
    if len(set(args.cases)) != len(args.cases):
        p.error("cases must be unique")
    if len(set(args.base_dimensions)) != len(args.base_dimensions) or any(
        d not in (1, 2, 4, 8, 16, 32) for d in args.base_dimensions
    ):
        p.error("base dimensions must be unique choices from 1,2,4,8,16,32")
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()) or output == OUTPUT_ROOT.resolve():
        p.error("output must be a fresh child directory of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error("output already exists; earlier reports will not be overwritten")
    report = {
        "schema_version": 1,
        "paper": PAPER_ID,
        "state": "running",
        "parameters": {
            "backend": args.backend,
            "dtype": args.dtype,
            "seed": args.seed,
            "samples": args.samples,
            "base_dimensions": args.base_dimensions,
            "cases": args.cases,
            "rng": "NumPy PCG64; SeedSequence([seed, canonical_case_index])",
            "finite_rings": [
                "F2[epsilon]/epsilon^2",
                "F3[epsilon]/epsilon^2",
                "Z4[epsilon]/epsilon^2",
            ],
            "finite_matrix_fields": [2, 3],
            "real_mu": [-2, -1, 1, 2],
            "random_distribution": "NumPy normal(0,1); explicit arrays stored in rows",
        },
        "arithmetic": {
            "products": "CK cpu_multiply float64"
            if args.backend == "cpu"
            else "compiled CK multiply on GPU; no CPU product fallback",
            "host": "input generation, stars, sums, modular reduction, generalized pair assembly, NumPy float64 SVD, SymPy integer determinants and ranks; matrix-example and finite-dual products assembled from CK scalar products",
            "parenthesization": "pair (u,v)*(x,y)=(u*x+mu*(star(y)*v),v*star(x)+y*u); all equation (6) triples left-associated; inverse c*star(d_inverse) then *star(y)",
            "exact_scope": "modular cases use CK scalar integer products bounded strictly below 2^20, checked before reductions; exact ranks only on bounded integral measured matrices; no integer rounding",
            "numerical_scope": "real samples are finite precision; scale-dependent tolerances and full rank spectra saved; no grid discretization or tower-limit extrapolation",
        },
        "versions": {
            "python": platform.python_version(),
            "CayleyKernel": ck.__version__,
            "cpu_backend": ck.cpu_backend(),
            **{name: importlib.metadata.version(name) for name in ("numpy", "sympy")},
        },
        "provenance": {},
        "cases": [],
        "failures": [],
    }
    start = time.perf_counter()
    engine = None
    write_report(output, report)
    try:
        report["provenance"] = provenance()
        if args.paper:
            actual = digest(args.paper)
            report["provenance"]["supplied_pdf_sha256"] = actual
            if actual != PAPER_SHA256:
                report["failures"].append({"case": "paper", "code": "reviewed_pdf_mismatch"})
                raise ValueError("PDF identity mismatch")
        engine = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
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
        write_report(output, report)
        for case in args.cases:
            try:
                result = run_case(
                    case,
                    engine,
                    args.seed,
                    args.samples,
                    args.base_dimensions,
                )
                result["scientific_sha256"] = scientific_digest(result)
                report["cases"].append(result)
                for label, passed in result["checks"].items():
                    if not passed:
                        report["failures"].append(
                            {"case": case, "check": label, "code": "expectation_failed"}
                        )
                print(f"{case}: measured", flush=True)
            except Exception as exc:
                # No raw messages or tracebacks: they may contain local paths.
                report["failures"].append(
                    {"case": case, "code": "case_exception", "type": type(exc).__name__}
                )
                print(f"{case}: {type(exc).__name__}; see report", flush=True)
            write_report(output, report)
    except BaseException as exc:
        report["failures"].append(
            {"case": "setup_or_interruption", "code": "run_incomplete", "type": type(exc).__name__}
        )
    finally:
        report["product_vectors"] = engine.products if engine else 0
        report["compiled_gpu_calls"] = engine.calls if engine else 0
        report["bounded_integral_scalar_products"] = engine.integral_products if engine else 0
        complete = len(report["cases"]) == len(args.cases)
        if args.backend == "gpu" and report["compiled_gpu_calls"] == 0:
            report["failures"].append({"case": "gpu", "code": "no_compiled_gpu_calls"})
        report["state"] = "passed" if complete and not report["failures"] else "failed"
        report["elapsed_seconds"] = time.perf_counter() - start
        write_report(output, report)
    print(f"{report['state']}: {args.output / 'report.json'}", flush=True)
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
