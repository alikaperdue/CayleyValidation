# SPDX-License-Identifier: Apache-2.0
"""Fresh, sanitized reports for the HAL hybrid geometric-algebra companion."""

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

from .experiments import CASES, Engine, input_digest, run_case

PAPER_ID = "hal-01552462v1"
PAPER_SHA256 = "ac65ed1e6060947aefbddbccf9783a3628857773a3474799687718d5aa8a0d65"
ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "validation-output"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity(root):
    def git(*args):
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None

    if not (root / ".git").exists():
        return {"head": None, "dirty": None}
    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def provenance():
    kernel = Path(ck.__file__).resolve().parent
    files = {}
    for label, directory in (("validation", Path(__file__).parent), ("kernel", kernel)):
        for p in sorted(directory.glob("*.py")):
            files[label + "/" + p.name] = digest(p)
    for name in (
        "tests/__init__.py",
        "tests/conftest.py",
        "tests/support/gpu_support.py",
        "pyproject.toml",
    ):
        files["validation/" + name] = digest(ROOT / name)
    for p in sorted((ROOT / "docs/papers/hal_01552462v1").glob("*.md")):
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
    temp = output / "report.partial.json"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--seed", type=int, default=1552462)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--dense-dimensions", type=int, nargs="+", default=[2, 4, 6, 8])
    p.add_argument("--sparse-dimensions", type=int, nargs="+", default=[12, 16, 20])
    p.add_argument("--support", type=int, default=48)
    p.add_argument("--cutoffs", type=int, nargs="+", default=[0, 2, 4])
    p.add_argument("--grade-limit", type=int, default=4)
    p.add_argument("--resource-dimension", type=int, default=20)
    p.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--paper", type=Path, help="Optional local PDF; path is never recorded")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.backend == "cpu" and args.dtype != "float64":
        p.error("CK CPU multiplication uses float64; float32 is a GPU option")
    if args.seed < 0 or not 1 <= args.samples <= 100 or not 1 <= args.support <= 512:
        p.error("seed >= 0, samples 1..100, support 1..512 required")
    for name, low, high in (
        ("dense_dimensions", 1, 10),
        ("sparse_dimensions", 1, 24),
        ("cutoffs", 0, 6),
    ):
        values = getattr(args, name)
        if len(set(values)) != len(values) or any(x < low or x > high for x in values):
            p.error(f"{name} must be unique integers in {low}..{high}")
    if set(args.dense_dimensions) & set(args.sparse_dimensions):
        p.error("dense and sparse dimensions must be disjoint")
    if not 1 <= args.grade_limit <= 10 or not 2 <= args.resource_dimension <= 24:
        p.error("grade-limit 1..10 and resource-dimension 2..24 required")
    if len(set(args.cases)) != len(args.cases) or (
        args.backend == "gpu" and "outer" not in args.cases
    ):
        p.error("cases must be unique; GPU mode must include outer")
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()) or output == OUTPUT_ROOT.resolve():
        p.error("output must be a fresh child of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error("output already exists; earlier reports will not be overwritten")
    parameters = {k: v for k, v in vars(args).items() if k not in ("output", "paper")}
    report = {
        "schema_version": 1,
        "paper": PAPER_ID,
        "state": "running",
        "parameters": parameters,
        "cases": [],
        "failures": [],
        "provenance": {},
        "versions": {
            "python": platform.python_version(),
            "CayleyKernel": ck.__version__,
            "numpy": importlib.metadata.version("numpy"),
            "cpu_backend": ck.cpu_backend(),
        },
        "arithmetic": {
            "coefficient_embedding": "real a -> (a,0) in CK dimension 2",
            "products": "CK cpu_multiply"
            if args.backend == "cpu"
            else "compiled CK multiply; required CUDA device; no CPU fallback",
            "host": "All masks, recursion, table construction, input generation, sign parity, reductions, exact oracles, grade and resource audits",
            "parenthesization": "each term is sign*(a_i*b_j); sum in reported pair order; no triple product",
            "rng": "NumPy PCG64, SeedSequence([seed,0]); same inputs across backends",
            "precision": "CK products use selected precision; host reduction float64; oracle uses exact Fraction on stored inputs, then rounds noninteger outputs to float64",
            "scope": "Independent algorithm reconstruction; not the Gaalop plug-in or a CK test",
        },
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
            name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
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
                result = run_case(case, engine, args)
                # The input hash excludes timings, outputs and backend-dependent residuals.
                if case == "outer":
                    inputs = [
                        {k: t[k] for k in ("dimension", "kind", "sample", "a", "b")}
                        for t in result["trials"]
                    ]
                    result["input_sha256"] = input_digest(inputs)
                report["cases"].append(result)
                if not result["passed"]:
                    report["failures"].append({"case": case, "code": "expectation_failed"})
                print(f"{case}: measured", flush=True)
            except Exception as exc:
                report["failures"].append(
                    {"case": case, "code": "case_exception", "type": type(exc).__name__}
                )
            write_report(output, report)
    except BaseException as exc:
        report["failures"].append(
            {"case": "setup_or_interruption", "code": "run_incomplete", "type": type(exc).__name__}
        )
    finally:
        report["coefficient_products"] = engine.products if engine else 0
        report["compiled_gpu_calls"] = engine.calls if engine else 0
        if args.backend == "gpu" and report["compiled_gpu_calls"] == 0:
            report["failures"].append({"case": "gpu", "code": "no_compiled_gpu_calls"})
        report["elapsed_seconds"] = time.perf_counter() - start
        report["state"] = (
            "passed"
            if len(report["cases"]) == len(args.cases) and not report["failures"]
            else "failed"
        )
        write_report(output, report)
    print(f"{report['state']}: see report.json in requested output directory", flush=True)
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
