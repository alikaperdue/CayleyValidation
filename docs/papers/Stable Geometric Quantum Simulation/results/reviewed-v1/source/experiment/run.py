# SPDX-License-Identifier: Apache-2.0
"""Run paper claim probes and checkpoint a private, path-free scientific report."""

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

from .experiments import CASES, DISPATCH, Engine, PrerequisiteError

PAPER_ID = "Stable Geometric Quantum Simulation"
PAPER_SHA256 = "e35e7068152ec6df8b95e15ad59547122765594671193f2329ccd687528ad6b2"
ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "validation-output"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity(root):
    if not (root / ".git").exists():
        return {"head": None, "dirty": None}

    def git(*args):
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"head": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def provenance(backend):
    kernel = Path(ck.__file__).resolve().parent
    files = {}
    for label, directory in (("experiment", Path(__file__).parent), ("kernel", kernel)):
        for p in sorted(directory.glob("*.py")):
            files[label + "/" + p.name] = digest(p)
    for name in ("tests/__init__.py", "tests/support/gpu_support.py", "pyproject.toml"):
        files["validation/" + name] = digest(ROOT / name)
    for directory, suffixes in (("cuda", {".cu", ".h", ".cuh"}), ("rust/src", {".rs"})):
        for p in sorted((kernel.parent / directory).rglob("*")):
            if p.is_file() and p.suffix in suffixes:
                files["kernel-source/" + p.relative_to(kernel.parent).as_posix()] = digest(p)
    for name in ("Makefile", "pyproject.toml", "setup.py", "rust/Cargo.toml", "rust/Cargo.lock"):
        if (kernel.parent / name).is_file():
            files["kernel-source/" + name] = digest(kernel.parent / name)
    if backend == "cpu" and ck.cpu_backend() == "rust":
        spec = importlib.util.find_spec("cayley_kernel_rust")
        if spec and spec.origin:
            files["kernel/native_cpu_binary"] = digest(Path(spec.origin))
    if backend == "gpu" and ck.library_path():
        files["kernel/compiled_gpu_binary"] = digest(Path(ck.library_path()))
    return {
        "validation": git_identity(ROOT),
        "kernel": git_identity(kernel.parent),
        "source_sha256": files,
        "reviewed_pdf_sha256": PAPER_SHA256,
    }


def write_report(output, report):
    # Only checkpoints belonging to this fresh run are replaced.
    temporary = output / "report.partial.json"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def expected_rows(case, args):
    return {
        "dense": len(args.levels) * 2 * args.samples,
        "orbits": len(args.levels) * 2 * args.samples,
        "operators": len(args.operator_levels) * args.samples,
        "confinement": len(args.witness_levels)
        + sum(n >= 4 for n in args.levels) * args.samples * len(args.deltas),
        "noise": len(args.levels) * 2,
    }[case]


def operation_budget(args):
    # Scalar pair contributions in the direct dense products, excluding sparse
    # probes and host SVD. Used for an explicit cost gate, not a timing model.
    factor = 0
    factor += 10 * args.samples if "dense" in args.cases else 0
    factor += 2 * args.steps * args.samples if "orbits" in args.cases else 0
    factor += 4 * args.noise_samples if "noise" in args.cases else 0
    total = factor * sum(4**n for n in args.levels)
    if "confinement" in args.cases:
        total += args.samples * len(args.deltas) * sum(4**n for n in args.levels if n >= 4)
    if "operators" in args.cases:
        total += args.samples * sum(8**n for n in args.operator_levels)
    return total


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--seed", type=int, default=20260531)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--levels", nargs="+", type=int, default=[2, 3, 4, 5, 6, 7, 8])
    p.add_argument("--operator-levels", nargs="+", type=int, default=[4, 5])
    p.add_argument("--witness-levels", nargs="+", type=int, default=[4, 8, 12, 16, 17, 18, 20])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--deltas", nargs="+", type=float, default=[0.1, 0.001, 0.000001])
    p.add_argument("--noise-samples", type=int, default=64)
    p.add_argument("--noise-sigma", type=float, default=0.5)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument(
        "--allow-expensive", action="store_true", help="Permit a dense pair budget above 2 billion"
    )
    p.add_argument("--paper", type=Path, help="Optional local PDF; path never enters the report")
    p.add_argument(
        "--output", type=Path, required=True, help="New directory under validation-output/"
    )
    return p


def validate(p, args):
    import math

    if args.backend == "cpu" and args.dtype != "float64":
        p.error("CPU arithmetic is float64; float32 requires GPU mode")
    if args.seed < 0 or args.samples < 2 or args.noise_samples < 2:
        p.error("seed >= 0 and sample counts >= 2 required")
    if args.steps < 4 or args.steps > 64 or args.steps % 4:
        p.error("steps must be a multiple of 4 from 4 through 64")
    for key, low, high in (("levels", 2, 18), ("operator_levels", 4, 6), ("witness_levels", 4, 20)):
        values = getattr(args, key)
        if len(set(values)) != len(values) or any(n < low or n > high for n in values):
            p.error(f"{key}: unique integers from {low} through {high} required")
    if args.backend == "cpu" and max(args.levels) > 9:
        p.error("CPU dense cutoff is level 9; high-level sparse witnesses remain available")
    if len(set(args.cases)) != len(args.cases):
        p.error("cases must be unique")
    if len(set(args.deltas)) != len(args.deltas) or any(
        not math.isfinite(x) or not 0 < x < 1 for x in args.deltas
    ):
        p.error("deltas must be unique finite numbers strictly between 0 and 1")
    if not math.isfinite(args.noise_sigma) or args.noise_sigma <= 0:
        p.error("noise sigma must be finite and positive")
    if operation_budget(args) > 2_000_000_000 and not args.allow_expensive:
        p.error(
            "dense pair budget exceeds 2 billion; reduce sizes or explicitly use --allow-expensive"
        )


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    validate(p, args)
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()) or output == OUTPUT_ROOT.resolve():
        p.error("output must be a child of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error("output already exists; choose a fresh run directory")
    params = {key: value for key, value in vars(args).items() if key not in ("paper", "output")}
    report = {
        "schema_version": 1,
        "paper": PAPER_ID,
        "reviewed_version": "2026-05-31; 3 pages; no author or revision identifier printed",
        "state": "running",
        "parameters": params,
        "dense_pair_budget": operation_budget(args),
        "rng": "NumPy PCG64; SeedSequence([seed, canonical_case_index, level, trial, ensemble_index])",
        "arithmetic": {
            "products": "CK cpu_multiply float64 and exact sparse integer accumulation via CK twist"
            if args.backend == "cpu"
            else "CK compiled multiply and guarded compiled sparse_multiply; no CPU product fallback",
            "host": "PCG64 generation, normalization, dtype conversion, sparse packing/extraction, reductions and float64 NumPy SVD/eigenvalues/matrix powers; GPU transfers per product",
            "parenthesization": "associator=(a*b)*c-a*(b*c); orbit x[k+1]=a*x[k]; operator column j=a*e_j; noisy state=(a*s)+sigma*(a*eta)",
            "tolerance": "64*eps(product dtype)*dimension*max(1,scale); witness integer cancellation tolerance=0",
            "meaning": "measured means execution succeeded; passed means controls/regressions succeeded, not agreement with all printed claims; no asymptotic acceptance band",
            "precision": "host reductions float64; CK CPU float64; GPU inputs and each product rounded to selected dtype",
        },
        "versions": {
            "python": platform.python_version(),
            "CayleyKernel": ck.__version__,
            "cpu_backend": ck.cpu_backend(),
            "numpy": importlib.metadata.version("numpy"),
        },
        "provenance": {},
        "cases": [],
        "failures": [],
    }
    e = None
    start = time.perf_counter()
    write_report(output, report)
    try:
        report["provenance"] = provenance(args.backend)
        if args.paper:
            report["provenance"]["supplied_pdf_sha256"] = digest(args.paper)
            if report["provenance"]["supplied_pdf_sha256"] != PAPER_SHA256:
                report["failures"].append({"case": "setup", "code": "reviewed_pdf_mismatch"})
                raise ValueError("PDF identity mismatch")
        e = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
            prop = e.cp.cuda.runtime.getDeviceProperties(e.cp.cuda.Device().id)
            model = prop["name"]
            report["gpu"] = {
                "model": model.decode() if isinstance(model, bytes) else model,
                "cupy": e.cp.__version__,
                "runtime": e.cp.cuda.runtime.runtimeGetVersion(),
                "driver": e.cp.cuda.runtime.driverGetVersion(),
                "kernel_abi": ck.abi_version(),
            }
        write_report(output, report)
        for case in args.cases:
            block = {
                "id": case,
                "state": "running",
                "expected_rows": expected_rows(case, args),
                "rows": [],
            }
            report["cases"].append(block)
            try:
                for row in DISPATCH[case](e, args):
                    json.dumps(
                        row, allow_nan=False
                    )  # Reject nonfinite measurements before checkpointing.
                    block["rows"].append(row)
                    for label, passed in row.get("checks", {}).items():
                        if not passed:
                            report["failures"].append(
                                {
                                    "case": case,
                                    "row": len(block["rows"]) - 1,
                                    "code": "control_or_regression_failed",
                                    "check": label,
                                }
                            )
                    write_report(output, report)
                block["state"] = (
                    "measured" if len(block["rows"]) == block["expected_rows"] else "incomplete"
                )
                if block["state"] == "incomplete":
                    report["failures"].append({"case": case, "code": "row_count_mismatch"})
            except Exception as exc:
                block["state"] = "failed"
                report["failures"].append(
                    {
                        "case": case,
                        "code": exc.report_code
                        if isinstance(exc, PrerequisiteError)
                        else "case_exception",
                        "type": type(exc).__name__,
                    }
                )
            print(f"{case}: {block['state']}", flush=True)
            write_report(output, report)
    except BaseException as exc:
        # No exception messages, paths, environment dumps, usernames or tracebacks.
        report["failures"].append(
            {
                "case": "setup_or_interruption",
                "code": exc.report_code if isinstance(exc, PrerequisiteError) else "run_incomplete",
                "type": type(exc).__name__,
            }
        )
    finally:
        report["product_counts"] = {
            "dense_calls": e.dense_calls if e else 0,
            "sparse_calls": e.sparse_calls if e else 0,
            "vectors": e.product_vectors if e else 0,
            "compiled_gpu_calls": e.dense_calls + e.sparse_calls
            if e and args.backend == "gpu"
            else 0,
        }
        if args.backend == "gpu" and report["product_counts"]["compiled_gpu_calls"] == 0:
            report["failures"].append({"case": "gpu", "code": "no_compiled_gpu_calls"})
        complete = len(report["cases"]) == len(args.cases) and all(
            b["state"] == "measured" for b in report["cases"]
        )
        report["state"] = "passed" if complete and not report["failures"] else "failed"
        report["elapsed_seconds"] = time.perf_counter() - start
        write_report(output, report)
    print(f"{report['state']}: report.json and SHA256SUMS saved in requested directory", flush=True)
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
