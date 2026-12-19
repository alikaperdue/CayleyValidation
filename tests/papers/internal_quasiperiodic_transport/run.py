# SPDX-License-Identifier: Apache-2.0
"""Save a fresh, private, checkpointed research report; no silent GPU fallback."""

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from .experiments import CASES, DISPATCH, KINDS, Engine, MeasurementError, PrerequisiteError

PAPER_ID = "Paper - Quasiperiodic Transport Geometry"
PAPER_SHA256 = "02a45f662a03fe89e44816d57c5653d74148c43eb68d17a8402380b85b3d8f7e"
ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "validation-output"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity(root):
    if not (root / ".git").exists():
        return {"head": None, "dirty": None}

    def git(*args):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"head": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def provenance(backend):
    kernel = Path(ck.__file__).resolve().parent
    hashes = {}
    for label, directory in (("companion", Path(__file__).parent), ("kernel", kernel)):
        for path in sorted(directory.glob("*.py")):
            hashes[label + "/" + path.name] = digest(path)
    for name in ("tests/__init__.py", "tests/support/gpu_support.py", "pyproject.toml"):
        hashes["validation/" + name] = digest(ROOT / name)
    for path in sorted((ROOT / "docs/papers/internal_quasiperiodic_transport").glob("*.md")):
        hashes["guide/" + path.name] = digest(path)
    for directory, suffixes in (("cuda", {".cu", ".h", ".cuh"}), ("rust/src", {".rs"})):
        for path in sorted((kernel.parent / directory).rglob("*")):
            if path.is_file() and path.suffix in suffixes:
                hashes["kernel-source/" + path.relative_to(kernel.parent).as_posix()] = digest(path)
    for name in ("Makefile", "pyproject.toml", "setup.py", "rust/Cargo.toml", "rust/Cargo.lock"):
        if (kernel.parent / name).is_file():
            hashes["kernel-source/" + name] = digest(kernel.parent / name)
    if backend == "cpu" and ck.cpu_backend() == "rust":
        spec = importlib.util.find_spec("cayley_kernel_rust")
        if spec and spec.origin:
            hashes["kernel/native_cpu_binary"] = digest(Path(spec.origin))
    if backend == "gpu" and ck.library_path():
        hashes["kernel/compiled_gpu_binary"] = digest(Path(ck.library_path()))
    return {
        "validation": git_identity(ROOT),
        "kernel": git_identity(kernel.parent),
        "source_sha256": hashes,
        "reviewed_pdf_sha256": PAPER_SHA256,
    }


def numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("unsupported_report_type")


def write_report(output, report):
    temporary = output / "report.partial.json"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False, default=numpy_scalar) + "\n")
    temporary.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def expected_rows(case, args):
    return {
        "statistics": len(args.levels) * (2 * args.samples + 2) + 2,
        "trajectories": len(args.levels) * len(KINDS) * args.orbit_trials * len(args.sides),
        "operators": len(args.operator_levels) * len(KINDS) * args.orbit_trials * len(args.sides),
        "zero_search": len(args.levels) * (args.samples + 1 + len(args.deltas)),
    }[case]


def operation_budget(args):
    # Conservative direct dense scalar-pair count, not a timing estimate.
    factor = 10 * args.samples if "statistics" in args.cases else 0
    if "trajectories" in args.cases:
        factor += 3 * len(KINDS) * args.steps * args.orbit_trials * len(args.sides)
    if "zero_search" in args.cases:
        factor += args.samples + 2 + len(args.deltas)
    total = factor * sum(4**level for level in args.levels)
    if "operators" in args.cases:
        total += (
            len(KINDS)
            * args.orbit_trials
            * len(args.sides)
            * sum(8**n for n in args.operator_levels)
        )
    return total


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--seed", type=int, default=20260527)
    p.add_argument("--levels", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    p.add_argument("--operator-levels", type=int, nargs="+", default=[4, 5, 6])
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--orbit-trials", type=int, default=2)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--burn-in", type=int, default=64)
    p.add_argument("--sides", choices=("right", "left"), nargs="+", default=["right"])
    p.add_argument("--delta", type=float, default=1e-5, help="Initial nearby-orbit displacement")
    p.add_argument("--deltas", type=float, nargs="+", default=[0.1, 0.001, 0.000001])
    p.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    p.add_argument(
        "--allow-expensive", action="store_true", help="Permit >2 billion dense pair contributions"
    )
    p.add_argument(
        "--paper", type=Path, help="Optional local PDF, checked by hash; path is not saved"
    )
    p.add_argument("--output", type=Path, required=True, help="Fresh child of validation-output/")
    return p


def validate(p, args):
    if args.backend == "cpu" and args.dtype != "float64":
        p.error("CPU products require float64; float32 requires explicit GPU mode")
    if not 0 <= args.seed < 2**64 or not 4 <= args.samples <= 100000:
        p.error("require 0 <= seed < 2^64 and 4 <= samples <= 100000")
    if not 100 <= args.bootstrap <= 10000 or args.bootstrap * args.samples > 10_000_000:
        p.error("bootstrap must be 100..10000, with bootstrap*samples <= 10000000")
    if not 1 <= args.orbit_trials <= 32:
        p.error("orbit-trials must be 1..32")
    if not 16 <= args.steps <= 4096 or not 0 <= args.burn_in <= args.steps - 16:
        p.error("steps must be 16..4096 with at least 16 retained samples")
    for key, low, high in (("levels", 4, 13), ("operator_levels", 4, 6)):
        values = getattr(args, key)
        if len(set(values)) != len(values) or any(n < low or n > high for n in values):
            p.error(f"{key}: unique levels {low}..{high} required")
    for key in ("sides", "cases", "deltas"):
        if len(set(getattr(args, key))) != len(getattr(args, key)):
            p.error(f"{key}: duplicate values are not permitted")
    if any(not math.isfinite(v) or not 0 < v < 1 for v in [args.delta, *args.deltas]):
        p.error("delta and deltas must be finite and strictly between 0 and 1")
    if operation_budget(args) > 2_000_000_000 and not args.allow_expensive:
        p.error("pair budget >2 billion: reduce sizes or explicitly use --allow-expensive")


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
        p.error("output already exists; use a fresh directory")
    report = {
        "schema_version": 1,
        "paper_id": PAPER_ID,
        "reviewed_version": "May 27, 2026; 12 PDF pages; no revision identifier",
        "state": "running",
        "parameters": {k: v for k, v in vars(args).items() if k not in ("paper", "output")},
        "dense_pair_budget": operation_budget(args),
        "rng": "NumPy PCG64; SeedSequence([seed,case_index,level,trial,variant]); indices follow statistics,trajectories,operators,zero_search",
        "interpretation": {
            "product": "standard real CK product; the paper does not specify RTA recursion",
            "parenthesization": "left=(a*b)*c; right=a*(b*c); associator=left-right; orbit F(x)=(x*v)/||x*v|| for right, (v*x)/||v*x|| for left",
            "statistics": "raw products; normalized-branch observables are separately labelled",
            "precision": "CPU CK float64; GPU every product input/output rounded to requested dtype; all other work host float64",
            "host_work": "PCG64, normalization, tangent projection, transfers per product, reductions, exact sparse certificates via trusted CK twist, bootstrap, covariance eigenvalues, FFT, operator eig/SVD",
            "tolerance": "32*eps(product_dtype)*D*max(1,scale); conservative arithmetic allowance, not an asymptotic acceptance band",
            "fft": "centered full-coordinate total-power real FFT, rectangular window, no padding, one sample per multiplication; DC excluded; one-sided energy weights",
            "lyapunov": "renormalized analytic tangent map; mean log stretch after burn-in, per multiplication, finite-time only",
            "meaning": "passed means execution and named analysis/positive controls passed; printed residuals may disagree; zero-product regression is not confirmation of a printed lower-bound observation",
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "CayleyKernel": ck.__version__,
            "cpu_backend": ck.cpu_backend(),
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
            report["supplied_pdf_sha256"] = digest(args.paper)
            if report["supplied_pdf_sha256"] != PAPER_SHA256:
                raise PrerequisiteError("reviewed_pdf_mismatch")
        e = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
            properties = e.cp.cuda.runtime.getDeviceProperties(e.cp.cuda.Device().id)
            model = properties["name"]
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
                    row = json.loads(json.dumps(row, allow_nan=False, default=numpy_scalar))
                    block["rows"].append(row)
                    for check, passed in row.get("checks", {}).items():
                        if not passed:
                            report["failures"].append(
                                {
                                    "case": case,
                                    "row": len(block["rows"]) - 1,
                                    "code": "control_failed",
                                    "check": check,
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
                        "code": str(exc) if isinstance(exc, MeasurementError) else "case_exception",
                        "type": type(exc).__name__,
                    }
                )
            print(f"{case}: {block['state']}", flush=True)
            write_report(output, report)
        # Detect edits during a run; immutable initial provenance stays intact.
        final = provenance(args.backend)
        report["source_unchanged_during_run"] = final == report["provenance"]
        if not report["source_unchanged_during_run"]:
            report["failures"].append({"case": "provenance", "code": "source_changed_during_run"})
    except BaseException as exc:
        report["failures"].append(
            {
                "case": "setup_or_interruption",
                "code": str(exc) if isinstance(exc, PrerequisiteError) else "run_incomplete",
                "type": type(exc).__name__,
            }
        )
    finally:
        report["product_counts"] = {
            "dense_calls": e.calls if e else 0,
            "vectors": e.vectors if e else 0,
            "compiled_gpu_calls": e.calls if e and args.backend == "gpu" else 0,
        }
        if args.backend == "gpu" and not report["product_counts"]["compiled_gpu_calls"]:
            report["failures"].append({"case": "gpu", "code": "no_compiled_gpu_calls"})
        complete = len(report["cases"]) == len(args.cases) and all(
            b["state"] == "measured" for b in report["cases"]
        )
        report["state"] = "passed" if complete and not report["failures"] else "failed"
        report["elapsed_seconds"] = time.perf_counter() - start
        write_report(output, report)
    print(
        f"{report['state']}: report.json and SHA256SUMS saved in requested fresh directory",
        flush=True,
    )
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
