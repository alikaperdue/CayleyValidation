# SPDX-License-Identifier: Apache-2.0
"""Checkpointed reports for the phase-transport claim probes."""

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

from .experiments import CASES, DISPATCH, KINDS, Engine, PrerequisiteError

PAPER_ID = "Phase-Transport Operational Routing"
PAPER_SHA256 = "03214cfb5e20938269f705d75dd489afe207d64d11790a632b3f01647a5ef125"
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
    for path in sorted((ROOT / "docs/papers/internal_phase_transport_routing").glob("*.md")):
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
        "certificate": len(args.certificate_levels),
        "unbinding": len(args.levels) * len(KINDS) * args.samples,
        "orbit": len(args.levels) * len(KINDS) * args.samples,
        "capacity": len(args.levels) * len(args.loads) * args.samples,
    }[case]


def operation_budget(args):
    calls = 0
    if "unbinding" in args.cases:
        calls += 12 * len(KINDS) * args.samples
    if "orbit" in args.cases:
        calls += args.steps * len(KINDS) * args.samples
    if "capacity" in args.cases:
        calls += (2 + max(args.loads) + len(args.loads)) * args.samples
    return calls * sum(4**n for n in args.levels)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--seed", type=int, default=20260531)
    p.add_argument("--levels", type=int, nargs="+", default=[4, 5, 6])
    p.add_argument("--certificate-levels", type=int, nargs="+", default=[10, 12, 18, 20])
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--burn-in", type=int, default=16)
    p.add_argument("--loads", type=int, nargs="+", default=[1, 8, 14, 15, 16, 32])
    p.add_argument("--probes", type=int, default=64)
    p.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--allow-expensive", action="store_true")
    p.add_argument("--paper", type=Path, help="Optional PDF checked by hash; local path omitted")
    p.add_argument("--output", type=Path, required=True, help="Fresh child of validation-output/")
    return p


def validate(p, args):
    if args.backend == "cpu" and args.dtype != "float64":
        p.error("CPU products require float64")
    if not 0 <= args.seed < 2**64 or not 1 <= args.samples <= 1024:
        p.error("require seed in 0..2^64-1 and samples in 1..1024")
    if not 16 <= args.steps <= 4096 or not 0 <= args.burn_in <= args.steps - 16:
        p.error("steps 16..4096; retain at least 16 samples")
    if (args.steps - args.burn_in) % 4:
        p.error("retained samples must be a multiple of four")
    if not 8 <= args.probes <= 4096:
        p.error("probes must be 8..4096")
    for key, low, high in (("levels", 4, 20), ("certificate_levels", 4, 30), ("loads", 1, 256)):
        values = getattr(args, key)
        if len(set(values)) != len(values) or any(n < low or n > high for n in values):
            p.error(f"{key}: unique integers {low}..{high} required")
    if len(set(args.cases)) != len(args.cases):
        p.error("duplicate cases")
    if operation_budget(args) > 2_000_000_000 and not args.allow_expensive:
        p.error("dense pair budget exceeds 2 billion; reduce scan or use --allow-expensive")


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
        p.error("output exists; choose a fresh directory")
    report = {
        "schema_version": 1,
        "paper_id": PAPER_ID,
        "reviewed_version": "May 31, 2026; two PDF pages; no author or revision identifier printed",
        "state": "running",
        "parameters": {k: v for k, v in vars(args).items() if k not in ("paper", "output")},
        "dense_pair_budget_upper_bound": operation_budget(args),
        "rng": "NumPy PCG64; SeedSequence([seed,case_index,level,trial,variant]); case order certificate,unbinding,orbit,capacity",
        "interpretation": {
            "unbinding": "literal a*(a*b); separate conjugate variant conjugate(a)*(a*b); never reassociate",
            "nested": "a*(a*(b*c)) and a*((a*b)*c), compared separately with -(b*c)",
            "orbit": "x[k+1]=(a*x[k])/norm(a*x[k]); normalization is an explicit shell interpretation",
            "capacity": "S=sum(a_i*b_i), no intermediate normalization; readout=-a_0*S; raw-sign cosine also reported",
            "snr": "abs(cos(readout,b_0))/RMS(cos(readout,independent heldout unit vectors)); companion definition absent from PDF",
            "host_work": "all PCG64 generation, normalization, sums, reductions, FFT, exact sparse certificates and report writing; GPU mode uses compiled CK for every dense product with roundtrips",
            "precision": "CPU float64; GPU casts each product input/output to selected dtype; other work host float64",
            "tolerances": "32*eps(product_dtype)*D; orbit control multiplied by steps; arithmetic allowances, not statistical claim bands",
            "fft": "centered all-coordinate one-sided total-power rFFT; rectangular window; no padding; one sample per product; burn-in removed; DC excluded",
            "pass_meaning": "execution, completeness and named controls passed; printed-target residuals do not determine run state",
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
    engine = None
    start = time.perf_counter()
    write_report(output, report)
    try:
        report["provenance"] = provenance(args.backend)
        if args.paper:
            report["supplied_pdf_sha256"] = digest(args.paper)
            if report["supplied_pdf_sha256"] != PAPER_SHA256:
                raise PrerequisiteError("reviewed_pdf_mismatch")
        engine = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
            prop = engine.cp.cuda.runtime.getDeviceProperties(engine.cp.cuda.Device().id)
            name = prop["name"]
            report["gpu"] = {
                "model": name.decode() if isinstance(name, bytes) else name,
                "cupy": engine.cp.__version__,
                "runtime": engine.cp.cuda.runtime.runtimeGetVersion(),
                "driver": engine.cp.cuda.runtime.driverGetVersion(),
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
            write_report(output, report)
            try:
                for row in DISPATCH[case](engine, args):
                    row = json.loads(json.dumps(row, allow_nan=False, default=numpy_scalar))
                    block["rows"].append(row)
                    for name, passed in row.get("checks", {}).items():
                        if not passed:
                            report["failures"].append(
                                {
                                    "case": case,
                                    "row": len(block["rows"]) - 1,
                                    "code": "control_failed",
                                    "check": name,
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
                    {"case": case, "code": "case_exception", "type": type(exc).__name__}
                )
            write_report(output, report)
            print(f"{case}: {block['state']}", flush=True)
        report["source_unchanged_during_run"] = provenance(args.backend) == report["provenance"]
        if not report["source_unchanged_during_run"]:
            report["failures"].append({"code": "source_changed_during_run"})
    except BaseException as exc:
        report["failures"].append(
            {
                "case": "setup_or_interruption",
                "code": str(exc) if isinstance(exc, PrerequisiteError) else "run_incomplete",
                "type": type(exc).__name__,
            }
        )
    finally:
        calls = engine.calls if engine else 0
        report["product_counts"] = {
            "dense_calls": calls,
            "compiled_gpu_calls": calls if args.backend == "gpu" else 0,
        }
        if args.backend == "gpu" and not calls:
            report["failures"].append({"code": "no_compiled_gpu_calls"})
        complete = len(report["cases"]) == len(args.cases) and all(
            b["state"] == "measured" for b in report["cases"]
        )
        report["state"] = "passed" if complete and not report["failures"] else "failed"
        report["elapsed_seconds"] = time.perf_counter() - start
        write_report(output, report)
    print(f"{report['state']}: report.json and SHA256SUMS saved", flush=True)
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
