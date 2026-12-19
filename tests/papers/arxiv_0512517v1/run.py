# SPDX-License-Identifier: Apache-2.0
"""Write fresh, sanitized Moreno v1 CPU or required-GPU experiment reports."""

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

from .experiments import CASES, Engine, iter_case

PAPER_ID = "0512517v1"
PAPER_SHA256 = "32fe067046f230b7b8f1f30fef9411170ea9223b68ec31de4bc27b61cc73d129"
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

    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def provenance():
    kernel = Path(ck.__file__).resolve().parent
    hashes = {}
    for label, directory in (("validation", Path(__file__).parent), ("kernel", kernel)):
        for p in sorted(directory.glob("*.py")):
            hashes[label + "/" + p.name] = digest(p)
    for name in ("tests/__init__.py", "tests/support/gpu_support.py", "pyproject.toml"):
        hashes["validation/" + name] = digest(ROOT / name)
    for p in sorted((ROOT / "docs/papers" / PAPER_ID).glob("*.md")):
        hashes["documentation/" + p.name] = digest(p)
    for directory, suffixes in (
        ("cuda", {".cu", ".cuh", ".h"}),
        ("rust", {".rs", ".toml", ".lock"}),
    ):
        for p in sorted((kernel.parent / directory).rglob("*")):
            if p.is_file() and p.suffix in suffixes and "target" not in p.parts:
                hashes["kernel-source/" + p.relative_to(kernel.parent).as_posix()] = digest(p)
    for name in ("Makefile", "pyproject.toml", "setup.py"):
        p = kernel.parent / name
        if p.is_file():
            hashes["kernel-source/" + name] = digest(p)
    if ck.cpu_backend() == "rust":
        spec = importlib.util.find_spec("cayley_kernel_rust")
        if spec and spec.origin:
            hashes["kernel/cpu_native_binary"] = digest(Path(spec.origin))
    if ck.library_path():
        hashes["kernel/compiled_library"] = digest(Path(ck.library_path()))
    return {
        "validation": git_identity(ROOT),
        "kernel": git_identity(kernel.parent),
        "source_sha256": hashes,
        "reviewed_pdf_sha256": PAPER_SHA256,
    }


def write_report(output, report):
    partial = output / "report.partial.json"
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    partial.replace(output / "report.json")
    lines = [
        "# Local experiment report",
        "",
        f"State: {report['state']}",
        "",
        "A passing discrepancy regression reproduces disagreement; it does not confirm the printed formula.",
        "",
        "| Case | Dimension | Sample | Failed checks |",
        "| --- | --- | --- | --- |",
    ]
    for r in report["records"]:
        failures = ", ".join(k for k, v in r["checks"].items() if not v) or "none"
        lines.append(f"| {r['case']} | {r['dimension']} | {r['sample']} | {failures} |")
    lines += ["", "Use report.json for measurements, inputs, tolerances, and failures.", ""]
    (output / "report.md").write_text("\n".join(lines))
    (output / "SHA256SUMS").write_text(
        "".join(digest(output / n) + "  " + n + "\n" for n in ("report.json", "report.md"))
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--seed", type=int, default=517)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--dimensions", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--paper", type=Path, help="Optional reviewed PDF; path is never recorded")
    p.add_argument("--output", type=Path, required=True, help="Fresh child of validation-output/")
    args = p.parse_args(argv)
    if args.backend == "cpu" and args.dtype != "float64":
        p.error("CPU multiplication is float64; float32 requires GPU mode")
    if args.samples < 1 or args.seed < 0:
        p.error("samples >= 1 and seed >= 0 required")
    if len(set(args.dimensions)) != len(args.dimensions) or any(
        d not in (8, 16, 32, 64) for d in args.dimensions
    ):
        p.error("dimensions must be unique choices from 8,16,32,64")
    if len(set(args.cases)) != len(args.cases):
        p.error("cases must be unique")
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()) or output == OUTPUT_ROOT.resolve():
        p.error("output must be a fresh child of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error("output already exists; choose a fresh directory")
    report = {
        "schema_version": 1,
        "paper": PAPER_ID,
        "state": "running",
        "parameters": {
            "backend": args.backend,
            "dtype": args.dtype,
            "seed": args.seed,
            "samples": args.samples,
            "dimensions": args.dimensions,
            "cases": args.cases,
            "rng": "NumPy PCG64; SeedSequence([seed, canonical case index]); ordered dimension/sample stream",
            "rank_tolerance_rule": "8*product_epsilon*max(matrix_shape)*max(sigma_max,1)",
            "identity_tolerance_rule": "32*product_epsilon*max(array_shape)*max(max_abs_operands,1)",
            "modular_prime": 65521,
        },
        "arithmetic": {
            "products": "CK cpu_multiply float64"
            if args.backend == "cpu"
            else "compiled CK multiply on GPU, no host product fallback",
            "host": "PCG64 inputs, tilde/swap, frame projection/QR, all sums and matrix compositions, NumPy float64 eigensolvers/SVD/solve/logdet, exact int64 modular elimination",
            "parenthesization": "L_a^2 x=a*(a*x); Sx=(a*x)*b-a*(x*b); (a,b)*(tilde(a),tilde(b)); (a,t*ell)*(a*x,-t*tilde(x))",
            "discretization": "Finite dimensions and samples only; full real multiplication operators (no coordinate truncation); no continuum or topology proof",
            "certificate_scope": "Integer operator entries must be exactly integral and <2^24; nonzero modular determinant proves nonsingularity, modular rank is a lower bound on rational/real rank",
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
            "CayleyKernel": ck.__version__,
            "cpu_backend": ck.cpu_backend(),
        },
        "provenance": {},
        "records": [],
        "cases": [],
        "failures": [],
    }
    write_report(output, report)
    start, engine = time.perf_counter(), None
    try:
        report["provenance"] = provenance()
        if args.paper:
            actual = digest(args.paper)
            report["provenance"]["supplied_pdf_sha256"] = actual
            if actual != PAPER_SHA256:
                raise ValueError("PDF mismatch")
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
            begin = time.perf_counter()
            engine.inputs = hashlib.sha256()
            try:
                # Checkpoint each completed sample, including on interruption of later samples.
                dims = [16] if case == "printed_spectral_lift" else args.dimensions
                count = 0
                for r in iter_case(case, engine, dims, args.samples, args.seed):
                    count += 1
                    report["records"].append(r)
                    for name, passed in r["checks"].items():
                        if not passed:
                            report["failures"].append(
                                {
                                    "kind": "scientific_check",
                                    "case": case,
                                    "dimension": r["dimension"],
                                    "sample": r["sample"],
                                    "check": name,
                                }
                            )
                    write_report(output, report)
                report["cases"].append(
                    {
                        "case": case,
                        "state": "complete",
                        "records": count,
                        "host_input_sha256": engine.inputs.hexdigest(),
                        "seconds": time.perf_counter() - begin,
                    }
                )
            except Exception as exc:
                report["failures"].append(
                    {"kind": "execution", "case": case, "exception_type": type(exc).__name__}
                )
                report["cases"].append(
                    {"case": case, "state": "error", "seconds": time.perf_counter() - begin}
                )
            write_report(output, report)
        report["state"] = "completed_with_failures" if report["failures"] else "complete"
    except KeyboardInterrupt:
        report["state"] = "interrupted"
        report["failures"].append({"kind": "interrupted"})
    except Exception as exc:
        # Exception messages and tracebacks can expose local paths; publish only a stable type/code.
        report["state"] = "error"
        report["failures"].append(
            {
                "kind": "setup",
                "exception_type": type(exc).__name__,
                "code": "setup_or_pdf_identity_failure",
            }
        )
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        if engine is not None:
            report["execution"] = {
                "products": engine.products,
                "compiled_gpu_calls": engine.device_calls,
            }
        write_report(output, report)
    print(
        f"{PAPER_ID}: {report['state']}; {len(report['records'])} records; {len(report['failures'])} failures"
    )
    return 0 if report["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
