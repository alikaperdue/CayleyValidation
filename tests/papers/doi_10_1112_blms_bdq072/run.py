# SPDX-License-Identifier: Apache-2.0
"""Save fresh local reports for doi:10.1112/blms/bdq072."""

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

from .experiments import CASES, Engine, records

PAPER_ID = "10.1112_blms_bdq072"
PAPER_SHA256 = "a23b7d20929c6508b3330e94b9cb0cf9cbc8dc6b505c87fda2ce883647859076"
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
    for p in sorted((ROOT / "docs/papers/doi_10_1112_blms_bdq072").glob("*.md")):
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
        lines.append(
            f"| {r['case']} | {r.get('dimension', '-')} | {r.get('sample', '-')} | {failures} |"
        )
    lines += ["", "Use report.json for measurements, inputs, tolerances, and failures.", ""]
    (output / "report.md").write_text("\n".join(lines))
    (output / "SHA256SUMS").write_text(
        "".join(digest(output / n) + "  " + n + "\n" for n in ("report.json", "report.md"))
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--seed", type=int, default=981)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--rows", type=int, nargs="+", default=[4, 12])
    p.add_argument("--length", type=int, default=4, choices=(4, 5))
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--paper", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.backend == "cpu" and args.dtype != "float64":
        p.error("CPU products are float64; use GPU mode for float32")
    if args.samples < 1 or args.seed < 0 or any(n < args.length for n in args.rows):
        p.error("samples >= 1, seed >= 0, rows >= length required")
    if len(set(args.rows)) != len(args.rows) or len(set(args.cases)) != len(args.cases):
        p.error("rows and cases must be unique")
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()) or output == OUTPUT_ROOT.resolve():
        p.error("output must be a fresh child of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error("output exists; choose a fresh suffix")
    report = {
        "schema_version": 1,
        "paper": PAPER_ID,
        "state": "running",
        "parameters": {
            k: getattr(args, k)
            for k in ("backend", "dtype", "seed", "samples", "rows", "length", "cases")
        },
        "arithmetic": {
            "products": "CK.cpu_multiply FP64"
            if args.backend == "cpu"
            else "compiled CK.multiply on CuPy arrays; no fallback",
            "host": "FP64 Gaussian frame construction uses CK.cpu_multiply, SVD and two projections; all ranks, norms, dimensions and checks on host; GPU measures orbit matrices only",
            "parenthesization": "Each orbit column is v*e_j, separately per tensor row; no reassociation or repeated nonassociative products",
            "rng": "PCG64 SeedSequence([seed, rows, frame_length, sample]); FP64 frames then cast for measurement",
            "rank_tolerance": "64*product_epsilon*max(matrix.shape)*max(sigma_max,1)",
            "identity_tolerance": "64*product_epsilon*max(combined.shape)",
            "discretization": "full orbit operators; finite rows, levels and random frames; no spatial grid or algebra-coordinate truncation within chosen dimension",
            "scope": "Numerical fibre evidence, not global bundle triviality, homology, or a proof for every frame",
            "cpu_backend": ck.cpu_backend(),
        },
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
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
            report["provenance"]["supplied_pdf_sha256"] = digest(args.paper)
            if digest(args.paper) != PAPER_SHA256:
                raise ValueError("pdf_identity_mismatch")
        engine = Engine(args.backend, args.dtype)
        if args.backend == "gpu":
            cp = ck.cp
            name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
            report["gpu"] = {
                "model": name.decode() if isinstance(name, bytes) else name,
                "cupy": cp.__version__,
                "runtime": cp.cuda.runtime.runtimeGetVersion(),
                "driver": cp.cuda.runtime.driverGetVersion(),
                "kernel_abi": ck.abi_version(),
            }
        for case in args.cases:
            begin, count = time.perf_counter(), 0
            try:
                for record in records(
                    case, engine, args.rows, args.length, args.samples, args.seed
                ):
                    count += 1
                    report["records"].append(record)
                    for check, passed in record["checks"].items():
                        if not passed:
                            report["failures"].append(
                                {
                                    "kind": "scientific_check",
                                    "record": len(report["records"]) - 1,
                                    "check": check,
                                }
                            )
                    write_report(output, report)
                report["cases"].append(
                    {
                        "case": case,
                        "state": "complete",
                        "records": count,
                        "seconds": time.perf_counter() - begin,
                    }
                )
            except Exception as exc:
                report["failures"].append(
                    {"kind": "execution", "case": case, "exception_type": type(exc).__name__}
                )
                report["cases"].append(
                    {
                        "case": case,
                        "state": "error",
                        "records": count,
                        "seconds": time.perf_counter() - begin,
                    }
                )
            write_report(output, report)
        report["state"] = "completed_with_failures" if report["failures"] else "complete"
    except KeyboardInterrupt:
        report["state"] = "interrupted"
        report["failures"].append({"kind": "interrupted"})
    except Exception as exc:
        report["state"] = "error"
        report["failures"].append(
            {
                "kind": "setup",
                "exception_type": type(exc).__name__,
                "code": "prerequisites_or_pdf_identity",
            }
        )
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        if engine:
            report["execution"] = {
                "measured_products": engine.products,
                "compiled_gpu_calls": engine.calls,
                "host_construction_products": sum(
                    r.get("host_construction_products", 0) for r in report["records"]
                ),
            }
        write_report(output, report)
    print(
        f"{PAPER_ID}: {report['state']}; {len(report['records'])} records; {len(report['failures'])} failures"
    )
    return 0 if report["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
