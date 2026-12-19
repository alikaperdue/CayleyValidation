# SPDX-License-Identifier: Apache-2.0
"""Fresh, private reports for Wilmot v4: CPU or required compiled GPU."""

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
from .experiments import digest as scientific_digest

PAPER_ID = "2512.07210v4"
PAPER_SHA256 = "1073f0bd00d5ecbce4d9022c4e3e339ffc9fc62c4604678321a23d989520b4b3"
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
    partial = output / "report.partial.json"
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    partial.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def snapshot(output):
    manifest = {}
    for source in sorted(Path(__file__).parent.glob("*.py")):
        target = output / "source" / source.name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(source.read_bytes())
        manifest["source/" + source.name] = digest(target)
    (output / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--seed", type=int, default=251207210)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[8, 16])
    parser.add_argument(
        "--angles-pi", type=float, nargs="+", default=[0, 1 / 6, 1 / 3, 1 / 2, 2 / 3, 1]
    )
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument(
        "--paper", type=Path, help="Optional PDF to hash; local path is never recorded"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Fresh child directory of validation-output/"
    )
    args = parser.parse_args(argv)
    if args.backend == "cpu" and args.dtype != "float64":
        parser.error("CPU products require float64")
    if args.seed < 0 or not 1 <= args.samples <= 256:
        parser.error("seed >= 0 and samples in 1..256 required")
    if (
        not args.dimensions
        or len(set(args.dimensions)) != len(args.dimensions)
        or any(d not in (8, 16, 32) for d in args.dimensions)
    ):
        parser.error("dimensions must be unique choices from 8,16,32")
    if len(set(args.cases)) != len(args.cases):
        parser.error("cases must be unique")
    if any(not -2 <= theta <= 2 for theta in args.angles_pi):
        parser.error("angle/pi must be finite and in [-2,2]")
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()) or output == OUTPUT_ROOT.resolve():
        parser.error("output must be a fresh child of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("output exists; earlier evidence will not be overwritten")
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
            "angles_pi": args.angles_pi,
            "cases": args.cases,
            "rng": "PCG64; SeedSequence([seed, canonical_case_index])",
            "candidate_dimension": 16,
            "candidate_count": 84,
            "candidate_variations": [1, 2],
            "plane_dimension": 16,
            "clifford_signature": [15, 0],
        },
        "versions": {
            "python": platform.python_version(),
            "CayleyKernel": ck.__version__,
            "cpu_backend": ck.cpu_backend(),
            **{name: importlib.metadata.version(name) for name in ("numpy", "sympy")},
        },
        "arithmetic": {
            "products": "CK cpu_multiply float64"
            if args.backend == "cpu"
            else "compiled CK.multiply on GPU; no CPU fallback",
            "host": "exact CK basis signs, Clifford arithmetic, equation assembly, integer nullspaces, modular rank, float64 SVD, transformations, random inputs, sums and residuals",
            "precision": "GPU operands quantized per product; host transformations and sums use float64; integer and signed permutation cases exact at either precision",
            "parenthesization": "D(x*y)=D(x)*y+x*D(y); T(x*y)=T(x)*T(y); associator (x*y)*z-x*(y*z)",
            "scope": "finite-dimensional algebra, no series truncation or spatial/time discretization; finite angles and samples do not exhaust a real group",
        },
        "provenance": {},
        "cases": [],
        "failures": [],
    }
    engine = None
    start = time.perf_counter()
    write_report(output, report)
    try:
        report["provenance"] = provenance()
        snapshot(output)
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
                result = run_case(
                    case, engine, args.seed, args.samples, args.dimensions, args.angles_pi
                )
                # Serialize before appending, so serialization failures cannot corrupt checkpoints.
                json.dumps(result, allow_nan=False)
                result["scientific_sha256"] = scientific_digest(result)
                report["cases"].append(result)
                for name, passed in result["checks"].items():
                    if not passed:
                        report["failures"].append(
                            {"case": case, "check": name, "code": "expectation_failed"}
                        )
                print(f"{case}: measured", flush=True)
            except Exception as exc:
                report["failures"].append(
                    {"case": case, "code": "case_exception", "type": type(exc).__name__}
                )
                print(f"{case}: {type(exc).__name__}; see report", flush=True)
            write_report(output, report)
    except BaseException as exc:
        # Exception messages and tracebacks may contain local paths or user information.
        report["failures"].append(
            {"case": "setup_or_interruption", "code": "run_incomplete", "type": type(exc).__name__}
        )
    finally:
        report["product_vectors"] = engine.products if engine else 0
        report["compiled_gpu_calls"] = engine.calls if engine else 0
        if args.backend == "gpu" and not report["compiled_gpu_calls"]:
            report["failures"].append({"case": "gpu", "code": "no_compiled_gpu_calls"})
        report["state"] = (
            "passed"
            if len(report["cases"]) == len(args.cases) and not report["failures"]
            else "failed"
        )
        report["elapsed_seconds"] = time.perf_counter() - start
        write_report(output, report)
    print(f"{report['state']}: {args.output / 'report.json'}", flush=True)
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
