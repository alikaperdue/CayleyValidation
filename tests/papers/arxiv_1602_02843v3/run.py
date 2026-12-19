# SPDX-License-Identifier: Apache-2.0
"""Fresh, checkpointed reports. GPU mode requires a device and compiled kernel."""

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
import numpy as np

from . import experiments as ex

PAPER_ID = "1602.02843v3"
PDF_SHA256 = "fbbe14abacae04442426cfef47eb7e2779464d69f4c71e2b45220b9caad51f35"
ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "validation-output"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity(root):
    # A wheel inside this repository's .venv must not inherit validation's HEAD.
    if not (root / ".git").exists():
        return {"head": None, "dirty": None}

    def git(*args):
        try:
            result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        except OSError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {"head": head, "dirty": status != "" if status is not None else None}


def provenance():
    kernel = Path(ck.__file__).resolve().parent
    hashes = {}
    for label, directory in (("companion", Path(__file__).parent), ("kernel", kernel)):
        for path in sorted(directory.glob("*.py")):
            hashes[f"{label}/{path.name}"] = digest(path)
    for name in ("tests/__init__.py", "tests/conftest.py", "pyproject.toml"):
        hashes[f"validation/{name}"] = digest(ROOT / name)
    for name in ("1602.02843v3.md", "EXPERIMENTS.md", "REPRODUCE.md"):
        path = ROOT / "docs/papers" / PAPER_ID / name
        if path.is_file():
            hashes[f"protocol/{name}"] = digest(path)
    for directory, suffixes in (
        ("cuda", {".cu", ".cuh", ".h"}),
        ("rust", {".rs", ".toml", ".lock"}),
    ):
        for path in sorted((kernel.parent / directory).rglob("*")):
            if path.is_file() and path.suffix in suffixes and "target" not in path.parts:
                hashes["kernel-source/" + path.relative_to(kernel.parent).as_posix()] = digest(path)
    for name in ("Makefile", "pyproject.toml", "setup.py"):
        path = kernel.parent / name
        if path.is_file():
            hashes[f"kernel-source/{name}"] = digest(path)
    if ck.cpu_backend() == "rust":
        spec = importlib.util.find_spec("cayley_kernel_rust")
        if spec and spec.origin:
            hashes["kernel/cpu_native_binary"] = digest(Path(spec.origin))
    return {
        "validation": git_identity(ROOT),
        "kernel": git_identity(kernel.parent),
        "source_sha256": hashes,
    }


def checkpoint(output, report):
    report["record_count"] = len(report["records"])
    temporary = output / "report.partial.json"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("cpu", "gpu"))
    parser.add_argument("--precision", default="float64", choices=("float64", "float32"))
    parser.add_argument("--seed", type=int, default=160202843)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-n", type=int, default=5)
    parser.add_argument("--widths", type=int, nargs="+", default=[8, 32, 128, 512, 4096])
    parser.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    parser.add_argument(
        "--paper", type=Path, help="Optional PDF identity check; path is never recorded"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh child of validation-output/"
    )
    args = parser.parse_args(argv)
    if args.mode == "cpu" and args.precision != "float64":
        parser.error("CK CPU products use float64; choose GPU for float32")
    if args.seed < 0 or args.samples < 1 or not 1 <= args.max_n <= 8:
        parser.error("require seed>=0, samples>=1, 1<=max-n<=8")
    if any(w < 2 or w > 16384 for w in args.widths) or len(set(args.widths)) != len(args.widths):
        parser.error("unique widths in 2..16384 required")
    if any(n < 2 or n > 8 for n in args.levels) or len(set(args.levels)) != len(args.levels):
        parser.error("unique dense levels in 2..8 required (exact-reference cost cutoff)")
    output = args.output.resolve()
    if output == OUTPUT_ROOT.resolve() or not output.is_relative_to(OUTPUT_ROOT.resolve()):
        parser.error("output must be a fresh child of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("output exists; refusing to overwrite earlier results")
    parameters = {k: v for k, v in vars(args).items() if k not in ("paper", "output")}
    parameters.update(
        families=ex.FAMILIES,
        shifts=ex.SHIFTS,
        rng="PCG64 SeedSequence([seed,level,sample,family_index]); exact streams Python Random(str(seed:kind:width))",
    )
    exact_count = 16 * args.max_n + 16 * len(args.widths) + 27 if args.mode == "cpu" else 0
    report = {
        "schema_version": 1,
        "protocol": "bales-periodicity-v3-1",
        "paper": PAPER_ID,
        "reviewed_pdf_sha256": PDF_SHA256,
        "parameters": parameters,
        "status": "running",
        "records": [],
        "errors": [],
        "expected_records": exact_count + len(args.levels) * (1 + len(ex.FAMILIES) * args.samples),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "CayleyKernel": importlib.metadata.version("cayley_kernel"),
        },
        "arithmetic": {
            "index": "exact Python integers; P3T signs from trusted CK.twist after fixed-width bit reversal",
            "other_variants": "host Table 1 model for P0..P3 and P0T..P2T; not GPU implementations",
            "dense": "CK.cpu_multiply float64"
            if args.mode == "cpu"
            else "compiled CK.multiply on CuPy inputs; no CPU fallback",
            "cpu_backend": ck.cpu_backend(),
            "gpu_product_calls": 0,
            "host": "all input generation, index reduction, signs, Table 1/figure models, coordinate permutation, exact dyadic references, query counts, residuals and tolerances",
            "parenthesization": "binary x*y only; no multi-factor reassociation",
            "tolerance": "exact/index/integer controls: 0; others: 8*gamma_(2D)*max_j sum_(p XOR q=j)|a_p b_q|; gamma_m=m*eps/(1-m*eps)",
            "input_digest": "SHA256 of concatenated a,b as little-endian float64 in shuffle coordinates; FP32 values widened exactly",
        },
    }
    stage, engine = "provenance", None
    start = time.perf_counter()
    checkpoint(output, report)
    try:
        report["provenance"] = provenance()
        if args.paper:
            report["supplied_pdf_sha256"] = digest(args.paper)
            if report["supplied_pdf_sha256"] != PDF_SHA256:
                raise ValueError("PDF identity mismatch")
        stage = "gpu-prerequisites" if args.mode == "gpu" else "cpu-initialization"
        engine = ex.Engine(args.mode, args.precision)
        if args.mode == "gpu":
            report["gpu"] = engine.gpu_info
            report["provenance"]["compiled_kernel_sha256"] = digest(Path(ck.library_path()))
        if args.mode == "cpu":
            stage = "exact-claims"
            for item in ex.exact_cases(args.max_n, args.widths, args.samples, args.seed):
                item["record_id"] = len(report["records"])
                report["records"].append(item)
                checkpoint(output, report)
        stage = "dense-extension"
        for item in ex.dense_cases(engine, args.levels, args.samples, args.seed):
            item["record_id"] = len(report["records"])
            report["records"].append(item)
            report["arithmetic"]["gpu_product_calls"] = engine.calls if args.mode == "gpu" else 0
            checkpoint(output, report)
        stage = "completeness"
        if len(report["records"]) != report["expected_records"]:
            raise RuntimeError("record count mismatch")
        report["status"] = "passed" if all(r["passed"] for r in report["records"]) else "failed"
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
        # Messages and tracebacks can contain personal paths, so retain type/stage only.
        report["errors"].append({"stage": stage, "type": type(error).__name__})
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        report["failed_records"] = sum(not r["passed"] for r in report["records"])
        report["product_calls"] = engine.calls if engine else 0
        report["arithmetic"]["gpu_product_calls"] = (
            engine.calls if engine and args.mode == "gpu" else 0
        )
        checkpoint(output, report)
    print(
        f"{PAPER_ID}: {report['status']}; {report['record_count']}/{report['expected_records']} records; {report['failed_records']} failed"
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
