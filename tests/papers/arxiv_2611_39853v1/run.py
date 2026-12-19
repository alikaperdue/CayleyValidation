# SPDX-License-Identifier: Apache-2.0
"""Fresh, checkpointed research reports for 2611.39853v1; no GPU fallback."""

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

from .experiments import CASES, FAMILIES, Engine, input_digest, run_case

PAPER_ID = "2611.39853v1"
PAPER_SHA256 = "6c314e29552a353b6f74d9d91f050ccd23dc1038953394065f1c42fefd56b89d"
ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "validation-output"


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
    hashes = {}
    for label, directory in (("companion", Path(__file__).parent), ("kernel", kernel)):
        for p in sorted(directory.glob("*.py")):
            hashes[label + "/" + p.name] = digest(p)
    for name in ("tests/__init__.py", "tests/support/gpu_support.py", "pyproject.toml"):
        hashes["validation/" + name] = digest(ROOT / name)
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
    # Only checkpoint within a new directory that this invocation created.
    temporary = output / "report.partial.json"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "report.json")
    (output / "SHA256SUMS").write_text(digest(output / "report.json") + "  report.json\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", required=True, choices=("cpu", "gpu"))
    p.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    p.add_argument("--seed", type=int, default=261139853)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--pairs", nargs="+", default=["1,2", "2,2", "2,3", "3,3"])
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument(
        "--paper", type=Path, help="Optional reviewed PDF identity check; path is not recorded"
    )
    p.add_argument(
        "--output", required=True, type=Path, help="New child directory of validation-output/"
    )
    args = p.parse_args(argv)
    if args.backend == "cpu" and args.dtype != "float64":
        p.error("CPU uses float64; float32 is available with GPU")
    if args.samples < 1 or args.seed < 0:
        p.error("samples >= 1 and seed >= 0 required")
    if len(set(args.levels)) != len(args.levels) or any(n < 1 or n > 8 for n in args.levels):
        p.error("unique levels from 1 through 8 required (exact-reference cutoff)")
    if "chains" in args.cases and not any(n <= 4 for n in args.levels):
        p.error("chains needs at least one level <= 4")
    try:
        pairs = [tuple(map(int, pair.split(","))) for pair in args.pairs]
        if any(len(pair) != 2 or min(pair) < 1 or sum(pair) > 8 for pair in pairs) or len(
            set(pairs)
        ) != len(pairs):
            raise ValueError
    except ValueError:
        p.error("pairs must be unique n,m with n,m >= 1 and n+m <= 8")
    if len(set(args.cases)) != len(args.cases):
        p.error("duplicate cases")
    if args.backend == "gpu" and not any(c in args.cases for c in ("split", "central", "chains")):
        p.error("GPU mode must include a case that calls the compiled kernel")
    output = args.output.resolve()
    allowed = OUTPUT_ROOT.resolve()
    if output == allowed or not output.is_relative_to(allowed):
        p.error("output must be a fresh child directory of validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error("output already exists; refusing to overwrite earlier results")
    report = {
        "schema_version": 1,
        "paper": PAPER_ID,
        "state": "running",
        "parameters": {
            "backend": args.backend,
            "dtype": args.dtype,
            "seed": args.seed,
            "samples": args.samples,
            "levels": args.levels,
            "central_pairs": pairs,
            "cases": args.cases,
            "families": FAMILIES,
            "rng": "NumPy PCG64; SeedSequence([seed, canonical_case_index])",
            "chain_levels": [n for n in args.levels if n <= 4],
            "chain_lengths": [4, 8],
            "exact_field_levels": [[1], [2], [3], [1, 1], [2, 2]],
            "field_degrees": [1, 2, 3],
        },
        "arithmetic": {
            "products": "CK cpu_multiply float64"
            if args.backend == "cpu"
            else "compiled CK.multiply on GPU; no fallback",
            "host": "input generation; WHT, tensor row accumulation and split conversions in selected dtype; exact integer/dyadic references, GF arithmetic and modular lifting; float64 norms and error metrics",
            "tensor_method": "ordered row contraction, not Algorithm 4.4 scalar schedule",
            "parenthesization": "binary x*y; chains (((x1*x2)*x3)*...); tensor rows U_p*V_r; all five fourth-power bracketings in characteristic 2",
            "pair_tolerance": "256*u*D*norm2(x)*norm2(y), u=eps(dtype)/2; zero scale means exact zero",
            "chain_tolerance": "256*u*length*D*(2*D)^((length-2)/2)*product(norm2(factors)); conservative diagnostic only",
            "exact_tolerance": 0,
            "precision_scope": "real coefficients only; exact fields F2,F4,F8 on host",
            "cost_scope": "quadratic CK/row substitutes; no validation of asymptotic schedule/storage bounds or published timings",
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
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
        report["provenance"] = provenance()
        if args.paper:
            actual = digest(args.paper)
            report["provenance"]["supplied_pdf_sha256"] = actual
            if actual != PAPER_SHA256:
                report["failures"].append({"case": "paper", "code": "reviewed_pdf_mismatch"})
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
        write_report(output, report)
        for case in args.cases:
            t0 = time.perf_counter()
            try:
                result = run_case(case, engine, args.seed, args.levels, pairs, args.samples)
                result["input_sha256"] = input_digest(result)
                result["elapsed_seconds"] = time.perf_counter() - t0
                json.dumps(
                    result, allow_nan=False
                )  # Reject invalid case data before checkpointing.
                report["cases"].append(result)
                for check, ok in result["checks"].items():
                    if not ok:
                        report["failures"].append(
                            {"case": case, "check": check, "code": "expectation_failed"}
                        )
                print(f"{case}: recorded", flush=True)
            except Exception as exc:
                # Error text and tracebacks may include private local paths.
                report["failures"].append(
                    {"case": case, "code": "case_exception", "type": type(exc).__name__}
                )
                print(f"{case}: {type(exc).__name__}; see report", flush=True)
            write_report(output, report)
    except BaseException as exc:
        report["failures"].append(
            {"case": "setup_or_interruption", "code": "incomplete", "type": type(exc).__name__}
        )
    finally:
        report["product_vectors"] = engine.products if engine else 0
        report["compiled_gpu_calls"] = engine.calls if engine else 0
        if args.backend == "gpu" and report["compiled_gpu_calls"] == 0:
            report["failures"].append({"case": "gpu", "code": "no_compiled_gpu_calls"})
        report["state"] = (
            "passed"
            if len(report["cases"]) == len(args.cases) and not report["failures"]
            else "failed"
        )
        report["elapsed_seconds"] = time.perf_counter() - start
        write_report(output, report)
    print(
        f"{report['state']}: report.json and SHA256SUMS in requested output directory", flush=True
    )
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
