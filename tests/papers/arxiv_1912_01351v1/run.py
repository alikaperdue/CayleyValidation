"""Checkpointed private reports; explicit GPU mode never falls back to CPU."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from . import experiments as ex

PAPER = "1912.01351v1"
PDF_SHA256 = "9acc2035adadf71050304ab673487741fed23f2711f418d25dde2647f3baacb2"
ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity(root):
    if not (root / ".git").exists():
        return {"head": None, "dirty": None}

    def git(*args):
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"head": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def provenance(output, mode):
    kernel = Path(ck.__file__).resolve().parent
    hashes = {}
    # Store local source snapshots so dirty-checkout results remain reviewable later.
    for label, directory in (("companion", Path(__file__).parent), ("kernel", kernel)):
        for p in sorted(directory.glob("*.py")):
            relative = f"source/{label}/{p.name}"
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(p.read_bytes())
            hashes[relative] = digest(target)
    for p in sorted((ROOT / "docs/papers" / PAPER).glob("*.md")):
        target = output / "source/protocol" / p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(p.read_bytes())
        hashes[target.relative_to(output).as_posix()] = digest(target)
    native = importlib.util.find_spec("cayley_kernel_rust") if ck.cpu_backend() == "rust" else None
    if native and native.origin:
        hashes["loaded_cpu_binary"] = digest(Path(native.origin))
    library = getattr(ck, "_lib", None)
    library_name = getattr(library, "_name", None)
    if mode == "gpu" and library_name and Path(library_name).is_file():
        hashes["loaded_gpu_binary"] = digest(Path(library_name))
    return {
        "validation": git_identity(ROOT),
        "kernel": git_identity(kernel.parent),
        "source_sha256": hashes,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "kernel_version": importlib.metadata.version("cayley-kernel"),
        "cpu_products": "host bilinear tensor from CK.basis",
        "gpu_products": "CK.multiply on device; q, norms, derivatives, RNG and reductions on host",
    }


def json_safe(value):
    """Preserve nonfinite failure evidence in strict JSON without losing the report."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def checkpoint(output, report):
    report["record_count"] = len(report["records"])
    temp = output / "report.partial.json"
    temp.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    temp.replace(output / "report.json")
    paths = [p for p in output.rglob("*") if p.is_file() and p.name != "SHA256SUMS"]
    (output / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(output).as_posix()}\n" for p in sorted(paths))
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("cpu", "gpu"))
    parser.add_argument("--precision", default="float64", choices=("float64", "float32"))
    parser.add_argument("--seed", type=int, default=191201351)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--chunk", type=int, default=8192)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.seed < 0 or not 1 <= args.samples <= 10000:
        parser.error("require seed>=0 and 1<=samples<=10000")
    if len(set(args.cutoffs)) != len(args.cutoffs) or any(c not in (1, 2, 3) for c in args.cutoffs):
        parser.error("cutoffs must be unique integers in 1..3")
    if not 1 <= args.chunk <= 1048576:
        parser.error("chunk must be in 1..1048576")
    output = args.output.resolve()
    if (
        not output.is_relative_to((ROOT / "validation-output").resolve())
        or output == (ROOT / "validation-output").resolve()
    ):
        parser.error("choose a fresh directory below validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("output exists; refusing to overwrite")
    tolerance = 2e-11 if args.precision == "float64" else 3e-4
    report = dict(
        schema=1,
        paper=PAPER,
        reviewed_pdf_sha256=PDF_SHA256,
        pdf_supplied_sha256=None,
        parameters={k: v for k, v in vars(args).items() if k not in ("paper", "output")},
        dimension=8,
        tolerance=tolerance,
        records=[],
        failures=[],
        status="running",
        scope="Finite evidence. Discrepancy regressions do not confirm printed claims. No certified lattice tail bounds.",
    )
    checkpoint(output, report)
    started = time.perf_counter()
    try:
        if args.paper:
            report["pdf_supplied_sha256"] = digest(args.paper)
            if report["pdf_supplied_sha256"] != PDF_SHA256:
                raise ValueError("PDF hash mismatch")
        report["provenance"] = provenance(output, args.mode)
        ar = ex.Arithmetic(args.mode, args.precision)
        if args.mode == "gpu":
            props = ck.cp.cuda.runtime.getDeviceProperties(ck.cp.cuda.Device().id)
            name = props.get("name", "")
            report["gpu"] = dict(
                name=name.decode() if isinstance(name, bytes) else name,
                cupy=ck.cp.__version__,
                runtime=ck.cp.cuda.runtime.runtimeGetVersion(),
                driver=ck.cp.cuda.runtime.driverGetVersion(),
                kernel_abi=ck.abi_version(),
            )
        cases = [
            ("transformations", lambda: ex.transformations(ar, args.seed, args.samples, tolerance)),
            ("regularity", lambda: ex.regularity(ar, tolerance)),
            ("series", lambda: ex.series(ar, args.cutoffs, args.chunk, tolerance)),
        ]
        if args.mode == "cpu":
            exact = ex.exact_witness()
            report["records"].append(exact)
            if exact["status"] == "fail":
                report["failures"].append({"case": exact["case"], "kind": "measurement"})
            checkpoint(output, report)
        for name, make in cases:
            try:
                for record in make():
                    if json_safe(record) != record:
                        record["status"] = "fail"
                        record["failure_kind"] = "nonfinite measurement"
                    report["records"].append(record)
                    if record["status"] == "fail":
                        report["failures"].append({"case": record["case"], "kind": "measurement"})
                    checkpoint(output, report)
            except Exception as exc:
                # Avoid paths and environment metadata in exception messages/tracebacks.
                report["failures"].append({"case": name, "kind": type(exc).__name__})
                checkpoint(output, report)
        report["status"] = "failed" if report["failures"] else "complete"
    except Exception as exc:
        failure = {"case": "setup", "kind": type(exc).__name__}
        if isinstance(exc, ex.GPURequirementError):
            failure["reason_code"] = str(exc)
        report["failures"].append(failure)
        report["status"] = "failed"
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        checkpoint(output, report)
    print(
        f"{report['status']}: {len(report['records'])} records, {len(report['failures'])} failures"
    )
    print("Return report.json, SHA256SUMS and source/ from this run, including on failure.")
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
