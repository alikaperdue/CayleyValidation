"""Fresh-directory report runner, including sanitized prerequisite/failure reports."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from tests.papers.arxiv_1602_02843 import experiments as ex
from tests.support.provenance import source_provenance

PDF_SHA256 = "fbbe14abacae04442426cfef47eb7e2779464d69f4c71e2b45220b9caad51f35"
ROOT = Path(__file__).resolve().parents[3]


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--precision", choices=("float64", "float32"), default="float64")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--seed", type=int, default=160202843)
    parser.add_argument("--max-n", type=int, default=5)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--widths", type=int, nargs="+", default=[8, 32, 128, 512, 4096])
    parser.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    args = parser.parse_args(argv)
    if args.mode == "cpu" and args.precision != "float64":
        parser.error("CPU dense multiplication is float64; use --precision float64")
    if (
        not 1 <= args.max_n <= 9
        or args.samples < 1
        or min(args.widths) < 2
        or not all(1 <= n <= 10 for n in args.levels)
    ):
        parser.error("require 1<=max-n<=9, samples>=1, widths>=2, 1<=levels<=10")
    args.output.mkdir(parents=True, exist_ok=False)
    params = {k: v for k, v in vars(args).items() if k not in ("output", "paper")}
    report = dict(
        schema=1,
        paper="1602.02843v3",
        reviewed_pdf_sha256=PDF_SHA256,
        parameters=params,
        status="running",
        records=[],
        errors=[],
        versions=dict(python=platform.python_version(), numpy=np.__version__),
        arithmetic=dict(
            index="exact Python integers",
            cpu_backend=ck.cpu_backend(),
            dense=args.precision,
            gpu_executed=False,
        ),
    )
    stage = "provenance"
    try:
        files = list(Path(__file__).parent.glob("*.py"))
        files += [
            ROOT / "tests/papers/desktop_batch/shuffle.py",
            ROOT / "tests/papers/desktop_batch/common.py",
            ROOT / "tests/support/provenance.py",
            ROOT / "tests/__init__.py",
        ]
        files += list(Path(ck.__file__).parent.glob("*.py"))
        report["provenance"] = source_provenance(files)
        try:
            report["versions"]["cayley_kernel"] = importlib.metadata.version("cayley_kernel")
        except importlib.metadata.PackageNotFoundError:
            report["versions"]["cayley_kernel"] = None
        if args.paper:
            report["supplied_pdf_sha256"] = hashlib.sha256(args.paper.read_bytes()).hexdigest()
            if report["supplied_pdf_sha256"] != PDF_SHA256:
                raise ValueError("pdf-mismatch")
        if args.mode == "gpu":
            stage = "gpu-prerequisites"
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount() < 1 or not ck.loaded() or ck.abi_version() < 1:
                raise RuntimeError("gpu-prerequisites")
            lib = Path(ck.library_path())
            report["provenance"]["compiled_kernel_sha256"] = hashlib.sha256(
                lib.read_bytes()
            ).hexdigest()
            report["versions"].update(
                cupy=cp.__version__,
                cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                kernel_abi=ck.abi_version(),
            )
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            report["device"] = dict(compute_capability=[props["major"], props["minor"]])
        if args.mode == "cpu":
            stage = "periodicity"
            report["records"].extend(
                ex.periodicity(args.max_n, args.samples, args.widths, args.seed)
            )
            stage = "controls"
            report["records"].extend(ex.controls())
            stage = "transpose-extension"
            report["records"].extend(ex.transpose_extension(args.seed))
        stage = "dense-products"
        # Append each measurement immediately so a failed run retains earlier cases.
        for item in ex.dense_cases(args.mode, args.precision, args.levels, args.samples, args.seed):
            report["records"].append(item)
            if args.mode == "gpu":
                report["arithmetic"]["gpu_executed"] = True
        report["status"] = "passed" if all(r["passed"] for r in report["records"]) else "failed"
    except Exception as error:
        # Never publish exception messages or tracebacks: they can expose local paths.
        report["status"] = "error"
        report["errors"].append(dict(stage=stage, type=type(error).__name__))
    finally:
        target = args.output / "report.json"
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        (args.output / "SHA256SUMS").write_text(f"{digest}  report.json\n")
    print(f"{report['status']}: {len(report['records'])} measurements; report.json and SHA256SUMS")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
