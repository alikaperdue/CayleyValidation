# SPDX-License-Identifier: Apache-2.0
"""Fresh, private report directories with incremental measurements and source hashes."""

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from .experiments import Study, campaign

PAPER = "10.1007_s12559-009-9009-8"
PDF_SHA256 = "2e738be5958fb9192346fc8a47bf7880e78a316a78e4c526de3c56467cf14d47"
ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision(root):
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def snapshot(out):
    kernel = Path(ck.__file__).resolve().parent
    sources = [
        (p, "validation/" + p.relative_to(ROOT).as_posix())
        for folder in (Path(__file__).parent, ROOT / "docs/papers/doi_10_1007_s12559_009_9009_8")
        for p in sorted(folder.glob("*"))
        if p.suffix in (".py", ".md")
    ]
    sources += [
        (p, "kernel/CayleyKernel/" + p.relative_to(kernel).as_posix())
        for p in sorted(kernel.rglob("*.py"))
    ]
    support = ROOT / "tests/support/gpu_support.py"
    sources.append((support, "validation/tests/support/gpu_support.py"))
    for name in ("pyproject.toml", "Makefile", "setup.py"):
        src = kernel.parent / name
        if src.is_file():
            sources.append((src, "kernel/" + name))
    for folder in ("cuda", "rust/src"):
        for src in sorted((kernel.parent / folder).rglob("*")):
            if src.suffix in (".cu", ".h", ".hpp", ".cpp", ".rs"):
                sources.append((src, "kernel/" + src.relative_to(kernel.parent).as_posix()))
    sources.append((ROOT / "pyproject.toml", "validation/pyproject.toml"))
    hashes = {}
    for src, name in sources:
        dest = out / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        hashes["source/" + name] = sha(dest)
    native = ck.library_path()
    cpu_native = sys.modules.get("cayley_kernel_rust")
    cpu_file = Path(cpu_native.__file__) if cpu_native is not None else None
    return dict(
        validation_revision=revision(ROOT),
        kernel_revision=revision(kernel),
        sources=hashes,
        compiled_library_sha256=sha(Path(native)) if native else None,
        cpu_native_sha256=sha(cpu_file) if cpu_file else None,
        kernel_abi=ck.abi_version(),
        cpu_backend=ck.cpu_backend(),
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    parser.add_argument(
        "--run", required=True, help="new directory name under validation-output/" + PAPER
    )
    parser.add_argument("--precision", choices=("float32", "float64"), default="float64")
    parser.add_argument("--seed", type=int, default=9009)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[256, 1024, 10000])
    parser.add_argument("--cd-dimensions", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--paper", type=Path, help="optional local PDF; only its hash is recorded")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run):
        parser.error("--run must be a short alphanumeric/hyphen/underscore identifier")
    if args.trials < 1 or args.seed < 0 or any(n < 32 for n in args.dimensions):
        parser.error("positive trials, nonnegative seed and HDC dimensions >=32 required")
    if any(n < 2 or n > 256 or n & (n - 1) for n in args.cd_dimensions):
        parser.error("CD dimensions must be powers of two in [2,256]")
    return args


def main():
    args = parse_args()
    out = ROOT / "validation-output" / PAPER / args.run
    out.mkdir(parents=True, exist_ok=False)  # Never overwrite, including failed runs.
    report = dict(
        schema=1,
        paper=PAPER,
        reviewed_pdf_sha256=PDF_SHA256,
        parameters={k: v for k, v in vars(args).items() if k not in ("paper", "run")},
        versions=dict(python=platform.python_version(), numpy=np.__version__),
        rng="numpy.PCG64; host-generated shared inputs",
        expected_records=9 + 10 * len(args.dimensions) + 2 * len(args.cd_dimensions),
        records=[],
        failures=[],
        status="running",
        execution=dict(
            paper_arithmetic="NumPy CPU" if args.mode == "cpu" else "CuPy GPU",
            cd_products="CK.basis bilinear CPU"
            if args.mode == "cpu"
            else "CK.multiply compiled GPU",
            host_diagnostic_precision="float64; combinatorics use exact integers",
            host_calculations="input generation, combinatorics, binomial tails, random indexing, FP64 cosine diagnostics, reporting",
        ),
    )
    phase = "provenance"
    report_path = out / "report.json"

    def save():
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def emit(row):
        # Write each completed case immediately; interruption leaves partial evidence.
        with (out / "measurements.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        report["records"].append(row)
        if not row.get("check", False):
            report["failures"].append(dict(case=row["case"], reason="diagnostic_outside_tolerance"))
        save()

    def progress(case, dimension):
        report["active_case"] = dict(case=case, dimension=dimension)
        save()

    save()
    try:
        report["provenance"] = snapshot(out)
        if args.paper:
            phase = "paper_hash_validation"
            report["supplied_pdf_sha256"] = sha(args.paper)
            if report["supplied_pdf_sha256"] != PDF_SHA256:
                raise ValueError("paper_hash_mismatch")
        phase = "gpu_prerequisites" if args.mode == "gpu" else "cpu_setup"
        if args.mode == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()
            report["versions"]["cupy"] = ck.cp.__version__
            props = ck.cp.cuda.runtime.getDeviceProperties(ck.cp.cuda.Device().id)
            name = props["name"]
            report["device"] = dict(
                model=name.decode() if isinstance(name, bytes) else name,
                compute_capability=[props["major"], props["minor"]],
                cuda_runtime=ck.cp.cuda.runtime.runtimeGetVersion(),
                cuda_driver=ck.cp.cuda.runtime.driverGetVersion(),
            )
        phase = "campaign"
        study = Study(args.mode, args.precision, args.seed)
        campaign(study, args.dimensions, args.cd_dimensions, args.trials, emit, progress)
        report.pop("active_case", None)
        report["status"] = "failed" if report["failures"] else "complete"
    except (Exception, KeyboardInterrupt) as exc:
        # No traceback or exception text: these often disclose paths or environment values.
        report["status"] = "failed"
        report["failures"].append(
            dict(
                phase=phase,
                exception_type=type(exc).__name__,
                reason="execution_failed; retain partial measurements",
            )
        )
    finally:
        save()
        hashes = {
            p.relative_to(out).as_posix(): sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS.json"
        }
        (out / "SHA256SUMS.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(f"{report['status']}: validation-output/{PAPER}/{args.run}/report.json")
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
