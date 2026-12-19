"""Fresh-directory report runner. GPU mode never skips or falls back."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision(root):
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def integers(value):
    result = [int(x) for x in value.split(",")]
    if not result or min(result) < 1 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("expected distinct positive comma-separated integers")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("cpu", "gpu"))
    p.add_argument(
        "--output", required=True, type=Path, help="fresh directory under validation-output/"
    )
    p.add_argument("--precision", choices=("float64", "float32"), default="float64")
    p.add_argument("--levels", type=integers, default=integers("1,2,3,4,5,6,7,8"))
    p.add_argument("--dense-levels", type=integers, default=integers("3,4,5,6,7,8"))
    p.add_argument("--index-bits", type=integers, default=integers("32,128,1024,4096"))
    p.add_argument(
        "--samples", type=int, default=8, help="dense samples per level and product variant"
    )
    p.add_argument("--index-samples", type=int, default=128, help="large-index samples per family")
    p.add_argument("--associator-level", type=int, default=4)
    p.add_argument("--seed", type=int, default=220507986)
    p.add_argument(
        "--paper", type=Path, help="optional local PDF; only its verified checksum is recorded"
    )
    return p


def snapshot(output, ck):
    manifest = {}
    sources = [
        (p, "validation/" + p.relative_to(ROOT).as_posix()) for p in sorted(PACKAGE.glob("*.py"))
    ]
    docdir = ROOT / "docs/papers/2205.07986v1"
    sources += [
        (p, "validation/" + p.relative_to(ROOT).as_posix()) for p in sorted(docdir.glob("*.md"))
    ]
    sources.append((ROOT / "pyproject.toml", "validation/pyproject.toml"))
    kernel = Path(ck.__file__).resolve().parent
    sources += [(p, "kernel/CayleyKernel/" + p.name) for p in sorted(kernel.glob("*.py"))]
    for relative in ("cuda/cuda_kernel.cu", "cuda/amd_kernel.cu", "pyproject.toml", "Makefile"):
        p = kernel.parent / relative
        if p.is_file():
            sources.append((p, "kernel/" + relative))
    sources += [
        (p, "kernel/rust/src/" + p.name) for p in sorted((kernel.parent / "rust/src").glob("*.rs"))
    ]
    for src, logical in sources:
        dest = output / "source" / logical
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        manifest[logical] = digest(dest)
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return dict(
        files=manifest,
        source_id=hashlib.sha256(canonical).hexdigest(),
        validation_revision=revision(ROOT),
        kernel_revision=revision(kernel.parent),
    )


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.mode == "cpu" and args.precision != "float64":
        p.error("CPU dense products use float64; float32 is an explicit GPU scan")
    if min(args.samples, args.index_samples, args.associator_level) < 1 or args.seed < 0:
        p.error("sample counts and associator level must be positive; seed must be nonnegative")
    if min(args.index_bits) < 2:
        p.error("large-index families require at least two bits")
    # Guard accidental exponential allocations; larger finite scopes require an intentional source change.
    if max(args.levels) > 12 or max(args.dense_levels) > 10 or args.associator_level > 6:
        p.error("limits: finite level <=12, dense level <=10, associator level <=6")
    output = args.output.resolve()
    if (
        not output.is_relative_to(ROOT / "validation-output")
        or output == ROOT / "validation-output"
    ):
        p.error("output must be a fresh child directory of validation-output/")
    output.mkdir(parents=True, exist_ok=False)
    parameters = {key: value for key, value in vars(args).items() if key not in ("output", "paper")}
    report = dict(
        schema="ren-zhao-v1/1",
        paper_id="2205.07986v1",
        status="running",
        started_utc=datetime.now(timezone.utc).isoformat(),
        parameters=parameters,
        python=platform.python_version(),
        records=0,
        failed_records=0,
        errors=[],
        execution_scope=(
            "exact CPU investigations and host dense products"
            if args.mode == "cpu"
            else "device dense products only; host paper tables, phase lifts and reductions"
        ),
    )
    failures = []
    started = time.monotonic()
    phase = "initialization"
    code = 2
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    try:
        import CayleyKernel as ck
        import numpy as np

        from . import experiments as ex

        report["paper_sha256"] = ex.PAPER_SHA256
        if args.paper is not None:
            phase = "paper_identity"
            if digest(args.paper) != ex.PAPER_SHA256:
                raise ValueError("paper checksum mismatch")
            report["local_paper_verified"] = True
        else:
            report["local_paper_verified"] = False
        phase = "source_snapshot"
        report["provenance"] = snapshot(output, ck)
        report["versions"] = dict(numpy=np.__version__, CayleyKernel=ck.__version__)
        report["host_arithmetic"] = dict(
            cpu_backend=ck.cpu_backend(), reference_mantissa_bits=int(np.finfo(np.longdouble).nmant)
        )
        if ck.cpu_backend() == "rust":
            from CayleyKernel import _cpu

            report["host_arithmetic"]["native_module_sha256"] = digest(Path(_cpu._native.__file__))
        if args.mode == "gpu":
            phase = "gpu_prerequisites"
            if ck.cp is None or not ck.loaded():
                raise RuntimeError("GPU runtime or compiled kernel unavailable")
            cp = ck.cp
            if cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("No GPU device")
            # Force context creation; all later products use CK.multiply on CuPy arrays.
            cp.zeros(1).get()
            report["gpu"] = dict(
                cupy=cp.__version__,
                runtime=int(cp.cuda.runtime.runtimeGetVersion()),
                driver=int(cp.cuda.runtime.driverGetVersion()),
                abi=ck.abi_version(),
                compiled_sha256=digest(Path(ck.library_path())),
            )
        phase = "experiments"
        (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        with (output / "measurements.jsonl").open("x", encoding="utf-8") as stream:
            sequences = []
            if args.mode == "cpu":
                sequences = [
                    ex.finite(args.levels),
                    ex.textual_discrepancies(),
                    ex.large_indices(args.index_bits, args.index_samples, args.seed),
                    ex.associators(args.associator_level),
                ]
            sequences.append(
                ex.dense(args.dense_levels, args.samples, args.seed, args.mode, args.precision)
            )
            for sequence in sequences:
                for row in sequence:
                    row["passed"] = not ex.failed(row)
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                    stream.flush()
                    report["records"] += 1
                    if not row["passed"]:
                        failures.append(row)
                    report["failed_records"] = len(failures)
                    (output / "report.json").write_text(
                        json.dumps(report, indent=2, sort_keys=True) + "\n"
                    )
        report["failed_records"] = len(failures)
        report["status"] = "failed" if failures else "complete"
        code = 1 if failures else 0
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        # Exception text and tracebacks can leak local paths, device identifiers or environment values.
        report["errors"].append(
            dict(
                phase=phase,
                exception_type=type(exc).__name__,
                detail="See REPRODUCE.md for phase-specific diagnostics; no raw exception text retained.",
            )
        )
        report["failed_records"] = len(failures)
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        for name, value in (("report.json", report), ("failures.json", failures)):
            (output / name).write_text(
                json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        manifest = [
            f"{digest(path)}  {path.relative_to(output).as_posix()}"
            for path in sorted(output.rglob("*"))
            if path.is_file()
        ]
        (output / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(
        f"{report['status']}: {report['records']} records, {report['failed_records']} failed records"
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
