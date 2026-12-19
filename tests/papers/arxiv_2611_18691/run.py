# SPDX-License-Identifier: Apache-2.0
"""Fresh-directory report runner; expected scientific discrepancies are measurements."""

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

from .experiments import EXPERIMENTS, Engine

PAPER = "2611.18691v1"
PAPER_SHA256 = "92349cfc6d0325fed1b637ed7e0bd1595c77e9af63f09ff59fff31bb01373178"
DEFAULT_MODULI = [2, 3, 4, 5, 8, 9, 16, 25, 32, 64]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity(root):
    def git(*args):
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None

    # Never record remotes, usernames, absolute paths, status filenames or environment.
    return dict(
        head=git("rev-parse", "HEAD"), tracked_changes=bool(git("diff", "HEAD", "--name-only"))
    )


def provenance():
    validation = Path(__file__).resolve().parents[3]
    kernel = Path(ck.__file__).resolve().parent
    sources = {}
    for root, label, files in [
        (
            validation,
            "validation",
            list(Path(__file__).parent.glob("*.py"))
            + [
                validation / "tests/__init__.py",
                validation / "tests/support/gpu_support.py",
                validation / "pyproject.toml",
            ],
        ),
        (kernel.parent, "kernel", list(kernel.glob("*.py"))),
    ]:
        for file in sorted(files):
            sources[f"{label}/{file.relative_to(root).as_posix()}"] = digest(file)
    library = ck.library_path()
    if library and Path(library).is_file():
        sources["kernel/native_library"] = digest(Path(library))
    spec = importlib.util.find_spec("cayley_kernel_rust")
    if spec and spec.origin and Path(spec.origin).is_file():
        sources["kernel/rust_extension"] = digest(Path(spec.origin))
    return dict(
        validation=git_identity(validation),
        kernel=git_identity(kernel.parent),
        source_sha256=sources,
    )


def json_numeric(value):
    """Convert NumPy numbers without stringifying unsupported report objects."""
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    raise TypeError(f"Unsupported report value type: {type(value).__name__}")


def save(output, report):
    # Atomic snapshots preserve completed cases if a later case is interrupted.
    payload = json.dumps(report, indent=2, allow_nan=False, default=json_numeric) + "\n"
    temp = output / "results.json.tmp"
    temp.write_text(payload)
    temp.replace(output / "results.json")
    (output / "SHA256SUMS").write_text(f"{digest(output / 'results.json')}  results.json\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--precision", choices=["float64", "float32"], default="float64")
    parser.add_argument("--seed", type=int, default=261118691)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--moduli", type=int, nargs="+", default=DEFAULT_MODULI)
    parser.add_argument("--detunings", type=float, nargs="+", default=[1e-1, 1e-2, 1e-3, 1e-4])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--paper", type=Path, help="Optional local PDF, hash checked; path never reported"
    )
    args = parser.parse_args(argv)
    if args.samples < 1 or any(q < 2 for q in args.moduli):
        parser.error("positive samples and moduli >=2 required")
    if not all(np.isfinite(d) and d > 0 for d in args.detunings):
        parser.error("detunings must be finite and positive")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.backend == "cpu" and args.precision != "float64":
        parser.error("CK CPU computes float64; request float64")
    # mkdir(exist_ok=False) is the overwrite guard, including concurrent invocations.
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("output exists; choose a fresh directory")
    report = dict(
        schema_version=1,
        paper=PAPER,
        reviewed_pdf_sha256=PAPER_SHA256,
        parameters={k: v for k, v in vars(args).items() if k not in ("output", "paper")},
        execution_status="running",
        experiments=[],
        precision_note="CPU CK float64; GPU CK selected real precision; host Fourier/SVD complex128",
        host_work="PRNG, phases, Fourier matrices, reductions, eigenvalues, SVD, report writing; GPU products return to host",
        scientific_scope="Finite probes; passing controls or discrepancy regressions do not confirm all printed claims",
    )
    start = time.perf_counter()
    save(args.output, report)
    engine = None
    try:
        report["tolerances"] = dict(
            base=3e-10 if args.precision == "float64" else 3e-4,
            control_rule="base * max(1, recorded scale); per-control values saved",
            pole_detection_rule="abs(denominator) <= 100 * base",
            scientific_discrepancy_rule="inspect measured residual against base and conditioning; not execution status",
        )
        report["provenance"] = provenance()
        report["software"] = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "kernel_distribution": importlib.metadata.version("cayley_kernel"),
            "cpu_backend": ck.cpu_backend(),
        }
        if args.paper:
            report["supplied_pdf_sha256"] = digest(args.paper)
            if report["supplied_pdf_sha256"] != PAPER_SHA256:
                raise ValueError("paper_hash_mismatch")
        engine = Engine(args.backend, args.precision)
        if args.backend == "gpu":
            props = ck.cp.cuda.runtime.getDeviceProperties(ck.cp.cuda.Device().id)
            name = props["name"]
            report["gpu"] = dict(
                model=name.decode() if isinstance(name, bytes) else name,
                cupy=ck.cp.__version__,
                abi=ck.abi_version(),
                runtime=ck.cp.cuda.runtime.runtimeGetVersion(),
                driver=ck.cp.cuda.runtime.driverGetVersion(),
            )
        for name, experiment in EXPERIMENTS.items():
            first = len(engine.checks)
            case_start = time.perf_counter()
            record = dict(id=name, status="running")
            report["experiments"].append(record)
            save(args.output, report)
            try:
                record["measurements"] = experiment(engine, args)
                record["status"] = "completed"
            except Exception as exc:
                # No raw exception text/traceback: libraries may embed local paths.
                record.update(
                    status="error",
                    error_type=type(exc).__name__,
                    error_code="experiment_failed_inspect_controls_or_rerun_locally",
                )
            record["controls"] = engine.checks[first:]
            record["seconds"] = time.perf_counter() - case_start
            save(args.output, report)
            print(f"{name}: {record['status']}", flush=True)
        report["execution_status"] = (
            "completed"
            if all(r["status"] == "completed" for r in report["experiments"])
            else "failed"
        )
    except (Exception, KeyboardInterrupt) as exc:
        report.update(
            execution_status="failed",
            setup_or_interrupt_error=type(exc).__name__,
            error_code="setup_or_interruption_no_cpu_fallback",
        )
    report["engine_real_product_calls"] = engine.calls if engine else 0
    report["seconds"] = time.perf_counter() - start
    save(args.output, report)
    print(f"Report: {args.output / 'results.json'}")
    return 0 if report["execution_status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
