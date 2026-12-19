# SPDX-License-Identifier: Apache-2.0
"""Fresh-directory report runner. CPU never requires a GPU; GPU never falls back."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PAPER_SHA256 = "ffde9fff35f7d02c4e71b196e150936ae07e7c5fcd6e410e452d1b32122027e9"
ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head(root):
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
    return p.stdout.strip() if p.returncode == 0 else None


def provenance(ck):
    kernel = Path(ck.__file__).resolve().parents[1]
    own = sorted(Path(__file__).parent.glob("*.py")) + [ROOT / "tests/__init__.py"]
    engine = sorted((kernel / "CayleyKernel").glob("*.py"))
    engine += sorted((kernel / "cuda").rglob("*.cu")) + sorted((kernel / "cuda").rglob("*.h"))
    for name in ("Makefile", "pyproject.toml", "setup.py"):
        if (kernel / name).is_file():
            engine.append(kernel / name)
    data = {
        "validation_head": git_head(ROOT),
        "kernel_head": git_head(kernel),
        "source_sha256": {"validation/" + p.relative_to(ROOT).as_posix(): digest(p) for p in own},
        "python": platform.python_version(),
        "kernel_version": ck.__version__,
        "cpu_backend": ck.cpu_backend(),
    }
    data["source_sha256"].update(
        {"kernel/" + p.relative_to(kernel).as_posix(): digest(p) for p in engine}
    )
    # A modified worktree is identified by content hashes, not HEAD alone.
    import CayleyKernel._cpu as cpu

    if cpu._native is not None:
        data["cpu_native_sha256"] = digest(Path(cpu._native.__file__))
    return data


def clean_json(obj):
    if isinstance(obj, np.bool_):
        obj = bool(obj)
    elif isinstance(obj, np.integer):
        obj = int(obj)
    elif isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    return obj


def save_checkpoint(output, report):
    """Atomically save parameters/provenance before work and after each group.

    The JSONL stream remains the authoritative incremental record if a hard
    kill occurs midway through a group. Only final reports have SHA256SUMS.
    """
    temporary = output / "report.json.tmp"
    temporary.write_text(
        json.dumps(clean_json(report), indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    temporary.replace(output / "report.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="fresh directory under validation-output/"
    )
    parser.add_argument("--paper", type=Path, help="optional local PDF; only digest is saved")
    parser.add_argument("--seed", type=int, default=260911588)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--max-level", type=int, default=8)
    parser.add_argument("--exact-level", type=int, default=5)
    parser.add_argument(
        "--dtype", choices=("float32", "float64", "complex64", "complex128"), default="float64"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.exact_level <= args.max_level <= 12 or args.samples < 1 or args.seed < 0:
        parser.error(
            "require 1 <= exact-level <= max-level <= 12, positive samples, nonnegative seed"
        )
    output = args.output.resolve()
    if (
        not output.is_relative_to(ROOT / "validation-output")
        or output == ROOT / "validation-output"
    ):
        parser.error("output must be a child directory of validation-output/")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)  # Never modify an earlier run, even an incomplete one.
    report = {
        "schema": "cayley-validation/2609.11588v4/1",
        "campaign_protocol": 2,
        "paper_id": "2609.11588v4",
        "reviewed_pdf_sha256": PAPER_SHA256,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {k: v for k, v in vars(args).items() if k not in ("output", "paper")},
        "records": [],
        "groups_completed": [],
        "failures": [],
        "complete": False,
    }
    stage = "imports"
    save_checkpoint(output, report)
    (output / "measurements.jsonl").touch(exist_ok=False)
    try:
        import CayleyKernel as ck

        from . import experiments

        report["provenance"] = provenance(ck)
        report["provenance"]["numpy"] = np.__version__
        stage = "paper_identity"
        report["local_pdf_verified"] = args.paper is not None
        if args.paper is not None:
            report["supplied_pdf_sha256"] = digest(args.paper)
            if report["supplied_pdf_sha256"] != PAPER_SHA256:
                raise ValueError("PDF identity mismatch")
        stage = "backend_prerequisites"
        if args.backend == "gpu":
            if ck.cp is None or not ck.loaded():
                raise RuntimeError("GPU runtime or compiled kernel unavailable")
            cp = ck.cp
            if cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("GPU unavailable")
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            name = props["name"]
            report["gpu"] = {
                "name": name.decode() if isinstance(name, bytes) else str(name),
                "cupy": cp.__version__,
                "runtime_version": cp.cuda.runtime.runtimeGetVersion(),
                "driver_version": cp.cuda.runtime.driverGetVersion(),
                "abi": ck.abi_version(),
                "compiled_kernel_sha256": digest(Path(ck.library_path())),
                "host_work": "fixtures, all paper QL schedules, exact/CPU references, metrics; device runs only CK.multiply",
                "device_input_identity": "little-endian dtype/shape/bytes SHA-256 after host readback; excluded from timing",
            }
        save_checkpoint(output, report)
        groups = [
            ("leaf", experiments.leaf_cases),
            ("counts", lambda: experiments.count_cases(args.max_level)),
            ("parameters", lambda: experiments.parameter_cases(args.seed, args.samples)),
            ("rings", lambda: experiments.ring_cases(args.seed, args.samples)),
            (
                "numerics",
                lambda: experiments.numeric_cases(
                    args.seed,
                    args.samples,
                    args.max_level,
                    args.exact_level,
                    args.dtype,
                    args.backend,
                ),
            ),
        ]
        for stage, call in groups:
            try:
                # Save each emitted measurement immediately, even on later exceptions.
                for row in call():
                    row = clean_json(row)
                    serialized = json.dumps(row, allow_nan=False, sort_keys=True)
                    with (output / "measurements.jsonl").open("a") as stream:
                        stream.write(serialized + "\n")
                    report["records"].append(row)
                report["groups_completed"].append(stage)
            except Exception as exc:
                report["failures"].append({"stage": stage, "exception_type": type(exc).__name__})
            save_checkpoint(output, report)
        stage = "source_stability"
        if provenance(ck) != {k: v for k, v in report["provenance"].items() if k != "numpy"}:
            raise RuntimeError("source changed during run")
        if (
            args.backend == "gpu"
            and digest(Path(ck.library_path())) != report["gpu"]["compiled_kernel_sha256"]
        ):
            raise RuntimeError("compiled kernel changed during run")
        report["complete"] = len(report["groups_completed"]) == len(groups)
    except (Exception, KeyboardInterrupt) as exc:
        # Exception strings/tracebacks may contain personal paths; do not serialize them.
        report["failures"].append({"stage": stage, "exception_type": type(exc).__name__})
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    counts = Counter(r["case"] for r in report["records"])
    failed = sum(not r["passed"] for r in report["records"])
    report["summary"] = {
        "measurements": len(report["records"]),
        "failed_measurements": failed,
        "case_counts": dict(counts),
        "status": "passed"
        if report["complete"] and not failed and not report["failures"]
        else "failed",
    }
    # Empty JSONL still exists for prerequisite failures.
    (output / "measurements.jsonl").touch(exist_ok=True)
    save_checkpoint(output, report)
    (output / "SHA256SUMS").write_text(
        "".join(
            f"{digest(output / name)}  {name}\n" for name in ("report.json", "measurements.jsonl")
        )
    )
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
