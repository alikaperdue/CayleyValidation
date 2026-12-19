"""Write a fresh, path-free machine-readable investigation report, even on failure."""

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from tests import KERNEL_ROOT
from tests.papers.arxiv_1707_07318v4.experiments import Products, dense_cases, exact_cases

ROOT = Path(__file__).resolve().parents[3]
PAPER_SHA256 = "c6d8b6d37f474aa0dcef33397ecb12068302b6101566dd0b6c4ffa800a094fd0"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def provenance():
    files = list(Path(__file__).parent.glob("*.py"))
    files += [ROOT / "tests" / "__init__.py"]
    files += list((ROOT / "tests/support").glob("*.py"))
    files += [
        ROOT / "tests/papers/desktop_batch" / name
        for name in ("shuffle.py", "common.py", "test_1707_07318v4.py")
    ]
    hashes = {"validation/" + p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    for p in sorted((KERNEL_ROOT / "CayleyKernel").glob("*.py")):
        hashes["kernel/" + p.relative_to(KERNEL_ROOT).as_posix()] = digest(p)
    for name in ("cuda/cuda_kernel.cu", "cuda/amd_kernel.cu", "Makefile", "pyproject.toml"):
        p = KERNEL_ROOT / name
        if p.is_file():
            hashes["kernel/" + name] = digest(p)
    if ck.cpu_backend() == "rust":
        spec = importlib.util.find_spec("cayley_kernel_rust")
        if spec is not None and spec.origin and Path(spec.origin).is_file():
            hashes["kernel/selected-cpu-native-binary"] = digest(Path(spec.origin))
    return dict(
        validation_git=git(ROOT, "rev-parse", "HEAD"),
        kernel_git=git(KERNEL_ROOT, "rev-parse", "HEAD"),
        validation_dirty=bool(git(ROOT, "status", "--porcelain")),
        kernel_dirty=bool(git(KERNEL_ROOT, "status", "--porcelain")),
        source_sha256=hashes,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--precision", choices=("float32", "float64"), default="float64")
    parser.add_argument("--seed", type=int, default=170707318)
    parser.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--cutoff", type=int, default=64)
    parser.add_argument("--max-bit", type=int, default=6)
    parser.add_argument("--output", required=True, help="Fresh directory below validation-output/")
    parser.add_argument("--paper", type=Path, help="Optional local PDF; only its hash is saved")
    args = parser.parse_args(argv)
    if (
        min(args.levels) < 3
        or max(args.levels) > 7
        or args.samples < 1
        or args.cutoff < 8
        or not 1 <= args.max_bit <= 9
    ):
        parser.error("require levels 3..7, samples>=1, cutoff>=8, max-bit 1..9")
    if args.mode == "cpu" and args.precision != "float64":
        parser.error("CayleyKernel CPU multiplication computes float64; use GPU for float32")
    output = (ROOT / args.output).resolve()
    if (
        not output.is_relative_to(ROOT / "validation-output")
        or output == ROOT / "validation-output"
    ):
        parser.error("output must be a fresh child directory of validation-output/")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema="bales-v4-stage1-1",
        paper_id="1707.07318v4",
        paper_sha256=PAPER_SHA256,
        parameters={k: v for k, v in vars(args).items() if k not in ("output", "paper")},
        versions=dict(
            python=platform.python_version(), numpy=np.__version__, kernel=ck.__version__
        ),
        provenance=provenance(),
        status="incomplete",
        records=[],
        failures=[],
    )
    code = 0
    try:
        if args.paper:
            report["supplied_paper_sha256"] = digest(args.paper)
            if report["supplied_paper_sha256"] != PAPER_SHA256:
                raise ValueError("PDF identity mismatch")
        engine = Products(args.mode, args.precision)
        report["execution"] = dict(
            cpu_backend=ck.cpu_backend() if args.mode == "cpu" else None,
            arithmetic="float64" if args.mode == "cpu" else args.precision,
            host_work="Exact sign enumeration, random inputs, reference contractions, report reductions; GPU mode runs recursive dense laws and quaternion leaves on device.",
        )
        if args.mode == "gpu":
            cp = engine.xp
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            name = props["name"]
            report["execution"].update(
                device_model=name.decode() if isinstance(name, bytes) else name,
                cupy=cp.__version__,
                cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                abi=ck.abi_version(),
                compiled_library_sha256=digest(Path(ck.library_path())),
            )
        report["records"].extend(exact_cases(args.cutoff, args.max_bit))
        report["records"].extend(dense_cases(engine, args.levels, args.samples, args.seed))
        report["kernel_leaf_calls"] = engine.calls
        for row in report["records"]:
            if row.get("status") == "fail" or (
                row.get("octonion_control") and row["nonzero_samples"]
            ):
                report["failures"].append(
                    dict(case=row["case"], kind=row.get("kind"), level=row.get("level"))
                )
        report["status"] = "failed" if report["failures"] else "complete"
        code = int(bool(report["failures"]))
    except Exception as exc:
        # Arbitrary exception messages can contain local paths or environment details.
        report["status"] = "error"
        report["failures"].append(
            dict(
                exception_type=type(exc).__name__,
                reason="Execution failed; check prerequisites and parameters. No CPU fallback is attempted.",
            )
        )
        print(f"Run failed: {type(exc).__name__}", file=sys.stderr)
        code = 2
    finally:
        report_path = output / "report.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (output / "SHA256SUMS").write_text(digest(report_path) + "  report.json\n")
        print(f"{output.relative_to(ROOT)}/report.json: {report['status']}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
