# SPDX-License-Identifier: Apache-2.0
"""Save a fresh pruned Walsh campaign with per-case checkpoints."""

import argparse
import hashlib
import importlib.util
import json
import platform
import re
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from tests import KERNEL_ROOT
from tests.support import gpu_support
from tests.support.provenance import VALIDATION_ROOT, source_provenance

from . import experiments as ex

PAPER = "cd-pruned-walsh"
PDF_SHA256 = "b2010720f1bb52edba07d5e8bf6e70022adfccf3fdc8f9178bd09d152b927cc6"
OUTPUT = VALIDATION_ROOT / "validation-output" / PAPER
DEFAULT_SEED = 20261201


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(backend):
    local = Path(__file__).parent
    files = [
        local / name for name in ("__init__.py", "run.py", "experiments.py", "shell.py", "radix.py")
    ]
    files += [
        VALIDATION_ROOT / "tests" / name
        for name in (
            "__init__.py",
            "papers/__init__.py",
            "support/__init__.py",
            "support/gpu_support.py",
            "support/provenance.py",
        )
    ]
    files += [KERNEL_ROOT / "CayleyKernel" / name for name in ("__init__.py", "_cpu.py")]
    result = source_provenance(files)
    result.update(
        reviewed_pdf_sha256=PDF_SHA256,
        python=platform.python_version(),
        numpy=np.__version__,
        kernel_version=ck.__version__,
    )
    if backend == "cpu":
        result["cpu_backend"] = ck.cpu_backend()
        if ck.cpu_backend() == "rust":
            result["cpu_binary_sha256"] = sha(importlib.util.find_spec("cayley_kernel_rust").origin)
    return result


def checkpoint(output, report):
    temp = output / "report.partial.json"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path = output / "report.json"
    temp.replace(path)
    (output / "SHA256SUMS").write_text(sha(path) + "  report.json\n", encoding="ascii")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument(
        "--run", required=True, help="New directory name below validation-output/cd-pruned-walsh/"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument(
        "--paper", type=Path, help="Check local source PDF against reviewed SHA-256"
    )
    args = parser.parse_args(argv)
    if args.seed < 0 or args.samples < 1:
        parser.error("require nonnegative seed and positive samples")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        parser.error("use letters, digits, underscores or hyphens for the run name")
    if OUTPUT.resolve() != OUTPUT:
        parser.error("refusing redirected output directory")
    output = OUTPUT / args.run
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("run exists, choose a fresh name")
    report = dict(
        schema=1,
        paper=PAPER,
        state="running",
        parameters=dict(
            backend=args.backend,
            seed=args.seed,
            samples=args.samples,
            plan=ex.plan(),
            radices=ex.RADICES,
            rng="PCG64([seed, N, int(stress)])",
            dense_range=[-3, 3],
            stress="x integer [-4095,4095]/4096, y=conj(x)+e1/4096",
            precision="float64, also float32 shell stress and GPU stress reference",
            reference="CK cpu_multiply"
            if args.backend == "cpu"
            else "compiled CK multiply on CuPy arrays",
            host="generation, all paper circuits, coefficient and count audits, comparisons",
            product="x*y in input order, no chained products",
            tolerance="0 except stress: 32 eps log2(N) max_batch(||x||2 ||y||2)",
        ),
        provenance={},
        results=[],
        failures=[],
    )
    checkpoint(output, report)
    step = "provenance"
    try:
        info = report["provenance"] = provenance(args.backend)
        if args.paper:
            step = "pdf"
            info["supplied_pdf_sha256"] = sha(args.paper)
            if info["supplied_pdf_sha256"] != PDF_SHA256:
                raise ValueError("PDF checksum mismatch")
        if args.backend == "gpu":
            step = "cuda_device"
            gpu_support.device_count()
            step = "compiled_kernel"
            gpu_support.check_compiled_kernel()
            info.update(
                cupy=ck.cp.__version__,
                cuda_runtime=ck.cp.cuda.runtime.runtimeGetVersion(),
                compute_capability=ck.cp.cuda.Device().compute_capability,
                kernel_abi=ck.abi_version(),
                library_sha256=sha(ck.library_path()),
            )
        for case, size in ex.plan():
            step = [case, size]
            if case == "schedule":
                row = ex.schedule(size)
            elif case == "local":
                row = ex.local(size)
            else:
                row = ex.products(case, size, args.backend, args.seed, args.samples)
            report["results"].append(row)
            if not row["passed"]:
                report["failures"].append(dict(step=step, reason="check"))
            checkpoint(output, report)
    except Exception as exc:
        # Tracebacks and driver messages can contain paths or machine identifiers.
        report["failures"].append(dict(step=step, reason=type(exc).__name__))
    report["state"] = "failed" if report["failures"] else "complete"
    checkpoint(output, report)
    print(
        report["state"],
        Path("validation-output") / PAPER / args.run / "report.json",
        report["failures"],
    )
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
