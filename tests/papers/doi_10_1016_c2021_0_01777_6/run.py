# SPDX-License-Identifier: Apache-2.0
"""Run the deterministic companion and optionally write a provenance report."""

import argparse
import hashlib
import io
import json
import platform
import unittest
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from tests.support.provenance import KERNEL_ROOT, source_provenance

from . import test_ch13 as test_sections
from .algebra import norm_certificate

SOURCE = "Andrew J. Hanson, Visualizing More Quaternions, chapter 13 (Morgan Kaufmann, 2024)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for report and test log")
    parser.add_argument("--chapter", type=Path, help="Optional local chapter file to hash")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("output directory already exists")
    if args.chapter and not args.chapter.is_file():
        parser.error("chapter must be a readable file")

    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_sections.Chapter13)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    print(stream.getvalue(), end="")
    if args.output:
        sources = [
            Path(__file__).with_name(name)
            for name in (
                "__init__.py",
                "algebra.py",
                "run.py",
                "test_ch13.py",
                "test_ch13_cuda.py",
                "train.py",
            )
        ]
        sources += [
            KERNEL_ROOT / "CayleyKernel" / name
            for name in ("__init__.py", "_cpu.py", "_algebra.py")
        ]
        report = {
            "source": SOURCE,
            "chapter_sha256": hashlib.sha256(args.chapter.read_bytes()).hexdigest()
            if args.chapter
            else None,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "kernel_cpu_backend": ck.cpu_backend(),
            **source_provenance(sources),
            "seed": test_sections.SEED,
            "test_count": result.testsRun,
            "successful": result.wasSuccessful(),
            "norm_certificates": [norm_certificate(d) for d in (1, 2, 4, 8, 16)],
        }
        args.output.mkdir(parents=True)
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output / "test-output.txt").write_text(stream.getvalue())
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
