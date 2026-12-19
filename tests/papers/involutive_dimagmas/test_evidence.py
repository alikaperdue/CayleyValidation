# SPDX-License-Identifier: Apache-2.0
"""Public evidence integrity and paper conclusions; no raw reports or GPU needed."""

import hashlib
import json
from pathlib import Path

import pytest

from .review import TAGS, assess
from .run import PAPER_ID, ROOT

pytestmark = pytest.mark.cpu
PACK = ROOT / "docs/papers" / PAPER_ID / "results/reviewed-v1"


def test_evidence_hashes_and_measured_sources():
    listed = set()
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = PACK / name
        assert path.resolve().is_relative_to(PACK.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        assert name not in listed
        listed.add(name)
    assert listed == {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    manifest = json.loads((PACK / "manifest.json").read_text())
    assert len(manifest["retained_execution_sources"]) == 26
    for label, expected in manifest["retained_execution_sources"].items():
        assert hashlib.sha256((PACK / "source" / label).read_bytes()).hexdigest() == expected
    # These are the measured scientific implementation and runner, unchanged in Stage 2.
    for name in ("experiments.py", "run.py"):
        assert (
            hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            == manifest["retained_execution_sources"]["validation/" + name]
        )


def test_public_measurements_reproduce_review():
    reports = {tag: json.loads((PACK / f"{tag}.json").read_text()) for tag in TAGS}
    actual = assess(reports)
    assert actual == json.loads((PACK / "analysis.json").read_text())
    assert actual["rows_per_run"] == 687
    classical = reports["cpu-f64"]["cases"][1]["rows"]
    unit = next(r for r in classical if r["label"] == "unit_witness")
    assert unit["lhs"] == [0.0, 2.0] and unit["rhs"] == [1.0, 0.0]
    closure = actual["min_zero_domain_closure_counterexample"]
    assert min(closure["f"]) == min(closure["T_f"]) == 0
    assert closure["minimum_of_sum"] == closure["minimum_of_max"] == 5
    assert closure["T_squared_of_sum"] != closure["f_plus_T_f"]
