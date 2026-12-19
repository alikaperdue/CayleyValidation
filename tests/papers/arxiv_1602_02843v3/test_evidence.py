# SPDX-License-Identifier: Apache-2.0
"""Check public evidence without access to private reports or a GPU."""

import copy
import json
from pathlib import Path

import pytest

from . import review, run

pytestmark = pytest.mark.cpu
PACK = run.ROOT / "docs/papers/1602.02843v3/results/reviewed-campaign1"


def test_public_hashes_sources_and_recomputed_scientific_measurements():
    audit = review.check_public(PACK)
    assert sum(r["records"] for r in audit["runs"].values()) == 875
    assert audit["pairing"]["matched_fp64_inputs"] == 80
    assert audit["pairing"]["bitwise_equal_fp64_outputs"] == 80
    package = json.loads((PACK / "measurements.json").read_text())
    for report in package["runs"].values():
        for name in ("experiments.py", "run.py", "test_companion.py", "__init__.py"):
            assert (
                run.digest(Path(__file__).parent / name)
                == report["provenance"]["source_sha256"]["companion/" + name]
            )
    text = (PACK / "measurements.json").read_text()
    assert all(value not in text for value in ("/home/", "/tmp/", "alika@", "hostname", "environ"))


def test_review_rejects_changed_metrics_even_if_status_still_passes():
    package = json.loads((PACK / "measurements.json").read_text())
    report = copy.deepcopy(package["runs"]["gpu-f32"])
    item = next(r for r in report["records"] if r["parameters"].get("family") == "dynamic")
    item["residual"] = 0.0
    with pytest.raises(AssertionError, match="saved references"):
        review.validate_measurements(report)
