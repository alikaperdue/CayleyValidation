# SPDX-License-Identifier: Apache-2.0
"""Check public evidence integrity and reject altered scientific certificates."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from .experiments import digest
from .review import compare, payload, validate_science

pytestmark = pytest.mark.cpu
PACK = Path(__file__).resolve().parents[3] / "docs/papers/2512.07210v4/results/reviewed-v2"


def read(name):
    return json.loads((PACK / (name + ".json")).read_text())


def test_public_checksums_and_measured_source_snapshots():
    listed = set()
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = (PACK / relative).resolve()
        assert path.is_relative_to(PACK.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        listed.add(relative)
    assert listed == {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    for name in ("cpu-f64", "gpu-f64", "gpu-f32", "cpu-scan", "gpu-scan", "cpu-d32"):
        report = read(name)
        for case in report["cases"]:
            assert digest(payload(case)) == case["scientific_sha256"]
        for source in (PACK / "source").glob("*.py"):
            assert (
                hashlib.sha256(source.read_bytes()).hexdigest()
                == report["provenance"]["source_sha256"]["validation/" + source.name]
            )
    assert (
        hashlib.sha256((PACK / "source/analysis-at-scan/review.py").read_bytes()).hexdigest()
        == read("cpu-scan")["provenance"]["source_sha256"]["validation/review.py"]
    )


def test_scientific_review_reproduces_published_findings():
    reports = {name: read(name) for name in ("cpu-f64", "gpu-f64", "gpu-f32")}
    scans = {name: read(name) for name in ("cpu-scan", "gpu-scan")}
    actual = compare(reports, read("cpu-d32"), scans)
    expected = read("review")
    assert actual == {k: v for k, v in expected.items() if k != "original_report_sha256"}
    for name in (*reports, *scans, "cpu-d32"):
        assert read(name)["original_report_sha256"] == expected["original_report_sha256"][name]


@pytest.mark.parametrize("corruption", ["null_vector", "witness", "random_stream", "metric"])
def test_semantic_review_rejects_corrupted_measurements(corruption):
    report = copy.deepcopy(read("cpu-f64"))
    if corruption == "null_vector":
        report["cases"][2]["trials"][0]["basis"][0][1][1] += 1
    elif corruption == "witness":
        report["cases"][3]["trials"][0]["infinitesimal_witness"]["lhs_vector"][0] += 1
    elif corruption == "random_stream":
        report["cases"][3]["trials"][0]["random_inputs"]["x"][0][0] += 1
    else:
        report["cases"][3]["trials"][0]["random_residual"]["max_abs"] += 1
    # Rehash the tampered case: semantic checks must reject it independently.
    for case in report["cases"]:
        case["scientific_sha256"] = digest(payload(case))
    with pytest.raises(ValueError):
        validate_science(report)


def test_review_rejects_listed_basis_dependency_corruption():
    from .review import rotation_algebra

    case = copy.deepcopy(read("cpu-f64")["cases"][3])
    case["Theorem8_dependencies_in_list_order"][0][0] += 1
    with pytest.raises(ValueError, match="dependency"):
        rotation_algebra(case)
