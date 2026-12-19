# SPDX-License-Identifier: Apache-2.0
"""Protect scientific review and curated evidence; no GPU experiments."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from . import review, run
from .test_companion import small_args

pytestmark = pytest.mark.cpu
PACK = (
    Path(__file__).resolve().parents[3] / "docs/papers" / run.PAPER_ID / "results/reviewed-20261211"
)


@pytest.fixture(scope="module")
def measured_report(tmp_path_factory):
    directory = tmp_path_factory.mktemp("qtg-review")
    previous = run.OUTPUT_ROOT
    try:
        run.OUTPUT_ROOT = directory
        assert run.main(small_args(directory / "measured")) == 0
    finally:
        run.OUTPUT_ROOT = previous
    return json.loads((directory / "measured/report.json").read_text())


def test_complete_small_report_review(measured_report):
    review.validate_report(measured_report)


@pytest.mark.parametrize(
    "corruption", ["coverage", "input", "summary", "exponent", "frequency", "certificate", "counts"]
)
def test_review_rejects_corrupted_science(measured_report, corruption):
    r = copy.deepcopy(measured_report)
    blocks = {b["id"]: b for b in r["cases"]}
    if corruption == "coverage":
        blocks["statistics"]["rows"].pop()
    elif corruption == "input":
        blocks["statistics"]["rows"][0]["input_sha256"] = "0" * 64
    elif corruption == "summary":
        row = next(x for x in blocks["statistics"]["rows"] if x["type"] == "summary")
        row["statistics"]["norm_ratio"]["mean"] += 0.1
    elif corruption == "exponent":
        blocks["trajectories"]["rows"][0]["finite_time_tangent_exponent"] += 0.01
    elif corruption == "frequency":
        blocks["operators"]["rows"][0]["leading_eigenvalue_frequencies"][0] += 0.02
    elif corruption == "certificate":
        blocks["zero_search"]["rows"][0]["exact_integer_product"] = {"0": 17}
    elif corruption == "counts":
        r["product_counts"]["compiled_gpu_calls"] = 1
    with pytest.raises(ValueError):
        review.validate_report(r)


def test_public_pack_hashes_sources_and_pairing():
    listed = set()
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        path = (PACK / relative).resolve()
        assert path.is_relative_to(PACK.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        listed.add(relative)
    assert listed == {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    reports = {label: json.loads((PACK / (label + ".json")).read_text()) for label in review.LABELS}
    saved = json.loads((PACK / "review.json").read_text())
    assert review.compare_reports(reports) == saved["comparisons"]
    for label, report in reports.items():
        assert report["original_report_sha256"] == saved["original_report_sha256"][label]
        for case in report["cases"]:
            copied = dict(case)
            digest = copied.pop("scientific_sha256")
            assert review.canonical_sha(copied) == digest
            assert len(case["rows"]) == case["row_count"] == saved["row_counts"][label][case["id"]]
        for name, digest in report["provenance"]["source_sha256"].items():
            if name.startswith("guide/") or name == "kernel/compiled_gpu_binary":
                continue
            assert hashlib.sha256((PACK / "source" / name).read_bytes()).hexdigest() == digest
        assert "/home/" not in (PACK / (label + ".json")).read_text()
