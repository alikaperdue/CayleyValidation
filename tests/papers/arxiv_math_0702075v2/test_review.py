# SPDX-License-Identifier: Apache-2.0
"""Public evidence integrity and rejection of corrupted scientific records."""

import copy
import json
from pathlib import Path

import pytest

from .review import RUNS, Reviewer, compare, sha

pytestmark = pytest.mark.cpu
PACK = (
    Path(__file__).resolve().parents[3] / "docs/papers/math-0702075v2/results/reviewed-2026-12-12"
)


def reports():
    out = {}
    review = json.loads((PACK / "review.json").read_text())
    for name in RUNS:
        r = json.loads((PACK / (name + ".json")).read_text())
        assert r["original_report_sha256"] == review["original_report_sha256"][name]
        # The extract omits process state and timing; completed intake is attested in review.json.
        r.update(schema_version=1, state="complete", failures=[])
        r["jobs_requested"] = [
            [c, n] for c in r["parameters"]["cases"] for n in r["parameters"]["levels"]
        ]
        r["jobs_completed"] = list(r["jobs_requested"])
        r["expected_row_counts"] = review["runs"][name]["case_counts"]
        out[name] = r
    return out


@pytest.fixture(scope="module")
def reviewer():
    return Reviewer()


def test_public_hash_inventory_and_source_snapshots():
    inventory = {}
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        file = (PACK / relative).resolve()
        assert file.is_relative_to(PACK.resolve())
        assert sha(file) == digest
        inventory[relative] = digest
    actual = {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file()
        and p.name != "SHA256SUMS"
        and not any(part in {"__pycache__", ".ruff_cache", ".pytest_cache"} for part in p.parts)
    }
    assert set(inventory) == actual
    result = json.loads((PACK / "review.json").read_text())
    for label, source in result["source_snapshots"].items():
        assert inventory[source["file"]] == source["sha256"]
        assert source["sha256"] == reports()["cpu-f64"]["provenance"]["source_sha256"][label]


def test_scientific_evidence_reproduces_without_gpu(reviewer):
    actual = compare(reports(), reviewer)
    saved = json.loads((PACK / "review.json").read_text())
    assert actual == {k: saved[k] for k in actual}
    assert reviewer.engine.gpu_calls == 0


@pytest.mark.parametrize(
    "corruption",
    ["missing_row", "input", "nullity", "kernel", "spectrum", "source", "resolution_flag"],
)
def test_corrupted_evidence_is_rejected(corruption, reviewer):
    data = copy.deepcopy(reports())
    r = data["cpu-f64"]
    if corruption == "missing_row":
        r["rows"].pop()
    elif corruption == "input":
        r["rows"][0]["inputs"]["a"][1] += 1
    elif corruption == "nullity":
        next(x for x in r["rows"] if x["case"] == "d_locus")["ann_B"]["exact_nullity"] += 1
    elif corruption == "kernel":
        next(x for x in r["rows"] if x["case"] == "d_locus")["ann_B"]["exact_kernel_basis_columns"][
            0
        ][0] = "1"
    elif corruption == "spectrum":
        next(x for x in r["rows"] if x["case"] == "sensitivity")["measurement"]["singular_values"][
            0
        ] += 1
    elif corruption == "source":
        data["gpu-f64"]["provenance"]["source_sha256"]["validation/experiments.py"] = "0" * 64
    else:
        next(x for x in r["rows"] if x["case"] == "sensitivity")[
            "represented_B_equals_zero_case"
        ] = False
    with pytest.raises(ValueError):
        compare(data, reviewer)
