# SPDX-License-Identifier: Apache-2.0
"""Integrity and scientific certificate checks for reviewed public evidence."""

import copy
import json
from pathlib import Path

import pytest

from .review import (
    discrete,
    exact_review,
    plus_i_certificate,
    validate_measurements,
)
from .run import PAPER_SHA256, ROOT, digest

pytestmark = pytest.mark.cpu
RESULTS = ROOT / "docs/papers/2612.13949v1/results"


def load(name):
    return json.loads((RESULTS / name).read_text())


def test_evidence_hashes_pairing_and_privacy():
    manifest = (RESULTS / "SHA256SUMS").read_text().splitlines()
    names = []
    for line in manifest:
        expected, name = line.split("  ")
        assert Path(name).name == name
        assert digest(RESULTS / name) == expected
        names.append(name)
    assert set(names) == {
        "cpu-f64.json",
        "gpu-f64.json",
        "gpu-f32.json",
        "cpu-wide-f64.json",
        "cpu-grid-f64.json",
        "review.json",
    }
    review = load("review.json")
    assert review["reviewed_pdf_sha256"] == PAPER_SHA256
    assert review["review_source_sha256"] == digest(Path(__file__).with_name("review.py"))
    assert review["experiment_source_sha256"] == digest(Path(__file__).with_name("experiments.py"))
    cpu = load("cpu-f64.json")
    for label in ("gpu-f64", "gpu-f32"):
        gpu = load(label + ".json")
        assert gpu["compiled_gpu_calls"] == 818
        assert [c["input_sha256"] for c in cpu["cases"]] == [
            c["input_sha256"] for c in gpu["cases"]
        ]
        assert discrete(cpu["cases"]) == discrete(gpu["cases"])
    assert cpu["cases"] == load("gpu-f64.json")["cases"]
    for name in names:
        raw = (RESULTS / name).read_text()
        for unwanted in (
            "/home/",
            "/Users/",
            "/tmp/",
            "file://",
            "source_report_path",
            "elapsed_seconds",
        ):
            assert unwanted not in raw
    for label, entry in review["evidence"].items():
        evidence = load(entry["file"])
        assert evidence["source_report_sha256"] == entry["source_report_sha256"]
        assert validate_measurements(evidence["cases"], evidence["parameters"]["dtype"]) == {
            k: v for k, v in entry["review"].items() if k != "host_recomputed_exact_certificates"
        }


def test_exact_public_certificates():
    assert plus_i_certificate() == load("review.json")["plus_i_exact_certificate"]
    for label in ("cpu-f64", "cpu-wide-f64"):
        e = load(label + ".json")
        assert exact_review(e["cases"]) == e["review"]["host_recomputed_exact_certificates"]


def test_review_rejects_measurement_tampering():
    cases = copy.deepcopy(load("cpu-f64.json")["cases"])
    examples = next(c for c in cases if c["id"] == "examples")
    examples["examples"][0]["base"]["nullity"] = 1
    with pytest.raises(ValueError, match="nullity"):
        validate_measurements(cases, "float64")
