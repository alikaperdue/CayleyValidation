# SPDX-License-Identifier: Apache-2.0
"""Protocol-2 public evidence and adversarial integrity checks; no GPU calls."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from . import experiments, method, review
from . import review_campaign as audit

pytestmark = pytest.mark.cpu
PACK = Path(__file__).resolve().parents[3] / "docs/papers/2609.11588v4/results/campaign-20261210"


def public():
    return json.loads((PACK / "measurements.json").read_text())


def test_published_checksums_sources_and_reviewer_snapshot():
    listed = set()
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        path = PACK / name
        assert path.resolve().is_relative_to(PACK.resolve())
        assert review.sha(path) == checksum
        listed.add(name)
    assert listed == {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    data = public()
    for relative, checksum in data["provenance"]["source_sha256"].items():
        assert review.sha(PACK / "source" / relative) == checksum
    assert review.sha(PACK / "reviewer/review_campaign.py") == data["reviewer_source_sha256"]
    assert review.sha(Path(audit.__file__)) == data["reviewer_source_sha256"]


def test_public_pairing_fingerprints_and_recomputed_summaries():
    data = public()
    summary = json.loads((PACK / "summary.json").read_text())
    assert summary["total_records"] == 4036
    assert summary["device_comparisons"] == 348
    audit.reject_private_strings(data)
    for dtype in review.DTYPES:
        cpu, gpu = data["runs"][f"cpu-{dtype}"], data["runs"][f"gpu-{dtype}"]
        assert cpu["campaign_protocol"] == gpu["campaign_protocol"] == 2
        assert data["pair_verification"][dtype] == audit.verify_pair(cpu, gpu)
        assert cpu["records"] == [r for r in gpu["records"] if r["case"] != "6_gpu_vs_paper_ql"]
        for run in (cpu, gpu):
            keys = [review.identity(r) for r in run["records"]]
            assert len(keys) == len(set(keys))
            assert set(keys) == review.expected_identities(run["parameters"])
        expected = review.summarize(cpu, gpu)
        expected["accumulation_comparisons"] = audit.compare_accumulation(cpu)
        assert summary["by_dtype"][dtype] == expected


@pytest.mark.parametrize(
    "mutation", ["host", "device", "missing", "forged_pair", "metadata", "metric", "tolerance"]
)
def test_rejects_corrupted_pairing_or_metrics(mutation):
    data = public()
    cpu, gpu = copy.deepcopy((data["runs"]["cpu-float64"], data["runs"]["gpu-float64"]))
    host = next(r for r in cpu["records"] if "input_sha256" in r)
    device = next(r for r in gpu["records"] if r["case"] == "6_gpu_vs_paper_ql")
    if mutation == "host":
        host["input_sha256"] = "0" * 64
    elif mutation == "device":
        device["device_input_sha256"] = "0" * 64
    elif mutation == "missing":
        del device["device_input_sha256"]
    elif mutation == "forged_pair":
        # Self-consistent forged hashes still fail independent fixture replay.
        for row in cpu["records"] + gpu["records"]:
            if "input_sha256" in row:
                row["input_sha256"] = "0" * 64
            if "device_input_sha256" in row:
                row["device_input_sha256"] = "0" * 64
    elif mutation == "metadata":
        host["environment"] = {"TOKEN": "private"}
    elif mutation == "metric":
        host["eta"] *= 2
    elif mutation == "tolerance":
        host["tolerance"] *= 2
    with pytest.raises(ValueError):
        audit.verify_pair(cpu, gpu)


def test_published_witness_inputs_reproduce_recorded_host_errors():
    data = json.loads((PACK / "witnesses.json").read_text())
    for dtype, witness in data["by_dtype"].items():

        def decode(value):
            real = np.array([float.fromhex(v) for v in value["real_hex"]])
            imag = np.array([float.fromhex(v) for v in value["imag_hex"]])
            return (real + 1j * imag if np.dtype(dtype).kind == "c" else real).astype(dtype)

        a, b = decode(witness["left"]), decode(witness["right"])
        assert experiments.fixture_sha256(a, b) == witness["input_sha256"]
        exact = method.exact_product(a, b)
        for row in witness["variants"]:
            result = method.multiply(a, b, use_leaf=row["leaf"], mode=row["accumulation"])
            metrics = method.error_metrics(result, a, b, exact)
            for name, value in metrics.items():
                assert row[name] == pytest.approx(value, rel=1e-12, abs=0)
        assert max(row["relative_error"] for row in witness["variants"]) > 0.5


def test_publication_refuses_existing_directory(tmp_path):
    with pytest.raises(ValueError, match="already exists"):
        audit.publish(tmp_path / "absent-reports", tmp_path)
