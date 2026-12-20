# SPDX-License-Identifier: Apache-2.0
"""Public evidence checks that need neither the private runs nor a device."""

import json
from pathlib import Path

import pytest

from . import experiments as ex
from . import review, run

pytestmark = pytest.mark.cpu
PACK = run.VALIDATION_ROOT / "docs/papers" / run.PAPER / "results/reviewed-v1"


def evidence():
    return json.loads((PACK / "evidence.json").read_text())


def test_manifest_and_measured_sources():
    assert {p.name for p in PACK.iterdir()} == {"SHA256SUMS", "evidence.json"}
    assert (PACK / "SHA256SUMS").read_text() == run.sha(
        PACK / "evidence.json"
    ) + "  evidence.json\n"
    data = evidence()
    assert data["report_sha256"] == review.REPORTS
    assert data["paper"] == run.PAPER
    info = data["provenance"]
    assert info["reviewed_pdf_sha256"] == run.PDF_SHA256
    assert info["gpu"]["kernel_abi"] == 5
    measured = info["source_sha256"]
    for name in ("__init__.py", "shell.py", "radix.py", "experiments.py", "run.py"):
        file = Path(__file__).parent / name
        assert run.sha(file) == measured[file.relative_to(run.VALIDATION_ROOT).as_posix()]


def test_coverage_and_residuals():
    data = evidence()
    for pair, (suffix, seed, samples) in zip(data["campaigns"], review.CAMPAIGNS, strict=True):
        p = pair["parameters"]
        assert (pair["pair"], p["seed"], p["samples"]) == (suffix, seed, samples)
        rows = data["shared"] + pair["cases"]
        assert [(r["case"], r.get("n", r.get("k"))) for r in rows] == ex.plan()
        for row in rows:
            assert row["passed"]
            if row["case"] == "schedule":
                # JSON serializes the printed table tuples as lists.
                assert row == json.loads(json.dumps(ex.schedule(row["n"])))
            elif row["case"] == "local":
                assert row == ex.local(row["k"])
            else:
                n = row["n"]
                x, y = ex.inputs(row["case"], n, seed, samples)
                assert len(x) == row["pairs"]
                assert ex.fingerprint(x, y) == row["input_sha256"]
                for key, m in row["measurements"].items():
                    assert m["outside"] == 0 and m["max_abs"] <= m["tolerance"]
                    if not key.endswith("float32"):
                        assert m["max_abs"] == 0
                        if key != "signs":
                            assert m["output_sha256"] == row["reference_sha256"]
                if row["case"] == "basis" and n >= 4:
                    assert row["omit_ties"]["differences"] == 6 * (n // 2 - 1)


def test_sign_reversals_match_reported_hashes():
    counts = dict.fromkeys(ex.STRESS, 0)
    for campaign in evidence()["campaigns"]:
        for row in campaign["cases"]:
            if row["case"] != "stress":
                continue
            witness = review.reversals(row, campaign["parameters"]["seed"])
            assert witness == row["replayed_sign_reversals"]
            counts[row["n"]] += len(witness)
            for key, m in row["gpu32"]["comparisons"].items():
                assert (
                    m["output_sha256"]
                    == row["measurements"][key.replace("vs_gpu32", "float32")]["output_sha256"]
                )
                assert m["max_abs"] <= m["tolerance"]
    assert counts == {64: 0, 256: 2, 1024: 10, 2048: 15}
