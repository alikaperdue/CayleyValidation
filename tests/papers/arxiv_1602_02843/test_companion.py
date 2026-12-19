"""CPU checks of paper reductions and evidence integrity (no device execution)."""

import hashlib
import json

import pytest

from . import experiments as ex
from .run import main

pytestmark = pytest.mark.cpu


def test_reduction_on_finite_claim_domain():
    for kind in range(8):
        for p in range(32):
            for q in range(32):
                assert ex.reduced_sign(p, q, kind) == ex.sign(p, q, kind), (kind, p, q)


def test_paper_experiments_and_dense_extension():
    records = list(ex.periodicity(3, 3, [8, 128], 4))
    records += list(ex.controls()) + list(ex.transpose_extension(4))
    records += list(ex.dense_cases("cpu", "float64", [3, 4], 3, 4))
    assert records and all(r["passed"] for r in records)


def test_fresh_reports_and_pdf_failure(tmp_path):
    output = tmp_path / "ok"
    args = [
        "--mode",
        "cpu",
        "--output",
        str(output),
        "--max-n",
        "1",
        "--samples",
        "1",
        "--widths",
        "8",
        "--levels",
        "3",
    ]
    assert main(args) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "passed"
    assert report["arithmetic"]["gpu_executed"] is False
    assert report["provenance"]["source_sha256"]
    assert str(tmp_path) not in (output / "report.json").read_text()
    digest = hashlib.sha256((output / "report.json").read_bytes()).hexdigest()
    assert (output / "SHA256SUMS").read_text() == f"{digest}  report.json\n"
    with pytest.raises(FileExistsError):
        main(args)
    bad = tmp_path / "wrong.pdf"
    bad.write_bytes(b"wrong version")
    failed = tmp_path / "failed"
    args[3] = str(failed)
    assert main(args + ["--paper", str(bad)]) == 1
    data = json.loads((failed / "report.json").read_text())
    assert data["errors"] == [{"stage": "provenance", "type": "ValueError"}]
    assert data["status"] == "error"
