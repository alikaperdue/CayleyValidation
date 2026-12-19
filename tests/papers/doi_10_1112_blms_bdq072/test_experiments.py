# SPDX-License-Identifier: Apache-2.0
"""Implementation controls for paper constraints and safe reporting; no kernel tests."""

import json

import numpy as np
import pytest

from .experiments import Engine, analyse, make_frame, records
from .run import PAPER_SHA256, digest, main

pytestmark = pytest.mark.cpu


def test_joint_dependency_is_not_hidden_by_pairwise_rank():
    r = next(records("pairwise_control", Engine("cpu", "float64"), [4], 4, 1, 981))
    assert all(r["checks"].values())
    assert r["measurements"]["combined"]["rank"] < r["measurements"]["sum_individual_ranks"]


def test_admissible_frame_and_duplicate_negative_control():
    engine = Engine("cpu", "float64")
    frame, _ = make_frame(4, 4, 981, 0)
    m = analyse(frame, 16, engine)
    assert m["combined"]["rank"] == 64
    assert m["fibre_dimension"] == 0
    assert m["frame_orthogonality_residual"] < m["identity_tolerance"]
    duplicate = np.pad(frame[0], ((0, 0), (0, 1)))
    bad = analyse([frame[0], duplicate], 16, engine)
    assert bad["combined"]["rank"] == 16
    assert bad["pairs"][0]["intersection_dimension"] == 16


def test_omission_control_and_rank_sphere_distinction():
    e = Engine("cpu", "float64")
    r = next(records("omission", e, [4], 4, 1, 981))
    assert all(r["checks"].values())
    dims = list(records("dimensions", e, [4], 4, 1, 981))
    assert len(dims) == 38
    assert all(all(r["checks"].values()) for r in dims)
    m = next(r["measurements"] for r in dims if r["n"] == 12)
    assert (m["q2_vector_rank"], m["q2_sphere_dimension"]) == (256, 255)


def test_input_identity_reproducible():
    a, _ = make_frame(4, 3, 981, 0)
    b, _ = make_frame(4, 3, 981, 0)
    c, _ = make_frame(4, 3, 982, 0)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_report_freshness_checksums_and_failure_privacy(tmp_path, monkeypatch):
    from . import run

    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    output = tmp_path / "good"
    args = ["--backend", "cpu", "--samples", "1", "--rows", "4", "--output", str(output)]
    assert main(args) == 0
    original = (output / "report.json").read_bytes()
    with pytest.raises(SystemExit):
        main(args)
    assert (output / "report.json").read_bytes() == original
    for line in (output / "SHA256SUMS").read_text().splitlines():
        h, name = line.split()
        assert digest(output / name) == h
    failure = tmp_path / "failure"
    paper = tmp_path / "private-name.pdf"
    paper.write_bytes(b"wrong pdf")
    assert main(["--backend", "cpu", "--paper", str(paper), "--output", str(failure)]) == 1
    report = json.loads((failure / "report.json").read_text())
    assert report["state"] == "error"
    assert report["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256
    assert str(tmp_path) not in (failure / "report.json").read_text()
    assert "private-name" not in (failure / "report.json").read_text()


def test_gpu_requirements_fail_without_host_fallback(monkeypatch):
    from tests.support import gpu_support

    def unavailable():
        raise gpu_support.GPUUnavailable("required_device_unavailable")

    monkeypatch.setattr(gpu_support, "device_count", unavailable)
    with pytest.raises(gpu_support.GPUUnavailable):
        Engine("gpu", "float64")


def test_reject_output_outside_validation_root(tmp_path):
    with pytest.raises(SystemExit):
        main(["--backend", "cpu", "--output", str(tmp_path / "outside")])
    assert not (tmp_path / "outside").exists()


def test_fp32_control_report_serialization_without_gpu(tmp_path):
    """Exercise FP32 scalar metadata on host; this is not a GPU measurement."""
    from .run import write_report

    host = Engine("cpu", "float64")
    # Only the tolerance follows FP32; orbit products remain CPU FP64.
    host.dtype = np.dtype("float32")
    omission = next(records("omission", host, [4], 4, 1, 981))
    report = {"state": "complete", "records": [omission]}
    write_report(tmp_path, report)
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["records"][0]["measurements"]["tolerance"] == float(
        64 * np.finfo(np.float32).eps * 16
    )
    assert all(saved["records"][0]["checks"].values())
