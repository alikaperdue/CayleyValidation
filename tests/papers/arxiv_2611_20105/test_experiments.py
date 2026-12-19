# SPDX-License-Identifier: Apache-2.0
"""CPU paper claims and report integrity. No kernel or tower property tests."""

import json

import pytest
from sympy import Matrix

from .experiments import Engine, generators, run_level
from .run import main

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_paper_claims(n):
    record = run_level(Engine("cpu", "float64"), n, 261120105, 2)
    assert all(record["claim_checks"].values()), record["claim_checks"]


@pytest.mark.parametrize("n", range(6))
def test_generator_transcription(n):
    # Independent tensor-entry formula from p.6 and row scaling from Prop.3.8.
    d = 2**n
    h, p = generators(n)
    for matrix, ceil in ((h, True), (p, False)):
        expected = Matrix(
            d, d, lambda i, j: 2 ** ((n - int(i).bit_count() + int(ceil)) // 2) if j & i == j else 0
        )
        assert matrix == expected


def test_report_no_overwrite_and_hash_failure(tmp_path):
    output = tmp_path / "run"
    assert (
        main(["--backend", "cpu", "--levels", "1", "2", "--samples", "1", "--output", str(output)])
        == 0
    )
    original = (output / "report.json").read_bytes()
    report = json.loads(original)
    assert report["state"] == "passed"
    assert str(tmp_path) not in original.decode()
    with pytest.raises(SystemExit):
        main(["--backend", "cpu", "--output", str(output)])
    assert (output / "report.json").read_bytes() == original
    paper = tmp_path / "wrong.pdf"
    paper.write_bytes(b"wrong version")
    bad = tmp_path / "bad"
    assert main(["--backend", "cpu", "--paper", str(paper), "--output", str(bad)]) == 1
    assert json.loads((bad / "report.json").read_text())["state"] == "failed"


def test_modular_hnf_matches_unbounded_lattice_algorithm():
    from sympy.matrices.normalforms import hermite_normal_form

    from .experiments import hnf, product, rows

    h, p = generators(3)
    for a, b in ((h, h), (h, p), (p, h), (p, p)):
        g = Matrix([product(x, y) for x in rows(a) for y in rows(b)])
        assert hnf(g) == hermite_normal_form(g.T)


def test_gpu_prerequisite_failure_is_reported_without_fallback(tmp_path, monkeypatch):
    from . import run

    def unavailable(*args):
        raise RuntimeError("simulated unavailable prerequisite")

    monkeypatch.setattr(run, "Engine", unavailable)
    output = tmp_path / "gpu-unavailable"
    assert main(["--backend", "gpu", "--output", str(output)]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["state"] == "failed"
    assert report["levels"] == []
    assert report["failures"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("mismatch", [False, True])
def test_gpu_measurement_checkpoint_serialization_on_cpu(tmp_path, monkeypatch, dtype, mismatch):
    """Exercise GPU measurement/report plumbing with fabricated CPU arrays, no device."""
    import hashlib
    from types import SimpleNamespace

    import numpy as np

    from . import experiments
    from .run import write_report

    engine = Engine.__new__(Engine)
    engine.backend, engine.dtype = "gpu", dtype
    engine.replays, engine.calls = [], 0
    engine.cp = SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray)
    # The known product here is [1,1]. Only report handling is under test.
    fabricated = np.array([[1 + int(mismatch), 1]], dtype=dtype)
    monkeypatch.setattr(experiments.ck, "multiply", lambda a, b: fabricated)
    engine.products(Matrix([[1, 1]]), Matrix([[1, 0]]), "simulated-replay")
    measurement = engine.replays[0]
    assert type(measurement["tolerance_scaled"]) is float
    assert measurement["passed"] is (not mismatch)
    # Strict encoding verifies the producer emits ordinary JSON types itself.
    json.dumps(engine.replays, allow_nan=False)
    report = {
        "state": "running",
        "gpu_replays": engine.replays,
        "metadata": {"count": np.int64(1), "valid": np.bool_(True), "epsilon": np.finfo(dtype).eps},
    }
    write_report(tmp_path, report)
    report["state"] = "failed" if mismatch else "passed"
    write_report(tmp_path, report)
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["gpu_replays"] == engine.replays
    assert saved["state"] == report["state"]
    assert saved["metadata"]["count"] == 1
    assert saved["metadata"]["valid"] is True
    assert (
        hashlib.sha256((tmp_path / "report.json").read_bytes()).hexdigest()
        == (tmp_path / "SHA256SUMS").read_text().split()[0]
    )


def test_report_still_rejects_nonfinite_or_unknown_values(tmp_path):
    import numpy as np

    from .run import write_report

    for value in (np.float32("nan"), np.float32("inf")):
        with pytest.raises(ValueError):
            write_report(tmp_path, {"measurement": value})
    with pytest.raises(TypeError):
        write_report(tmp_path, {"measurement": object()})
