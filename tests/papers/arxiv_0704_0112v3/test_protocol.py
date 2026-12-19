"""Checks of the companion's evidence pipeline and nontrivial paper controls."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from . import model as m
from . import run

pytestmark = pytest.mark.cpu


def test_dyadic_perturbation_survives_sparse_assembly():
    # A paper DMZ fixture and a perturbed slope: guard against truncating a
    # fractional residual to integer zero in the companion's reference path.
    a, b = m.dyad(5, 1, 2), m.dyad(5, 1, 8, -1)
    assert not m.product(a, b)
    b[max(b)] += 2**-10
    residual = m.product(a, b)
    assert residual
    assert max(abs(x) for x in residual.values()) == 2**-10


def test_literal_and_proposed_recipes_stay_separate():
    # A discrepancy regression supports the distinction, not the printed claim.
    pairs = [(r, c) for r in m.labels(7, 48) for c in m.labels(7, 48)]
    disagreements = [(r, c) for r, c in pairs if m.recipe(48, r, c) != bool(m.cell(7, 48, r, c))]
    assert disagreements
    r, c = disagreements[0]
    assert m.recipe(48, r, c, proposed=True) == bool(m.cell(7, 48, r, c))
    certificate = m.witness(7, 48, r, c)
    assert len(certificate["products"]) == 4
    assert all(p["ab"] and p["ba"] for p in certificate["products"])


def test_cpu_dense_experiment_never_accesses_gpu(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU mode accessed the GPU")

    class NoDevice:
        def __getattr__(self, name):
            forbidden()

    monkeypatch.setattr(run.ck, "cp", NoDevice())
    monkeypatch.setattr(run.ck, "multiply", forbidden)
    args = SimpleNamespace(seed=7040112, dense_max=4, samples=1, precision="float64", mode="cpu")
    records, timing = [], []
    run.dense_experiments(args, records, timing)
    assert records and all(r["status"] == "agreement" for r in records)
    assert any(r["data"]["perturbation"] and r["data"]["product_linf"] > 0 for r in records)
    assert {r["data"]["order"] for r in records} == {"ab", "ba"}


def test_failed_run_report_and_no_overwrite(tmp_path, monkeypatch):
    # Map the ignored output root into pytest's temporary directory; no real
    # experiment or backend probe is needed to verify the failure contract.
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "snapshot", lambda output: {"source_id": "fixture"})

    def fail(*args):
        raise ValueError("private /example/path must not enter reports")

    monkeypatch.setattr(run, "exact_experiments", fail)
    output = tmp_path / "validation-output" / "failure"
    argv = ["--mode", "cpu", "--output", str(output)]
    assert run.main(argv) == 1
    report_path = output / "report.json"
    raw = report_path.read_bytes()
    report = json.loads(raw)
    assert report["errors"][0]["phase"] == "exact_experiments"
    assert not report["completed"] and not report["protocol_success"]
    assert b"/example/path" not in raw and str(tmp_path).encode() not in raw
    assert (output / "SHA256SUMS").read_text().split()[0] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(SystemExit):
        run.main(argv)
    assert report_path.read_bytes() == raw


def test_bad_paper_hash_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "snapshot", lambda output: {"source_id": "fixture"})
    paper = tmp_path / "different.pdf"
    paper.write_bytes(b"different paper")
    output = tmp_path / "validation-output" / "bad-paper"
    assert run.main(["--mode", "cpu", "--paper", str(paper), "--output", str(output)]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["errors"][0]["phase"] == "paper_verification"
    assert report["supplied_paper_sha256"] != report["paper_sha256"]
    assert not report["paper_verified"]


def test_nonfinite_failure_remains_serializable():
    records = []
    run.record(records, "fixture", "numerical failure", float("nan"), data={"actual": float("inf")})
    assert records[0]["status"] == "failed"
    encoded = json.dumps(run.json_safe(records), allow_nan=False)
    assert json.loads(encoded)[0]["residual"] == "nan"
