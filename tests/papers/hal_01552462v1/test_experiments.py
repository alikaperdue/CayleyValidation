# SPDX-License-Identifier: Apache-2.0
"""Verify the paper algorithm reconstruction and report safety on CPU."""

import json
from types import SimpleNamespace

import pytest

from .experiments import Engine, evaluate, grades, oracle, plan
from .run import main

pytestmark = pytest.mark.cpu


def test_signed_recursion_and_hybrid_against_all_small_blade_pairs():
    # Verifies exterior-algorithm signs, not CK basis products.
    e = Engine("cpu", "float64")
    for d in range(1, 5):
        for i in range(1 << d):
            for j in range(1 << d):
                a, b = {i: 2}, {j: -3}
                expected = oracle(a, b)
                for cutoff in (0, min(2, d), d):
                    pairs, _ = plan(a, b, d, cutoff)
                    assert evaluate(e, a, b, pairs) == expected
    assert oracle({2: 1}, {1: 1}) == {3: -1}
    assert oracle({1: 1}, {3: 1}) == {}


def test_grade_discrepancy_is_not_marked_as_printed_agreement():
    result = grades(None, SimpleNamespace(grade_limit=2))
    assert result["passed"]
    row = next(r for r in result["records"] if (r["k"], r["l"], r["i"], r["j"]) == (1, 1, 0, 1))
    assert row["actual9_minus6"] == 0
    assert row["printed10"] == 2
    assert not row["equation10_matches_difference"]


def test_fresh_reports_and_setup_failure_are_preserved(tmp_path, monkeypatch):
    from . import run

    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda: {})
    output = tmp_path / "run"
    argv = ["--backend", "cpu", "--cases", "grades", "--output", str(output)]
    assert main(argv) == 0
    original = (output / "report.json").read_bytes()
    with pytest.raises(SystemExit):
        main(argv)
    assert (output / "report.json").read_bytes() == original

    def unavailable(*args):
        raise RuntimeError("private path /home/example and SECRET should not be recorded")

    monkeypatch.setattr(run, "Engine", unavailable)
    failed = tmp_path / "failed"
    # Mocked prerequisite failure: this does not initialize or run a GPU.
    assert main(["--backend", "gpu", "--output", str(failed)]) == 1
    report = json.loads((failed / "report.json").read_text())
    assert report["state"] == "failed"
    assert report["failures"][0]["type"] == "RuntimeError"
    assert report["compiled_gpu_calls"] == 0
    assert any(f["code"] == "no_compiled_gpu_calls" for f in report["failures"])
    assert "/home/" not in (failed / "report.json").read_text()
    assert (failed / "SHA256SUMS").is_file()
