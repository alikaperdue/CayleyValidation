# SPDX-License-Identifier: Apache-2.0
"""Host checks of paper formulas and meaningful experiment controls."""

import math

import pytest

from .experiments import Study, binomial_cdf, discrete_claims

pytestmark = pytest.mark.cpu


def test_binomial_against_small_exact_distribution():
    for n in (4, 8, 16):
        for k in range(n + 1):
            expected = sum(math.comb(n, j) for j in range(k + 1)) / 2**n
            assert binomial_cdf(n, k) == pytest.approx(expected, abs=1e-13)


def test_printed_count_and_probability_remain_distinct():
    rows = discrete_claims()
    assert all(row["check"] for row in rows)
    assert next(r for r in rows if r["case"] == "paths" and r["k"] == 3)["residual"] == -2
    p = next(r for r in rows if r["case"] == "permutation_probability")
    assert p["printed_probability"] == 2
    assert p["measured_probability"] == 0.5


def test_normalization_and_analogy_controls():
    study = Study("cpu", "float64", 9009)
    binding = study.binding(256)
    assert binding["check"]
    assert binding["fixed_tie_mismatches"] > 0
    analogy = study.analogy(256, 4)
    assert analogy["check"]
    assert analogy["arithmetic_sum_involution_max_residual"] > 0
    assert analogy["normalized_involution_max_residual"] == 0
    assert study.indexing(256)["check"]


def test_report_failure_is_retained_and_output_cannot_be_reused(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys

    from . import run

    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "snapshot", lambda out: {"sources": {}})
    monkeypatch.setattr(sys, "argv", ["run", "--mode", "cpu", "--run", "failure-control"])

    def interrupted(study, dimensions, cd_dimensions, trials, emit, progress):
        progress("injected_failure_control", 32)
        emit(dict(case="completed_control", check=True, residual=0, tolerance=0))
        raise RuntimeError("this private message must not be serialized")

    monkeypatch.setattr(run, "campaign", interrupted)
    assert run.main() == 1
    out = tmp_path / "validation-output" / run.PAPER / "failure-control"
    saved = (out / "report.json").read_bytes()
    report = json.loads(saved)
    assert report["status"] == "failed"
    assert len(report["records"]) == 1
    assert report["active_case"]["case"] == "injected_failure_control"
    assert b"private message" not in saved
    manifest = json.loads((out / "SHA256SUMS.json").read_text())
    assert all(
        hashlib.sha256((out / key).read_bytes()).hexdigest() == value
        for key, value in manifest.items()
    )
    with pytest.raises(FileExistsError):
        run.main()
    assert (out / "report.json").read_bytes() == saved


def test_public_evidence_hashes_pairing_and_exact_application_certificate():
    from .review import verify

    verify()


def test_source_snapshot_excludes_nested_archived_evidence(tmp_path, monkeypatch):
    from . import run

    fake_module = tmp_path / "tests/papers/doi_10_1007_s12559_009_9009_8/run.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text("# measured runner\n")
    docs = tmp_path / "docs/papers/doi_10_1007_s12559_009_9009_8"
    docs.mkdir(parents=True)
    (docs / "README.md").write_text("review\n")
    nested = docs / "results/reviewed-v1/source"
    nested.mkdir(parents=True)
    (nested / "archived.py").write_text("# must not recursively snapshot archives\n")
    support = tmp_path / "tests/support/gpu_support.py"
    support.parent.mkdir(parents=True)
    support.write_text("# support\n")
    (tmp_path / "pyproject.toml").write_text("# configuration\n")
    kernel = tmp_path / "kernel/CayleyKernel/__init__.py"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("# trusted kernel source\n")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "__file__", str(fake_module))
    monkeypatch.setattr(run.ck, "__file__", str(kernel))
    monkeypatch.setattr(run.ck, "library_path", lambda: None)
    result = run.snapshot(tmp_path / "output")
    names = result["sources"]
    assert "source/validation/docs/papers/doi_10_1007_s12559_009_9009_8/README.md" in names
    assert not any("results/" in name for name in names)
