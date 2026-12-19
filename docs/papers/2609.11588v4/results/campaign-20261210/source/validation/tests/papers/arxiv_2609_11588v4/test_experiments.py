# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the paper companion; CayleyKernel is the trusted oracle."""

import hashlib
import json

import numpy as np
import pytest

from . import experiments, method, rings, run

pytestmark = pytest.mark.cpu


def test_json_numpy_scalars():
    cleaned = run.clean_json(
        {
            "nested": [np.float32(0.25), np.int64(3), np.bool_(True)],
            "nonfinite": (np.float32(np.inf), np.float64(np.nan)),
        }
    )
    assert json.loads(json.dumps(cleaned, allow_nan=False)) == {
        "nested": [0.25, 3, True],
        "nonfinite": ["inf", "nan"],
    }


def test_fixture_fingerprint_identifies_quantized_operands():
    a, b = np.arange(8, dtype=np.float64), np.ones(8)
    digest = experiments.fixture_sha256(a, b)
    assert digest == experiments.fixture_sha256(a.astype(">f8"), b.astype(">f8"))
    assert digest != experiments.fixture_sha256(b, a)
    assert digest != experiments.fixture_sha256(a.astype(np.float32), b.astype(np.float32))
    changed = a.copy()
    changed[3] = np.nextafter(changed[3], np.inf)
    assert digest != experiments.fixture_sha256(changed, b)


def test_fixture_fingerprints_replay_across_ql_variants():
    rows = list(experiments.numeric_cases(47, 1, 4, 4, "complex64"))
    fixtures = {}
    for row in rows:
        if "input_sha256" in row:
            key = (row["dimension"], row["sample"], row["family"])
            fixtures.setdefault(key, set()).add(row["input_sha256"])
    assert len(fixtures) == 13
    assert all(len(hashes) == 1 for hashes in fixtures.values())
    assert len({next(iter(hashes)) for hashes in fixtures.values()}) == 13


def test_checkpoint_survives_interrupted_group(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "provenance", lambda ck: {"source_sha256": {}})
    monkeypatch.setattr(run, "ROOT", tmp_path)
    out = tmp_path / "validation-output" / "interrupted"

    def interrupt():
        checkpoint = json.loads((out / "report.json").read_text())
        assert checkpoint["parameters"]["seed"] == 260911588
        assert checkpoint["provenance"]["source_sha256"] == {}
        assert not checkpoint["complete"]
        yield experiments.record("partial_control", 0)
        raise KeyboardInterrupt

    monkeypatch.setattr(experiments, "leaf_cases", interrupt)
    assert run.main(["--backend", "cpu", "--output", str(out)]) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["failures"] == [{"stage": "leaf", "exception_type": "KeyboardInterrupt"}]
    assert report["records"] == [experiments.record("partial_control", 0)]
    assert (out / "SHA256SUMS").is_file()


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_runner_serializes_each_precision(tmp_path, monkeypatch, dtype):
    monkeypatch.setattr(run, "provenance", lambda ck: {"source_sha256": {}})
    monkeypatch.setattr(run, "ROOT", tmp_path)
    out = tmp_path / "validation-output" / dtype
    assert (
        run.main(
            [
                "--backend",
                "cpu",
                "--output",
                str(out),
                "--dtype",
                dtype,
                "--samples",
                "1",
                "--max-level",
                "4",
                "--exact-level",
                "4",
            ]
        )
        == 0
    )
    report = json.loads((out / "report.json").read_text())
    assert report["complete"] and not report["failures"]
    assert report["records"] == [
        json.loads(line) for line in (out / "measurements.jsonl").read_text().splitlines()
    ]
    assert any(row["case"] == "5_rounding_exact" for row in report["records"])
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize(
    "case",
    [
        experiments.leaf_cases,
        lambda: experiments.count_cases(6),
        lambda: experiments.parameter_cases(47, 2),
        lambda: experiments.ring_cases(47, 2),
    ],
)
def test_claim_cases(case):
    rows = case()
    assert rows and all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_numeric_protocol(dtype):
    rows = list(experiments.numeric_cases(47, 1, 4, 4, dtype))
    assert rows and all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]


def test_broadcast_and_complex_linearity():
    rng = np.random.default_rng(47)
    a, b = rng.integers(-2, 3, size=(2, 2, 1, 32)).astype(float)
    b = np.broadcast_to(b, (2, 3, 32))
    got = method.multiply(a, b)
    for index in np.ndindex(got.shape[:-1]):
        assert np.array_equal(got[index], method.trusted_product(a[index[0], 0], b[index]))
    aa, bb = a[0, 0].astype(complex), b[0, 0].astype(complex)
    assert np.array_equal(method.multiply(1j * aa, bb), 1j * method.multiply(aa, bb))


def test_ring_rejects_nonunit_two():
    with pytest.raises(ValueError):
        rings.product([1, 2], [3, 4], 2)


def test_exact_oracle_and_error_metric():
    a, b = np.array([0.1, 0.2]), np.array([0.3, 0.4])
    exact = method.exact_product(a, b)
    got = method.multiply(a, b)
    metric = method.error_metrics(got, a, b, exact)
    assert metric["error_2"] > 0
    assert metric["error_inf"] <= metric["paper_tolerance"]


def test_runner_fresh_output_and_failure_report(tmp_path, monkeypatch):
    # Exercise durable failure reporting without touching GPU or its prerequisites.
    monkeypatch.setattr(run, "provenance", lambda ck: {"source_sha256": {}})
    monkeypatch.setattr(run, "ROOT", tmp_path)
    out = tmp_path / "validation-output" / "failed"
    assert (
        run.main(
            ["--backend", "cpu", "--output", str(out), "--paper", str(tmp_path / "absent.pdf")]
        )
        == 1
    )
    report = json.loads((out / "report.json").read_text())
    assert not report["complete"] and report["summary"]["status"] == "failed"
    assert report["failures"] and (out / "SHA256SUMS").is_file()
    before = (out / "report.json").read_bytes()
    with pytest.raises(FileExistsError):
        run.main(["--backend", "cpu", "--output", str(out)])
    assert (out / "report.json").read_bytes() == before
    assert str(tmp_path) not in before.decode()


def test_gpu_prerequisite_failure_never_runs_experiments(tmp_path, monkeypatch):
    import CayleyKernel as ck

    monkeypatch.setattr(run, "provenance", lambda ck: {"source_sha256": {}})
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(ck, "cp", None)
    monkeypatch.setattr(experiments, "leaf_cases", lambda: pytest.fail("fallback executed"))
    out = tmp_path / "validation-output" / "gpu-mock"
    assert run.main(["--backend", "gpu", "--output", str(out)]) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["failures"] == [
        {"stage": "backend_prerequisites", "exception_type": "RuntimeError"}
    ]
    assert report["records"] == []


def test_cpu_runner_does_not_access_device(tmp_path, monkeypatch):
    import CayleyKernel as ck

    class NoDeviceAccess:
        def __getattr__(self, name):
            raise AssertionError("CPU runner accessed GPU")

    monkeypatch.setattr(ck, "cp", NoDeviceAccess())
    monkeypatch.setattr(run, "provenance", lambda ck: {"source_sha256": {}})
    monkeypatch.setattr(run, "ROOT", tmp_path)
    out = tmp_path / "validation-output" / "cpu"
    assert (
        run.main(
            [
                "--backend",
                "cpu",
                "--output",
                str(out),
                "--samples",
                "1",
                "--max-level",
                "1",
                "--exact-level",
                "1",
            ]
        )
        == 0
    )
    report = json.loads((out / "report.json").read_text())
    assert report["complete"] and report["summary"]["failed_measurements"] == 0
