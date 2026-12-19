# SPDX-License-Identifier: Apache-2.0
"""CPU paper-case and reporting checks; never starts GPU experiments."""

import json

import pytest

from . import run
from .experiments import CASES, Engine, input_digest, run_case

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("case", CASES)
def test_paper_cases(case):
    result = run_case(case, Engine(), 261139853, [1, 2, 3], [(1, 2), (2, 2)], 1)
    assert result["checks"]
    assert all(result["checks"].values()), result


def test_fresh_report_and_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    output = tmp_path / "cpu"
    args = [
        "--backend",
        "cpu",
        "--cases",
        "split",
        "central",
        "--pairs",
        "1,1",
        "--levels",
        "1",
        "--samples",
        "1",
        "--output",
        str(output),
    ]
    assert run.main(args) == 0
    raw = (output / "report.json").read_bytes()
    r = json.loads(raw)
    assert r["state"] == "passed" and r["product_vectors"] > 0
    assert r["compiled_gpu_calls"] == 0
    assert r["cases"][0]["input_sha256"] == input_digest(r["cases"][0])
    assert (output / "SHA256SUMS").read_text() == run.digest(
        output / "report.json"
    ) + "  report.json\n"
    assert "/home/" not in raw.decode() and str(tmp_path) not in raw.decode()
    assert "source_sha256" in r["provenance"]
    with pytest.raises(SystemExit):
        run.main(args)
    assert (output / "report.json").read_bytes() == raw
    wrong = tmp_path / "wrong.pdf"
    wrong.write_bytes(b"wrong PDF")
    assert (
        run.main(["--backend", "cpu", "--paper", str(wrong), "--output", str(tmp_path / "bad-pdf")])
        == 1
    )
    assert (
        json.loads((tmp_path / "bad-pdf/report.json").read_text())["failures"][0]["code"]
        == "reviewed_pdf_mismatch"
    )


def test_gpu_failure_report_without_opening_device(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def missing(*args):
        raise RuntimeError("private diagnostic at /private/path")

    monkeypatch.setattr(run, "Engine", missing)
    out = tmp_path / "missing"
    assert run.main(["--backend", "gpu", "--output", str(out)]) == 1
    raw = (out / "report.json").read_text()
    r = json.loads(raw)
    assert r["state"] == "failed" and r["cases"] == []
    assert r["compiled_gpu_calls"] == 0
    assert "/private/path" not in raw


def test_failure_preserves_completed_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    original = run.run_case

    def fail(case, *args):
        if case == "central":
            raise ArithmeticError("simulated case failure")
        return original(case, *args)

    monkeypatch.setattr(run, "run_case", fail)
    out = tmp_path / "partial"
    assert (
        run.main(
            [
                "--backend",
                "cpu",
                "--cases",
                "split",
                "central",
                "lifting",
                "--levels",
                "1",
                "--samples",
                "1",
                "--output",
                str(out),
            ]
        )
        == 1
    )
    r = json.loads((out / "report.json").read_text())
    assert r["state"] == "failed"
    assert [c["id"] for c in r["cases"]] == ["split", "lifting"]
    assert r["failures"] == [
        {"case": "central", "code": "case_exception", "type": "ArithmeticError"}
    ]


@pytest.mark.parametrize("case", ("split", "central", "chains"))
def test_float32_metrics_serialize_without_gpu(case, monkeypatch):
    """Exercise FP32 reporting with mocked prerequisites and host products only."""
    import CayleyKernel as ck
    import numpy as np

    from tests.support import gpu_support

    monkeypatch.setattr(gpu_support, "device_count", lambda: 1)
    monkeypatch.setattr(gpu_support, "check_compiled_kernel", lambda: None)
    e = Engine("gpu", "float32")
    assert type(e.u) is float

    def host_product(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=e.dtype), np.asarray(y, dtype=e.dtype))
        d = x.shape[-1]
        return np.array(
            [ck.cpu_multiply(a, b) for a, b in zip(x.reshape(-1, d), y.reshape(-1, d))],
            dtype=e.dtype,
        ).reshape(x.shape)

    monkeypatch.setattr(e, "multiply", host_product)
    result = run_case(case, e, 261139853, [1, 2], [(1, 2)], 1)
    assert all(result["checks"].values())
    assert e.calls == 0  # No device or compiled kernel was accessed.
    json.dumps(result, allow_nan=False)
