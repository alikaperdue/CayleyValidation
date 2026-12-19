# SPDX-License-Identifier: Apache-2.0
"""Paper claims, exact certificates, and private report lifecycle regressions."""

import hashlib
import json

import CayleyKernel as ck
import numpy as np
import pytest

from . import run
from .experiments import CASES, Engine, run_case

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("case", CASES)
def test_paper_cases(case):
    result = run_case(case, Engine(), 251207210, 2, [8, 16], [0, 1 / 6, 2 / 3, 1])
    assert all(result["checks"].values()), result["checks"]
    if case == "derivations":
        assert [(t["dimension"], t["nullity"]) for t in result["trials"]] == [(8, 14), (16, 14)]
    if case == "candidates":
        assert result["Theorem8_listed_count"] == 49
        assert result["Theorem8_span_dimension"] == 42
        assert len(result["Theorem8_dependencies_in_list_order"]) == 7
        witness = next(
            t for t in result["trials"] if t["domain"] == "P" and t["sign_variation"] == 1
        )
        assert witness["infinitesimal_Leibniz"]["max_abs"] == 2
        assert not witness["quarter_turn_multiplicativity"]["passed"]


def test_cpu_does_not_call_device(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU mode touched a device entry point")

    monkeypatch.setattr(ck, "multiply", forbidden)
    import tests.support.gpu_support as gpu

    monkeypatch.setattr(gpu, "device_count", forbidden)
    result = run_case("discrete", Engine(), 1, 1, [16], [0, 2 / 3])
    assert all(result["checks"].values())


def test_required_gpu_fails_without_fallback(monkeypatch):
    import tests.support.gpu_support as gpu

    def missing():
        raise gpu.GPUUnavailable("synthetic missing device")

    monkeypatch.setattr(gpu, "device_count", missing)
    with pytest.raises(gpu.GPUUnavailable):
        Engine("gpu", "float32")


def test_failed_report_sanitized_and_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda: {"reviewed_pdf_sha256": run.PAPER_SHA256})

    def failure(*args, **kwargs):
        raise RuntimeError("private path /home/test-person/secret")

    monkeypatch.setattr(run, "Engine", failure)
    output = tmp_path / "failed"
    args = ["--backend", "cpu", "--output", str(output)]
    assert run.main(args) == 1
    raw = (output / "report.json").read_bytes()
    report = json.loads(raw)
    assert report["state"] == "failed" and report["failures"]
    assert b"test-person" not in raw and b"private path" not in raw
    assert (output / "SHA256SUMS").read_text().split()[0] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(SystemExit):
        run.main(args)
    assert (output / "report.json").read_bytes() == raw


def test_float32_metrics_serialize_on_host():
    # Exercises quantization and metric serialization without starting a GPU.
    engine = Engine()
    engine.dtype, engine.eps = "float32", float(np.finfo("float32").eps)
    for case in ("candidates", "discrete"):
        result = run_case(case, engine, 25, 1, [16], [0, 2 / 3])
        json.dumps(result, allow_nan=False)
        assert all(result["checks"].values())
