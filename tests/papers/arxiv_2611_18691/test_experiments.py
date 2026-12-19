# SPDX-License-Identifier: Apache-2.0
"""Controls and paper-specific discrepancy regressions; no CK primitive tests."""

from types import SimpleNamespace

import numpy as np
import pytest

from .experiments import EXPERIMENTS, Engine
from .run import main

pytestmark = pytest.mark.cpu


@pytest.fixture
def parameters():
    return SimpleNamespace(
        seed=261118691, samples=2, moduli=[2, 5, 8], detunings=[0.1, 0.01, 0.001]
    )


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_experiment_controls(name, parameters):
    e = Engine()
    metrics = EXPERIMENTS[name](e, parameters)
    assert metrics
    assert e.calls > 0
    assert e.checks and all(check["passed"] for check in e.checks)
    if name == "sieve":
        # A discrepancy regression, not agreement with Theorem 5.2.
        assert metrics["moduli"][0]["exact_edge_retained"]
        assert all(not row["zero_mode_retained"] for row in metrics["moduli"])
    elif name == "propagator":
        assert metrics["pole_witness"]["smallest_singular_value"] < 1e-12
        assert metrics["detuning"][-1]["inverse_norm"] > metrics["detuning"][0]["inverse_norm"]
    elif name == "clifford":
        assert metrics["generated_real_rank"] == 16
    elif name == "beats":
        assert max(row["eq49_printed_residual"] for row in metrics["samples"]) > 0.1


def test_runner_preserves_existing_directory(tmp_path):
    out = tmp_path / "earlier"
    out.mkdir()
    sentinel = out / "results.json"
    sentinel.write_text("preserve original\n")
    with pytest.raises(SystemExit):
        main(["--backend", "cpu", "--output", str(out)])
    assert sentinel.read_text() == "preserve original\n"


def test_failed_setup_saves_sanitized_report(tmp_path, monkeypatch):
    import json

    from . import run

    def unavailable(*args):
        raise RuntimeError("private /home/example/device/path")

    monkeypatch.setattr(run, "Engine", unavailable)
    output = tmp_path / "failed"
    assert run.main(["--backend", "cpu", "--output", str(output)]) == 1
    payload = (output / "results.json").read_text()
    report = json.loads(payload)
    assert report["execution_status"] == "failed"
    assert report["setup_or_interrupt_error"] == "RuntimeError"
    assert "/home/" not in payload and "private" not in payload
    assert (output / "SHA256SUMS").read_text().startswith(run.digest(output / "results.json"))


def test_runner_serializes_numpy_controls_and_measurements(tmp_path, monkeypatch):
    import json

    from . import run

    def numpy_metrics(engine, args):
        # GPU float32 overlaps can propagate a NumPy float32 into control scales.
        engine.check("float32-scale", np.float32(1), np.float32(1), scale=np.float32(2))
        return {"value": np.float32(1.25), "count": np.int64(3), "flag": np.bool_(True)}

    monkeypatch.setattr(run, "EXPERIMENTS", {"numpy_metrics": numpy_metrics})
    output = tmp_path / "numpy-report"
    assert run.main(["--backend", "cpu", "--output", str(output)]) == 0
    report = json.loads((output / "results.json").read_text())
    assert report["execution_status"] == "completed"
    case = report["experiments"][0]
    assert case["measurements"] == {"value": 1.25, "count": 3, "flag": True}
    assert case["controls"][0]["scale"] == 2.0
    assert (output / "SHA256SUMS").read_text().startswith(run.digest(output / "results.json"))


@pytest.mark.parametrize("invalid", [np.float32(np.nan), np.float32(np.inf)])
def test_nonfinite_numpy_values_preserve_last_snapshot(tmp_path, invalid):
    from .run import digest, save

    save(tmp_path, {"status": "earlier"})
    original = (tmp_path / "results.json").read_bytes()
    with pytest.raises(ValueError):
        save(tmp_path, {"value": invalid})
    assert (tmp_path / "results.json").read_bytes() == original
    assert (tmp_path / "SHA256SUMS").read_text().startswith(digest(tmp_path / "results.json"))
