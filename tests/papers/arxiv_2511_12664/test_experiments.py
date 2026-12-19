# SPDX-License-Identifier: Apache-2.0
"""Scientific regressions and report integrity checks, not CK primitive tests."""

import json
from argparse import Namespace

import numpy as np
import pytest

from .experiments import CASES, FUNCTIONS, Engine
from .run import main

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("case", CASES)
def test_scientific_cases(case):
    e = Engine()
    args = Namespace(seed=251112664, shots=10000, rounds=6)
    for trial in range(4):
        r = FUNCTIONS[case](e, np.random.default_rng(trial + 42), 16, trial, args)
        assert r["checks"] and all(r["checks"].values()), r


def test_report_refuses_overwrite_and_preserves_failure(tmp_path, monkeypatch):
    from . import run

    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda output, backend: {})
    output = tmp_path / "validation-output" / "fresh"
    # Deliberately unavailable input is reported after exclusive directory creation.
    argv = ["--backend", "cpu", "--paper", str(tmp_path / "missing.pdf"), "--output", str(output)]
    assert main(argv) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["failures"][0]["error_type"] == "FileNotFoundError"
    assert str(tmp_path) not in (output / "report.json").read_text()
    before = (output / "report.json").read_bytes()
    with pytest.raises(FileExistsError):
        main(argv)
    assert (output / "report.json").read_bytes() == before
    assert (output / "SHA256SUMS").is_file()


def test_gpu_prerequisite_failure_is_reported(tmp_path, monkeypatch):
    from . import run

    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda output, backend: {})

    def unavailable(*args):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(run, "Engine", unavailable)
    output = tmp_path / "validation-output" / "gpu-failure"
    assert main(["--backend", "gpu", "--output", str(output)]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed" and not report["records"]
