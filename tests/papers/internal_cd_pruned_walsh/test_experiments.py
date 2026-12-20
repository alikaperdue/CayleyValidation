# SPDX-License-Identifier: Apache-2.0
"""Checks of the companion and its report contract."""

import json

import numpy as np
import pytest

from . import experiments as ex
from . import radix, run, shell


@pytest.mark.cpu
def test_scaled_transform():
    for n in (8, 16, 64, 512):
        values, f = shell.transform(np.eye(n), True)
        assert f == 2 ** ((n.bit_length() - 1) // 3)
        np.testing.assert_array_equal(np.array(values) * f, radix.walsh(n))


@pytest.mark.cpu
def test_counts_and_coefficients():
    for n in ex.TABLE:
        assert ex.schedule(n)["passed"]
    for k in range(2, 9):
        assert ex.local(k)["passed"]


@pytest.mark.cpu
@pytest.mark.parametrize(("case", "size"), [("basis", 32), ("dense", 256), ("stress", 64)])
def test_examples(case, size):
    row = ex.products(case, size, "cpu", run.DEFAULT_SEED, 3)
    assert row["passed"], row


@pytest.mark.cpu
@pytest.mark.slow
def test_restored_shell():
    assert ex.products("dense", 2048, "cpu", 2, 1)["passed"]


def test_device(gpu_kernel):
    assert ex.products("basis", 16, "gpu", 0, 1)["passed"]
    assert ex.products("stress", 64, "gpu", 17, 2)["passed"]


@pytest.mark.cpu
def test_private_failure_and_exclusive_run(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT", tmp_path)
    bad = tmp_path / "private-path.pdf"
    bad.write_bytes(b"wrong")
    args = ["--backend", "cpu", "--paper", str(bad), "--run", "trial"]
    assert run.main(args) == 1
    report = tmp_path / "trial/report.json"
    original = report.read_text()
    assert json.loads(original)["failures"] == [{"step": "pdf", "reason": "ValueError"}]
    assert str(tmp_path) not in original
    assert (report.parent / "SHA256SUMS").read_text() == run.sha(report) + "  report.json\n"
    with pytest.raises(SystemExit):
        run.main(args)
    assert report.read_text() == original
