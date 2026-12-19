"""Public evidence integrity and scientific rejection checks; CPU only."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from .review import NAMES, cross_review

pytestmark = pytest.mark.cpu
PACK = Path(__file__).resolve().parents[3] / "docs/papers/1912.01351v1/results/reviewed-v1"


def reports():
    return {n: json.loads((PACK / f"{n}.json").read_text()) for n in NAMES}


def test_public_manifest_sources_and_scientific_review():
    listed = set()
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = (PACK / relative).resolve()
        assert path.is_relative_to(PACK.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        listed.add(relative)
    # Ignore interpreter/editor caches when checking an immutable evidence payload.
    files = {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file()
        and p.name != "SHA256SUMS"
        and not any(x in p.parts for x in ("__pycache__", ".ruff_cache", ".pytest_cache"))
    }
    assert listed == files
    data = reports()
    actual = cross_review(data)
    saved = json.loads((PACK / "review.json").read_text())
    assert actual == {k: v for k, v in saved.items() if k != "original_report_sha256"}
    for n, r in data.items():
        assert r["original_report_sha256"] == saved["original_report_sha256"][n]
        for relative, expected in r["provenance"]["source_sha256"].items():
            if relative.startswith(("source/companion/", "source/kernel/")):
                assert hashlib.sha256((PACK / relative).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_case",
        "residual",
        "input",
        "census",
        "precision",
        "source",
        "compiled_binary",
        "diagnostic",
    ],
)
def test_rejects_corrupt_or_incomplete_evidence(corruption):
    data = copy.deepcopy(reports())
    r = data["gpu-f64"]
    if corruption == "missing_case":
        r["records"].pop()
    elif corruption == "residual":
        next(x for x in r["records"] if x["case"] == "dense-octonion")["observed"][0] += 1
    elif corruption == "input":
        next(x for x in r["records"] if x["case"] == "dense-octonion")["inputs"][0][0] += 1
    elif corruption == "census":
        r["records"][0]["observed"] = [512, 0]
    elif corruption == "precision":
        r["parameters"]["precision"] = "float32"
    elif corruption == "source":
        r["provenance"]["source_sha256"]["source/companion/experiments.py"] = "0" * 64
    elif corruption == "compiled_binary":
        r["provenance"]["source_sha256"].pop("loaded_gpu_binary")
    else:
        next(x for x in r["records"] if x["case"] == "zeta-sign")["proposed_derivative_defect"][
            0
        ] = 1
    with pytest.raises(ValueError):
        cross_review(data)
