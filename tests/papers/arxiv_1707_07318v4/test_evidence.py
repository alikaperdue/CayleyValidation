"""Check published scientific evidence, not local execution prerequisites."""

import json
from pathlib import Path

import pytest

from .experiments import exact_cases
from .review import RUNS, sha

pytestmark = pytest.mark.cpu
PACK = Path(__file__).resolve().parents[3] / "docs/papers/1707.07318v4/results/reviewed-baseline1"


def test_public_manifest_and_source_snapshots():
    listed = set()
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        assert relative not in listed
        assert not Path(relative).is_absolute() and ".." not in Path(relative).parts
        path = PACK / relative
        assert path.is_file() and not path.is_symlink()
        assert sha(path) == digest
        listed.add(relative)
    assert listed == {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    audit = json.loads((PACK / "review.json").read_text())
    for section in ("recorded_source_sha256", "supplemental_import_only_source_sha256"):
        for relative, digest in audit[section].items():
            assert sha(PACK / "source" / relative) == digest


def test_reviewed_measurements_and_pairing():
    reports = [json.loads((PACK / (run + ".json")).read_text()) for run in RUNS]
    audit = json.loads((PACK / "review.json").read_text())
    assert audit["total_records"] == 444
    exact = exact_cases(64, 6)
    for name, r in zip(RUNS, reports, strict=True):
        assert len(r["records"]) == 148
        assert r["status"] == "complete" and not r["failures"]
        assert r["raw_report_sha256"] == audit["raw_report_sha256"][name]
        assert r["records"][:52] == exact
        assert r["provenance"]["source_sha256"] == audit["recorded_source_sha256"]
        assert "/home/" not in json.dumps(r)
    assert reports[0]["records"] == reports[1]["records"]
    for a, b in zip(reports[0]["records"], reports[2]["records"], strict=True):
        if a["case"] != "floating-law":
            a, b = dict(a), dict(b)
            a.pop("tolerance", None)
            b.pop("tolerance", None)
            assert a == b
