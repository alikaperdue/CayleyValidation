# SPDX-License-Identifier: Apache-2.0
"""Public evidence integrity, reproducible analysis and an exact ranking correction."""

from pathlib import Path

import pytest

from . import review

pytestmark = pytest.mark.cpu
PACK = Path(__file__).resolve().parents[3] / "docs/papers/2511.12664/results/reviewed-v1"


def test_public_evidence_and_reproducible_review():
    review.verify_manifest(PACK)
    reports = {mode: review.read(PACK / (mode + ".json")) for mode in review.MODES}
    expected = review.analyze(reports)
    expected["report_sha256"] = {mode: review.sha(PACK / (mode + ".json")) for mode in review.MODES}
    assert expected == review.read(PACK / "analysis.json")
    for label, checksum in reports["cpu-f64"]["provenance"]["source_sha256"].items():
        assert review.sha(PACK / "source" / label) == checksum
    assert (PACK / "review-source/review.py").read_bytes() == Path(review.__file__).read_bytes()
    for name in ("__init__.py", "experiments.py", "run.py", "test_experiments.py"):
        assert (PACK / "source/validation" / name).read_bytes() == Path(__file__).with_name(
            name
        ).read_bytes()


def test_exact_tie_corrects_floating_strict_win():
    analysis = review.read(PACK / "analysis.json")
    witness = next(
        x for x in analysis["exact_analogy_records"] if x["dimension"] == 16 and x["trial"] == 5
    )
    assert witness["integer_numerators"] == [-2, 4, 8, -8, 4, -2, -2, 8, -4]
    assert witness["peso_tied_for_first"] and not witness["peso_strict_winner"]
    raw = review.read(PACK / "gpu-f32.json")
    recorded = next(
        x for x in raw["records"] if (x["case"], x["dimension"], x["trial"]) == ("analogy", 16, 5)
    )
    assert recorded["peso_unique_winner"]
    assert recorded["scores"][7] > recorded["scores"][2]
