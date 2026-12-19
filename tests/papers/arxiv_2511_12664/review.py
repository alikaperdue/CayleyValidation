# SPDX-License-Identifier: Apache-2.0
"""Audit returned QHDC reports and derive reproducible evidence summaries.

Host-only report analysis; never imports a GPU interface or changes input reports.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

MODES = ("cpu-f64", "gpu-f64", "gpu-f32")
CASES = ("binding_shift", "lcu", "analogy", "rms", "classification", "printed_table")
PAPER_SHA256 = "061790fe29f739209fc2cc18a3ee9c3cb4ce4bd7fb1dfa8ddbe7f11d673d8f4b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def record_key(r):
    return r["case"], r["dimension"], r["trial"]


def verify_manifest(root):
    listed = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        p = (root / name).resolve()
        assert p.is_relative_to(root.resolve()) and name not in listed
        assert sha(p) == checksum, name
        listed[name] = checksum
    assert set(listed) == {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    return listed


def expected_keys():
    return {
        (case, d, t)
        for case in CASES
        for d in (
            [16]
            if case == "printed_table"
            else [16, 32]
            if case == "lcu"
            else [16, 32, 64, 128, 256]
        )
        for t in (range(1) if case == "printed_table" else range(8))
    }


def exact_analogy(r):
    b = np.asarray(r["codebook"], dtype=np.int64)
    assert np.array_equal(b, r["codebook"]) and set(np.unique(b)) <= {-1, 1}
    us = b[0] * b[3] + b[1] * b[4] + b[2] * b[5]
    mx = b[0] * b[6] + b[1] * b[7] + b[2] * b[8]
    q = b[4] * (us * mx)
    numerators = b @ q
    gap = int(numerators[7] - np.max(np.delete(numerators, 7)))
    return {
        "dimension": r["dimension"],
        "trial": r["trial"],
        "input_sha256": r["input_sha256"],
        "integer_numerators": numerators.tolist(),
        "query_norm_squared": int(q @ q),
        "peso_strict_winner": gap > 0,
        "peso_tied_for_first": gap == 0,
        "peso_rank": int(1 + np.count_nonzero(numerators > numerators[7])),
        "peso_margin_numerator": gap,
    }


def analyze(reports):
    base = reports["cpu-f64"]
    by_mode = {}
    expected_parameters = {
        "backend": "cpu",
        "dtype": "float64",
        "seed": 251112664,
        "trials": 8,
        "dimensions": [16, 32, 64, 128, 256],
        "rounds": 12,
        "shots": 10000,
        "cases": list(CASES),
    }
    for mode in MODES:
        r = reports[mode]
        params = dict(
            expected_parameters,
            backend="cpu" if mode == "cpu-f64" else "gpu",
            dtype="float32" if mode == "gpu-f32" else "float64",
        )
        assert r["parameters"] == params
        assert r["schema"] == "qhdc-1" and r["paper_id"] == "2511.12664"
        assert r["reviewed_pdf_sha256"] == PAPER_SHA256
        assert r["status"] == "complete" and not r["failures"] and len(r["records"]) == 177
        assert {record_key(x) for x in r["records"]} == expected_keys()
        assert r["provenance"]["source_sha256"] == base["provenance"]["source_sha256"]
        assert r["ck_usage"] == {"calls": 1953, "scalar_complex_products": 1004562}
        if mode != "cpu-f64":
            assert r["provenance"]["binary_sha256"]["compiled_gpu_library"]
            assert r["gpu_runtime"]
        for x in r["records"]:
            assert x["passed"] and x["checks"] and all(v is True for v in x["checks"].values())
            for measure in x["residuals"].values():
                assert (
                    np.isfinite(measure["max_abs"])
                    and 0 <= measure["max_abs"] <= measure["tolerance"]
                )
            if x["case"] == "classification":
                assert not x.get("status")
                labels = np.asarray(x["test_labels"], dtype=int)
                for field, scores in (
                    ("cosine_weighted_f1", x["cosine_scores"]),
                    ("rms_weighted_f1", x["rms_scores"]),
                    ("sampled_rms_weighted_f1", x["simulated_zero_counts"]),
                ):
                    predictions = np.argmax(scores, axis=1)
                    confusion = np.zeros((2, 2), dtype=np.int64)
                    np.add.at(confusion, (labels, predictions), 1)
                    support = confusion.sum(axis=1)
                    f1 = np.sum(
                        support * 2 * np.diag(confusion) / (support + confusion.sum(axis=0))
                    ) / len(labels)
                    assert abs(float(f1) - x[field]) < 1e-14
                assert np.argmax(x["rms_scores"], axis=1).tolist() == x["rms_predictions"]
            if x["case"] == "lcu":
                assert [a["r"] for a in x["rounds"]] == list(range(13))
        by_mode[mode] = {record_key(x): x for x in r["records"]}
    assert (
        reports["gpu-f64"]["provenance"]["binary_sha256"]
        == reports["gpu-f32"]["provenance"]["binary_sha256"]
    )
    out = {
        "schema": "qhdc-review-1",
        "total_records": 531,
        "report_sha256": {},
        "case_counts_per_run": dict(Counter(x["case"] for x in base["records"])),
        "residuals": {},
        "pairing": {},
        "classification": [],
        "analogy": [],
        "exact_analogy_records": [],
        "lcu": {},
    }
    for mode, index in by_mode.items():
        out["residuals"][mode] = {}
        for case in CASES:
            measurements = [
                (v, key, label)
                for key, x in index.items()
                if key[0] == case
                for label, v in x["residuals"].items()
            ]
            v, key, label = max(measurements, key=lambda item: item[0]["max_abs"])
            out["residuals"][mode][case] = {
                "max_abs": v["max_abs"],
                "tolerance_at_max": v["tolerance"],
                "dimension": key[1],
                "trial": key[2],
                "label": label,
                "max_tolerance": max(m[0]["tolerance"] for m in measurements),
                "max_residual_to_tolerance_ratio": max(
                    m[0]["max_abs"] / m[0]["tolerance"] for m in measurements
                ),
            }
        for d in (16, 32, 64, 128, 256):
            c = [x for key, x in index.items() if key[0] == "classification" and key[1] == d]
            assert all("undefined_zero_vector" != x.get("status") for x in c)
            row = {"mode": mode, "dimension": d, "trials": len(c)}
            for field in ("cosine_weighted_f1", "rms_weighted_f1", "sampled_rms_weighted_f1"):
                a = np.array([x[field] for x in c])
                row[field] = {
                    "mean": float(a.mean()),
                    "sample_sd": float(a.std(ddof=1)),
                    "min": float(a.min()),
                    "max": float(a.max()),
                }
            out["classification"].append(row)
        lcu = [x for key, x in index.items() if key[0] == "lcu"]
        out["lcu"][mode] = {
            "random": [
                {
                    "dimension": x["dimension"],
                    "trial": x["trial"],
                    "K": x["K"],
                    "p0": x["p0"],
                    "max_probability_r0_to_12": max(v["success_probability"] for v in x["rounds"]),
                    "negative_signed_overlaps": sum(
                        v.get("conditional_signed_overlap", 0) < 0 for v in x["rounds"]
                    ),
                    "mixture_purity": x["mixture_purity"],
                }
                for x in lcu
                if x["mode"] == "random"
            ],
            "orthogonal_max_error_from_half": max(
                abs(v["success_probability"] - 0.5)
                for x in lcu
                if x["mode"] == "orthogonal"
                for v in x["rounds"]
            ),
            "cancellation_max_probability": max(
                v["success_probability"]
                for x in lcu
                if x["mode"] == "cancellation"
                for v in x["rounds"]
            ),
        }
    base_index = by_mode["cpu-f64"]
    for mode in MODES[1:]:
        index = by_mode[mode]
        assert all(
            base_index[key]["input_sha256"] == index[key]["input_sha256"] for key in base_index
        )
        for field in ("data_sha256", "random_inputs_sha256"):
            assert all(x.get(field) == index[key].get(field) for key, x in base_index.items())
        p = {
            "all_input_hashes_match": True,
            "all_records_identical": base["records"] == reports[mode]["records"],
            "metrics": {},
        }
        for case, field in (
            ("analogy", "scores"),
            ("classification", "rms_scores"),
            ("classification", "simulated_zero_counts"),
            ("classification", "rms_predictions"),
            ("rms", "printed_rms_similarities"),
        ):
            keys = [key for key in base_index if key[0] == case]
            deltas = [
                np.abs(np.asarray(base_index[key][field]) - np.asarray(index[key][field]))
                for key in keys
            ]
            p["metrics"][case + "/" + field] = {
                "max_abs_difference": float(max(np.max(a) for a in deltas)),
                "different_records": sum(bool(np.any(a != 0)) for a in deltas),
                "different_elements": sum(int(np.count_nonzero(a)) for a in deltas),
            }
        out["pairing"][mode] = p
    exact = [exact_analogy(x) for x in base["records"] if x["case"] == "analogy"]
    out["exact_analogy_records"] = exact
    for d in (16, 32, 64, 128, 256):
        rows = [x for x in exact if x["dimension"] == d]
        out["analogy"].append(
            {
                "dimension": d,
                "trials": 8,
                "exact_strict_wins": sum(x["peso_strict_winner"] for x in rows),
                "exact_first_place_ties": sum(x["peso_tied_for_first"] for x in rows),
                "reported_strict_wins": {
                    mode: sum(
                        x["peso_unique_winner"]
                        for key, x in index.items()
                        if key[0] == "analogy" and key[1] == d
                    )
                    for mode, index in by_mode.items()
                },
            }
        )
    out["table_audit"] = base_index[("printed_table", 16, 0)]
    out["table_audit"]["peso_mexico_margin_z_independent"] = (
        out["table_audit"]["peso_margin_over_mexico"]
        / out["table_audit"]["margin_standard_error_independent_runs"]
    )
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--evidence", type=Path, required=True, help="Public pack with MODE.json and source/"
    )
    p.add_argument("--output", type=Path, help="New analysis JSON; refuse overwrite")
    args = p.parse_args(argv)
    reports = {mode: read(args.evidence / (mode + ".json")) for mode in MODES}
    analysis = analyze(reports)
    analysis["report_sha256"] = {mode: sha(args.evidence / (mode + ".json")) for mode in MODES}
    for label, checksum in reports["cpu-f64"]["provenance"]["source_sha256"].items():
        assert sha(args.evidence / "source" / label) == checksum, label
    payload = json.dumps(analysis, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x") as f:
            f.write(payload)
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
