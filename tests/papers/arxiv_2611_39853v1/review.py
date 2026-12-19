# SPDX-License-Identifier: Apache-2.0
"""Validate returned reports and publish deterministic, sanitized scientific evidence.

No GPU is opened. Original reports are read only. Exact host references and
stored measurements are checked; this does not replay GPU computations.
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .experiments import (
    CASES,
    Engine,
    exact_product,
    formal_product,
    input_digest,
    loop_table,
    measure,
    run_case,
)
from .run import PAPER_ID, PAPER_SHA256, ROOT, digest


def require(condition, label):
    if not condition:
        raise ValueError(label)


def scientific(value):
    if isinstance(value, dict):
        return {k: scientific(v) for k, v in value.items() if k != "elapsed_seconds"}
    if isinstance(value, list):
        return [scientific(v) for v in value]
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def read_report(path):
    payload = path.read_bytes()
    expected = hashlib.sha256(payload).hexdigest()
    require(
        (path.parent / "SHA256SUMS").read_text().strip() == expected + "  report.json",
        "report checksum mismatch",
    )
    report = json.loads(payload)
    require(report["paper"] == PAPER_ID, "paper id mismatch")
    require(report["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256, "reviewed PDF mismatch")
    for case in report["cases"]:
        require(case["input_sha256"] == input_digest(case), "case input digest mismatch")
        require(case["checks"] and all(case["checks"].values()), "recorded check failure")
    return report, expected


def verify_measurement(record, exact, exponent, scale, d):
    require(record["exact_numerators"] == [str(v) for v in exact], "exact numerator mismatch")
    require(record["exact_denominator_power_of_two"] == exponent, "exact denominator mismatch")
    rebuilt = measure(np.asarray(record["output"]), exact, exponent, scale, 2**-53, d)
    for key in (
        "max_abs_error",
        "l2_error",
        "reference_l2",
        "operand_norm_product",
        "eta",
        "relative_product_error",
        "tolerance",
    ):
        a, b = record[key], rebuilt[key]
        require(
            a is b if a is None or b is None else math.isclose(a, b, rel_tol=1e-14, abs_tol=0),
            "stored metric mismatch: " + key,
        )
    require(
        record["within_tolerance"] == rebuilt["within_tolerance"],
        "stored tolerance verdict mismatch",
    )


def validate(cpu, gpu, failed, measured_source):
    expected = {
        "seed": 261139853,
        "samples": 4,
        "levels": [1, 2, 3, 4, 5, 6],
        "central_pairs": [[1, 2], [2, 2], [2, 3], [3, 3]],
        "cases": list(CASES),
    }
    for report, backend, dtype in (
        (cpu, "cpu", "float64"),
        (gpu, "gpu", "float64"),
        (failed, "gpu", "float32"),
    ):
        for key, value in expected.items():
            require(report["parameters"][key] == value, "review specification mismatch: " + key)
        require(
            report["parameters"]["backend"] == backend and report["parameters"]["dtype"] == dtype,
            "backend/precision mismatch",
        )
        require(report["product_vectors"] == 9043, "product-vector coverage mismatch")
        require(report["provenance"] == cpu["provenance"], "source identity mismatch between runs")
    require(
        cpu["state"] == gpu["state"] == "passed" and not cpu["failures"] and not gpu["failures"],
        "incomplete FP64 reports",
    )
    require(
        cpu["compiled_gpu_calls"] == 0
        and gpu["compiled_gpu_calls"] == failed["compiled_gpu_calls"] == 787,
        "compiled GPU coverage mismatch",
    )
    for report in (cpu, gpu):
        require([c["id"] for c in report["cases"]] == list(CASES), "missing FP64 cases")
        require(
            [len(c["trials"]) for c in report["cases"]] == [203, 136, 32, 60, 75],
            "trial coverage mismatch",
        )
        require(
            [len(c["checks"]) for c in report["cases"]] == [203, 264, 32, 63, 76],
            "check coverage mismatch",
        )
    require(
        scientific(cpu["cases"]) == scientific(gpu["cases"]),
        "CPU/GPU scientific measurements differ",
    )
    require(
        failed["state"] == "failed"
        and [c["id"] for c in failed["cases"]] == ["characteristic2", "lifting"],
        "unexpected FP32 report coverage",
    )
    require(
        failed["failures"]
        == [
            {"case": c, "code": "case_exception", "type": "TypeError"}
            for c in ("split", "central", "chains")
        ],
        "unexpected FP32 failure record",
    )
    require(
        scientific(failed["cases"]) == scientific(cpu["cases"][3:]),
        "FP32 host-field results differ",
    )
    for name in ("experiments.py", "run.py"):
        require(
            digest(measured_source / name)
            == cpu["provenance"]["source_sha256"]["companion/" + name],
            "measured source snapshot mismatch",
        )

    # Rebuild exact references from all stored FP64 inputs, without a CK dense product.
    for case in cpu["cases"][:2]:
        for trial in case["trials"]:
            exact, exponent = exact_product(
                trial["x"], trial["y"], loop_table(tuple(trial["levels"]))
            )
            scale = math.hypot(*trial["x"]) * math.hypot(*trial["y"])
            verify_measurement(trial, exact, exponent, scale, trial["D"])
    for trial in cpu["cases"][2]["trials"]:
        from .experiments import dyadic

        factors = trial["factors"]
        exact, exponent = dyadic(factors[0])
        for factor in factors[1:]:
            other, exp = dyadic(factor)
            exact = formal_product(exact, other, loop_table((trial["n"],)))
            exponent += exp
        d, length = 1 << trial["n"], trial["length"]
        scale = math.prod(math.hypot(*v) for v in factors)
        for method in ("converted", "retained"):
            verify_measurement(
                trial[method], exact, exponent, scale, length * d * (2 * d) ** ((length - 2) / 2)
            )
        a, b = trial["retained"]["l2_error"], trial["converted"]["l2_error"]
        require(
            trial["comparison"] == ("smaller" if a < b else "larger" if a > b else "equal"),
            "chain comparison mismatch",
        )
    for case in cpu["cases"][3:]:
        regenerated = run_case(
            case["id"], Engine(), 261139853, [1, 2, 3, 4, 5, 6], [(1, 2), (2, 2), (2, 3), (3, 3)], 4
        )
        recorded = {k: v for k, v in case.items() if k not in ("elapsed_seconds", "input_sha256")}
        require(regenerated == recorded, "exact host case regeneration mismatch")


def aggregate(cases):
    result = {"cases": {}}
    for case in cases:
        entry = {
            "trials": len(case["trials"]),
            "checks": len(case["checks"]),
            "failed_checks": sum(not v for v in case["checks"].values()),
        }
        if case["id"] in ("split", "central"):
            trials = case["trials"]
            entry["max_eta"] = max(t["eta"] for t in trials if t["eta"] is not None)
            entry["max_error_to_tolerance"] = max(
                t["max_abs_error"] / t["tolerance"] for t in trials if t["tolerance"]
            )
            entry["cross_ideal_zero_domains"] = [
                t["levels"]
                for t in trials
                if t["label"] == "cross_ideals" and t["exactly_zero"] and t["max_abs_error"] == 0
            ]
            if case["id"] == "central":
                entry["max_factor_swap_absolute_residual"] = max(
                    t.get("factor_swap_max_abs", 0) for t in trials
                )
                entry["max_factor_swap_to_allowed_tolerance"] = max(
                    t["factor_swap_max_abs"] / (2 * t["tolerance"])
                    for t in trials
                    if t.get("tolerance") and "factor_swap_max_abs" in t
                )
        elif case["id"] == "chains":
            entry["comparison_counts"] = case["comparison_counts"]
            entry["by_n_length"] = [
                {
                    "n": n,
                    "length": length,
                    **{
                        k: sum(
                            t["n"] == n and t["length"] == length and t["comparison"] == k
                            for t in case["trials"]
                        )
                        for k in ("smaller", "equal", "larger")
                    },
                }
                for n in (1, 2, 3, 4)
                for length in (4, 8)
            ]
        elif case["id"] == "characteristic2":
            entry["exhaustive_F2_idempotents"] = case["exhaustive_F2_idempotents"]
            entry["basis_pairs_checked_across_sampled_squares"] = sum(
                t["basis_pairs_checked"] for t in case["trials"]
            )
        elif case["id"] == "lifting":
            entry["bound_saturating_trials"] = sum(
                t["max_coefficient"] == t["bound_2kD"] for t in case["trials"]
            )
            entry["unsafe_prime_control"] = case["unsafe_prime_control"]
        result["cases"][case["id"]] = entry
    chains = next(c for c in cases if c["id"] == "chains")
    witness = max(
        (t for t in chains["trials"] if t["comparison"] == "larger"),
        key=lambda t: t["retained"]["l2_error"] / t["converted"]["l2_error"],
    )
    result["retained_split_worse_witness"] = copy.deepcopy(witness)
    return result


def publish(reports, measured_source, output):
    (cpu, cpu_hash), (gpu, gpu_hash), (failed, failed_hash) = [read_report(p) for p in reports]
    validate(cpu, gpu, failed, measured_source)
    # Whitelist only scientific fields; no raw transcripts, paths, or timings.
    entries = []
    for label, report, checksum in (
        ("cpu-f64", cpu, cpu_hash),
        ("gpu-f64", gpu, gpu_hash),
        ("gpu-f32-incomplete", failed, failed_hash),
    ):
        item = {
            "id": label,
            "original_report_sha256": checksum,
            "state": report["state"],
            "parameters": report["parameters"],
            "versions": report["versions"],
            "arithmetic": report["arithmetic"],
            "failures": report["failures"],
            "compiled_gpu_calls": report["compiled_gpu_calls"],
            "product_vectors": report["product_vectors"],
            "saved_case_ids": [c["id"] for c in report["cases"]],
            "case_input_sha256": {c["id"]: c["input_sha256"] for c in report["cases"]},
            "case_data": "fp64-cases.json",
            "case_data_scope": "all cases"
            if label != "gpu-f32-incomplete"
            else "characteristic2 and lifting only (host arithmetic)",
        }
        if "gpu" in report:
            item["gpu"] = report["gpu"]
        entries.append(item)
    evidence = {
        "schema_version": 1,
        "paper": PAPER_ID,
        "reviewed_pdf_sha256": PAPER_SHA256,
        "runs": entries,
        "measured_provenance": cpu["provenance"],
        "review": {
            "report_checksums_verified": True,
            "matching_fp64_inputs_and_sources": True,
            "fp64_scientific_cases_identical": True,
            "exact_references_and_metrics_recomputed": True,
            "exact_host_cases_regenerated": True,
            "gpu_replayed_during_review": False,
            "floating_fp32_measurements_available": False,
            "reviewer_sha256": digest(Path(__file__)),
            "current_experiments_sha256": digest(Path(__file__).with_name("experiments.py")),
            "post_measurement_change": "unit roundoff now a Python float; avoids FP32 JSON serialization failure; no product or input formula change",
        },
    }
    data = {"schema_version": 1, "paper": PAPER_ID, "cases": scientific(cpu["cases"])}
    metrics = aggregate(cpu["cases"])
    # Validate first; then create an exclusively new public directory.
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("evidence.json", evidence),
        ("fp64-cases.json", data),
        ("analysis.json", metrics),
    ):
        (output / name).write_text(canonical(value))
    source = output / "source"
    source.mkdir()
    for name in ("experiments.py", "run.py"):
        (source / name).write_bytes((measured_source / name).read_bytes())
    files = sorted(p for p in output.rglob("*") if p.is_file())
    (output / "SHA256SUMS").write_text(
        "".join(digest(p) + "  " + p.relative_to(output).as_posix() + "\n" for p in files)
    )
    print("Verified reports and wrote scientific evidence; original reports unchanged.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--fp32", type=Path, required=True)
    parser.add_argument("--measured-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    require(
        output.is_relative_to(ROOT / "docs/papers" / PAPER_ID)
        and output != ROOT / "docs/papers" / PAPER_ID,
        "output must be a new child of the paper documentation directory",
    )
    publish([args.cpu, args.gpu, args.fp32], args.measured_source, output)


if __name__ == "__main__":
    main()
