# SPDX-License-Identifier: Apache-2.0
"""Audit the returned campaign and create reviewed, portable evidence extracts.

This performs host-only analysis of saved reports; it never runs an experiment.
Output must be a fresh directory. Original reports are never modified.
"""

import argparse
import hashlib
import json
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from .experiments import CASES, KINDS
from .run import PAPER_SHA256, ROOT

TAGS = ("cpu-f64", "gpu-f64", "gpu-f32")
EXPECTED_LEVELS = {
    "cpu-f64": [4, 5, 6, 7],
    "gpu-f64": [4, 5, 6, 7, 10, 12],
    "gpu-f32": [4, 5, 6, 7, 10, 12],
}
METRICS = {
    "unbinding": (
        "raw_unbinding_cosine",
        "negative_recovery_residual",
        "conjugate_recovery_residual",
        "reassociation_gap",
        "right_nested_peel_residual",
        "left_nested_peel_residual",
    ),
    "orbit": (
        "lag4_max_residual",
        "fft_peak_frequency",
        "quarter_bin_energy",
        "lag4_residuals",
        "raw_product_norms",
        "fft_energy_fractions",
    ),
    "capacity": (
        "target_cosine_sign_corrected",
        "heldout_rms_cosine",
        "snr_absolute_target_over_heldout_rms",
        "crosstalk_vector_norm",
    ),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def row_key(case, row):
    return case, row["level"], row.get("kind"), row.get("trial"), row.get("load")


def indexed(report):
    out = {}
    for block in report["cases"]:
        for row in block["rows"]:
            key = row_key(block["id"], row)
            if key in out:
                raise ValueError("duplicate_row_identity")
            out[key] = row
    return out


def expected_keys(p):
    keys = {("certificate", n, None, None, None) for n in p["certificate_levels"]}
    for n in p["levels"]:
        for trial in range(p["samples"]):
            keys.update(
                (case, n, kind, trial, None) for case in ("unbinding", "orbit") for kind in KINDS
            )
            keys.update(("capacity", n, None, trial, load) for load in p["loads"])
    return keys


def audit(report, tag):
    if report["schema_version"] != 1 or report["paper_id"] != "Phase-Transport Operational Routing":
        raise ValueError("report_schema_or_paper_mismatch")
    p = report["parameters"]
    expected = {
        "backend": "cpu" if tag == "cpu-f64" else "gpu",
        "dtype": "float32" if tag == "gpu-f32" else "float64",
        "seed": 20260531,
        "levels": EXPECTED_LEVELS[tag],
        "certificate_levels": [10, 12, 18, 20],
        "samples": 8,
        "steps": 64,
        "burn_in": 16,
        "loads": [1, 8, 14, 15, 16, 32],
        "probes": 64,
        "cases": list(CASES),
        "allow_expensive": tag != "cpu-f64",
    }
    if p != expected or report["state"] != "passed" or report["failures"]:
        raise ValueError("unexpected_parameters_or_failed_report")
    if (
        not report["source_unchanged_during_run"]
        or report["provenance"]["reviewed_pdf_sha256"] != PAPER_SHA256
    ):
        raise ValueError("unverified_source_identity")
    if [b["id"] for b in report["cases"]] != list(CASES):
        raise ValueError("case_order_or_selection_mismatch")
    rows = indexed(report)
    if set(rows) != expected_keys(p):
        raise ValueError("row_coverage_mismatch")
    for block in report["cases"]:
        if block["state"] != "measured" or len(block["rows"]) != block["expected_rows"]:
            raise ValueError("incomplete_case")
        for row in block["rows"]:
            if row["dimension"] != 2 ** row["level"] or not all(row["checks"].values()):
                raise ValueError("dimension_or_analysis_control_failure")
            dtype = p["dtype"]
            arithmetic_tolerance = float(32 * np.finfo(dtype).eps * row["dimension"])
            if block["id"] == "unbinding":
                if (
                    row["arithmetic_tolerance"] != arithmetic_tolerance
                    or abs(
                        row["similarity_residual_from_printed"] - row["raw_unbinding_cosine"] - 0.60
                    )
                    > 1e-14
                ):
                    raise ValueError("unbinding_analysis_inconsistency")
            if block["id"] == "orbit":
                lengths = {
                    "lag4_residuals": 61,
                    "lag2_cosines": 63,
                    "raw_product_norms": 64,
                    "fft_frequencies": 25,
                    "fft_energy_fractions": 25,
                }
                if any(len(row[k]) != count for k, count in lengths.items()):
                    raise ValueError("orbit_measurement_length_mismatch")
                power = np.asarray(row["fft_energy_fractions"])
                if (
                    abs(float(power.sum()) - 1) > 1e-12
                    or row["fft_peak_frequency"] != row["fft_frequencies"][int(np.argmax(power))]
                    or row["quarter_bin_energy"] != power[12]
                    or row["lag4_max_residual"] != max(row["lag4_residuals"])
                    or row["arithmetic_tolerance_accumulated"] != arithmetic_tolerance * p["steps"]
                ):
                    raise ValueError("orbit_analysis_inconsistency")
            if block["id"] == "capacity":
                if (
                    len(row["heldout_cosines"]) != p["probes"]
                    or len(row["inbundle_nontarget_cosines"]) != row["load"] - 1
                ):
                    raise ValueError("capacity_measurement_length_mismatch")
                noise = float(np.sqrt(np.mean(np.square(row["heldout_cosines"]))))
                signal = row["target_cosine_sign_corrected"]
                if (
                    abs(noise - row["heldout_rms_cosine"]) > 1e-14
                    or abs(abs(signal) / noise - row["snr_absolute_target_over_heldout_rms"])
                    > 1e-12
                    or row["target_cosine_raw"] != -signal
                    or row["snr_exceeds_15_under_our_definition"] != (abs(signal) / noise > 15)
                    or row["target_beats_all_inbundle_candidates"]
                    != all(signal > v for v in row["inbundle_nontarget_cosines"])
                    or row["arithmetic_tolerance"] != arithmetic_tolerance
                ):
                    raise ValueError("capacity_analysis_inconsistency")
    calls = (
        len(p["levels"])
        * p["samples"]
        * (10 * len(KINDS) + p["steps"] * len(KINDS) + 2 + max(p["loads"]) + len(p["loads"]))
    )
    expected_calls = {
        "dense_calls": calls,
        "compiled_gpu_calls": calls if p["backend"] == "gpu" else 0,
    }
    if report["product_counts"] != expected_calls:
        raise ValueError("product_count_mismatch")
    return {
        "row_count": len(rows),
        "exact_row_coverage_verified": True,
        "analysis_controls_passed": True,
        "source_stable_during_run": True,
        "product_counts": expected_calls,
    }


def describe(values):
    a = np.asarray(values, dtype=float)
    return {
        "count": len(a),
        "mean": float(a.mean()),
        "sample_std": float(a.std(ddof=1)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def summarize(report):
    summaries = {}
    for case in ("unbinding", "orbit", "capacity"):
        rows = next(b["rows"] for b in report["cases"] if b["id"] == case)
        groups = []
        for level in report["parameters"]["levels"]:
            variants = report["parameters"]["loads"] if case == "capacity" else KINDS
            label = "load" if case == "capacity" else "kind"
            for variant in variants:
                selected = [r for r in rows if r["level"] == level and r[label] == variant]
                scalar_keys = [k for k in METRICS[case] if not isinstance(selected[0][k], list)]
                group = {
                    "level": level,
                    "dimension": 2**level,
                    label: variant,
                    "metrics": {k: describe([r[k] for r in selected]) for k in scalar_keys},
                }
                if case == "orbit":
                    group["final_lag4_residual"] = describe(
                        [r["lag4_residuals"][-1] for r in selected]
                    )
                    # Index j measures ||x[j+4]-x[j]||; j>=burn_in uses two retained-era states.
                    group["post_burn_max_lag4_residual"] = describe(
                        [
                            max(r["lag4_residuals"][report["parameters"]["burn_in"] :])
                            for r in selected
                        ]
                    )
                if case == "capacity":
                    group["snr_exceeds_15_count"] = sum(
                        r["snr_exceeds_15_under_our_definition"] for r in selected
                    )
                    group["target_wins_count"] = sum(
                        r["target_beats_all_inbundle_candidates"] for r in selected
                    )
                groups.append(group)
        summaries[case] = groups
    return summaries


def compare(left, right):
    a, b = indexed(left), indexed(right)
    common = a.keys() & b.keys()
    for key in common:
        for field in ("input_sha256", "input_prefix_sha256", "target_input_sha256"):
            if a[key].get(field) != b[key].get(field):
                raise ValueError("paired_input_hash_mismatch")
        if key[0] == "certificate" and a[key] != b[key]:
            raise ValueError("exact_certificate_mismatch")
    differences = {}
    for case, metrics in METRICS.items():
        keys = [k for k in common if k[0] == case]
        differences[case] = {
            m: max(float(np.max(np.abs(np.asarray(a[k][m]) - np.asarray(b[k][m])))) for k in keys)
            for m in metrics
        }
    return {
        "shared_rows": len(common),
        "input_hashes_match": True,
        "exact_certificates_match": True,
        "max_absolute_measurement_differences": differences,
    }


def source_path(label):
    suffix = label.split("/", 1)[1]
    kernel = Path(ck.__file__).resolve().parent
    directories = {
        "companion": Path(__file__).parent,
        "kernel": kernel,
        "kernel-source": kernel.parent,
        "validation": ROOT,
        "guide": ROOT / "docs/papers/Phase-Transport Operational Routing",
    }
    base = directories[label.split("/", 1)[0]].resolve()
    path = (base / suffix).resolve()
    if not path.is_relative_to(base):
        raise ValueError("unsafe_source_label")
    return path


def create_review(inputs, output):
    reports, input_hashes, audits = {}, {}, {}
    for tag in TAGS:
        path = inputs / f"phase-routing-{tag}-s20260531/report.json"
        digest = sha(path)
        if path.with_name("SHA256SUMS").read_text() != digest + "  report.json\n":
            raise ValueError("raw_report_checksum_mismatch")
        report = json.loads(
            path.read_text(),
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite_json")),
        )
        # Round-trip validation also rejects nonfinite numbers encoded as huge exponents.
        json.dumps(report, allow_nan=False)
        audits[tag] = audit(report, tag)
        reports[tag], input_hashes[tag] = report, digest
    measured_hashes = reports["cpu-f64"]["provenance"]["source_sha256"]
    binaries = []
    for tag in TAGS:
        hashes = reports[tag]["provenance"]["source_sha256"]
        if any(hashes.get(k) != v for k, v in measured_hashes.items()):
            raise ValueError("campaign_source_mismatch")
        if (
            reports[tag]["provenance"]["validation"]
            != reports["cpu-f64"]["provenance"]["validation"]
            or reports[tag]["provenance"]["kernel"] != reports["cpu-f64"]["provenance"]["kernel"]
        ):
            raise ValueError("campaign_revision_mismatch")
        if tag != "cpu-f64":
            binaries.append(hashes["kernel/compiled_gpu_binary"])
    if len(set(binaries)) != 1:
        raise ValueError("gpu_binary_identity_mismatch")
    snapshots = {}
    for label, digest in measured_hashes.items():
        # Guide hashes remain in the reports. Mutable final prose is not needed
        # to replay the numerical code; omit obsolete Stage 1 guide snapshots.
        if not label.startswith("guide/"):
            path = source_path(label)
            if sha(path) != digest:
                raise ValueError("measured_source_not_available_unchanged")
            snapshots[label] = path.read_bytes()
    comparisons = {
        "cpu_f64_vs_gpu_f64": compare(reports["cpu-f64"], reports["gpu-f64"]),
        "gpu_f64_vs_gpu_f32": compare(reports["gpu-f64"], reports["gpu-f32"]),
    }
    output.mkdir(parents=True, exist_ok=False)
    whitelist = (
        "schema_version",
        "paper_id",
        "reviewed_version",
        "state",
        "parameters",
        "rng",
        "interpretation",
        "versions",
        "gpu",
        "provenance",
        "cases",
        "failures",
        "product_counts",
        "source_unchanged_during_run",
    )
    for tag, report in reports.items():
        extract = {key: report[key] for key in whitelist if key in report}
        extract["evidence_role"] = (
            "reviewed scientific extract; timing and operation-budget metadata omitted; measurements unchanged"
        )
        extract["original_report_sha256"] = input_hashes[tag]
        dump(output / f"{tag}.json", extract)
    for label, data in snapshots.items():
        target = output / "source" / label
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    review_source = output / "review-source" / "review.py"
    review_source.parent.mkdir()
    review_source.write_bytes(Path(__file__).read_bytes())
    manifest = {
        "schema_version": 1,
        "reviewed_on": "2026-12-12",
        "review_tool_sha256": sha(review_source),
        "original_report_sha256": input_hashes,
        "audits": audits,
        "paired_comparisons": comparisons,
        "source_snapshot_sha256": {k: measured_hashes[k] for k in snapshots},
        "guide_hash_policy": "historical guide hashes retained in extracts; final prose is updated outside measured-source snapshots",
        "compiled_binary_policy": "both GPU reports record the same binary SHA-256; binary is unavailable locally for rehashing and is not published",
        "raw_report_policy": "original local reports and SHA256SUMS preserved byte-for-byte; transcript is not measurement evidence",
    }
    dump(output / "audit.json", manifest)
    dump(output / "summary.json", {tag: summarize(report) for tag, report in reports.items()})
    (output / "SHA256SUMS").write_text(
        "".join(
            f"{sha(p)}  {p.relative_to(output).as_posix()}\n"
            for p in sorted(output.rglob("*"))
            if p.is_file()
        )
    )
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "validation-output")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    manifest = create_review(args.inputs, args.output)
    print("Reviewed rows:", {tag: block["row_count"] for tag, block in manifest["audits"].items()})


if __name__ == "__main__":
    main()
