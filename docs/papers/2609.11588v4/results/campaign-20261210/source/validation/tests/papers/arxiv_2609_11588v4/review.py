# SPDX-License-Identifier: Apache-2.0
"""Validate the returned primary CPU/GPU campaign and publish sanitized evidence.

No experiments or GPU calls are made. Original reports are read without modification.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from tests import KERNEL_ROOT

from .run import PAPER_SHA256, ROOT

DTYPES = ("float64", "complex128", "float32", "complex64")
GROUPS = {"leaf", "counts", "parameters", "rings", "numerics"}
PARAMETERS = ((-1, -1, -1, -1, -1), (1, 1, 1, 1, 1), (-4, 1, 4, -1, 4), (4, -4, -1, 4, -4))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(row):
    case = row["case"]
    if case.startswith("A1_") or case == "5_printed_zero_divisor_control":
        return (case,)
    if case.startswith(("A2_", "A4_")):
        return (case, row["level"])
    if case == "3_parameter_branches_A7_transport":
        return (case, tuple(row["parameters"]), row["sample"])
    if case == "3_odd_ring_one_call":
        return (case, row["modulus"], row["dimension"], row["sample"])
    if case == "6_gpu_vs_paper_ql":
        return (
            case,
            row["level"] if "level" in row else row["dimension"].bit_length() - 1,
            row["sample"],
            row["family"],
        )
    require(case in ("5_rounding_exact", "3_dense_full_output"), "Unknown measurement case")
    return (case, row["level"], row["sample"], row["family"], row["leaf"], row["accumulation"])


def expected_identities(params):
    maximum, samples, cutoff = params["max_level"], params["samples"], params["exact_level"]
    keys = {
        ("A1_leaf_all_real_basis_planes",),
        ("A1_transpose_negative_control",),
        ("5_printed_zero_divisor_control",),
    }
    for level in range(1, max(10, maximum) + 1):
        keys.add(("A2_recurrences_vs_closed_forms", level))
        if level <= 10:
            keys.update((case, level) for case in ("A2_table7", "A4_schedule_comparisons"))
        if level <= maximum:
            keys.add(("A2_executed_M", level))
    keys.update(
        ("3_parameter_branches_A7_transport", p, sample)
        for p in PARAMETERS
        for sample in range(samples)
    )
    keys.update(
        ("3_odd_ring_one_call", modulus, 1 << level, sample)
        for modulus in (3, 5, 15, 17)
        for level in range(1, 6)
        for sample in range(samples)
    )
    for level in range(1, maximum + 1):
        families = ("gaussian", "correlated", "cancellation") + (
            ("near_zero_divisor",) if level >= 4 else ()
        )
        case = "5_rounding_exact" if level <= cutoff else "3_dense_full_output"
        for sample in range(samples):
            for family in families:
                keys.update(
                    (case, level, sample, family, leaf, mode)
                    for leaf in (False, True)
                    for mode in ("sequential", "blocked")
                )
                if params["backend"] == "gpu":
                    keys.add(("6_gpu_vs_paper_ql", level, sample, family))
    return keys


def sanitized(value):
    if isinstance(value, dict):
        return {k: sanitized(v) for k, v in value.items() if not k.endswith("_seconds")}
    if isinstance(value, list):
        return [sanitized(v) for v in value]
    if isinstance(value, float):
        require(math.isfinite(value), "Nonfinite measurement")
    return value


def load_report(directory):
    files = {name: directory / name for name in ("report.json", "measurements.jsonl", "SHA256SUMS")}
    entries = {}
    for line in files["SHA256SUMS"].read_text().splitlines():
        checksum, name = line.split("  ")
        require(
            name in ("report.json", "measurements.jsonl") and name not in entries,
            "Invalid checksum manifest",
        )
        entries[name] = checksum
    require(set(entries) == {"report.json", "measurements.jsonl"}, "Incomplete checksum manifest")
    require(
        all(sha(files[name]) == checksum for name, checksum in entries.items()),
        "Report checksum mismatch",
    )
    report = json.loads(files["report.json"].read_text())
    require(report["schema"] == "cayley-validation/2609.11588v4/1", "Unexpected report schema")
    require(
        report["paper_id"] == "2609.11588v4" and report["reviewed_pdf_sha256"] == PAPER_SHA256,
        "Wrong paper identity",
    )
    require(
        report["local_pdf_verified"] and report["supplied_pdf_sha256"] == PAPER_SHA256,
        "Supplied PDF not verified",
    )
    require(report["complete"] and not report["failures"], "Incomplete or failed run")
    require(
        len(report["groups_completed"]) == 5 and set(report["groups_completed"]) == GROUPS,
        "Incomplete groups",
    )
    rows = report["records"]
    require(
        rows == [json.loads(line) for line in files["measurements.jsonl"].read_text().splitlines()],
        "JSON and JSONL measurements disagree",
    )
    keys = [identity(row) for row in rows]
    require(
        len(set(keys)) == len(keys) and set(keys) == expected_identities(report["parameters"]),
        "Duplicate or missing experiment identities",
    )
    summary = report["summary"]
    require(
        summary["measurements"] == len(rows)
        and summary["case_counts"] == dict(Counter(r["case"] for r in rows)),
        "Incorrect summary counts",
    )
    require(summary["status"] == "passed" and summary["failed_measurements"] == 0, "Failed summary")
    for row in rows:
        require(
            row["passed"] is True and 0 <= row["residual"] <= row["tolerance"], "Failed measurement"
        )
        if "input_dtype" in row:
            require(
                row["input_dtype"] == row["output_dtype"] == report["parameters"]["dtype"],
                "Unexpected numerical precision",
            )
            require(
                row["dimension"] >= 2 and row["dimension"] & (row["dimension"] - 1) == 0,
                "Invalid dimension",
            )
            require(
                row["parameters"] == [-1] * (row["dimension"].bit_length() - 1), "Unexpected tower"
            )
        if row["case"] == "5_rounding_exact":
            require(
                row["error_inf"] == row["residual"] and row["paper_tolerance"] == row["tolerance"],
                "Exact metrics do not match residual/tolerance",
            )
        if row["case"] == "6_gpu_vs_paper_ql":
            require(
                row["gpu_vs_cpu_primitive"] <= row["tolerance"], "GPU/CPU primitive discrepancy"
            )
            if "gpu_exact_error" in row:
                require(
                    row["gpu_exact_error"]["error_inf"] <= row["tolerance"],
                    "GPU exact tolerance failure",
                )
        sanitized(row)  # Also reject nonfinite data before publishing.
    return report, {name: sha(path) for name, path in files.items()}


def summarize(cpu, gpu):
    exact = [r for r in cpu["records"] if r["case"] == "5_rounding_exact"]
    near = [r for r in exact if r["family"] == "near_zero_divisor"]
    device = [r for r in gpu["records"] if r["case"] == "6_gpu_vs_paper_ql"]
    numeric = [
        r for r in cpu["records"] if r["case"] in ("5_rounding_exact", "3_dense_full_output")
    ]
    witness = max(near, key=lambda r: r["relative_error"] or 0)
    variants = []
    for leaf in (False, True):
        for accumulation in ("sequential", "blocked"):
            selected = [r for r in exact if r["leaf"] == leaf and r["accumulation"] == accumulation]
            variants.append(
                {
                    "leaf": leaf,
                    "accumulation": accumulation,
                    "maximum_eta": max(r["eta"] for r in selected),
                    "maximum_near_zero_relative_error": max(
                        r["relative_error"] or 0
                        for r in selected
                        if r["family"] == "near_zero_divisor"
                    ),
                }
            )
    return {
        "cpu_measurements": len(cpu["records"]),
        "gpu_measurements": len(gpu["records"]),
        "exact_fixture_count": len(exact) // 4,
        "device_fixture_count": len(device),
        "maximum_ql_eta": max(r["eta"] for r in exact),
        "maximum_gpu_eta": max(
            r["gpu_exact_error"]["eta"] for r in device if "gpu_exact_error" in r
        ),
        "maximum_ql_residual_over_tolerance": max(r["residual"] / r["tolerance"] for r in numeric),
        "maximum_gpu_residual_over_tolerance": max(r["residual"] / r["tolerance"] for r in device),
        "maximum_gpu_vs_ql_residual": max(r["residual"] for r in device),
        "maximum_near_zero_gpu_relative_error": max(
            r["gpu_exact_error"]["relative_error"] or 0
            for r in device
            if r["family"] == "near_zero_divisor" and "gpu_exact_error" in r
        ),
        "near_zero_witness": sanitized(witness),
        "variants": variants,
    }


def build_evidence(reports, kernel_root=KERNEL_ROOT):
    loaded, origins = {}, {}
    for backend in ("cpu", "gpu"):
        for dtype in DTYPES:
            name = f"{backend}-{dtype}"
            loaded[name], origins[name] = load_report(reports / name)
            require(
                loaded[name]["parameters"]["backend"] == backend
                and loaded[name]["parameters"]["dtype"] == dtype,
                "Mislabelled run",
            )
    first = loaded["cpu-float64"]
    reference_params = {
        k: v for k, v in first["parameters"].items() if k not in ("backend", "dtype")
    }
    for report in loaded.values():
        require(report["provenance"] == first["provenance"], "Run source/version mismatch")
        require(
            {k: v for k, v in report["parameters"].items() if k not in ("backend", "dtype")}
            == reference_params,
            "Campaign parameter mismatch",
        )
    for label, checksum in first["provenance"]["source_sha256"].items():
        namespace, relative = label.split("/", 1)
        require(namespace in ("validation", "kernel"), "Unexpected source namespace")
        root = ROOT if namespace == "validation" else kernel_root
        path = (root / relative).resolve()
        require(
            path.is_relative_to(root.resolve()) and path.is_file() and sha(path) == checksum,
            "Recorded source does not match current experiment implementation",
        )
    summaries, pairs = {}, {}
    device_info = loaded["gpu-float64"]["gpu"]
    for dtype in DTYPES:
        cpu, gpu = loaded[f"cpu-{dtype}"], loaded[f"gpu-{dtype}"]
        require(gpu["gpu"] == device_info, "GPU library/device mismatch")
        host = [r for r in gpu["records"] if r["case"] != "6_gpu_vs_paper_ql"]
        require(sanitized(host) == sanitized(cpu["records"]), "CPU/GPU host measurements disagree")
        pairs[dtype] = {
            "parameters_match": True,
            "source_versions_match": True,
            "host_measurements_equal_without_timings": True,
            "fixture_identity_basis": "same seed, parameters, recorded source, versions and identical host numerical records; input vectors were not hashed by the runner",
        }
        summaries[dtype] = summarize(cpu, gpu)
    public = {
        "schema": "cayley-validation/2609.11588v4/reviewed-evidence/1",
        "paper_id": first["paper_id"],
        "reviewed_pdf_sha256": PAPER_SHA256,
        "provenance": first["provenance"],
        "gpu": device_info,
        "recorded_sources_match_current_implementation": True,
        "reviewer_source_sha256": sha(Path(__file__)),
        "report_file_sha256": origins,
        "pair_verification": pairs,
        "runs": {
            name: {
                "parameters": r["parameters"],
                "groups_completed": r["groups_completed"],
                "summary": r["summary"],
                "records": sanitized(r["records"]),
            }
            for name, r in loaded.items()
        },
    }
    summary = {
        "paper_id": first["paper_id"],
        "total_records": sum(len(r["records"]) for r in loaded.values()),
        "failed_measurements": 0,
        "device_comparisons": sum(v["device_fixture_count"] for v in summaries.values()),
        "by_dtype": summaries,
    }
    return public, summary, origins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="fresh public evidence directory"
    )
    args = parser.parse_args()
    public, summary, original = build_evidence(args.reports)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in (("measurements.json", public), ("summary.json", summary)):
        (args.output / name).write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    (args.output / "SHA256SUMS").write_text(
        "".join(
            f"{sha(args.output / name)}  {name}\n" for name in ("measurements.json", "summary.json")
        )
    )
    require(
        all(
            sha(args.reports / run / name) == checksum
            for run, files in original.items()
            for name, checksum in files.items()
        ),
        "Original reports changed during review",
    )
    print(f"Reviewed {summary['total_records']} records; originals unchanged.")


if __name__ == "__main__":
    main()
