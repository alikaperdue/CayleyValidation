# SPDX-License-Identifier: Apache-2.0
"""Verify the returned three-run campaign and publish scientific extracts only.

No experiments or device operations run here. Originals are opened read-only.
The accepted campaign parameters are deliberately explicit: a different campaign
needs a separate scope review rather than silently replacing these findings.
"""

import argparse
import collections
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .run import PAPER_ID, PAPER_SHA256, ROOT

TAGS = ("cpu-f64", "gpu-f64", "gpu-f32")
LABEL_COUNTS = {
    "parentheses": {"printed_tree": 81, "reassociation_changes_value": 1},
    "classical": {
        "unit_witness": 6,
        "expanded_literal_specialization": 192,
        "printed_vs_classical_sample": 192,
        "eq23_nonassociative": 6,
    },
    "vectors": {
        "norm_based_deduction": 12,
        "eq24_with_declared_angle": 12,
        "eq25_vector_part": 12,
        "random_norm_deduction": 32,
    },
    "complex_closure": {
        "eq27_velocity_zero": 1,
        "eq31_mass_zero": 1,
        "B_average_zero": 1,
        "eq30_pole": 1,
        "map_types": 1,
        "three_dimensional_extension": 32,
    },
    "interval": {
        "ordinary_denominator_partial_sum": 7,
        "outside_interval": 6,
        "both_denominator_readings": 7,
        "weighted_extension": 7,
        "zero_link_undefined": 1,
    },
    "partitions": {
        "double_conjugate_formula": 36,
        "eq37_involution_measurement": 36,
        "positive_minimum_counterexample": 1,
        "min_zero_restriction": 2,
        "infinite_domain_obstruction": 1,
    },
}
SCIENTIFIC_KEYS = (
    "schema_version",
    "paper_id",
    "state",
    "parameters",
    "arithmetic",
    "versions",
    "provenance",
    "cases",
    "failures",
    "completed_cases",
    "ck_products",
    "gpu",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_run(directory, tag):
    listed = set()
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = directory / name
        require(path.resolve().is_relative_to(directory.resolve()), "unsafe checksum path")
        require(name not in listed and path.is_file(), "duplicate or missing manifest member")
        require(sha(path) == expected, "raw checksum mismatch")
        listed.add(name)
    actual = {
        p.relative_to(directory).as_posix()
        for p in directory.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    require(listed == actual, "raw manifest does not enumerate the full run")
    report = json.loads((directory / "report.json").read_text())
    require(
        report["schema_version"] == 1 and report["paper_id"] == PAPER_ID,
        "wrong report schema or paper",
    )
    require(
        report["state"] == "complete" and report["failures"] == [], "incomplete or failed campaign"
    )
    p = report["parameters"]
    require(p["backend"] == ("cpu" if tag == "cpu-f64" else "gpu"), "backend mismatch")
    require(p["dtype"] == ("float32" if tag == "gpu-f32" else "float64"), "precision mismatch")
    require(p["seed"] == 12070996 and p["samples"] == 32, "unreviewed seed or sample count")
    require(p["dimensions"] == [1, 2, 4, 8, 16, 32], "unreviewed dimensions")
    require(p["cutoffs"] == [1, 2, 4, 8, 16, 32, 64], "unreviewed cutoffs")
    require(p["cases"] == list(LABEL_COUNTS), "case selection mismatch")
    require(report["completed_cases"] == p["cases"], "case completion mismatch")
    require([c["case"] for c in report["cases"]] == p["cases"], "missing or duplicate case results")
    require(report["ck_products"] == 7168, "product-count mismatch")
    require(report["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256, "PDF identity mismatch")
    for label, expected in report["provenance"]["source_sha256"].items():
        if label.startswith("binary/"):
            continue
        path = directory / "source" / label
        require(
            path.resolve().is_relative_to((directory / "source").resolve()), "unsafe source label"
        )
        require(path.is_file() and sha(path) == expected, "source identity mismatch")
    require(
        "binary/compiled_gpu" in report["provenance"]["source_sha256"],
        "compiled library identity missing",
    )
    if tag.startswith("gpu"):
        require(
            report.get("gpu_prerequisites")
            == {"cupy_imported": True, "compiled_library_loaded": True},
            "GPU prerequisites incomplete",
        )
        require(
            all(
                k in report.get("gpu", {})
                for k in ("model", "cupy", "runtime", "driver", "kernel_abi")
            ),
            "GPU provenance incomplete",
        )
    for case in report["cases"]:
        require(case["passed"], "failed case")
        require(
            collections.Counter(r["label"] for r in case["rows"]) == LABEL_COUNTS[case["case"]],
            "row coverage mismatch",
        )
        for row in case["rows"]:
            require(row["passed"], "failed row")
            if "residual_linf" in row:
                residual = float(np.max(np.abs(np.asarray(row["lhs"]) - np.asarray(row["rhs"]))))
                require(residual == row["residual_linf"], "serialized residual is inconsistent")
                tol = row["tolerance"]
                require(np.isfinite(tol) and tol >= 0, "invalid tolerance")
                expectation = row["expectation"]
                require(
                    expectation in ("equal", "different", "measure_only"), "unknown expectation"
                )
                require(
                    expectation == "measure_only"
                    or (residual > tol if expectation == "different" else residual <= tol),
                    "row expectation is inconsistent",
                )
    return report


def summarize(report):
    result = {}
    for case in report["cases"]:
        by_label = collections.defaultdict(list)
        for row in case["rows"]:
            by_label[row["label"]].append(row)
        labels = {}
        for label, rows in by_label.items():
            numerical = [r for r in rows if "residual_linf" in r]
            info = {"rows": len(rows)}
            if numerical:
                info.update(
                    {
                        "residual_min": min(r["residual_linf"] for r in numerical),
                        "residual_max": max(r["residual_linf"] for r in numerical),
                        "tolerance_max": max(r["tolerance"] for r in numerical),
                        "within_tolerance": sum(
                            r["residual_linf"] <= r["tolerance"] for r in numerical
                        ),
                    }
                )
            labels[label] = info
        result[case["case"]] = {
            "rows": len(case["rows"]),
            "kinds": dict(collections.Counter(r["kind"] for r in case["rows"])),
            "labels": labels,
        }
    return result


def assess(reports):
    cpu, gpu64, gpu32 = (reports[t] for t in TAGS)
    source_ids = cpu["provenance"]["source_sha256"]
    for report in reports.values():
        require(report["provenance"]["source_sha256"] == source_ids, "campaign sources differ")
        for key in ("validation", "kernel"):
            require(report["provenance"][key] == cpu["provenance"][key], "Git provenance differs")
        require(report["versions"] == cpu["versions"], "host software versions differ")
    require(cpu["cases"] == gpu64["cases"], "CPU/GPU FP64 case records differ")
    require(gpu64["gpu"] == gpu32["gpu"], "GPU runtime identities differ")
    max_delta = 0.0
    max_where = None
    for a, b in zip(cpu["cases"], gpu32["cases"]):
        for index, (x, y) in enumerate(zip(a["rows"], b["rows"])):
            require(
                (x["label"], x["kind"], x.get("inputs"))
                == (y["label"], y["kind"], y.get("inputs")),
                "precision runs have different inputs or row identities",
            )
            if "lhs" in x:
                delta = float(np.max(np.abs(np.asarray(x["lhs"]) - np.asarray(y["lhs"]))))
                if delta > max_delta:
                    max_delta, max_where = (
                        delta,
                        {"case": a["case"], "row_index": index, "label": x["label"]},
                    )
    classical = cpu["cases"][1]["rows"]
    per_dimension = {}
    for d in cpu["parameters"]["dimensions"]:
        rows = [
            r
            for r in classical
            if r["label"] == "printed_vs_classical_sample" and r["inputs"]["dimension"] == d
        ]
        per_dimension[str(d)] = {
            "samples": len(rows),
            "disagree": sum(r["residual_linf"] > r["tolerance"] for r in rows),
            "max_residual": max(r["residual_linf"] for r in rows),
        }
    partition_rows = [
        r for r in cpu["cases"][5]["rows"] if r["label"] == "eq37_involution_measurement"
    ]
    for r in partition_rows:
        f = np.array(r["inputs"]["f"])
        require(
            np.array_equal(np.asarray(r["lhs"]), f - f.min()),
            "double conjugation does not equal min-normalization",
        )
    normal = next(r for r in partition_rows if r["inputs"]["f"] == [0, 5])
    f = np.array(normal["inputs"]["f"])
    conjugate = f.max() - f
    summed = f + conjugate
    maximum = np.maximum(f, conjugate)
    return {
        "schema_version": 1,
        "paper_id": PAPER_ID,
        "review_date": "2026-12-12",
        "rows_per_run": sum(len(c["rows"]) for c in cpu["cases"]),
        "numeric_rows_per_run": sum("residual_linf" in r for c in cpu["cases"] for r in c["rows"]),
        "cpu_gpu_f64_case_records_identical": True,
        "same_source_manifest": True,
        "same_inputs": True,
        "gpu_f32_vs_cpu_f64_max_lhs_difference": max_delta,
        "max_difference_row": max_where,
        "classical_measurements_by_base_dimension": per_dimension,
        "partition_min_normalization_matches_all_36": True,
        "min_zero_domain_closure_counterexample": {
            "derivation": "Host deduction from returned f=[0,5]; not an additional device run",
            "f": f.tolist(),
            "T_f": conjugate.tolist(),
            "f_plus_T_f": summed.tolist(),
            "pointwise_max": maximum.tolist(),
            "T_squared_of_sum": (summed - summed.min()).tolist(),
            "minimum_of_sum": int(summed.min()),
            "minimum_of_max": int(maximum.min()),
        },
        "runs": {tag: summarize(r) for tag, r in reports.items()},
    }


def publish(input_root, output):
    directories = {tag: input_root / f"{PAPER_ID}-{tag}" for tag in TAGS}
    reports = {tag: read_run(directories[tag], tag) for tag in TAGS}
    analysis = assess(reports)
    output.mkdir(parents=True, exist_ok=False)

    def write(name, value):
        (output / name).write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    identities = {}
    for tag, report in reports.items():
        raw_hash = sha(directories[tag] / "report.json")
        raw_manifest_hash = sha(directories[tag] / "SHA256SUMS")
        extract = {key: report[key] for key in SCIENTIFIC_KEYS if key in report}
        extract["reviewed_extract_schema"] = 1
        extract["raw_report_sha256"] = raw_hash
        extract["raw_checksum_manifest_sha256"] = raw_manifest_hash
        write(f"{tag}.json", extract)
        identities[tag] = {
            "raw_report_sha256": raw_hash,
            "raw_checksum_manifest_sha256": raw_manifest_hash,
            "published_extract": f"{tag}.json",
        }
    files = reports["cpu-f64"]["provenance"]["source_sha256"]
    retained = {}
    for label, expected in files.items():
        if label.startswith(("documentation/", "binary/")):
            continue
        target = output / "source" / label
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directories["cpu-f64"] / "source" / label, target)
        require(sha(target) == expected, "copied execution source changed")
        retained[label] = expected
    write("analysis.json", analysis)
    write(
        "manifest.json",
        {
            "schema_version": 1,
            "paper_id": PAPER_ID,
            "reviewed_pdf_sha256": PAPER_SHA256,
            "raw_identities": identities,
            "retained_execution_sources": retained,
            "excluded_fields": ["elapsed_seconds", "gpu_prerequisites"],
            "excluded_snapshots": "Historical Stage 1 documentation omitted; identities retained in extract manifests. Compiled binaries are identified by hashes, not redistributed.",
        },
    )
    (output / "SHA256SUMS").write_text(
        "".join(
            f"{sha(p)}  {p.relative_to(output).as_posix()}\n"
            for p in sorted(output.rglob("*"))
            if p.is_file()
        )
    )
    return analysis


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "validation-output")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    analysis = publish(args.input_root, args.output)
    print(
        json.dumps(
            {
                key: analysis[key]
                for key in (
                    "rows_per_run",
                    "cpu_gpu_f64_case_records_identical",
                    "same_source_manifest",
                    "gpu_f32_vs_cpu_f64_max_lhs_difference",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
