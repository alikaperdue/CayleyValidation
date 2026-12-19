# SPDX-License-Identifier: Apache-2.0
"""Verify the reviewed report scope and export scientific evidence without GPU use.

This reads saved measurements; it does not execute any algebra products.
"""

import argparse
import copy
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

PAPER = "2606.27798v3"
PDF_SHA = "fc737919d2d8a792c56cabd9d466b87474d53b5656445f598e6a3633a15a228f"
ROOT = Path(__file__).resolve().parents[3]
CASES = ["real_involutions", "finite_dual", "shears", "matrix_example", "table1", "remark4"]
ROW_COUNTS = [45, 11, 4, 3, 12, 11]
CHECK_COUNTS = [245, 1867, 32, 101, 36, 17]
SNAPSHOTS = [
    "tests/papers/arxiv_2606_27798v3/" + name
    for name in ("__init__.py", "experiments.py", "run.py", "test_experiments.py")
] + ["tests/__init__.py", "tests/support/gpu_support.py", "pyproject.toml"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def require(truth, message):
    if not truth:
        raise ValueError(message)


def read_report(directory):
    data = (directory / "report.json").read_bytes()
    manifest = (directory / "SHA256SUMS").read_text().split()
    require(manifest == [sha(data), "report.json"], "raw report checksum mismatch")
    report = json.loads(data)
    require(report["schema_version"] == 1 and report["paper"] == PAPER, "report identity")
    require(
        report["state"] == "passed" and report["failures"] == [], "report is incomplete or failed"
    )
    for case in report["cases"]:
        saved = dict(case)
        digest = saved.pop("scientific_sha256")
        require(sha(canonical(saved)) == digest, "scientific case checksum mismatch")
    return report, sha(data)


def walk_measurements(obj, prefix=""):
    if isinstance(obj, dict):
        if {"max_abs", "tolerance", "holds"}.issubset(obj):
            yield prefix, obj
        for key, value in obj.items():
            yield from walk_measurements(value, prefix + "/" + str(key))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from walk_measurements(value, prefix + "/" + str(index))


def dual_rule(c, b, modulus, mu1, mu2=None):
    """Independent scalar specialization of the printed parameter conditions."""
    u, v = map(int, c)
    r, s = map(int, b)
    if mu2 is not None:
        return (
            (2 * u) % modulus == 0
            and math.gcd(r, modulus) == 1
            and (u * u + mu2 * r * r - mu1) % modulus == 0
        )
    return all(
        k % modulus == 0
        for k in (2 * u, u * u, r * r - 1, 2 * r * s, (r - 1) * u, (r - 1) * v + s * u)
    )


def validate_finite(row):
    label = row["label"]
    match = re.fullmatch(r"dual_Z([234]),involutions,mu=([12])", label)
    if match:
        modulus, mu1 = map(int, match.groups())
        mu2, left, right = None, "a", "b"
    else:
        match = re.fullmatch(r"dual_Z([234]),isomorphisms,mu1=([12]),mu2=([12])", label)
        require(match is not None, "unexpected finite configuration")
        modulus, mu1, mu2 = map(int, match.groups())
        left, right = "c", "d"
    expected = set(itertools.product(range(modulus), repeat=4))
    seen, accepted = set(), []
    for item in row["candidates"]:
        key = tuple(item[left] + item[right])
        require(
            key in expected and key not in seen,
            "finite candidate missing, duplicated or out of domain",
        )
        seen.add(key)
        predicted = dual_rule(item[left], item[right], modulus, mu1, mu2)
        require(
            item["conditions"]["holds"] == item["direct"]["holds"] == predicted,
            "finite scalar classification mismatch",
        )
        if predicted:
            accepted.append([item[left], item[right]])
    require(
        seen == expected and row["parameter_pair_count"] == len(expected),
        "finite enumeration incomplete",
    )
    require(row["accepted"] == accepted, "finite accepted set mismatch")


def validate_science(report):
    p = report["parameters"]
    require(p["seed"] == 260627798 and p["samples"] == 4, "seed or samples differ")
    require(p["base_dimensions"] == [1, 2, 4, 8, 16] and p["cases"] == CASES, "scope differs")
    require([c["name"] for c in report["cases"]] == CASES, "case coverage differs")
    for case, rows, checks in zip(report["cases"], ROW_COUNTS, CHECK_COUNTS):
        require(
            len(case["rows"]) == rows and len(case["checks"]) == checks,
            "row or check coverage differs",
        )
        require(all(type(v) is bool and v for v in case["checks"].values()), "case check failed")
        flattened = {
            f"row_{i}:{key}": value
            for i, row in enumerate(case["rows"])
            for key, value in row["checks"].items()
        }
        require(flattened == case["checks"], "case/row checks differ")
        for _, m in walk_measurements(case):
            require(
                all(math.isfinite(m[k]) and m[k] >= 0 for k in ("max_abs", "tolerance")),
                "invalid numerical measurement",
            )
            require(
                m["holds"] == (m["max_abs"] <= m["tolerance"]), "residual and comparison disagree"
            )
            if "expected_holds" in m:
                require(m["holds"] == m["expected_holds"], "measurement expectation failed")
        if case["name"] == "finite_dual":
            for row in case["rows"]:
                validate_finite(row)
        if case["name"] == "matrix_example":
            require(case["rows"][0]["computed_rhs"] == [0, 1, 0, 0], "printed discrepancy changed")
            require(
                case["rows"][0]["replacement_commutator"] == [1, 0, 0, -1], "replacement changed"
            )
            for row, modulus in zip(case["rows"][1:], (2, 3)):
                expected = set(itertools.product(range(modulus), repeat=4))
                require(
                    {tuple(c["b"]) for c in row["candidates"]} == expected
                    and len(row["candidates"]) == len(expected),
                    "matrix enumeration incomplete",
                )
                accepted = []
                for item in row["candidates"]:
                    b = item["b"]
                    predicted = (
                        b[0] == b[3]
                        and (2 * b[1]) % modulus == 0
                        and (2 * b[2]) % modulus == 0
                        and (b[0] ** 2 + b[1] * b[2]) % modulus == 1
                    )
                    require(
                        item["direct"]["holds"]
                        == item["conditions"]["holds"]
                        == item["example1_rule"]
                        == predicted,
                        "matrix classification mismatch",
                    )
                    if predicted:
                        accepted.append(b)
                require(row["accepted"] == accepted, "matrix accepted set mismatch")
        if case["name"] == "table1":
            require(
                [row["fixed_dimension"] for row in case["rows"]]
                == [1, 3, 1, 3, 3, 2, 2, 4, 3, 4, 3, 2],
                "Table 1 dimensions differ",
            )
        if case["name"] == "remark4":
            for row in case["rows"][-3:]:
                for key, expected in (("nucleus", 1), ("commuter", 1), ("skew_star", 0)):
                    m = row[key]
                    numerical = 8 - sum(s > m["tolerance"] for s in m["singular_values"])
                    require(
                        m["nullity"] == m["exact_integer_nullity"] == numerical == expected
                        and m["rank_agrees"],
                        "rank evidence mismatch",
                    )
    require(
        report["product_vectors"] == 3048956
        and report["bounded_integral_scalar_products"] == 2425363,
        "product coverage differs",
    )
    require(report["provenance"]["reviewed_pdf_sha256"] == PDF_SHA, "reviewed PDF differs")
    supplied = report["provenance"].get("supplied_pdf_sha256")
    require(supplied is None or supplied == PDF_SHA, "supplied PDF differs")


def input_payload(report):
    return [
        [
            {key: row[key] for key in ("label", "random_inputs", "parameters", "b") if key in row}
            for row in case["rows"]
        ]
        for case in report["cases"]
    ]


def key_outcomes(report):
    out = {}
    for case in report["cases"]:
        values = []
        for row in case["rows"]:
            values.append({k: row[k] for k in ("label", "accepted", "fixed_dimension") if k in row})
            if "nucleus" in row:
                values[-1]["exact_nullities"] = [
                    row[k]["exact_integer_nullity"] for k in ("nucleus", "commuter", "skew_star")
                ]
        out[case["name"]] = values
    return out


def positive_measurements(case):
    for row in case["rows"]:
        for path, m in walk_measurements(row["measurements"], row["label"]):
            if m["expected_holds"]:
                yield path, m
        if row.get("direct", {}).get("holds"):
            yield from walk_measurements(row["direct"], row["label"] + "/direct")


def statistics(report):
    out = {}
    for case in report["cases"]:
        measures = list(positive_measurements(case))
        largest = max(measures, key=lambda pair: pair[1]["max_abs"], default=None)
        ratios = [(path, m["max_abs"] / m["tolerance"]) for path, m in measures if m["tolerance"]]
        out[case["name"]] = {
            "rows": len(case["rows"]),
            "checks": len(case["checks"]),
            "largest_positive_residual": {"location": largest[0], **largest[1]}
            if largest
            else None,
            "largest_residual_tolerance_ratio": max((v for _, v in ratios), default=None),
        }
    out["finite_counts"] = {r["label"]: len(r["accepted"]) for r in report["cases"][1]["rows"]}
    return out


def recover_shear_parameters(report):
    """Recover an omitted raw parameter using the pinned RNG and stored inputs."""
    import numpy as np

    require(
        np.__version__ == report["versions"]["numpy"],
        "RNG recovery requires the recorded NumPy version",
    )
    rng = np.random.default_rng(np.random.SeedSequence([report["parameters"]["seed"], 2]))
    recovered = []
    for index, row in enumerate(report["cases"][2]["rows"]):
        s, t, v = rng.normal(size=3)
        scale = (-2, -0.5, 0.5, 2)[index % 4]
        inputs = rng.normal(size=(2, report["parameters"]["samples"], 4)).tolist()
        require(row["parameters"]["c"] == [0, s], "shear c differs from reconstructed stream")
        require(row["parameters"]["d"] == [scale, v], "shear d differs from reconstructed stream")
        require(
            row["parameters"]["inputs"] == inputs, "shear inputs differ from reconstructed stream"
        )
        recovered.append(
            {
                "label": row["label"],
                "t": float(t),
                "status": "reconstructed from seed, not explicitly stored in raw report",
            }
        )
    return recovered


def compare_reports(reports, source_root=ROOT):
    cpu = reports["cpu-f64"]
    docs_differences = {}
    for name, report in reports.items():
        validate_science(report)
        expected = (
            ("cpu", "float64")
            if name == "cpu-f64"
            else ("gpu", "float64" if name == "gpu-f64" else "float32")
        )
        require(
            (report["parameters"]["backend"], report["parameters"]["dtype"]) == expected,
            "arithmetic identity differs",
        )
        require(
            report["compiled_gpu_calls"] == (0 if name == "cpu-f64" else 99869),
            "compiled GPU coverage differs",
        )
        require(input_payload(report) == input_payload(cpu), "stored inputs differ")
        require(key_outcomes(report) == key_outcomes(cpu), "scientific decisions differ")
        require(report["cases"][1] == cpu["cases"][1], "finite dual payload differs")
        a, b = cpu["provenance"]["source_sha256"], report["provenance"]["source_sha256"]
        differences = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        require(
            all(k.startswith("documentation/") for k in differences),
            "experimental or kernel source mismatch",
        )
        docs_differences[name] = differences
        for relative in SNAPSHOTS:
            key = "validation/" + (
                Path(relative).name if relative.startswith("tests/papers/") else relative
            )
            require(
                b[key] == sha((source_root / relative).read_bytes()),
                "measured source differs from snapshot",
            )
    require(cpu["cases"] == reports["gpu-f64"]["cases"], "CPU and GPU FP64 payloads differ")
    return {
        "paper": PAPER,
        "reviewed_pdf_sha256": PDF_SHA,
        "scope_verified": True,
        "stored_inputs_identical": True,
        "cpu_gpu_fp64_case_payloads_identical": True,
        "finite_dual_payloads_identical_all_precisions": True,
        "accepted_sets_fixed_dimensions_exact_nullities_identical": True,
        "source_differences_from_cpu": docs_differences,
        "statistics": {name: statistics(report) for name, report in reports.items()},
        "reconstructed_shear_parameters": {
            name: recover_shear_parameters(report) for name, report in reports.items()
        },
    }


def evidence(report, report_sha):
    # Whitelist fields; omit raw timing, command/session metadata and local paths.
    keys = (
        "paper",
        "state",
        "parameters",
        "arithmetic",
        "versions",
        "provenance",
        "cases",
        "failures",
        "product_vectors",
        "compiled_gpu_calls",
        "bounded_integral_scalar_products",
        "gpu",
    )
    result = {key: copy.deepcopy(report[key]) for key in keys if key in report}
    result["evidence_schema_version"] = 1
    result["original_report_sha256"] = report_sha
    serialized = canonical(result).decode()
    require(
        not any(x in serialized for x in ("/home/", "/tmp/", "hostname", "environ", "traceback")),
        "private metadata in extract",
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--gpu-f64", type=Path, required=True)
    parser.add_argument("--gpu-f32", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, help="Optional fresh evidence directory; never overwrite"
    )
    args = parser.parse_args(argv)
    loaded = {
        name: read_report(directory)
        for name, directory in (
            ("cpu-f64", args.cpu),
            ("gpu-f64", args.gpu_f64),
            ("gpu-f32", args.gpu_f32),
        )
    }
    reports = {key: value[0] for key, value in loaded.items()}
    summary = compare_reports(reports)
    summary["original_report_sha256"] = {key: value[1] for key, value in loaded.items()}
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, (report, digest) in loaded.items():
            (args.output / (name + ".json")).write_text(
                json.dumps(evidence(report, digest), indent=2, allow_nan=False) + "\n"
            )
        (args.output / "review.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        for relative in SNAPSHOTS:
            dest = args.output / "source" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT / relative).read_bytes())
        # Archive this review implementation too; it was added after the runs.
        dest = args.output / "review.py"
        dest.write_bytes(Path(__file__).read_bytes())
        paths = sorted(p for p in args.output.rglob("*") if p.is_file())
        (args.output / "SHA256SUMS").write_text(
            "".join(
                sha(p.read_bytes()) + "  " + p.relative_to(args.output).as_posix() + "\n"
                for p in paths
            )
        )
    print(
        "Verified all three reports: scope, checksums, source identities, inputs, finite classifications and rank evidence."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
