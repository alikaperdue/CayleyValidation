# SPDX-License-Identifier: Apache-2.0
"""Audit saved reports and create fresh, reviewed scientific evidence extracts.

This command performs host-only review. It never initializes a GPU engine.
Original reports are read, hashed and left unchanged.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp

from .experiments import (
    CASES,
    Engine,
    action,
    ell,
    embed,
    exact_characteristic,
    example_inputs,
    input_digest,
    moore_coefficients,
    operator,
    transpose,
)
from .run import PAPER_ID, PAPER_SHA256, ROOT, digest, provenance

RUNS = (
    ("user-cpu-f64", "cpu-f64", "returned main CPU FP64"),
    ("user-gpu-f64", "gpu-f64", "returned main GPU FP64"),
    ("user-gpu-f32", "gpu-f32", "returned main GPU FP32"),
    ("preparation-wide-cpu-f64-v1", "cpu-wide-f64", "supplemental Stage 1 CPU wide scan"),
    ("preparation-grid-cpu-f64-v1", "cpu-grid-f64", "supplemental Stage 1 CPU fine grid"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def visit(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from visit(item)
    elif isinstance(value, list):
        for item in value:
            yield from visit(item)


def validate_measurements(cases, dtype):
    """Check actual residuals/rank data, not just the saved pass/fail booleans."""
    residuals, retained, discarded = [], [], []
    ranks = checks = 0
    for node in visit(cases):
        if "checks" in node:
            require(
                bool(node["checks"]) and all(v is True for v in node["checks"].values()),
                "failed check",
            )
            checks += len(node["checks"])
        if "max_abs" in node and "tolerance" in node:
            error, tol = node["max_abs"], node["tolerance"]
            require(
                math.isfinite(error) and math.isfinite(tol) and 0 <= error <= tol and tol > 0,
                "invalid residual",
            )
            residuals.append((error, error / tol))
        if "singular_values" in node:
            s = np.asarray(node["singular_values"])
            tol = node["rank_tolerance"]
            require(
                s.ndim == 1 and len(s) > 0 and np.all(np.isfinite(s)) and np.all(s >= 0),
                "invalid singular spectrum",
            )
            require(np.all(np.diff(s) <= 0), "unordered singular spectrum")
            require(
                np.isclose(
                    tol, 64 * np.finfo(dtype).eps * len(s) * max(1.0, s[0]), rtol=1e-14, atol=0
                ),
                "rank threshold mismatch",
            )
            rank = int(np.count_nonzero(s > tol))
            require(node["nullity"] == len(s) - rank, "nullity does not follow measurements")
            require(node["smallest_singular_value"] == s[-1], "smallest singular value mismatch")
            if rank:
                require(
                    node["smallest_retained_singular_value"] == s[rank - 1],
                    "retained singular value mismatch",
                )
                retained.append(float(s[rank - 1] / tol))
            if rank < len(s):
                require(
                    node["largest_discarded_singular_value"] == s[rank],
                    "discarded singular value mismatch",
                )
                discarded.append(float(s[rank] / tol))
            if "exact_integer_nullity" in node:
                require(
                    node["exact_integer_nullity"] == node["nullity"]
                    and node["rank_agrees_with_exact"],
                    "exact/numerical rank disagreement",
                )
            ranks += 1
    return {
        "checked_boolean_expectations": checks,
        "checked_rank_measurements": ranks,
        "maximum_recorded_equality_residual": max((a for a, b in residuals), default=0.0),
        "maximum_equality_residual_over_tolerance": max((b for a, b in residuals), default=0.0),
        "minimum_retained_singular_value_over_threshold": min(retained, default=None),
        "maximum_discarded_singular_value_over_threshold": max(discarded, default=None),
    }


def check_shape(report):
    p = report["parameters"]
    require(
        report["schema_version"] == 1 and report["paper"] == PAPER_ID,
        "wrong report schema or paper",
    )
    require(report["state"] == "passed" and not report["failures"], "report incomplete or failed")
    require([c["id"] for c in report["cases"]] == p["cases"], "missing or reordered cases")
    for c in report["cases"]:
        require(c["input_sha256"] == input_digest(c), "scientific input hash mismatch")
        if c["id"] == "blocks":
            require(
                len(c["trials"]) == len(p["base_dimensions"]) * p["samples"], "missing block trials"
            )
        elif c["id"] == "examples":
            require(
                [t["id"] for t in c["examples"]] == [t[0] for t in example_inputs()],
                "missing examples",
            )
        elif c["id"] in ("sphere", "nonreal"):
            require(len(c["points"]) == p["points"], "incomplete grid")
            if c["id"] == "nonreal":
                require(len(c["deduced_family"]) == 8, "incomplete transformed family")
        elif c["id"] == "cubic":
            require(len(c["trials"]) == p["samples"], "missing cubic trials")
        elif c["id"] == "higher_order":
            require(
                len(c["trials"]) == len(p["orders"]) * (p["samples"] + 3),
                "missing higher-order trials",
            )
    require(report["product_vectors"] > 0, "no multiplication measurements")
    if p["backend"] == "gpu":
        require(report["compiled_gpu_calls"] > 0 and "gpu" in report, "GPU execution unverified")
        require(
            "kernel/compiled_library" in report["provenance"]["source_sha256"],
            "missing GPU binary hash",
        )
    else:
        require(report["compiled_gpu_calls"] == 0, "CPU report used GPU")


def exact_review(cases):
    """Reconstruct integer operators/certificates on CPU from recorded inputs."""
    e = Engine("cpu", "float64")
    counts = {"integer_example_operators": 0, "higher_order_pairs": 0, "cubic_pairs": 0}
    for c in cases:
        if c["id"] == "examples":
            for t in c["examples"]:
                m, lam = np.array(t["matrix"]), np.array(t["lambda"])
                for key, d in (("base", len(lam)), ("double", 2 * len(lam))):
                    if "exact_integer_nullity" in t[key]:
                        a = operator(e, embed(m, d), embed(lam, d), t["side"])
                        require(
                            np.array_equal(a, np.trunc(a)), "integer example transcription changed"
                        )
                        nullity = len(a) - sp.Matrix(a.astype(int).tolist()).rank()
                        require(
                            nullity == t[key]["exact_integer_nullity"],
                            "exact example certificate mismatch",
                        )
                        counts["integer_example_operators"] += 1
        elif c["id"] == "cubic":
            for t in c["trials"]:
                m = np.array(t["matrix"])
                p, pt = moore_coefficients(e, m), moore_coefficients(e, transpose(m))
                tau = float(np.dot(m[1, 0, 1:], np.cross(m[2, 0, 1:], m[2, 1, 1:])))
                require(
                    p.tolist() == t["chi_M_descending"]
                    and pt.tolist() == t["chi_transpose_descending"],
                    "cubic certificate mismatch",
                )
                require(
                    tau == t["tau"] and np.array_equal(pt - p, [0, 0, 0, 4 * tau]),
                    "printed cubic identity mismatch",
                )
                counts["cubic_pairs"] += 1
        elif c["id"] == "higher_order":
            for t in c["trials"]:
                m = np.array(t["matrix"])
                a, b = action(e, m), action(e, transpose(m))
                require(np.array_equal(a, a.T) and np.array_equal(b, b.T), "non-Hermitian action")
                p, pt = exact_characteristic(a), exact_characteristic(b)
                hidden = pt.exquo(sp.gcd(pt, p ** len(m))).sqf_part()
                require(
                    [str(v) for v in p.all_coeffs()] == t["M_characteristic_descending"],
                    "M polynomial mismatch",
                )
                require(
                    [str(v) for v in pt.all_coeffs()] == t["transpose_characteristic_descending"],
                    "transpose polynomial mismatch",
                )
                require(
                    sp.gcd(p, pt).degree() == t["common_characteristic_degree"],
                    "gcd degree mismatch",
                )
                require(
                    hidden.degree() == t["distinct_real_hidden_count_exact"],
                    "hidden count mismatch",
                )
                require(
                    [str(v) for v in hidden.all_coeffs()]
                    == t["hidden_characteristic_squarefree_descending"],
                    "hidden polynomial mismatch",
                )
                require(
                    (p == pt) == t["same_spectrum_with_multiplicity_exact"],
                    "polynomial equality mismatch",
                )
                counts["higher_order_pairs"] += 1
    return counts


def discrete(cases):
    """Scientific decisions that must agree across product precisions."""
    keys = {
        "checks",
        "nullity",
        "exact_integer_nullity",
        "rank_agrees_with_exact",
        "numerically_hidden",
        "M_characteristic_descending",
        "transpose_characteristic_descending",
        "common_characteristic_degree",
        "same_spectrum_with_multiplicity_exact",
        "distinct_real_hidden_count_exact",
        "hidden_characteristic_squarefree_descending",
        "chi_M_descending",
        "chi_transpose_descending",
        "tau",
    }
    return [
        {k: v for k, v in node.items() if k in keys}
        for node in visit(cases)
        if any(k in keys for k in node)
    ]


def plus_i_certificate():
    m = example_inputs()[-1][2]
    lam = np.eye(4)[1]
    x = ell(np.array([[0, 0, 3, -3], [1, -1, 0, 0], [4, 0, 0, 0]], dtype=float))
    e = Engine()
    a, b = operator(e, m, lam), operator(e, embed(m, 8), embed(lam, 8))
    aa, bb = sp.Matrix(a.astype(int).tolist()), sp.Matrix(b.astype(int).tolist())
    residual = bb * sp.Matrix(x.astype(int).ravel().tolist())
    require(
        all(v == 0 for v in residual) and aa.rank() == 12 and bb.rank() == 20,
        "plus-i certificate failed",
    )
    return {
        "source": "companion extension of Example 6.12 prompted by the saved nonreal circle scan",
        "matrix": m.astype(int).tolist(),
        "lambda": lam.astype(int).tolist(),
        "eigenvector": x.astype(int).tolist(),
        "base_operator_order": 12,
        "base_rank_exact": 12,
        "double_operator_order": 24,
        "double_rank_exact": 20,
        "eigenvector_residual_exact": [str(v) for v in residual],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, default=ROOT / "validation-output" / PAPER_ID)
    p.add_argument("--paper", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = p.parse_args(argv)
    require(digest(args.paper) == PAPER_SHA256, "local PDF differs from reviewed source")
    current = provenance()["source_sha256"]
    extracts, source_files = {}, {}
    for raw_name, label, role in RUNS:
        file = args.raw_root / raw_name / "report.json"
        if not file.exists() and label.startswith("cpu-") and label not in ("cpu-f64",):
            continue
        raw_hash = digest(file)
        require(
            (file.parent / "SHA256SUMS").read_text() == raw_hash + "  report.json\n",
            "raw checksum mismatch",
        )
        report = json.loads(file.read_text())
        check_shape(report)
        require(
            report["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256, "PDF provenance mismatch"
        )
        for name, value in report["provenance"]["source_sha256"].items():
            # Documentation is finalized in Stage 2; CPU never executes the GPU binary.
            if name.startswith("documentation/") or (
                name == "kernel/compiled_library" and report["parameters"]["backend"] == "cpu"
            ):
                continue
            require(current.get(name) == value, "computational source differs: " + name)
        audit = validate_measurements(report["cases"], report["parameters"]["dtype"])
        audit["host_recomputed_exact_certificates"] = exact_review(report["cases"])
        extract = {
            "evidence_schema_version": 1,
            "paper": PAPER_ID,
            "role": role,
            "source_report_sha256": raw_hash,
            "reported_state": report["state"],
            **{
                k: copy.deepcopy(report[k])
                for k in (
                    "parameters",
                    "arithmetic",
                    "versions",
                    "provenance",
                    "product_vectors",
                    "compiled_gpu_calls",
                    "cases",
                    "failures",
                )
            },
            "review": audit,
        }
        if "gpu" in report:
            extract["gpu"] = copy.deepcopy(report["gpu"])
        extracts[label] = extract
        source_files[file] = raw_hash
    base = extracts["cpu-f64"]
    require(base["parameters"]["cases"] == list(CASES), "main CPU suite is not complete")
    pairings = {}
    for label in ("gpu-f64", "gpu-f32"):
        target = extracts[label]
        ignore = {"backend", "dtype"}
        require(
            {k: v for k, v in base["parameters"].items() if k not in ignore}
            == {k: v for k, v in target["parameters"].items() if k not in ignore},
            "unpaired parameters",
        )
        hashes = [
            a["input_sha256"] == b["input_sha256"] for a, b in zip(base["cases"], target["cases"])
        ]
        require(all(hashes), "unpaired inputs")
        require(
            discrete(base["cases"]) == discrete(target["cases"]),
            "precision changed scientific decisions",
        )
        source_a, source_b = (
            base["provenance"]["source_sha256"],
            target["provenance"]["source_sha256"],
        )
        differences = [k for k in source_a if source_a[k] != source_b.get(k)]
        require(set(differences) <= {"kernel/compiled_library"}, "paired source mismatch")
        pairings[label] = {
            "all_case_input_hashes_equal": True,
            "all_discrete_scientific_decisions_equal": True,
            "case_measurements_identical": base["cases"] == target["cases"],
            "recorded_source_differences": differences,
        }
    require(
        extracts["gpu-f64"]["provenance"]["source_sha256"]
        == extracts["gpu-f32"]["provenance"]["source_sha256"],
        "GPU binary or source changed between precisions",
    )
    summary = {
        "review_schema_version": 1,
        "paper": PAPER_ID,
        "reviewed_pdf_sha256": PAPER_SHA256,
        "local_pdf_verified": True,
        "gpu_experiments_rerun_during_review": False,
        "review_source_sha256": digest(Path(__file__)),
        "experiment_source_sha256": digest(Path(__file__).with_name("experiments.py")),
        "pairings": pairings,
        "plus_i_exact_certificate": plus_i_certificate(),
        "evidence": {
            label: {
                "file": label + ".json",
                "source_report_sha256": e["source_report_sha256"],
                "role": e["role"],
                "review": e["review"],
            }
            for label, e in extracts.items()
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for label, extract in extracts.items():
        (args.output / (label + ".json")).write_text(
            json.dumps(extract, indent=2, allow_nan=False) + "\n"
        )
    (args.output / "review.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    files = sorted(args.output.glob("*.json"))
    (args.output / "SHA256SUMS").write_text(
        "".join(digest(file) + "  " + file.name + "\n" for file in files)
    )
    require(
        all(digest(file) == value for file, value in source_files.items()),
        "original reports changed during review",
    )
    print(f"Reviewed {len(extracts)} reports; original reports unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
