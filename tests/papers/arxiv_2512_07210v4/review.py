# SPDX-License-Identifier: Apache-2.0
"""Audit saved scientific evidence and publish fresh sanitized extracts.

Only host arithmetic is used. No CUDA runtime is queried and no GPU is run.
Original reports and measured source snapshots are read only.
"""

import argparse
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from sympy import Matrix

from .experiments import (
    CASES,
    TABLE_O,
    TABLE_P,
    calibration_case,
    candidate,
    derivation_rows,
    digest,
    exact_rank,
    map_measure,
    modular_rank,
    planes_case,
    quarter_turn,
    real_pair_rotation,
    residual,
    table,
)
from .run import PAPER_ID, PAPER_SHA256, ROOT

LABELS = ("cpu-f64", "gpu-f64", "gpu-f32")
SCAN_ANGLES = [0, 1 / 12, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1]
CORE_SOURCES = {"__init__.py", "experiments.py", "run.py", "test_experiments.py"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payload(case):
    return {k: v for k, v in case.items() if k != "scientific_sha256"}


def load_report(path):
    raw_sha = file_hash(path)
    require(
        (path.parent / "SHA256SUMS").read_text().strip() == raw_sha + "  report.json",
        "report checksum",
    )
    report = json.loads(path.read_text())
    manifest = json.loads((path.parent / "source-manifest.json").read_text())
    inventory = {Path(name).name for name in manifest}
    require(
        CORE_SOURCES <= inventory <= CORE_SOURCES | {"review.py", "test_evidence.py"}
        and set(manifest) == {"source/" + name for name in inventory},
        "source snapshot inventory",
    )
    for relative, expected in manifest.items():
        source = path.parent / relative
        require(source.resolve().is_relative_to(path.parent.resolve()), "source snapshot path")
        require(file_hash(source) == expected, "source snapshot checksum")
        require(
            expected == report["provenance"]["source_sha256"]["validation/" + source.name],
            "source snapshot identity",
        )
    for case in report["cases"]:
        require(digest(payload(case)) == case["scientific_sha256"], "scientific checksum")
    return report, raw_sha


def bilinear(x, y, c):
    return np.einsum("...i,...j,ijk->...k", x, y, c, optimize=True)


def verify_metric(saved, lhs, rhs, tolerance, label):
    expected = residual(lhs, rhs, tolerance)
    require(saved == expected, "stored metric: " + label)


def verify_derivations(case, dtype):
    results = []
    for trial in case["trials"]:
        d = trial["dimension"]
        c = table(d)
        rows = derivation_rows(c)
        basis = np.asarray(trial["basis"], dtype=np.int64)
        require(np.array_equal(basis, trial["basis"]), "nullspace integer coordinates")
        flat = basis.reshape(len(basis), -1)
        require(trial["unknowns"] == d * d and trial["equations"] == d**3, "derivation dimensions")
        require(
            digest([sorted(row.items()) for row in rows]) == trial["equation_rows_sha256"],
            "derivation equation hash",
        )
        require(
            all(
                all(sum(v * int(vector[j]) for j, v in row.items()) == 0 for vector in flat)
                for row in rows
            ),
            "exact null vector",
        )
        independent = exact_rank(flat)
        require(
            independent == len(basis) == trial["integer_basis_independent_rank"],
            "nullspace independence",
        )
        require(trial["modular_lower_rank_certificate"]["prime"] == 1000003, "certificate prime")
        certificate = modular_rank(rows, trial["modular_lower_rank_certificate"]["prime"])
        require(certificate == trial["modular_lower_rank_certificate"], "modular rank certificate")
        require(certificate["rank"] + independent == d * d, "rank bounds do not meet")
        require(
            trial["exact_rank"] == certificate["rank"] and trial["nullity"] == independent,
            "exact rank/nullity",
        )
        require(trial["exact_null_vectors_verified"], "recorded null-vector verification")
        metric = trial["device_or_cpu_Leibniz"]
        require(
            metric == residual(np.zeros((len(basis), d, d, d)), np.zeros((len(basis), d, d, d)), 0),
            "saved exact product replay",
        )
        if "host_float64_SVD" in trial:
            a = np.zeros((len(rows), d * d))
            for i, row in enumerate(rows):
                for j, value in row.items():
                    a[i, j] = value
            sv = np.linalg.svd(a, compute_uv=False)
            saved = trial["host_float64_SVD"]
            require(
                np.allclose(sv, saved["singular_values"], rtol=1e-12, atol=1e-12), "SVD spectrum"
            )
            cutoff = 64 * np.finfo(dtype).eps * max(a.shape) * saved["singular_values"][0]
            require(cutoff == saved["threshold_using_requested_precision"], "SVD threshold")
            require(
                saved["numerical_nullity"]
                == int(sum(np.array(saved["singular_values"]) <= cutoff)),
                "numerical nullity",
            )
        block = all(
            np.array_equal(b, np.kron(np.eye(d // 8, dtype=np.int64), b[:8, :8])) for b in basis
        )
        results.append(
            {
                "dimension": d,
                "equations": d**3,
                "unknowns": d * d,
                "rank": certificate["rank"],
                "nullity": independent,
                "identical_octonion_diagonal_blocks": block,
            }
        )
    return results


def rotation_algebra(case):
    by_label = {
        f"{t['domain']}{t['sign_variation']}:{t['table_index']}": np.array(
            t["generator"], dtype=np.int64
        )
        for t in case["trials"]
    }
    listed = np.array([by_label[label] for label in case["Theorem8_list_order"]])
    flat = listed.reshape(len(listed), -1)
    rank = exact_rank(flat)
    require(
        case["Theorem8_listed_count"] == len(listed) == 49
        and rank == case["Theorem8_span_dimension"],
        "listed basis dimension",
    )
    dependencies = np.array(case["Theorem8_dependencies_in_list_order"], dtype=np.int64)
    require(
        dependencies.shape == (49 - rank, 49)
        and np.all(dependencies @ flat == 0)
        and exact_rank(dependencies) == 49 - rank,
        "listed dependency certificate",
    )
    all_flat = np.array(list(by_label.values())).reshape(84, -1)
    require(exact_rank(all_flat) == case["all_84_span_dimension"] == rank, "84-map span")
    indices = list(Matrix(flat.T).rref()[1])
    basis = listed[indices]
    basis_flat = basis.reshape(len(basis), -1)
    coordinate_indices = list(Matrix(basis_flat).rref()[1])
    coordinate_inverse = Matrix(basis_flat[:, coordinate_indices]).inv()
    denominator = math.lcm(*(int(v.q) for v in coordinate_inverse))
    inverse_integer = np.array(coordinate_inverse * denominator, dtype=np.int64)
    commutators, records = [], []
    for i, j in itertools.combinations(range(len(basis)), 2):
        commutator = basis[i] @ basis[j] - basis[j] @ basis[i]
        numerator = commutator.ravel()[coordinate_indices] @ inverse_integer
        require(
            np.array_equal(numerator @ basis_flat, denominator * commutator.ravel()),
            "commutator leaves span",
        )
        terms = []
        for k, value in enumerate(numerator):
            if value:
                common = math.gcd(int(value), denominator)
                terms.append([k, int(value) // common, denominator // common])
        records.append({"basis_pair": [i, j], "coefficients": terms})
        commutators.append(commutator)
    lower = basis[:, 1:8, 1:8].reshape(len(basis), -1)
    upper = basis[:, 8:, 8:].reshape(len(basis), -1)
    return {
        "span_dimension": rank,
        "O1_span_dimension": exact_rank(
            np.array([by_label[f"O1:{i}"] for i in range(1, 22)]).reshape(21, -1)
        ),
        "listed_basis_indices": indices,
        "listed_basis_labels": [case["Theorem8_list_order"][i] for i in indices],
        "commutator_membership": records,
        "commutators_sha256": digest(np.array(commutators).tolist()),
        "lower_block_dimension": exact_rank(lower),
        "upper_block_dimension": exact_rank(upper),
        "all_skew_and_no_mixed_blocks": all(
            np.array_equal(b, -b.T)
            and np.all(b[0] == 0)
            and np.all(b[:, 0] == 0)
            and np.all(b[1:8, 8:] == 0)
            and np.all(b[8:, 1:8] == 0)
            for b in basis
        ),
    }


def exact_order_three():
    # Twice the real map at theta=2pi/3 is A+B*sqrt(3).
    a = np.diag([2] + [-1] * 7 + [2] + [-1] * 7)
    b = np.zeros((16, 16), dtype=np.int64)
    for i in range(1, 8):
        b[i + 8, i], b[i, i + 8] = 1, -1
    c = table(16)
    lhs_a = 2 * np.einsum("kp,ijp->ijk", a, c)
    lhs_b = 2 * np.einsum("kp,ijp->ijk", b, c)
    rhs_a = np.einsum("pi,qj,pqk->ijk", a, a, c) + 3 * np.einsum("pi,qj,pqk->ijk", b, b, c)
    rhs_b = np.einsum("pi,qj,pqk->ijk", a, b, c) + np.einsum("pi,qj,pqk->ijk", b, a, c)
    a2, b2 = a @ a + 3 * b @ b, a @ b + b @ a
    a3, b3 = a2 @ a + 3 * b2 @ b, a2 @ b + b2 @ a
    eps = np.diag([1] * 8 + [-1] * 8)
    result = {
        "twice_map_rational": a.tolist(),
        "twice_map_sqrt3": b.tolist(),
        "multiplicativity_integer_residuals": [
            int(np.max(abs(lhs_a - rhs_a))),
            int(np.max(abs(lhs_b - rhs_b))),
        ],
        "cube_integer_residuals": [
            int(np.max(abs(a3 - 8 * np.eye(16, dtype=int)))),
            int(np.max(abs(b3))),
        ],
        "epsilon_relation_integer_residuals": [
            int(np.max(abs(2 * eps @ a - a2 @ eps))),
            int(np.max(abs(2 * eps @ b - b2 @ eps))),
        ],
        "square_is_identity": bool(
            np.array_equal(a2, 4 * np.eye(16, dtype=int)) and not np.any(b2)
        ),
    }
    require(
        result["multiplicativity_integer_residuals"]
        == result["cube_integer_residuals"]
        == result["epsilon_relation_integer_residuals"]
        == [0, 0]
        and not result["square_is_identity"],
        "exact order-three certificate",
    )
    return result


class HostReference:
    """Float64 tensor contraction, not a GPU or an exact floating reference."""

    eps = float(np.finfo("float64").eps)

    def multiply(self, a, b):
        a, b = np.broadcast_arrays(a, b)
        return bilinear(a, b, table(a.shape[-1]))


def verify_candidates(case, parameters):
    c, eps = table(16), float(np.finfo(parameters["dtype"]).eps)
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([parameters["seed"], CASES.index("candidates")]))
    )
    expected_labels = [
        (domain, variation, i + 1)
        for domain in ("O", "P")
        for variation in (1, 2)
        for i in range(21)
    ]
    require(
        [(t["domain"], t["sign_variation"], t["table_index"]) for t in case["trials"]]
        == expected_labels,
        "candidate coverage",
    )
    maxima, ratios, reference_ratios = [], [], []
    for trial in case["trials"]:
        spec = (TABLE_O if trial["domain"] == "O" else TABLE_P)[trial["table_index"] - 1]
        require(spec == trial["printed_bivector_twice"], "printed candidate transcription")
        d = candidate(spec, trial["sign_variation"])
        t = quarter_turn(d)
        require(
            np.array_equal(d, trial["generator"])
            and np.array_equal(t, trial["exact_quarter_turn"]),
            "candidate transformation",
        )
        lhs = np.einsum("kp,ijp->ijk", d, c)
        rhs = np.einsum("pi,pjk->ijk", d, c) + np.einsum("pj,ipk->ijk", d, c)
        verify_metric(trial["infinitesimal_Leibniz"], lhs, rhs, 0, "Leibniz")
        finite_lhs = np.einsum("kp,ijp->ijk", t, c)
        finite_rhs = np.einsum("pi,qj,pqk->ijk", t, t, c)
        verify_metric(
            trial["quarter_turn_multiplicativity"], finite_lhs, finite_rhs, 0, "quarter turn"
        )
        for key, measurement, left, right in (
            ("infinitesimal_witness", trial["infinitesimal_Leibniz"], lhs, rhs),
            ("finite_witness", trial["quarter_turn_multiplicativity"], finite_lhs, finite_rhs),
        ):
            pair = measurement["worst_index"][:2]
            require(
                trial[key]
                == {
                    "basis_indices": pair,
                    "lhs_vector": left[tuple(pair)].tolist(),
                    "rhs_vector": right[tuple(pair)].tolist(),
                },
                "basis witness",
            )
        x = rng.normal(size=(parameters["samples"], 16)).astype(parameters["dtype"]).astype(float)
        y = rng.normal(size=(parameters["samples"], 16)).astype(parameters["dtype"]).astype(float)
        require(trial["random_inputs"] == {"x": x.tolist(), "y": y.tolist()}, "random input stream")
        require(
            digest(trial["random_inputs"]) == trial["random_inputs_sha256"], "random input hash"
        )
        left, right = np.array(trial["random_lhs"]), np.array(trial["random_rhs"])
        tolerance = 128 * eps * 16 * max(1.0, float(abs(x).max() * abs(y).max()))
        verify_metric(trial["random_residual"], left, right, tolerance, "random product")
        reference_tolerance = 256 * eps * 16 * max(1.0, float(abs(x).max() * abs(y).max()))
        reference_error = max(
            float(abs(left - bilinear(x, y, c) @ t.T).max()),
            float(abs(right - bilinear(x @ t.T, y @ t.T, c)).max()),
        )
        require(
            reference_error <= reference_tolerance, "saved output disagrees with host reference"
        )
        reference_ratios.append(reference_error / reference_tolerance)
        if trial["quarter_turn_multiplicativity"]["passed"]:
            maxima.append(trial["random_residual"]["max_abs"])
            ratios.append(trial["random_residual"]["max_abs"] / tolerance)
    expected_counts = {"O1": 21}
    require(
        case["infinitesimal_pass_counts"] == case["quarter_turn_pass_counts"] == expected_counts,
        "candidate decision counts",
    )
    # Check the counts from individual measurements, not just the saved summary.
    require(
        sum(t["infinitesimal_Leibniz"]["passed"] for t in case["trials"])
        == sum(t["quarter_turn_multiplicativity"]["passed"] for t in case["trials"])
        == 21,
        "candidate individual decisions",
    )
    return {
        "passing_generators": 21,
        "rejected_generators": 63,
        "passing_quarter_turns": 21,
        "random_pairs": 84 * parameters["samples"],
        "max_passing_random_residual": max(maxima),
        "max_passing_random_residual_to_tolerance": max(ratios),
        "max_output_to_host_float64_reference_diagnostic_ratio": max(reference_ratios),
    }


def verify_discrete(case, dtype):
    # Integer/float64 contractions independently check saved decisions. Metrics
    # for irrational GPU products retain their observed rounding, checked below.
    eps = float(np.finfo(dtype).eps)
    for item in [
        case["epsilon"]["multiplicativity"],
        case["separate_real_order3_candidate"]["multiplicativity"],
        case["generic_plane_negative_control"],
    ] + [t["multiplicativity"] for t in case["trials"]]:
        require(
            item["passed"] == (item["max_abs"] <= item["tolerance"])
            and item["max_abs"] == abs(item["lhs"] - item["rhs"]),
            "discrete metric decision",
        )
        require(item["tolerance"] == 64 * eps * 16, "discrete tolerance")
    require(case["epsilon"]["matrix"] == np.diag([1] * 8 + [-1] * 8).tolist(), "epsilon matrix")
    require(case["epsilon"]["multiplicativity"]["max_abs"] == 0, "epsilon exact multiplicativity")
    psi = real_pair_rotation(2 * np.pi / 3)
    require(case["separate_real_order3_candidate"]["matrix"] == psi.tolist(), "order-three map")
    relations = case["separate_real_order3_candidate"]["relations"]
    identity, sign = np.eye(16), np.diag([1] * 8 + [-1] * 8)
    for name, lhs, rhs in (
        ("psi_cubed_identity", np.linalg.matrix_power(psi, 3), identity),
        ("psi_squared_identity_printed_p26", psi @ psi, identity),
        ("epsilon_psi_equals_psi_squared_epsilon", sign @ psi, psi @ psi @ sign),
    ):
        verify_metric(relations[name], lhs, rhs, 128 * eps * 16, "group relation")
    decisions = []
    for trial in case["trials"]:
        theta = trial["angle_pi"]
        reference, _, _ = map_measure(HostReference(), real_pair_rotation(np.pi * theta), table(16))
        saved = trial["multiplicativity"]
        require(
            abs(reference["max_abs"] - saved["max_abs"]) <= 32 * eps,
            "angle residual versus reference",
        )
        require(reference["passed"] == saved["passed"], "angle decision versus reference")
        decisions.append(
            {"angle_pi": theta, "passed": saved["passed"], "residual": saved["max_abs"]}
        )
    return {
        "epsilon_exact": True,
        "order_three_product_residual": case["separate_real_order3_candidate"]["multiplicativity"][
            "max_abs"
        ],
        "finite_angle_decisions": decisions,
    }


def validate_science(report, extension=False, scan=False):
    require(
        report["paper"] == PAPER_ID and report["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256,
        "paper identity",
    )
    require(report["state"] == "passed" and not report["failures"], "incomplete or failed report")
    p = report["parameters"]
    expected = (
        ["derivations"] if extension else (["candidates", "discrete"] if scan else list(CASES))
    )
    require(
        p["cases"] == expected and [c["id"] for c in report["cases"]] == expected,
        "case completeness",
    )
    require(
        p["seed"] == (251207211 if scan else 251207210)
        and p["samples"] == (64 if scan else 8)
        and p["dimensions"] == ([32] if extension else [8, 16]),
        "review parameter scope",
    )
    require(
        p["angles_pi"] == (SCAN_ANGLES if scan else [0, 1 / 6, 1 / 3, 1 / 2, 2 / 3, 1]),
        "angle scan scope",
    )
    require(
        p["candidate_dimension"] == p["plane_dimension"] == 16
        and p["candidate_count"] == 84
        and p["candidate_variations"] == [1, 2]
        and p["clifford_signature"] == [15, 0],
        "fixed experiment scope",
    )
    for case in report["cases"]:
        require(all(case["checks"].values()), "reported check failure")
        if case["id"] == "derivations":
            require(
                [t["dimension"] for t in case["trials"]] == p["dimensions"],
                "derivation trial coverage",
            )
        if case["id"] == "discrete":
            require(
                case["angles_pi"] == p["angles_pi"]
                and [t["angle_pi"] for t in case["trials"]] == p["angles_pi"],
                "discrete trial coverage",
            )
    if extension:
        return {"derivations": verify_derivations(report["cases"][0], p["dtype"])}
    if scan:
        require([len(c["checks"]) for c in report["cases"]] == [5, 5], "scan check completeness")
        return {
            "candidates": verify_candidates(report["cases"][0], p),
            "discrete": verify_discrete(report["cases"][1], p["dtype"]),
        }
    require([len(c["checks"]) for c in report["cases"]] == [6, 3, 5, 5, 5], "check completeness")
    require(payload(report["cases"][0]) == calibration_case(), "exact calibration regeneration")
    require(payload(report["cases"][1]) == planes_case(), "exact plane regeneration")
    return {
        "derivations": verify_derivations(report["cases"][2], p["dtype"]),
        "candidates": verify_candidates(report["cases"][3], p),
        "discrete": verify_discrete(report["cases"][4], p["dtype"]),
    }


def compare(reports, extension=None, scans=None):
    cpu = reports["cpu-f64"]
    summary = {"runs": {}}
    base_params = {k: v for k, v in cpu["parameters"].items() if k not in ("backend", "dtype")}
    for name, backend, dtype, calls in (
        ("cpu-f64", "cpu", "float64", 0),
        ("gpu-f64", "gpu", "float64", 433),
        ("gpu-f32", "gpu", "float32", 433),
    ):
        r = reports[name]
        require(
            r["parameters"]["backend"] == backend and r["parameters"]["dtype"] == dtype,
            "backend/precision pairing",
        )
        require(
            {k: v for k, v in r["parameters"].items() if k not in ("backend", "dtype")}
            == base_params,
            "run parameter agreement",
        )
        require(
            r["provenance"] == cpu["provenance"] and r["versions"] == cpu["versions"],
            "run source/version agreement",
        )
        require(
            r["compiled_gpu_calls"] == calls and r["product_vectors"] == 77120, "execution coverage"
        )
        summary["runs"][name] = validate_science(r)
    require(cpu["cases"] == reports["gpu-f64"]["cases"], "FP64 scientific measurements differ")
    summary["cpu_gpu_fp64_cases_identical"] = True
    summary["fp32_exact_host_cases_identical"] = cpu["cases"][:2] == reports["gpu-f32"]["cases"][:2]
    summary["rotation_algebra"] = rotation_algebra(cpu["cases"][3])
    summary["exact_order_three"] = exact_order_three()
    if extension:
        # Documentation was edited after this preparer run; numerical identities must match.
        for key, value in cpu["provenance"]["source_sha256"].items():
            if not key.startswith("documentation/"):
                require(
                    extension["provenance"]["source_sha256"].get(key) == value,
                    "extension numerical source agreement",
                )
        require(
            extension["parameters"]["backend"] == "cpu"
            and extension["parameters"]["dtype"] == "float64"
            and extension["compiled_gpu_calls"] == 0,
            "extension backend",
        )
        require(extension["product_vectors"] == 28672, "extension product coverage")
        summary["cpu_d32_extension"] = validate_science(extension, extension=True)
    if scans:
        for name, backend, calls in (("cpu-scan", "cpu", 0), ("gpu-scan", "gpu", 432)):
            r = scans[name]
            require(
                r["parameters"]["backend"] == backend
                and r["parameters"]["dtype"] == "float64"
                and r["compiled_gpu_calls"] == calls
                and r["product_vectors"] == 78336,
                "scan execution coverage",
            )
            require(r["versions"] == cpu["versions"], "scan version agreement")
            for key, value in cpu["provenance"]["source_sha256"].items():
                require(
                    r["provenance"]["source_sha256"].get(key) == value,
                    "scan measured source agreement",
                )
            summary["runs"][name] = validate_science(r, scan=True)
        require(
            scans["cpu-scan"]["provenance"] == scans["gpu-scan"]["provenance"],
            "scan provenance agreement",
        )
        require(
            scans["cpu-scan"]["cases"] == scans["gpu-scan"]["cases"],
            "scan scientific measurements differ",
        )
        summary["cpu_gpu_scan_cases_identical"] = True
    return summary


def extract(report, raw_sha):
    keep = (
        "schema_version",
        "paper",
        "state",
        "parameters",
        "versions",
        "arithmetic",
        "provenance",
        "cases",
        "failures",
        "product_vectors",
        "compiled_gpu_calls",
        "gpu",
    )
    clean = {k: copy.deepcopy(report[k]) for k in keep if k in report}
    clean["original_report_sha256"] = raw_sha
    return clean


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in LABELS:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--cpu-d32", type=Path)
    parser.add_argument("--cpu-scan", type=Path)
    parser.add_argument("--gpu-scan", type=Path)
    parser.add_argument(
        "--output", required=True, type=Path, help="Fresh directory under this paper's results/"
    )
    args = parser.parse_args(argv)
    reports, raw_hashes = {}, {}
    for name in LABELS:
        reports[name], raw_hashes[name] = load_report(getattr(args, name.replace("-", "_")))
    extension = None
    if args.cpu_d32:
        extension, raw_hashes["cpu-d32"] = load_report(args.cpu_d32)
    require(bool(args.cpu_scan) == bool(args.gpu_scan), "both scan reports required")
    scans = None
    if args.cpu_scan:
        scans = {}
        for name, path in (("cpu-scan", args.cpu_scan), ("gpu-scan", args.gpu_scan)):
            scans[name], raw_hashes[name] = load_report(path)
    summary = compare(reports, extension, scans)
    summary["original_report_sha256"] = raw_hashes
    root = (ROOT / "docs/papers" / PAPER_ID / "results").resolve()
    output = args.output.resolve()
    require(
        output != root and output.is_relative_to(root),
        "public output must be a fresh child of results/",
    )
    # Verify measured sources before publishing; never import a returned snapshot.
    measured = args.cpu_f64.parent / "source"
    for source in measured.glob("*.py"):
        require(
            file_hash(source)
            == reports["cpu-f64"]["provenance"]["source_sha256"]["validation/" + source.name],
            "measured source identity",
        )
    output.mkdir(parents=True, exist_ok=False)
    public_reports = dict(reports)
    if scans:
        public_reports.update(scans)
    if extension:
        public_reports["cpu-d32"] = extension
    for name, report in public_reports.items():
        (output / (name + ".json")).write_text(
            json.dumps(
                extract(report, raw_hashes[name]),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
    (output / "review.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if args.cpu_scan:
        scan_source = args.cpu_scan.parent / "source/review.py"
        target = output / "source/analysis-at-scan/review.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(scan_source.read_bytes())
    for source in measured.glob("*.py"):
        target = output / "source" / source.name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(source.read_bytes())
    # Minimal shared dependencies were hashed by the runs. Keep exact copies.
    for relative in ("tests/__init__.py", "tests/support/gpu_support.py", "pyproject.toml"):
        source = ROOT / relative
        require(
            file_hash(source)
            == reports["cpu-f64"]["provenance"]["source_sha256"]["validation/" + relative],
            "shared source identity",
        )
        target = output / "source/shared" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    files = sorted(p for p in output.rglob("*") if p.is_file())
    (output / "SHA256SUMS").write_text(
        "".join(file_hash(p) + "  " + p.relative_to(output).as_posix() + "\n" for p in files)
    )
    print("Verified reports and published sanitized evidence", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
