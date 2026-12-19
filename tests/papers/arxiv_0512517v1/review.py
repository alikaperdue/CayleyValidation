# SPDX-License-Identifier: Apache-2.0
"""Review saved reports and independently replay their exact scientific witnesses on CPU.

No GPU operations are performed. Published extracts omit timings, terminal text and paths.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import sympy as sp

from .experiments import CASES, Engine, left, unit
from .run import PAPER_ID, PAPER_SHA256, ROOT

RUNS = {
    "cpu-f64-seed517": ("cpu", "float64", "cpu-f64.json"),
    "gpu-f64-seed517": ("gpu", "float64", "gpu-f64.json"),
    "gpu-f32-seed517": ("gpu", "float32", "gpu-f32.json"),
}
JSON_FILES = ("cpu-f64.json", "gpu-f64.json", "gpu-f32.json", "analysis.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    def no_nonfinite(value):
        raise ValueError("nonfinite JSON number")

    return json.loads(path.read_text(), parse_constant=no_nonfinite)


def check_sums(directory, names):
    rows = (directory / "SHA256SUMS").read_text().splitlines()
    require(len(rows) == len(names), "checksum file count mismatch")
    found = set()
    for line in rows:
        expected, name = line.split("  ")
        require(name in names and name not in found, "invalid checksum filename")
        require(sha(directory / name) == expected, "checksum mismatch")
        found.add(name)
    require(found == set(names), "missing checksum")


def validate_run(r, backend, dtype):
    require(r["paper"] == PAPER_ID and r["schema_version"] == 1, "wrong paper/schema")
    p = r["parameters"]
    for name, expected in {
        "backend": backend,
        "dtype": dtype,
        "seed": 517,
        "samples": 4,
        "dimensions": [8, 16, 32],
        "cases": list(CASES),
    }.items():
        require(p[name] == expected, "unexpected run parameters")
    require(r["state"] == "completed_with_failures", "unexpected completion state")
    expected_keys = {
        (case, d, j)
        for case in CASES
        if case != "printed_spectral_lift"
        for d in (8, 16, 32)
        for j in range(4)
    } | {("printed_spectral_lift", 16, 0)}
    keys = [(x["case"], x["dimension"], x["sample"]) for x in r["records"]]
    require(len(keys) == 49 and set(keys) == expected_keys, "missing/duplicate records")
    failures = [
        {
            "kind": "scientific_check",
            "case": x["case"],
            "dimension": x["dimension"],
            "sample": x["sample"],
            "check": k,
        }
        for x in r["records"]
        for k, v in x["checks"].items()
        if not v
    ]
    require(failures == r["failures"] and len(failures) == 6, "failure list mismatch")
    require([x["case"] for x in r["cases"]] == list(CASES), "missing/reordered cases")
    for case in r["cases"]:
        require(case["state"] == "complete", "incomplete case")
        require(
            case["records"] == (1 if case["case"] == "printed_spectral_lift" else 12),
            "case count mismatch",
        )
    require(r["execution"]["products"] == 4568, "product count mismatch")
    require(
        r["execution"]["compiled_gpu_calls"] == (0 if backend == "cpu" else 251),
        "device call count mismatch",
    )
    require(r["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256, "PDF identity mismatch")
    if backend == "gpu":
        require(r.get("gpu", {}).get("kernel_abi") == 5, "missing/unexpected GPU ABI")


def exact_matrix(matrix):
    require(
        np.all(np.isfinite(matrix)) and np.array_equal(matrix, np.trunc(matrix)),
        "nonintegral certificate input",
    )
    require(np.max(np.abs(matrix)) < 2**24, "integer certificate outside scope")
    return sp.Matrix(matrix.astype(np.int64).tolist())


def exact_witnesses(cpu):
    """Independent SymPy rational rank/determinant, not the runner's modular elimination."""
    engine = Engine("cpu", "float64")
    unit_certificates, stiefel_certificates = [], []
    t = sp.Symbol("t")
    for r in cpu["records"]:
        if r["dimension"] != 32 or r["sample"] == 0:
            continue
        if r["case"] == "spectrum_orbits":
            raw = np.array(r["inputs"]["integer_a"])
            n2 = int(raw @ raw)
            L = exact_matrix(left(engine, raw))
            shifted = L * L + n2 * sp.eye(32)
            exact_rank = shifted.rank()
            recorded = r["measurements"]["unit_eigenvalue_integer_rank_certificate"]
            require(
                exact_rank == recorded["rank_mod_prime"] == 28,
                "unit-value rank certificate mismatch",
            )
            polynomial = (-L * L).charpoly(t).as_expr()
            factors = sp.factor_list(polynomial)[1]
            seventh = next((f for f, m in factors if sp.degree(f, t) == 7 and m == 4), None)
            require(seventh is not None, "unexpected squared-spectrum factorization")
            require(
                sp.expand((t - n2) ** 4 * seventh**4 - polynomial) == 0,
                "characteristic polynomial mismatch",
            )
            evaluation = int(seventh.subs(t, n2))
            require(evaluation != 0, "unit value not excluded")
            unit_certificates.append(
                {
                    "dimension": 32,
                    "sample": r["sample"],
                    "integer_a": raw.astype(int).tolist(),
                    "norm_squared": n2,
                    "exact_rank_L_squared_plus_norm_squared_I": exact_rank,
                    "exact_nullity": 32 - exact_rank,
                    "restricted_unit_value_present": False,
                    "charpoly_minus_L_squared": {
                        "formula": "(t-norm_squared)^4*q(t)^4",
                        "q_coefficients_descending": [
                            int(x) for x in sp.Poly(seventh, t).all_coeffs()
                        ],
                        "q_at_norm_squared": evaluation,
                    },
                }
            )
        elif r["case"] == "stiefel":
            a, b = np.array(r["inputs"]["a"]), np.array(r["inputs"]["b"])
            N = int(r["inputs"]["N"])
            require(a[0] == b[0] == a @ b == 0 and a @ a == b @ b == N**2, "invalid Stiefel frame")
            L = exact_matrix(left(engine, np.r_[a, b]))
            determinant = int(L.det(method="domain-ge"))
            recorded = r["measurements"]["integer_nonsingularity_certificate"]
            require(
                determinant != 0 and determinant % 65521 == recorded["determinant_mod_prime"],
                "Stiefel determinant mismatch",
            )
            stiefel_certificates.append(
                {
                    "base_dimension": 32,
                    "product_dimension": 64,
                    "sample": r["sample"],
                    "inputs": r["inputs"],
                    "exact_determinant_decimal": str(determinant),
                    "prime": 65521,
                    "determinant_mod_prime": determinant % 65521,
                    "exact_nullity": 0,
                }
            )
    # An explicit annihilator distinguishes the same-spectrum reflection orbit members.
    a, reflected, x = (
        unit(16, 1) + unit(16, 10),
        unit(16, 1) - unit(16, 10),
        -unit(16, 4) + unit(16, 15),
    )
    ax, bx = engine.mul(a, x), engine.mul(reflected, x)
    require(not np.any(ax) and np.any(bx), "reflection witness failed")
    return {
        "arithmetic": "trusted CK CPU integer operators; independent SymPy rational rank, characteristic polynomial and integer determinant",
        "sympy_version": sp.__version__,
        "unit_value_counterexamples": unit_certificates,
        "stiefel_counterexamples": stiefel_certificates,
        "reflection_kernel_counterexample": {
            "a": a.astype(int).tolist(),
            "reflected_a": reflected.astype(int).tolist(),
            "x": x.astype(int).tolist(),
            "a_times_x": ax.astype(int).tolist(),
            "reflected_a_times_x": bx.astype(int).tolist(),
        },
    }


def compare_runs(runs):
    cpu, gpu64, gpu32 = runs
    require(
        cpu["provenance"] == gpu64["provenance"] == gpu32["provenance"], "source identities differ"
    )
    digests = [[(x["case"], x["host_input_sha256"]) for x in r["cases"]] for r in runs]
    require(digests[0] == digests[1] == digests[2], "canonical inputs differ")
    require(cpu["records"] == gpu64["records"], "CPU/GPU FP64 measurements differ")
    require(cpu["failures"] == gpu64["failures"] == gpu32["failures"], "scientific failures differ")
    differences, max_eigen_difference = [], 0.0

    def walk(a, b, label, path=()):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in a.keys() & b.keys():
                if k == "nullity" and a[k] != b[k]:
                    differences.append(
                        {
                            **label,
                            "measurement_path": ".".join(path),
                            "cpu_f64": a[k],
                            "gpu_f32": b[k],
                        }
                    )
                walk(a[k], b[k], label, path + (k,))

    for a, b in zip(cpu["records"], gpu32["records"]):
        label = {k: a[k] for k in ("case", "dimension", "sample")}
        require(label == {k: b[k] for k in label}, "record ordering differs")
        walk(a["measurements"], b["measurements"], label)
        if a["case"] == "spectrum_orbits":
            max_eigen_difference = max(
                max_eigen_difference,
                max(
                    abs(x - y)
                    for x, y in zip(
                        a["measurements"]["squared_spectrum"], b["measurements"]["squared_spectrum"]
                    )
                ),
            )
    return {
        "provenance_equal": True,
        "canonical_case_input_hashes_equal": True,
        "cpu_gpu_f64_records_exactly_equal": True,
        "failure_lists_equal": True,
        "maximum_cpu_f64_gpu_f32_squared_eigenvalue_difference": max_eigen_difference,
        "numerical_nullity_differences": differences,
        "checks_per_run": sum(len(x["checks"]) for x in cpu["records"]),
        "false_scientific_checks_per_run": len(cpu["failures"]),
    }


def sanitized(r, run_id, directory):
    # Explicit report-level and record-level allowlists. No terminal summaries or timings.
    out = {
        k: r[k]
        for k in (
            "schema_version",
            "paper",
            "state",
            "parameters",
            "arithmetic",
            "versions",
            "provenance",
            "execution",
            "failures",
        )
    }
    out["evidence_kind"] = "reviewed_scientific_extract"
    out["original_run_id"] = run_id
    out["original_file_sha256"] = {
        name: sha(directory / name) for name in ("report.json", "report.md", "SHA256SUMS")
    }
    if "gpu" in r:
        out["gpu"] = r["gpu"]
    out["cases"] = [
        {k: x[k] for k in ("case", "state", "records", "host_input_sha256")} for x in r["cases"]
    ]
    fields = (
        "case",
        "dimension",
        "sample",
        "checks",
        "measurements",
        "inputs",
        "interpretation",
        "schur_status",
        "stiefel_question_observation",
    )
    out["records"] = [{k: x[k] for k in fields if k in x} for x in r["records"]]
    return out


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def publish(reports, output):
    values = []
    for run_id, (backend, dtype, filename) in RUNS.items():
        directory = reports / run_id
        check_sums(directory, ("report.json", "report.md"))
        r = load_json(directory / "report.json")
        validate_run(r, backend, dtype)
        # Documentation will evolve after review; executable identities must still match.
        for label, expected in r["provenance"]["source_sha256"].items():
            if label in {
                "validation/experiments.py",
                "validation/run.py",
                "validation/__init__.py",
                "validation/test_experiments.py",
            }:
                require(
                    sha(Path(__file__).parent / label.split("/")[-1]) == expected,
                    "run source changed",
                )
        values.append(sanitized(r, run_id, directory))
    comparison = compare_runs(values)
    exact = exact_witnesses(values[0])
    output.mkdir(parents=True, exist_ok=False)
    for r, (_, _, filename) in zip(values, RUNS.values()):
        write_json(output / filename, r)
    write_json(
        output / "analysis.json",
        {
            "paper": PAPER_ID,
            "reviewed_pdf_sha256": PAPER_SHA256,
            "comparison": comparison,
            "exact_replay": exact,
            "analysis_source_sha256": sha(Path(__file__)),
            "review_scope": "Three complete seed-517 user runs, no optional scans; exact CPU witness replay added at review",
        },
    )
    (output / "SHA256SUMS").write_text(
        "".join(sha(output / name) + "  " + name + "\n" for name in JSON_FILES)
    )
    return comparison


def verify(directory):
    check_sums(directory, JSON_FILES)
    values = [load_json(directory / name) for name in JSON_FILES[:3]]
    for r, (backend, dtype, _) in zip(values, RUNS.values()):
        validate_run(r, backend, dtype)
    analysis = load_json(directory / "analysis.json")
    require(compare_runs(values) == analysis["comparison"], "comparison summary changed")
    replay = exact_witnesses(values[0])
    # Preserve the archived version without rejecting an identical exact result
    # merely because a future reader uses another SymPy release.
    archived = analysis["exact_replay"]
    require(
        {k: v for k, v in replay.items() if k != "sympy_version"}
        == {k: v for k, v in archived.items() if k != "sympy_version"},
        "exact witness replay changed",
    )
    require(analysis["analysis_source_sha256"] == sha(Path(__file__)), "analysis source changed")
    return analysis["comparison"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--reports", type=Path, help="Parent of the three original local run directories"
    )
    group.add_argument(
        "--check", type=Path, help="Verify published evidence and replay exact witnesses on CPU"
    )
    p.add_argument(
        "--output", type=Path, help="Fresh public directory under this companion's results/"
    )
    args = p.parse_args(argv)
    if args.reports:
        if args.output is None:
            p.error("--reports requires --output")
        output = args.output.resolve()
        allowed = ROOT / "docs/papers" / PAPER_ID / "results"
        require(
            output.is_relative_to(allowed.resolve()) and output != allowed.resolve(),
            "invalid public output directory",
        )
        result = publish(args.reports, output)
    else:
        if args.output:
            p.error("--output requires --reports")
        result = verify(args.check)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
