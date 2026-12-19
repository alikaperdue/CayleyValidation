# SPDX-License-Identifier: Apache-2.0
"""Review saved measurements and export scientific evidence; never launches GPU work."""

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sympy as sp

from .experiments import CASES, Engine, digest_data, pc, unit
from .run import PAPER_ID, PAPER_SHA256, ROOT, provenance

RUNS = {"cpu-f64": ("cpu", "float64"), "gpu-f64": ("gpu", "float64"), "gpu-f32": ("gpu", "float32")}
SUFFIX = {"cpu-f64": "cpu-f64-s702075", "gpu-f64": "gpu-f64-s702075", "gpu-f32": "gpu-f32-s702075"}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_mod(matrix, prime=1000003):
    """Rank lower bound over Q, using a fixed prime and exact modular arithmetic."""
    a = np.array(
        [
            [int(sp.Rational(v).p) * pow(int(sp.Rational(v).q), -1, prime) % prime for v in row]
            for row in matrix.tolist()
        ],
        dtype=np.int64,
    ).reshape(matrix.rows, matrix.cols)
    rank = 0
    for j in range(a.shape[1]):
        candidates = np.flatnonzero(a[rank:, j])
        if not len(candidates):
            continue
        pivot = rank + int(candidates[0])
        a[[rank, pivot]] = a[[pivot, rank]]
        a[rank] = a[rank] * pow(int(a[rank, j]), -1, prime) % prime
        a[rank + 1 :] = (a[rank + 1 :] - a[rank + 1 :, j, None] * a[rank]) % prime
        rank += 1
        if rank == a.shape[0]:
            break
    return rank


def certificate(operator, basis_rows):
    m = sp.Matrix(operator.astype(np.int64).tolist())
    k = sp.Matrix([[sp.Rational(x) for x in row] for row in basis_rows])
    require(k.rows == m.cols, "kernel dimension")
    require(m * k == sp.zeros(m.rows, k.cols), "nonzero exact kernel residual")
    require(rank_mod(k) == k.cols, "dependent kernel basis")
    require(rank_mod(m) == m.cols - k.cols, "operator rank does not complement kernel")
    return k


class Reviewer:
    def __init__(self):
        self.engine = Engine("cpu", "float64")
        self.operators = {}
        self.certificates = {}
        self.spectra = {}

    def operator(self, element):
        key = digest_data(element)
        if key not in self.operators:
            self.operators[key] = self.engine.left(np.array(element, dtype=float))
        return self.operators[key]

    def measured(self, value, dtype):
        element = np.asarray(value["element"], dtype=dtype).astype(float).tolist()
        require(value["element_at_product_precision"] == element, "represented element mismatch")
        m = self.operator(element)
        key = digest_data(m.tolist())
        require(
            value["operator_sha256"] == key, "measured operator disagrees with trusted CPU assembly"
        )
        s = np.array(value["singular_values"], dtype=float)
        d = len(m)
        require(
            len(s) == d and np.all(np.isfinite(s)) and np.all(s >= 0) and np.all(s[:-1] >= s[1:]),
            "invalid singular spectrum",
        )
        if key not in self.spectra:
            self.spectra[key] = np.linalg.svd(m, compute_uv=False)
        require(
            np.max(np.abs(s - self.spectra[key])) <= 8 * np.finfo(float).eps * d * max(1.0, s[0]),
            "spectrum does not reproduce",
        )
        tau = 32 * np.finfo(dtype).eps * d * max(1.0, s[0])
        require(value["rank_tolerance"] == tau, "rank threshold mismatch")
        require(
            value["numerical_nullity"] == np.count_nonzero(s <= tau), "numerical nullity mismatch"
        )
        require(
            value["nullities_at_tolerance_factors"]
            == {str(f): int(np.count_nonzero(s <= f * tau)) for f in (0.1, 1, 10)},
            "threshold scan mismatch",
        )
        if "exact_nullity" in value:
            require(
                np.array_equal(m, np.trunc(m)) and np.max(np.abs(m)) < 2**24,
                "nonintegral exact operator",
            )
            basis_hash = digest_data(value["exact_kernel_basis_columns"])
            if (key, basis_hash) not in self.certificates:
                self.certificates[key, basis_hash] = certificate(
                    m, value["exact_kernel_basis_columns"]
                )
            k = self.certificates[key, basis_hash]
            require(
                k.cols == value["exact_nullity"] and value["exact_kernel_residual_zero"] is True,
                "exact certificate summary mismatch",
            )
            require(
                value["numerical_rank_agrees"] is True and value["numerical_nullity"] == k.cols,
                "structural rank unresolved",
            )
            return k
        return None

    def science(self, report):
        p = report["parameters"]
        dtype = p["dtype"]
        expected = {
            "formula": 32,
            "d_locus": 23,
            "off_locus": 4,
            "sensitivity": 24,
            "families": 4,
            "large": 12,
            "discrepancies": 8,
        }
        require(
            report["schema_version"] == 1 and report["paper_id"] == PAPER_ID,
            "paper/schema mismatch",
        )
        require(
            report["state"] == "complete" and not report["failures"], "failed/incomplete report"
        )
        require(
            p["levels"] == [3, 4, 5, 6]
            and p["seed"] == 702075
            and p["samples"] == 6
            and p["powers"] == [4, 12, 20, 30, 40]
            and p["cases"] == list(CASES),
            "unexpected campaign parameters",
        )
        require(
            report["jobs_requested"]
            == report["jobs_completed"]
            == [[c, n] for c in CASES for n in p["levels"]],
            "incomplete job list",
        )
        require(
            report["expected_row_counts"] == expected
            and Counter(x["case"] for x in report["rows"]) == expected,
            "incomplete case coverage",
        )
        keys = [(x["case"], x["source_level"], x["label"]) for x in report["rows"]]
        require(len(keys) == len(set(keys)) == 107, "duplicate/missing rows")
        for row in report["rows"]:
            require(row["input_sha256"] == digest_data(row["inputs"]), "input digest mismatch")
            require(
                row["checks"] and all(v is True for v in row["checks"].values()),
                "failed row assertion",
            )
            for residual in row.get("residuals", {}).values():
                require(
                    np.isfinite(residual["max_abs"])
                    and 0 <= residual["max_abs"] <= residual["tolerance"]
                    and np.isfinite(residual["tolerance"]),
                    "failed residual",
                )
            n = row["source_level"]
            d = 2**n
            case = row["case"]
            x = row["inputs"]
            require(row["source_dimension"] == d, "source dimension mismatch")
            if case == "d_locus":
                ka, kb, kz = [self.measured(row[k], dtype) for k in ("ann_a", "ann_b", "ann_B")]
                a, b = np.array(x["a"]), np.array(x["b"])
                require(
                    row["ann_a"]["element"] == x["a"] and row["ann_b"]["element"] == x["b"],
                    "wrong source operator",
                )
                require(
                    np.array_equal(row["ann_B"]["element"], self.engine.B(a, b)),
                    "wrong target operator",
                )
                h = self.engine.hermitian(a, b)
                ob1, ob2 = sp.Matrix([x["a"]]) * kb, sp.Matrix([x["b"]]) * ka
                conditions = [
                    bool(np.all(h == 0)),
                    all(v == 0 for v in ob1),
                    all(v == 0 for v in ob2),
                ]
                require(
                    row["D_conditions"] == conditions and row["hermitian_ab"] == h.tolist(),
                    "incorrect D conditions",
                )
                require(
                    kz.cols
                    == row["expected_nullity"]
                    == ka.cols + kb.cols + 4 * int(all(conditions)),
                    "D dimension rule mismatch",
                )
                if not all(conditions):
                    require(
                        all(
                            kz[j, k] == 0
                            for j in (0, d // 2, d, d + d // 2)
                            for k in range(kz.cols)
                        ),
                        "off-D kernel outside H-perp",
                    )
            elif case == "large":
                k = self.measured(row["measurement"], dtype)
                target = {
                    "one_slot": 2 ** (n + 1) - 4 * (n + 1) + 4,
                    "both_slots": 2 ** (n + 1) - 8 * n + 12,
                    "outside_H_perp": d - 4,
                }[row["label"]]
                require(
                    k.cols == row["expected_nullity"] == target
                    and x["element"] == row["measurement"]["element"],
                    "large-annihilator mismatch",
                )
            elif case == "off_locus":
                m = self.operator(self.engine.B(np.array(x["a"]), np.array(x["b"])).tolist())
                k = certificate(m, row["candidate_basis_columns"])
                require(
                    k.cols
                    == row["candidate_dimension"]
                    == row["measured_kernel_dimension"]
                    == row["constraint_nullity"]
                    and row["exact_residual_zero"] is True,
                    "off-D span mismatch",
                )
            elif case == "families":
                family = np.array(x["family"])
                require(
                    len(family) == row["family_size"] == 2 ** (n - 3)
                    and rank_mod(sp.Matrix(family.astype(int).tolist())) == len(family),
                    "family size/rank",
                )
                require(row["subalgebra_dimension"] == 1 + len(family), "subalgebra dimension")
                require(
                    all(
                        np.all(self.engine.mul(a, b) == 0)
                        for i, a in enumerate(family)
                        for j, b in enumerate(family)
                        if i != j
                    ),
                    "nonzero family product",
                )
                m = np.vstack(
                    [self.operator(a.tolist()) for a in family] + [family, unit(d, 0)[None, :]]
                )
                k = certificate(m, row["extension_basis_columns"])
                require(
                    k.cols == row["common_orthogonal_annihilator_dimension"]
                    and row["exact_extension_residual_zero"] is True,
                    "extension space mismatch",
                )
            elif case == "sensitivity":
                value = row["measurement"]
                self.measured(value, dtype)
                a, b, t = np.array(x["a"]), np.array(x["b"]), x["t"]
                require(
                    np.array_equal(a, unit(d, 1))
                    and np.array_equal(b, unit(d, 2) + t * unit(d, 1)),
                    "sensitivity design",
                )
                require(
                    t == (0.0 if row["label"] == "zero" else 2.0 ** (-int(row["label"][3:]))),
                    "sensitivity label",
                )
                require(
                    row["algebraic_nullity_for_designed_family"] == (4 if t == 0 else 0),
                    "designed rank",
                )
                z = np.array(value["element_at_product_precision"])
                z0 = self.engine.B(unit(d, 1), unit(d, 2))
                require(
                    row["represented_B_equals_zero_case"] == np.array_equal(z, z0),
                    "input collapse flag",
                )
                require(
                    row["numerical_rank_matches_algebraic"]
                    == (value["numerical_nullity"] == row["algebraic_nullity_for_designed_family"]),
                    "rank-resolution flag",
                )
            elif case == "formula":
                a, b, u, v = [np.array(x[k]) for k in ("a", "b", "x", "y")]
                lift = lambda z: z[0] * unit(2 * d, 0) + z[d // 2] * unit(2 * d, d)
                ax, by = self.engine.mul(a, u), self.engine.mul(b, v)
                t1 = self.engine.B(ax - pc(ax), by - pc(by))
                t2 = lift(pc(self.engine.mul(u, a) + by))
                t3 = self.engine.mul(
                    lift(pc(self.engine.mul(a, v) - self.engine.mul(u, b))), unit(2 * d, d + d // 2)
                )
                require(
                    np.array_equal(
                        self.engine.mul(self.engine.B(a, b), self.engine.B(u, v)),
                        2 * (t1 + t2 + t3),
                    ),
                    "formula replay",
                )
            elif case == "discrepancies":
                a, b = np.array(x["a"]), np.array(x["b"])
                if row["label"] == "lemma_2_15_corollary_2_18":
                    product = self.engine.mul(a, b)
                    require(
                        np.array_equal(a, unit(d, 0) + unit(d, 1)) and np.array_equal(a, b),
                        "projection witness",
                    )
                    require(
                        np.array_equal(product, 2 * unit(d, 1))
                        and not np.array_equal(pc(product), product)
                        and row["product"] == product.tolist(),
                        "printed projection counterexample",
                    )
                else:
                    k = self.measured(row["ann_b"], dtype)
                    x0, x1, u = [np.array(x[k]) for k in ("x0", "x1", "u")]
                    require(
                        k.cols == 0 and np.array_equal(x1 - x0, u) and np.any(u), "division witness"
                    )
                    require(
                        np.array_equal(self.engine.mul(a, x0), b)
                        and np.array_equal(self.engine.mul(a, x1), b),
                        "printed uniqueness counterexample",
                    )
        return {
            "rows": 107,
            "case_counts": expected,
            "operator_and_kernel_certificates_valid": True,
            "singular_spectra_and_thresholds_valid": True,
            "scientific_constraints_valid": True,
        }


def compare(reports, reviewer=None):
    reviewer = reviewer or Reviewer()
    summaries = {}
    baseline = reports["cpu-f64"]
    require(baseline["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256, "PDF identity")
    for name, (backend, dtype) in RUNS.items():
        report = reports[name]
        require(
            (report["parameters"]["backend"], report["parameters"]["dtype"]) == (backend, dtype),
            "backend identity",
        )
        require(
            report["provenance"] == baseline["provenance"], "source identity differs between runs"
        )
        require(
            [x["input_sha256"] for x in report["rows"]]
            == [x["input_sha256"] for x in baseline["rows"]],
            "paired input mismatch",
        )
        require(report["product_counts"]["products"] == 11935, "product coverage")
        require(
            report["product_counts"]["compiled_gpu_calls"] == (0 if backend == "cpu" else 1595),
            "GPU execution coverage",
        )
        if backend == "gpu":
            require(
                report.get("gpu", {}).get("kernel_abi") == 5
                and "kernel/compiled_gpu_binary" in report["provenance"]["source_sha256"],
                "missing compiled GPU identity",
            )
        summaries[name] = reviewer.science(report)
    require(
        reports["cpu-f64"]["rows"] == reports["gpu-f64"]["rows"], "FP64 paired measurements differ"
    )
    for a, b in zip(baseline["rows"], reports["gpu-f32"]["rows"]):
        if a["case"] != "sensitivity":
            # Tolerances depend on precision; every other saved scientific field agrees.
            def scientific(value):
                if isinstance(value, dict):
                    return {
                        k: scientific(v)
                        for k, v in value.items()
                        if k not in ("tolerance", "rank_tolerance")
                    }
                if isinstance(value, list):
                    return [scientific(v) for v in value]
                return value

            require(scientific(a) == scientific(b), "structural CPU/FP32 measurements differ")
    return {
        "runs": summaries,
        "paired_inputs_identical": True,
        "FP64_scientific_rows_identical": True,
        "structural_rows_agree_across_precisions": True,
        "total_rows": 321,
        "verification": "CPU-only trusted CK operator assembly, rational zero products and complementary modular rank bounds at prime 1000003; host SVD replay",
    }


def export(raw_root, output):
    reports = {}
    originals = {}
    for name in RUNS:
        path = raw_root / SUFFIX[name] / "report.json"
        checksum = (path.parent / "SHA256SUMS").read_text().split()
        require(checksum == [sha(path), "report.json"], "original checksum mismatch")
        originals[name] = sha(path)
        reports[name] = json.loads(path.read_text())
    result = compare(reports)
    current = provenance()["source_sha256"]
    recorded = reports["cpu-f64"]["provenance"]["source_sha256"]
    matches = {k: current.get(k) == v for k, v in recorded.items()}
    require(
        all(matched for k, matched in matches.items() if not k.startswith("documentation/")),
        "execution source changed since measured campaign",
    )
    output.mkdir(parents=True, exist_ok=False)
    # Preserve exact runtime code, not local binaries, metadata files or raw transcripts.
    import CayleyKernel as ck

    kernel = Path(ck.__file__).resolve().parent
    snapshots = {}
    for label, digest in recorded.items():
        if (
            label.startswith("documentation/")
            or label.endswith("binary")
            or label.endswith(".toml")
            or label.endswith(".lock")
        ):
            continue
        if label.startswith("kernel/"):
            path = kernel / label.removeprefix("kernel/")
            relative = "kernel/" + path.relative_to(kernel).as_posix()
        elif label.startswith("kernel-source/"):
            path = kernel.parent / label.removeprefix("kernel-source/")
            relative = "kernel/" + path.relative_to(kernel.parent).as_posix()
            if "rust" in path.parts:
                continue  # reported CPU backend is Python
        elif label.startswith("validation/tests/"):
            path = ROOT / label.removeprefix("validation/")
            relative = label
        elif label.startswith("validation/"):
            path = Path(__file__).parent / label.removeprefix("validation/")
            relative = "validation/tests/papers/arxiv_math_0702075v2/" + path.name
        else:
            continue
        require(sha(path) == digest, "snapshot source mismatch")
        target = output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        snapshots[label] = {"sha256": digest, "file": "source/" + relative}
    for name, report in reports.items():
        extract = {
            "evidence_schema": 1,
            "paper_id": PAPER_ID,
            "original_report_sha256": originals[name],
            **{
                k: copy.deepcopy(report[k])
                for k in (
                    "parameters",
                    "versions",
                    "arithmetic",
                    "provenance",
                    "product_counts",
                    "rows",
                )
            },
        }
        if "gpu" in report:
            extract["gpu"] = report["gpu"]
        (output / (name + ".json")).write_text(
            json.dumps(extract, indent=2, allow_nan=False) + "\n"
        )
    result.update(
        original_report_sha256=originals,
        intake_all_recorded_source_hashes_match=all(matches.values()),
        source_snapshots=snapshots,
    )
    (output / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_checksums(output)
    return result


def write_checksums(output):
    files = sorted(p for p in output.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha(p)}  {p.relative_to(output).as_posix()}\n" for p in files)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.reports_root, args.output)
    print(
        f"Reviewed {result['total_rows']} rows; originals unchanged; public extracts and sources saved"
    )


if __name__ == "__main__":
    main()
