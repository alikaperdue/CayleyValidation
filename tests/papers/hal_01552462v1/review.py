# SPDX-License-Identifier: Apache-2.0
"""Audit saved scientific evidence without executing CK products or GPU code."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

from .experiments import comparison, encode, grades, input_digest, oracle, plan, resources
from .run import PAPER_ID, PAPER_SHA256

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "docs/papers" / PAPER_ID / "results/reviewed-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_report(r):
    """Recompute completeness, residuals, counts and exact audits from saved data."""
    require(r["paper"] == PAPER_ID and r["schema_version"] == 1, "paper/schema mismatch")
    require(r["state"] == "passed" and not r["failures"], "incomplete or failed report")
    require(r["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256, "paper hash mismatch")
    p = r["parameters"]
    require(p["cases"] == ["outer", "grades", "resources"], "missing/reordered cases")
    require([c["id"] for c in r["cases"]] == p["cases"], "case completeness")
    outer, grade, resource = r["cases"]
    trials = outer["trials"]
    expected = (len(p["dense_dimensions"]) + len(p["sparse_dimensions"])) * p["samples"] + 6
    require(len(trials) == expected, "trial completeness")
    inputs = [{k: t[k] for k in ("dimension", "kind", "sample", "a", "b")} for t in trials]
    require(input_digest(inputs) == outer["input_sha256"], "input hash mismatch")
    workload_keys = [(t["dimension"], t["kind"], t["sample"]) for t in trials]
    expected_keys = [
        (d, kind, s)
        for kind, dims in (("dense", p["dense_dimensions"]), ("sparse", p["sparse_dimensions"]))
        for d in dims
        for s in range(p["samples"])
    ]
    expected_keys += [
        (2, kind, 0)
        for kind in (
            "antisymmetry",
            "overlap_zero",
            "scalar",
            "empty",
            "input_rounding",
            "cancellation",
        )
    ]
    require(workload_keys == expected_keys, "missing/duplicate workload")
    products = calls = 0
    max_residual = max_fraction = 0.0
    integer_max = 0.0
    for t in trials:
        a, b = dict(t["a"]), dict(t["b"])
        require(len(a) == len(t["a"]) and len(b) == len(t["b"]), "duplicate input mask")
        require(all(0 <= k < 2 ** t["dimension"] for k in a.keys() | b.keys()), "mask range")
        if t["kind"] == "dense":
            require(len(a) == len(b) == 2 ** t["dimension"], "dense support incomplete")
        if t["kind"] == "sparse":
            require(len(a) == len(b) == min(p["support"], 2 ** t["dimension"]), "sparse support")
        ref = oracle(a, b)
        require(encode(ref) == t["reference"], "reference does not match independent oracle")
        disjoint = sum(not i & j for i in a for j in b)
        require(
            t["candidate_pairs"] == len(a) * len(b) and t["disjoint_pairs"] == disjoint,
            "pair counts",
        )
        require([m["cutoff"] for m in t["methods"]] == [-1] + p["cutoffs"], "method completeness")
        for m in t["methods"]:
            stats = m["measurements"]
            if m["cutoff"] == -1:
                expected_stats = {
                    "nodes": 0,
                    "table_probes": len(a) * len(b),
                    "leaf_products": disjoint,
                }
            else:
                _, expected_stats = plan(a, b, t["dimension"], min(m["cutoff"], t["dimension"]))
            require(stats == expected_stats, "traversal counts mismatch")
            products += disjoint
            calls += bool(disjoint)
            measured = dict(m["output"])
            require(len(measured) == len(m["output"]), "duplicate output mask")
            check = comparison(SimpleNamespace(dtype=p["dtype"]), measured, ref, a, b)
            for key, val in check.items():
                require(m["comparison"][key] == val, "residual/tolerance mismatch")
            require(
                check["passed"] and m["comparison"]["pair_enumeration_passed"],
                "algorithm disagreement",
            )
            if t["kind"] == "dense" and m["cutoff"] == 0:
                require(
                    disjoint == 3 ** t["dimension"]
                    and stats["nodes"] == (3 ** (t["dimension"] + 1) - 1) // 2,
                    "dense count identity",
                )
                require(m["comparison"]["dense_count_passed"], "dense flag mismatch")
            require(all(math.isfinite(v) for v in measured.values()), "nonfinite output")
            max_residual = max(max_residual, check["max_abs_residual"])
            max_fraction = max(max_fraction, check["max_abs_residual"] / check["tolerance"])
            if t["kind"] != "input_rounding":
                integer_max = max(integer_max, check["max_abs_residual"])
    require(products == r["coefficient_products"], "product accounting mismatch")
    if p["backend"] == "gpu":
        require(r["compiled_gpu_calls"] == calls > 0 and bool(r["gpu"]), "GPU execution accounting")
    else:
        require(
            r["compiled_gpu_calls"] == 0 and p["dtype"] == "float64", "CPU precision/accounting"
        )
    require(grade == grades(None, SimpleNamespace(**p)), "exact grade audit mismatch")
    require(resource == resources(None, SimpleNamespace(**p)), "resource audit mismatch")
    require(all(c["passed"] for c in r["cases"]), "case disagreement")
    return {
        "outer_workloads": len(trials),
        "method_measurements": sum(len(t["methods"]) for t in trials),
        "grade_rows": len(grade["records"]),
        "grade_discrepancies": grade["equation10_discrepancy_count"],
        "coefficient_products": products,
        "compiled_gpu_calls": r["compiled_gpu_calls"],
        "max_abs_residual": max_residual,
        "max_residual_over_tolerance": max_fraction,
        "max_residual_outside_input_rounding": integer_max,
    }


def audit_pairing(reports):
    cpu, fp64, fp32 = [reports[n] for n in ("cpu-fp64", "gpu-fp64", "gpu-fp32")]
    for other in (fp64, fp32):
        for key in cpu["parameters"]:
            if key not in ("backend", "dtype"):
                require(cpu["parameters"][key] == other["parameters"][key], "unpaired parameters")
        require(cpu["provenance"] == other["provenance"], "source identity differs")
        require(
            cpu["cases"][0]["input_sha256"] == other["cases"][0]["input_sha256"], "unpaired inputs"
        )
    require(cpu["parameters"]["backend"] == "cpu", "CPU mislabeled")
    require(
        fp64["parameters"]["backend"] == fp32["parameters"]["backend"] == "gpu", "GPU mislabeled"
    )
    require(
        fp64["parameters"]["dtype"] == "float64" and fp32["parameters"]["dtype"] == "float32",
        "precision mismatch",
    )
    require(
        [m["output"] for t in cpu["cases"][0]["trials"] for m in t["methods"]]
        == [m["output"] for t in fp64["cases"][0]["trials"] for m in t["methods"]],
        "FP64 outputs differ",
    )


def audit_pack(folder=PACK):
    entries = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        rel = Path(name)
        require(
            not rel.is_absolute() and ".." not in rel.parts and name not in entries,
            "unsafe manifest",
        )
        target = folder / rel
        require(
            target.is_file() and not target.is_symlink() and sha(target) == checksum,
            "manifest hash mismatch",
        )
        entries[name] = checksum
    actual = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    require(set(entries) == actual, "manifest completeness")
    catalog = json.loads((folder / "catalog.json").read_text())
    reports = {}
    for label, item in catalog["runs"].items():
        r = json.loads((folder / item["evidence"]).read_text())
        reports[label] = r
        require(audit_report(r) == item["review"], "catalog review differs")
        require(r["raw_report_sha256"] == item["raw_report_sha256"], "raw origin identity mismatch")
        for name, digest in r["provenance"]["source_sha256"].items():
            if name in ("kernel/compiled_library", "kernel/cpu_native_binary"):
                continue  # Identity retained; binary deliberately not redistributed.
            require(
                sha(folder / catalog["source_map"][name]) == digest, "snapshot identity mismatch"
            )
    audit_pairing(reports)
    return {label: audit_report(r) for label, r in reports.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, default=PACK)
    args = p.parse_args()
    print(json.dumps(audit_pack(args.pack), indent=2))


if __name__ == "__main__":
    main()
