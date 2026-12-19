"""Validate the fixed baseline campaign and publish reviewed scientific extracts.

No GPU calls. Original reports remain unchanged. Review thresholds on numerical
 diagnostics are editorial checks, not retroactive runner pass/fail decisions.
"""

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import experiments as ex
from .run import PAPER, PDF_SHA256

NAMES = ("cpu-f64", "gpu-f64", "gpu-f32")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def numeric_equal(a, b, tolerance=0):
    return np.allclose(a, b, atol=tolerance, rtol=tolerance)


def validate(report, name):
    p = report["parameters"]
    require(
        p
        == dict(
            mode="cpu" if name == "cpu-f64" else "gpu",
            precision="float32" if name == "gpu-f32" else "float64",
            seed=191201351,
            samples=32,
            cutoffs=[1, 2],
            chunk=8192,
        ),
        "unexpected baseline parameters",
    )
    require(
        report["schema"] == 1 and report["paper"] == PAPER and report["dimension"] == 8, "identity"
    )
    require(report["reviewed_pdf_sha256"] == PDF_SHA256, "paper digest")
    require(report["pdf_supplied_sha256"] in (None, PDF_SHA256), "supplied PDF digest")
    require(report["status"] == "complete" and not report["failures"], "incomplete or failed run")
    rows = report["records"]
    require(
        report["record_count"] == len(rows) == (120 if name == "cpu-f64" else 119), "record count"
    )
    expected = Counter(dict(exact_witness=1)) if name == "cpu-f64" else Counter()
    expected = Counter({k.replace("_", "-"): v for k, v in expected.items()})
    expected.update(
        {
            "basis-claim-census": 1,
            "basis-proposed-brackets": 1,
            "dense-octonion": 32,
            "dense-quaternion-control": 32,
            "associative-printed": 32,
            "pole-cancellation": 4,
            "regularity-printed": 1,
            "derivative-step-scan": 6,
            "regularity-corrected": 1,
            "zeta-sign": 4,
            "trace-unit-index": 2,
            "summand-decay": 2,
            "single-summand-sign": 1,
        }
    )
    require(Counter(r["case"] for r in rows) == expected, "case completeness")
    tol = 3e-4 if name == "gpu-f32" else 2e-11
    require(report["tolerance"] == tol, "tolerance")
    for row in rows:
        require(row["status"] in ("pass", "diagnostic"), "failed record")
        if "observed" in row:
            a, b = np.asarray(row["observed"], float), np.asarray(row["expected"], float)
            absolute = float(np.max(np.abs(a - b)))
            scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
            require(
                absolute == row["absolute_residual"]
                and absolute / scale == row["relative_residual"],
                "residual integrity",
            )
            require(
                row["tolerance"] in (0, tol)
                and (absolute <= row["tolerance"] or absolute / scale <= row["tolerance"]),
                "residual decision",
            )
    # Independent CPU evaluation of the sampled inputs and function identities.
    reference = list(ex.transformations(ex.Arithmetic("cpu", p["precision"]), p["seed"], 32, tol))
    actual = [r for r in rows if r["case"] in {r["case"] for r in reference}]
    require(len(reference) == len(actual), "transformation inventory")
    for a, b in zip(actual, reference):
        require(a["case"] == b["case"], "case order")
        for key in ("inputs", "triples", "t", "sample"):
            require(a.get(key) == b.get(key), "input identity")
        for key in (
            "observed",
            "expected",
            "printed_lhs",
            "printed_rhs",
            "printed_relative_defect",
            "printed_residuals",
            "unscaled_defect",
        ):
            if key in b:
                require(numeric_equal(a[key], b[key], tol), "CPU review of transformation")
    if name == "cpu-f64":
        require(rows[0] == ex.exact_witness(), "exact rational witness")
    for case, target in (
        ("regularity-printed", -8 * ex.E[0]),
        ("regularity-corrected", np.zeros(8)),
    ):
        row = next(r for r in rows if r["case"] == case)
        require(
            numeric_equal(row["observed"], [target, target], tol), "analytic regularity conclusion"
        )
    signs = [r for r in rows if r["case"] == "zeta-sign"]
    require(
        {(r["lattice"], r["cutoff"]) for r in signs}
        == {(lattice, k) for lattice in ("cubic", "radical") for k in (1, 2)},
        "lattice inventory",
    )
    bound = 0.02 if name == "gpu-f32" else 2e-5
    for row in signs:
        require(row["nonzero_points"] == (2 * row["cutoff"] + 1) ** 8 - 1, "lattice size")
        require(
            np.max(np.abs(row["proposed_derivative_defect"])) < bound,
            "proposed derivative diagnostic",
        )
        require(
            numeric_equal(row["printed_derivative_defect"], row["predicted_printed_defect"], bound),
            "printed derivative diagnostic",
        )
        if row["lattice"] == "radical":
            require(abs(row["predicted_printed_defect"][1]) > 1, "anisotropic sign discrepancy")
        else:
            require(
                np.max(np.abs(row["predicted_printed_defect"])) < 1e-5, "cubic cancellation control"
            )
    traces = [r for r in rows if r["case"] == "trace-unit-index"]
    require([r["cutoff"] for r in traces] == [1, 2], "trace inventory")
    for row in traces:
        require(
            row["exact_lhs"] == [0] * 8 and row["i_kernel"] == 4 and row["i_paper"] == 3,
            "trace definition",
        )
        require(
            numeric_equal(row["rhs_with_truncated_eta"], -2 * row["eta0"][0] * ex.E[4], 1e-6),
            "finite trace formula",
        )
    dense = [r for r in rows if r["case"] == "dense-octonion"]
    return dict(
        records=len(rows),
        statuses=dict(Counter(r["status"] for r in rows)),
        max_dense_corrected_relative_residual=max(
            r["relative_residual"] for r in rows if r["case"].startswith("dense-")
        ),
        printed_dense_defect_range=[
            min(r["printed_relative_defect"] for r in dense),
            max(r["printed_relative_defect"] for r in dense),
        ],
        zeta_proposed_max_derivative_defect=max(
            float(np.max(np.abs(r["proposed_derivative_defect"]))) for r in signs
        ),
        review_diagnostic_absolute_bound=bound,
        trace_rhs_e4=[r["rhs_with_truncated_eta"][4] for r in traces],
    )


def cross_review(reports):
    summary = {n: validate(reports[n], n) for n in NAMES}
    cpu = reports["cpu-f64"]
    for n in NAMES[1:]:
        r = reports[n]
        a, b = cpu["provenance"], r["provenance"]
        require(
            a["validation"] == b["validation"] and a["kernel"] == b["kernel"], "repository identity"
        )
        require(
            {k: v for k, v in a["source_sha256"].items() if not k.startswith("loaded_")}
            == {k: v for k, v in b["source_sha256"].items() if not k.startswith("loaded_")},
            "measured source identity",
        )
        require(
            "loaded_gpu_binary" in b["source_sha256"] and r.get("gpu", {}).get("kernel_abi") == 5,
            "compiled GPU provenance",
        )
    require(
        reports["gpu-f64"]["provenance"]["source_sha256"]["loaded_gpu_binary"]
        == reports["gpu-f32"]["provenance"]["source_sha256"]["loaded_gpu_binary"],
        "GPU binary identity",
    )
    summary["cpu_gpu_fp64_scientific_records_identical"] = (
        cpu["records"][1:] == reports["gpu-f64"]["records"]
    )
    require(summary["cpu_gpu_fp64_scientific_records_identical"], "FP64 cross-run mismatch")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {}
    raw_hashes = {}
    for name in NAMES:
        directory = args.input / f"{name}-s191201351"
        listed = set()
        for line in (directory / "SHA256SUMS").read_text().splitlines():
            h, relative = line.split("  ", 1)
            path = (directory / relative).resolve()
            require(path.is_relative_to(directory.resolve()), "unsafe manifest path")
            require(digest(path) == h, "raw file checksum")
            listed.add(relative)
        require(
            listed
            == {
                p.relative_to(directory).as_posix()
                for p in directory.rglob("*")
                if p.is_file() and p.name != "SHA256SUMS"
            },
            "raw manifest completeness",
        )
        reports[name] = json.loads((directory / "report.json").read_text())
        raw_hashes[name] = digest(directory / "report.json")
        for relative, h in reports[name]["provenance"]["source_sha256"].items():
            if relative.startswith("source/"):
                require(digest(directory / relative) == h, "recorded source digest")
    summary = cross_review(reports)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, report in reports.items():
        extract = copy.deepcopy(report)
        extract.pop("elapsed_seconds", None)
        extract["original_report_sha256"] = raw_hashes[name]
        (args.output / f"{name}.json").write_text(
            json.dumps(extract, indent=2, allow_nan=False) + "\n"
        )
    for directory in ("companion", "kernel"):
        for path in (args.input / "cpu-f64-s191201351/source" / directory).glob("*.py"):
            target = args.output / "source" / directory / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    summary["original_report_sha256"] = raw_hashes
    (args.output / "review.json").write_text(json.dumps(summary, indent=2) + "\n")
    paths = sorted(p for p in args.output.rglob("*") if p.is_file())
    (args.output / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(args.output).as_posix()}\n" for p in paths)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
