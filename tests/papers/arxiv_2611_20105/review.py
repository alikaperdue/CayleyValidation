# SPDX-License-Identifier: Apache-2.0
"""Audit returned reports on CPU and publish allowlisted scientific extracts.

This performs no GPU calls. Raw reports are read-only, and public output must
be a fresh directory. Source hashes identify the measured versions, including
historical documentation which may subsequently be updated for the findings.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from sympy import ZZ, Matrix
from sympy.matrices.normalforms import smith_normal_form

from .experiments import Engine, run_level
from .run import PAPER_SHA256

RUNS = {
    "cpu-main": ("cpu", "float64", [1, 2, 3, 4, 5], 4, 261120105),
    "gpu-f64": ("gpu", "float64", [1, 2, 3, 4, 5], 4, 261120105),
    "gpu-f32": ("gpu", "float32", [1, 2, 3, 4, 5], 4, 261120105),
    "cpu-n6": ("cpu", "float64", [6], 2, 261120106),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_report(report, name):
    backend, dtype, levels, samples, seed = RUNS[name]
    require(
        report["schema_version"] == 1 and report["paper"] == "2611.20105v1", name + ": schema/paper"
    )
    require(report["state"] == "passed" and report["failures"] == [], name + ": failed/incomplete")
    require(
        report["parameters"]
        == {
            "backend": backend,
            "dtype": dtype,
            "levels": levels,
            "seed": seed,
            "samples": samples,
            "coefficient_range": [-3, 3],
        },
        name + ": parameters",
    )
    require(report["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256, name + ": paper hash")
    require([v["n"] for v in report["levels"]] == levels, name + ": missing/duplicate levels")
    for level in report["levels"]:
        require(level["dimension"] == 2 ** level["n"], name + ": dimension")
        require(
            level["claim_checks"] and all(level["claim_checks"].values()), name + ": claim checks"
        )
    replays = report["gpu_replays"]
    require(
        report["compiled_gpu_calls"] == (11 * len(levels) if backend == "gpu" else 0),
        name + ": call count",
    )
    if backend == "cpu":
        require(replays == [], name + ": unexpected CPU replay")
        return
    require(len(replays) == 11 * len(levels), name + ": replay count")
    for i, n in enumerate(levels):
        d = 2**n
        batch = replays[11 * i : 11 * (i + 1)]
        expected = [(label, d * d) for label in ("LL", "LP", "PL", "PP")]
        expected += [(label, d) for label in ("P*u", "L*u/2", "u*P")]
        expected += [("sampled-" + label, samples * samples) for label in ("LL", "LP", "PL", "PP")]
        require([(x["label"], x["products"]) for x in batch] == expected, name + ": batch coverage")
        for replay in batch:
            require(
                replay["dimension"] == d and replay["passed"] is True, name + ": replay failure"
            )
            residual, tolerance = replay["residual_scaled"], replay["tolerance_scaled"]
            eps = 2.0 ** (-23 if dtype == "float32" else -52)
            require(tolerance == 32 * eps * d * replay["reference_scale"], name + ": tolerance")
            require(
                isinstance(residual, (int, float)) and 0 <= residual <= tolerance,
                name + ": residual",
            )
    require(
        bool(report.get("gpu")) and "kernel/compiled_library" in report["provenance"]["sha256"],
        name + ": GPU identity",
    )


def quotient_invariants(relation):
    """Nonunit Smith factors of target/product, derived from exact saved bases."""
    require(relation["included"], "quotient requires inclusion")
    product = Matrix(relation["hnf_columns_scaled"]).T
    target = Matrix(relation["target_hnf_columns_scaled"]).T
    coordinates = product * target.inv()
    require(all(x.q == 1 for x in coordinates), "quotient coordinates are not integral")
    smith = smith_normal_form(coordinates, domain=ZZ)
    factors = [abs(int(smith[i, i])) for i in range(smith.rows) if abs(smith[i, i]) != 1]
    determinant = abs(int(coordinates.det()))
    require(str(determinant) == relation["index_in_target"], "index mismatch")
    return factors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    require(not args.output.exists(), "output exists; choose a fresh directory")
    reports, input_hashes = {}, {}
    for name in RUNS:
        directory = args.input_root / name
        path = directory / "report.json"
        checksum = (directory / "SHA256SUMS").read_text().strip().split()
        require(checksum == [sha(path), "report.json"], name + ": checksum")
        reports[name] = json.loads(path.read_text())
        input_hashes[name] = sha(path)
        validate_report(reports[name], name)
    reference = reports["cpu-main"]
    for name, report in reports.items():
        require(
            report["provenance"] == reference["provenance"], name + ": source identities differ"
        )
        require(report["versions"] == reference["versions"], name + ": host versions differ")
        if name.startswith("gpu"):
            require(
                report["levels"] == reference["levels"], name + ": CPU/GPU exact evidence differs"
            )
    require(reports["gpu-f32"]["gpu"] == reports["gpu-f64"]["gpu"], "GPU devices/versions differ")
    # Compare measured executable validation sources to this checkout. Updated
    # prose and this post-run audit module are not relabeled as measured sources.
    root = Path(__file__).resolve().parents[3]
    for name, expected in reference["provenance"]["sha256"].items():
        if name.startswith("validation/"):
            suffix = name.split("/", 1)[1]
            path = root / (
                "tests/papers/arxiv_2611_20105/" + suffix
                if "/" not in suffix and suffix.endswith(".py")
                else suffix
            )
            require(sha(path) == expected, name + ": current measured source differs")
    # Recompute all exact measurements, including saved witnesses and sampled
    # coefficients, using trusted CK basis products. No device is initialized.
    for name in ("cpu-main", "cpu-n6"):
        _, _, levels, samples, seed = RUNS[name]
        engine = Engine("cpu", "float64")
        for i, n in enumerate(levels):
            require(
                run_level(engine, n, seed, samples) == reports[name]["levels"][i],
                name + ": exact replay mismatch",
            )
            print(f"Audited exact level {n}", flush=True)
    quotients = []
    for name in ("cpu-main", "cpu-n6"):
        for level in reports[name]["levels"]:
            if level["n"] >= 2:
                quotients.append(
                    {
                        "n": level["n"],
                        "PL_in_P": quotient_invariants(level["ordinary"]["PL"]),
                        "PP_in_half_L": quotient_invariants(level["ordinary"]["PP"]),
                    }
                )
    audit = {
        "schema_version": 1,
        "paper": "2611.20105v1",
        "status": "verified",
        "checks": [
            "input checksums",
            "parameters and complete case coverage",
            "matching source identities and host versions",
            "CPU/GPU exact evidence equality",
            "all exact levels independently replayed on CPU",
            "GPU call counts, batch sizes, residuals and tolerances",
            "exact quotient Smith factors",
        ],
        "source_report_sha256": input_hashes,
        "reviewer_source_sha256": sha(Path(__file__)),
        "quotient_nonunit_smith_factors": quotients,
        "gpu_product_count_each": sum(x["products"] for x in reports["gpu-f32"]["gpu_replays"]),
        "gpu_residuals_each": {
            name: dict(Counter(str(x["residual_scaled"]) for x in reports[name]["gpu_replays"]))
            for name in ("gpu-f32", "gpu-f64")
        },
    }
    # Explicit allowlist. No elapsed times, paths, environment, logs, or transcripts.
    keys = (
        "schema_version",
        "paper",
        "state",
        "parameters",
        "arithmetic",
        "versions",
        "provenance",
        "levels",
        "gpu_replays",
        "compiled_gpu_calls",
        "failures",
        "gpu",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    for name, report in reports.items():
        evidence = {key: report[key] for key in keys if key in report}
        evidence["source_report_sha256"] = input_hashes[name]
        evidence["evidence_kind"] = "reviewed scientific extract; timing omitted"
        (args.output / (name + ".json")).write_text(
            json.dumps(evidence, indent=2, allow_nan=False) + "\n"
        )
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    files = sorted(args.output.glob("*.json"))
    (args.output / "SHA256SUMS").write_text("".join(sha(p) + "  " + p.name + "\n" for p in files))
    # Ensure auditing and extraction did not modify the original files.
    for name, expected in input_hashes.items():
        require(
            sha(args.input_root / name / "report.json") == expected, name + ": raw report changed"
        )
    print("Verified and extracted all four reports.")


if __name__ == "__main__":
    main()
