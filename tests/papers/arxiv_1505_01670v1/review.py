# SPDX-License-Identifier: Apache-2.0
"""Validate returned evidence and export a fresh scientific evidence package."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from .experiments import PAPER, PAPER_SHA256

RUNS = {"cpu-f64": "cpu-f64-01", "gpu-f64": "gpu-f64-01", "gpu-f32": "gpu-f32-01"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_reports(directory):
    reports, hashes = {}, {}
    for name, relative in RUNS.items():
        folder = directory / relative
        path = folder / "report.json"
        hashes[name] = sha(path)
        if (folder / "SHA256SUMS").read_text() != hashes[name] + "  report.json\n":
            raise ValueError("report checksum mismatch")
        r = json.loads(path.read_text())
        if r["paper"] != PAPER or r["protocol"] != "radius-subnorm-v1" or r["schema_version"] != 1:
            raise ValueError("unrecognized campaign")
        params = r["parameters"]
        expected_ids = {"exact_classification", "angle_discrepancies"} | {
            f"{kind}_d{d}"
            for kind in ("gelfand", "weighted", "roots", "conditioning")
            for d in params["dimensions"]
        }
        if (
            r["state"] != "passed"
            or r["failures"]
            or not all(c["passed"] for c in r["cases"])
            or len(r["cases"]) != r["expected_cases"]
            or len(r["cases"]) != len(expected_ids)
            or {c["id"] for c in r["cases"]} != expected_ids
            or r["product_calls"] <= 0
        ):
            raise ValueError("incomplete or failed required checks; review separately")
        backend, dtype = (
            ("cpu", "float64")
            if name == "cpu-f64"
            else ("gpu", "float64" if name == "gpu-f64" else "float32")
        )
        if params["backend"] != backend or params["dtype"] != dtype:
            raise ValueError("run label differs from arithmetic")
        if backend == "gpu" and not r.get("gpu", {}).get("kernel_abi"):
            raise ValueError("GPU identity missing")
        if r["provenance"]["reviewed_pdf_sha256"] != PAPER_SHA256:
            raise ValueError("reviewed paper differs")
        reports[name] = r
    cpu = reports["cpu-f64"]
    for r in reports.values():
        for field in ("dimensions", "samples", "cutoff", "seed", "weights"):
            if r["parameters"][field] != cpu["parameters"][field]:
                raise ValueError("runs are not parameter matched")
        if r["provenance"]["sha256"] != cpu["provenance"]["sha256"]:
            raise ValueError("runs did not use identical measured sources")
        for c, other in zip(cpu["cases"], r["cases"], strict=True):
            if c["id"] != other["id"]:
                raise ValueError("case ordering differs")
            for field in ("trajectories", "records"):
                for x, y in zip(c.get(field, []), other.get(field, []), strict=True):
                    if "input" in x and not np.array_equal(
                        np.asarray(x["input"], dtype=r["parameters"]["dtype"]),
                        np.asarray(y["input"], dtype=r["parameters"]["dtype"]),
                    ):
                        raise ValueError("represented inputs do not pair after precision cast")
    return reports, hashes


def summarize(reports):
    result = {"paper": PAPER, "protocol": "radius-subnorm-v1", "runs": {}}
    for name, r in reports.items():

        def cases(kind):
            return [c for c in r["cases"] if c["case"] == kind]

        g = [m for c in cases("gelfand") for t in c["trajectories"] for m in t["measurements"]]
        w = [m for c in cases("weighted") for t in c["trajectories"] for m in t["measurements"]]
        roots = [m for c in cases("roots") for m in c["records"]]
        conditioning = [
            m for c in cases("conditioning") for t in c["records"] for m in t["measurements"]
        ]
        rows = []
        for c in cases("conditioning"):
            ms = [m for t in c["records"] for m in t["measurements"]]
            rows.append(
                {
                    "dimension": c["dimension"],
                    "sequential_flags": sum(not m["sequential_within_budget"] for m in ms),
                    "maximum_sequential_norm": max(m["sequential_norm"] for m in ms),
                    "maximum_transverse_norm": max(m["transverse_norm"] for m in ms),
                    "maximum_binary_log_root_drift": max(
                        m["binary_log_root_norm_drift"] for m in ms
                    ),
                    "right_operator_spectral_radius_range": [
                        min(t["right_operator_spectral_radius_host_float64"] for t in c["records"]),
                        max(t["right_operator_spectral_radius_host_float64"] for t in c["records"]),
                    ],
                }
            )
        result["runs"][name] = {
            "completed_cases": len(r["cases"]),
            "product_calls": r["product_calls"],
            "gelfand_measurements": len(g),
            "weighted_measurements": len(w),
            "root_measurements": len(roots),
            "conditioning_measurements": len(conditioning),
            "maximum_gelfand_envelope_excess": max(
                abs(m["log_root_ratio"]) - m["finite_k_bound"] for m in g
            ),
            "maximum_stable_root_residual": max(
                m["relative_square_residual"] for m in roots if m["required_regression"]
            ),
            "literal_root_zero_denominators": sum(
                m["status"] == "zero_rounded_denominator" for m in roots
            ),
            "literal_root_outside_tolerance": sum(
                not m["within_tolerance"] for m in roots if not m["required_regression"]
            ),
            "maximum_strong_log_ratio": max(
                m["log_stability_ratio"] for m in w if m["strong_prediction"]
            ),
            "sequential_flags": sum(not m["sequential_within_budget"] for m in conditioning),
            "conditioning_by_dimension": rows,
        }
    result["cpu_gpu_float64_case_payloads_identical"] = (
        reports["cpu-f64"]["cases"] == reports["gpu-f64"]["cases"]
    )
    return result


def plot(reports, output):
    # No device work. The figure is derived solely from saved measurements.
    import os

    with tempfile.TemporaryDirectory(prefix="radius-plot-") as temp:
        prior = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = temp
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.rcParams["svg.hashsalt"] = "radius-subnorm-v1"
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True)
            for axis, dimension in zip(axes, (16, 32), strict=True):
                for name, color in (("gpu-f64", "#145da0"), ("gpu-f32", "#c95517")):
                    c = next(
                        c
                        for c in reports[name]["cases"]
                        if c["case"] == "conditioning" and c["dimension"] == dimension
                    )
                    powers = [m["k"] for m in c["records"][0]["measurements"]]
                    maximum = [
                        max(t["measurements"][j]["sequential_norm"] for t in c["records"])
                        for j in range(len(powers))
                    ]
                    binary = [
                        max(t["measurements"][j]["binary_norm"] for t in c["records"])
                        for j in range(len(powers))
                    ]
                    axis.plot(powers, maximum, "o-", color=color, label=name + " sequential")
                    axis.plot(powers, binary, "--", color=color, label=name + " binary")
                axis.set(
                    xscale="log", yscale="log", xlabel="Exponent k", title=f"Dimension {dimension}"
                )
                axis.grid(alpha=0.25)
            axes[0].set_ylabel("Maximum power norm over 4 seeded inputs")
            axes[0].legend(fontsize=7)
            fig.suptitle("Rounded sequential powers can leave the exact unit slice")
            fig.tight_layout()
            fig.savefig(output, metadata={"Date": None})
            fig.savefig(output.with_suffix(".png"), dpi=180)
            plt.close(fig)
        finally:
            if prior is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = prior


def export(directory, output):
    reports, hashes = load_reports(directory)
    root = Path(__file__).resolve().parents[3]
    kernel = Path(ck.__file__).resolve().parent
    # Verify every archived measured source before creating the destination.
    sources = {}
    for label, expected in reports["cpu-f64"]["provenance"]["sha256"].items():
        group, relative = label.split("/", 1)
        if group == "campaign":
            path = Path(__file__).parent / relative
        elif group == "validation":
            path = root / relative
        elif group == "kernel-python":
            path = kernel / relative
        elif group == "kernel-source":
            path = kernel.parent / relative
        else:
            continue  # Old documentation hashes and binary fingerprint stay in provenance.
        if sha(path) != expected:
            raise ValueError("measured source differs; recover that version before export")
        sources[label] = path
    output.mkdir(parents=True, exist_ok=False)
    for label, path in sources.items():
        destination = output / "source" / label
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    for label, path in (
        ("kernel-source", kernel.parent / "LICENSE"),
        ("validation", root / "LICENSE"),
    ):
        shutil.copyfile(path, output / "source" / label / "LICENSE")
    for name, r in reports.items():
        cleaned = {
            key: r[key]
            for key in (
                "schema_version",
                "protocol",
                "paper",
                "state",
                "parameters",
                "precision",
                "versions",
                "arithmetic",
                "expected_cases",
                "cases",
                "failures",
                "product_calls",
            )
        }
        if "gpu" in r:
            cleaned["gpu"] = r["gpu"]
        cleaned["provenance"] = {
            "original_report_sha256": hashes[name],
            "reviewed_pdf_sha256": r["provenance"]["reviewed_pdf_sha256"],
            "validation_head": r["provenance"]["validation"]["head"],
            "kernel_head": r["provenance"]["kernel"]["head"],
            "measured_sha256": r["provenance"]["sha256"],
        }
        (output / f"{name}.json").write_text(json.dumps(cleaned, indent=2, allow_nan=False) + "\n")
    (output / "summary.json").write_text(
        json.dumps(summarize(reports), indent=2, allow_nan=False) + "\n"
    )
    (output / "review.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "paper": PAPER,
                "original_report_sha256": hashes,
                "review_tool_sha256": sha(__file__),
                "archived_measured_source_count": len(sources),
                "checks": [
                    "original checksums",
                    "complete case coverage",
                    "matched parameters",
                    "identical measured source fingerprints",
                    "precision-cast input correspondence",
                    "current archived-source hash agreement",
                ],
                "publication": "scientific fields retained; timing, checkout dirtiness and terminal transcripts excluded; no binaries or PDF distributed",
            },
            indent=2,
        )
        + "\n"
    )
    plot(reports, output / "power-conditioning.svg")
    manifest(output)


def manifest(output):
    files = sorted(p for p in output.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (output / "SHA256SUMS").write_text(
        "".join(sha(p) + "  " + p.relative_to(output).as_posix() + "\n" for p in files)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.input_root, args.output)


if __name__ == "__main__":
    main()
