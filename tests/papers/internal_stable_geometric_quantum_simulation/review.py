# SPDX-License-Identifier: Apache-2.0
"""Review saved measurements and publish fresh, sanitized evidence; no GPU execution."""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .experiments import input_hash, seeded, stats
from .run import PAPER_ID, PAPER_SHA256, ROOT, expected_rows

RUNS = ("cpu-f64-r1", "gpu-f64-r2", "gpu-f32-r1", "gpu-threshold-f64-r1")
MEASURED_FILES = ("__init__.py", "experiments.py", "run.py", "test_reports.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def identities(case, p):
    if case == "dense":
        return [
            ("dense_trial", n, ensemble, t)
            for n in p["levels"]
            for ensemble in ("independent", "orthonormal")
            for t in range(p["samples"])
        ]
    if case == "orbits":
        return [
            ("orbit_trial", n, t, a)
            for n in p["levels"]
            for t in range(p["samples"])
            for a in ("fixed_unit_basis_control", "fixed_dense_imaginary")
        ]
    if case == "operators":
        return [("left_operator", n, t) for n in p["operator_levels"] for t in range(p["samples"])]
    if case == "confinement":
        return [("sparse_confinement_witness", n) for n in p["witness_levels"]] + [
            ("dense_near_witness", n, t, delta)
            for n in p["levels"]
            if n >= 4
            for t in range(p["samples"])
            for delta in p["deltas"]
        ]
    return [
        ("noise_ensemble", n, ensemble)
        for n in p["levels"]
        for ensemble in ("real_sphere", "imaginary_sphere")
    ]


def identity(row):
    kind, n = row["kind"], row["level"]
    if kind == "dense_trial":
        return kind, n, row["ensemble"], row["trial"]
    if kind == "orbit_trial":
        return kind, n, row["trial"], row["multiplier"]
    if kind == "left_operator":
        return kind, n, row["trial"]
    if kind == "dense_near_witness":
        return kind, n, row["trial"], row["delta"]
    if kind == "noise_ensemble":
        return kind, n, row["ensemble"]
    return kind, n


def _recorded_dot(x, y):
    """Replay the recorded OpenBLAS reduction order without using host BLAS.

    The SkylakeX kernel accumulates four groups of eight doubles, folds each
    group in half, then handles a possible 16-element block and scalar tail.
    Both fused rounding and the order of additions affect the input bytes.
    """
    if hasattr(math, "fma"):
        fma = math.fma
    else:
        # Python 3.10–3.12 do not yet expose the C library's fused operation.
        import ctypes
        import sys

        fma = ctypes.CDLL("ucrtbase" if sys.platform == "win32" else None).fma
        fma.argtypes = (ctypes.c_double,) * 3
        fma.restype = ctypes.c_double

    total = 0.0
    # Only the level 15–17 threshold scan used a threaded dot product.
    parts = 24 if len(x) >= 2**15 else 1
    for left, right in zip(np.array_split(x, parts), np.array_split(y, parts)):
        a, b = left.tolist(), right.tolist()
        end32 = len(a) // 32 * 32
        end16 = len(a) // 16 * 16
        lanes = [0.0] * 32
        for i in range(end32):
            j = i % 32
            lanes[j] = fma(a[i], b[i], lanes[j])
        folded = [lanes[i] + lanes[i + 4] for i in range(32) if i % 8 < 4]
        for j, i in enumerate(range(end32, end16)):
            folded[j] = fma(a[i], b[i], folded[j])
        sums = [folded[j] + folded[j + 4] + folded[j + 8] + folded[j + 12] for j in range(4)]
        partial = (sums[0] + sums[2]) + (sums[1] + sums[3])
        for i in range(end16, len(a)):
            partial = fma(a[i], b[i], partial)
        total += partial
    return total


def _input_digest(case, row, seed, trial, dot):
    """Reconstruct one seeded draw using the specified binary64 reduction."""
    n, d = row["level"], row["dimension"]
    ensemble = row.get("ensemble")
    rng = seeded(seed, case, n, trial, int(ensemble in ("orthonormal", "imaginary_sphere")))

    def normalize(x):
        return x / math.sqrt(dot(x, x))

    def draw(imaginary=True):
        x = rng.normal(size=d)
        if imaginary:
            x[0] = 0
        return normalize(x)

    if case == "dense":
        a, b, c = draw(), draw(), draw()
        if ensemble == "orthonormal":
            b = normalize(b - a * dot(a, b))
            c = normalize(c - (a * dot(a, c) + b * dot(b, c)))
        return input_hash(a, b, c)
    if case == "orbits":
        a, x = draw(), draw()
        if row["multiplier"] == "fixed_unit_basis_control":
            a = np.zeros(d)
            a[1] = 1
        return input_hash(a, x)
    if case == "operators":
        return input_hash(draw())
    if case == "confinement":
        if row["kind"] == "sparse_confinement_witness":
            return input_hash([3, 10, 1, 1], [6, 15, 1, -1], [d])
        a, b = np.zeros(d), np.zeros(d)
        a[[3, 10]] = 1 / np.sqrt(2)
        b[[6, 15]] = [1 / np.sqrt(2), -1 / np.sqrt(2)]
        return input_hash(
            normalize(a + row["delta"] * draw()), normalize(b + row["delta"] * draw())
        )
    imaginary = ensemble == "imaginary_sphere"
    s, eta, a = draw(imaginary), draw(imaginary), draw()
    return input_hash(a, s, eta)


def verify_inputs(case, row, p):
    """Regenerate only host inputs, never products or device calculations."""
    require(row["dimension"] == 2 ** row["level"], "dimension/level mismatch")

    def matches(sample):
        # Fresh reports can use the host BLAS. Archived reports may require
        # the original reduction order. Both paths demand an exact digest.
        trial = sample.get("trial", 0)
        return any(
            _input_digest(case, row, p["seed"], trial, dot) == sample["input_sha256"]
            for dot in (np.dot, _recorded_dot)
        )

    if case != "noise":
        require(matches(row), "input digest mismatch")
        return 1
    require(
        [x["trial"] for x in row["samples"]] == list(range(p["noise_samples"])),
        "missing noise trials",
    )
    for sample in row["samples"]:
        require(matches(sample), "noise input digest mismatch")
        require(
            sample["squared_projection"] == sample["projection"] ** 2,
            "projection square mismatch",
        )
    squared = [x["squared_projection"] for x in row["samples"]]
    require(stats(squared) == row["squared_projection_statistics"], "noise statistics mismatch")
    return len(row["samples"])


def all_hashes(x):
    if isinstance(x, dict):
        for key, value in x.items():
            if key == "input_sha256":
                yield value
            else:
                yield from all_hashes(value)
    elif isinstance(x, list):
        for value in x:
            yield from all_hashes(value)


def source_paths(kernel_root):
    return {
        "experiment": Path(__file__).parent,
        "validation": ROOT,
        "kernel": kernel_root / "CayleyKernel",
        "kernel-source": kernel_root,
    }


def verify_sources(report, kernel_root, binary):
    paths = source_paths(kernel_root)
    for label, sha in report["provenance"]["source_sha256"].items():
        if label == "kernel/compiled_gpu_binary":
            require(
                binary is not None and binary.is_file() and digest(binary) == sha,
                "compiled binary identity mismatch",
            )
            continue
        prefix, relative = label.split("/", 1)
        root = paths[prefix].resolve()
        file = (root / relative).resolve()
        require(file.is_relative_to(root), "invalid source label")
        require(
            file.is_file() and digest(file) == sha, "measured source identity mismatch: " + label
        )


def verify_report(report, name):
    p = report["parameters"]
    require(
        report["paper"] == PAPER_ID and report["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256,
        "paper identity mismatch",
    )
    require(report["state"] == "passed" and not report["failures"], "run not complete and passing")
    require([b["id"] for b in report["cases"]] == p["cases"], "case sequence mismatch")
    paired = name != "gpu-threshold-f64-r1"
    require(p["seed"] == 20260531 and p["samples"] == 8, "unreviewed seed/sample scope")
    require(
        p["levels"] == (list(range(2, 9)) if paired else [15, 16, 17]), "unreviewed dense levels"
    )
    require(
        p["cases"]
        == (["dense", "orbits", "operators", "confinement", "noise"] if paired else ["dense"]),
        "unreviewed cases",
    )
    require(
        p["operator_levels"] == [4, 5] and p["witness_levels"] == [4, 8, 12, 16, 17, 18, 20],
        "unreviewed auxiliary levels",
    )
    require(
        p["noise_samples"] == 64
        and p["noise_sigma"] == 0.5
        and p["steps"] == 8
        and p["deltas"] == [0.1, 0.001, 1e-6],
        "unreviewed auxiliary parameters",
    )
    backend, dtype = (
        ("cpu", "float64")
        if name == "cpu-f64-r1"
        else ("gpu", "float32" if name == "gpu-f32-r1" else "float64")
    )
    require((p["backend"], p["dtype"]) == (backend, dtype), "backend/precision mismatch")
    expected_counts = {
        "dense_calls": 3384 if paired else 240,
        "sparse_calls": 7 if paired else 0,
        "vectors": 3759 if paired else 240,
        "compiled_gpu_calls": 0 if backend == "cpu" else (3391 if paired else 240),
    }
    require(report["product_counts"] == expected_counts, "product count mismatch")
    checked_inputs = 0
    for block in report["cases"]:
        case = block["id"]
        require(block["state"] == "measured", "unmeasured case")
        require(
            block["expected_rows"]
            == expected_rows(case, SimpleNamespace(**p))
            == len(block["rows"]),
            "row count mismatch",
        )
        require(
            [identity(x) for x in block["rows"]] == identities(case, p), "case identities mismatch"
        )
        for row in block["rows"]:
            checked_inputs += verify_inputs(case, row, p)
            require(all(row.get("checks", {}).values()), "failed control/regression")
            if case == "dense":
                for key, target in (
                    ("norm_ratio", 1),
                    ("associator_gap", np.sqrt(2)),
                    ("commutator_norm", 2),
                ):
                    m = row[key]
                    require(
                        m["target"] == target
                        and m["absolute_residual"] == abs(m["value"] - target),
                        "claim residual mismatch",
                    )
                    require(
                        m["within_arithmetic_tolerance"]
                        == (m["absolute_residual"] <= m["arithmetic_tolerance"]),
                        "claim flag mismatch",
                    )
            if row["kind"] == "sparse_confinement_witness":
                require(
                    row["a"] == {"3": 1, "10": 1}
                    and row["b"] == {"6": 1, "15": -1}
                    and row["product"] == {},
                    "witness mismatch",
                )
    return {
        "top_level_rows": sum(len(b["rows"]) for b in report["cases"]),
        "regenerated_input_hashes": checked_inputs,
        "checksums_verified": True,
        "sources_verified": True,
        "scope_and_completeness_verified": True,
    }


def metric_values(case, row):
    if case == "dense":
        return [row[k]["value"] for k in ("norm_ratio", "associator_gap", "commutator_norm")]
    if case == "orbits":
        return row["norms"] + [x["value"] for x in row["recurrence_residuals"].values()]
    if case == "operators":
        return row["singular_values"] + [
            row[k] for k in ("orthogonality_max_abs", "four_cycle_max_abs", "spectral_radius")
        ]
    if case == "confinement":
        return [
            row["product_norm"]
            if row["kind"] == "dense_near_witness"
            else row["squared_normalized_product_norm"]
        ]
    return [
        s[k]
        for s in row["samples"]
        for k in (
            "signal_norm_after_binding",
            "noise_norm_after_binding",
            "real_squared_cosine_after_noise_and_binding",
            "output_signal_to_noise_norm_ratio",
        )
    ]


def paired_comparison(base, other):
    require(
        list(all_hashes(base["cases"])) == list(all_hashes(other["cases"])), "paired input mismatch"
    )
    return {
        "paired_input_hashes": len(list(all_hashes(base["cases"]))),
        "all_initial_inputs_match": True,
        "maximum_absolute_measurement_difference_by_case": {
            a["id"]: max(
                abs(x - y)
                for ra, rb in zip(a["rows"], b["rows"])
                for x, y in zip(metric_values(a["id"], ra), metric_values(b["id"], rb))
            )
            for a, b in zip(base["cases"], other["cases"])
        },
    }


def summaries(reports):
    dense = []
    for name in ("cpu-f64-r1", "gpu-threshold-f64-r1"):
        rows = next(b["rows"] for b in reports[name]["cases"] if b["id"] == "dense")
        for n in sorted({r["level"] for r in rows}):
            for ensemble in ("independent", "orthonormal"):
                selected = [r for r in rows if r["level"] == n and r["ensemble"] == ensemble]
                dense.append(
                    {
                        "run": name,
                        "level": n,
                        "ensemble": ensemble,
                        **{
                            m: stats([r[m]["value"] for r in selected])
                            for m in ("norm_ratio", "associator_gap", "commutator_norm")
                        },
                    }
                )
    return dense


def figure(output, reports):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["svg.hashsalt"] = "stable-geometric-quantum-reviewed-v1"
    rows = reports["gpu-threshold-f64-r1"]["cases"][0]["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for ax, metric, title, target in zip(
        axes,
        ("norm_ratio", "associator_gap", "commutator_norm"),
        ("Product norm ratio", "Associator norm", "Commutator norm"),
        (1, np.sqrt(2), 2),
    ):
        ax.axhline(target, color="0.3", linestyle="--", linewidth=1, label="Printed target")
        for ensemble, color, marker, offset in (
            ("independent", "#0072B2", "o", -0.12),
            ("orthonormal", "#D55E00", "x", 0.12),
        ):
            for n in (15, 16, 17):
                values = [
                    r[metric]["value"]
                    for r in rows
                    if r["level"] == n and r["ensemble"] == ensemble
                ]
                ax.scatter(
                    n + offset + np.linspace(-0.06, 0.06, len(values)),
                    values,
                    s=23,
                    color=color,
                    marker=marker,
                    label=ensemble.title() if n == 15 else None,
                )
        ax.set(title=title, xlabel="Doubling level N", xticks=[15, 16, 17])
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.grid(alpha=0.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8)
    fig.suptitle(
        "GPU FP64: 8 triples per ensemble and level; finite variation remains", fontsize=12
    )
    fig.savefig(
        output / "threshold.svg",
        metadata={"Date": None, "Creator": "CayleyValidation reviewed scientific evidence"},
    )
    plt.close(fig)


def publish(raw_root, output, kernel_root, binary):
    reports, reviews, extracts = {}, {}, {}
    for name in RUNS:
        source = raw_root / name / "report.json"
        sha = digest(source)
        require(
            (source.parent / "SHA256SUMS").read_text() == sha + "  report.json\n",
            "raw checksum mismatch",
        )
        r = json.loads(
            source.read_text(),
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        )
        json.dumps(r, allow_nan=False)
        verify_sources(r, kernel_root, binary)
        reviews[name] = {"source_report_sha256": sha, **verify_report(r, name)}
        reports[name] = r
        # Explicit scientific whitelist: no terminal output, paths, elapsed time,
        # output location or unrelated workspace listings are copied.
        extracts[name] = {
            "evidence_kind": "reviewed scientific extract",
            "source_report_sha256": sha,
            **{
                k: r[k]
                for k in (
                    "paper",
                    "reviewed_version",
                    "parameters",
                    "rng",
                    "arithmetic",
                    "versions",
                    "provenance",
                    "product_counts",
                    "cases",
                )
            },
        }
        if "gpu" in r:
            extracts[name]["gpu"] = r["gpu"]
    hashes = reports[RUNS[0]]["provenance"]["source_sha256"]
    for r in reports.values():
        require(
            all(r["provenance"]["source_sha256"].get(k) == v for k, v in hashes.items()),
            "cross-run source drift",
        )
    require(
        len(
            {
                r["provenance"]["source_sha256"]["kernel/compiled_gpu_binary"]
                for r in reports.values()
                if r["parameters"]["backend"] == "gpu"
            }
        )
        == 1,
        "GPU binary drift",
    )
    paired = {name: paired_comparison(reports[RUNS[0]], reports[name]) for name in RUNS[1:3]}
    review = {
        "paper": PAPER_ID,
        "reviewed_pdf_sha256": PAPER_SHA256,
        "runs": reviews,
        "all_common_measured_sources_match": True,
        "all_gpu_binaries_match": True,
        "comparisons_to_cpu": paired,
        "dense_statistics": summaries(reports),
        "analysis_source_sha256": digest(Path(__file__)),
        "measurement_comparison_scope": "dense target values; orbit norms/recurrence residuals; operator singular values, orthogonality/four-cycle errors/spectral radius; confinement product norms; noise output norms, squared cosine and norm SNR",
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, extract in extracts.items():
        dump(output / (name + ".json"), extract)
    dump(output / "review.json", review)
    source_root = output / "source"
    for name in MEASURED_FILES:
        target = source_root / "experiment" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).parent / name, target)
    for label in ("tests/__init__.py", "tests/support/gpu_support.py", "pyproject.toml"):
        target = source_root / "validation" / label
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / label, target)
    shutil.copyfile(Path(__file__), output / "review.py")
    figure(output, reports)
    files = sorted(p for p in output.rglob("*") if p.is_file())
    (output / "SHA256SUMS").write_text(
        "".join(digest(p) + "  " + p.relative_to(output).as_posix() + "\n" for p in files)
    )
    return review


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Fresh evidence directory")
    p.add_argument("--kernel-root", type=Path, required=True)
    p.add_argument(
        "--compiled-library",
        type=Path,
        required=True,
        help="Hash validation only; runs no GPU kernels",
    )
    args = p.parse_args()
    require(not args.output.exists(), "evidence directory exists")
    result = publish(args.raw_root, args.output, args.kernel_root, args.compiled_library)
    print("Reviewed", len(result["runs"]), "complete reports; preserved all raw inputs unchanged.")


if __name__ == "__main__":
    main()
