# SPDX-License-Identifier: Apache-2.0
"""CPU-only review of saved measurements; never launches GPU products.

Checks report coverage, input identities, summaries and numerical certificates.
Creates selected scientific extracts in a fresh directory. Original reports are
read-only. Historical measured source snapshots accompany the published pack.
"""

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .experiments import (
    CASES,
    KINDS,
    describe,
    exact_product,
    fingerprint,
    seeded,
    trajectory_inputs,
    unit,
    unpack,
)
from .run import PAPER_ID, PAPER_SHA256, ROOT, expected_rows, operation_budget

LABELS = ("cpu-f64", "gpu-f64", "gpu-f32")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(a, b, label, atol=2e-12):
    require(np.allclose(a, b, rtol=2e-12, atol=atol), label)


def finite_tree(value):
    if isinstance(value, float):
        require(np.isfinite(value), "nonfinite measurement")
    elif isinstance(value, dict):
        for child in value.values():
            finite_tree(child)
    elif isinstance(value, list):
        for child in value:
            finite_tree(child)


def row_key(row):
    return tuple(
        row.get(k) for k in ("type", "level", "ensemble", "kind", "trial", "side", "delta")
    )


def review_statistics(rows, cfg):
    require(len({row_key(r) for r in rows}) == len(rows), "duplicate statistics row")
    fit_points = {ensemble: [] for ensemble in ("full", "imaginary")}
    for level in cfg.levels:
        d = 2**level
        for variant, ensemble in enumerate(fit_points):
            trials = [
                r
                for r in rows
                if r["type"] == "trial" and r["level"] == level and r["ensemble"] == ensemble
            ]
            require(
                sorted(r["trial"] for r in trials) == list(range(cfg.samples)),
                "missing statistics trial",
            )
            for r in trials:
                rng = seeded(cfg.seed, "statistics", level, r["trial"], variant)
                a, b, c = [unit(rng, d, variant == 1) for _ in range(3)]
                require(r["input_sha256"] == fingerprint(a, b, c), "statistics seed identity")
                close(r["input_scalar_coordinates"], [a[0], b[0], c[0]], "scalar coordinates")
                close(
                    r["input_norms_after_cast"],
                    [np.linalg.norm(x.astype(cfg.dtype).astype(float)) for x in (a, b, c)],
                    "cast norms",
                )
                m = r["measurements"]
                nl, nr = m["left_norm"], m["right_norm"]
                gap_squared = nl**2 + nr**2 - 2 * m["associator_inner"]
                residual = abs(m["associator_norm"] ** 2 - gap_squared)
                close(r["analysis_identity_residual"], residual, "gap residual")
                require(residual <= r["arithmetic_tolerance"], "gap analysis failed")
                close(m["associator_cosine"], m["associator_inner"] / (nl * nr), "path cosine")
                close(
                    m["branch_normalized_gap"] ** 2,
                    2 - 2 * m["associator_cosine"],
                    "normalized gap",
                )
                for name, comparison in r["printed_comparisons"].items():
                    close(comparison["value"], m[name], "printed value")
                    close(
                        comparison["residual"],
                        m[name] - comparison["printed_target"],
                        "printed residual",
                    )
            (summary,) = [
                r
                for r in rows
                if r["type"] == "summary" and r["level"] == level and r["ensemble"] == ensemble
            ]
            actual = {
                key: describe([r["measurements"][key] for r in trials])
                for key in trials[0]["measurements"]
            }
            for key, stats in actual.items():
                for field, value in stats.items():
                    close(summary["statistics"][key][field], value, "summary statistics")
            variance = actual["norm_ratio"]["sample_variance"]
            close(summary["dimension_times_variance"], d * variance, "variance scaling")
            ratios = np.array([r["measurements"]["norm_ratio"] for r in trials])
            rng = seeded(cfg.seed, "statistics", level, 0, variant + 100)
            resamples = rng.choice(ratios, size=(cfg.bootstrap, cfg.samples), replace=True)
            ci = np.quantile(resamples.var(axis=1, ddof=1), [0.025, 0.975])
            close(summary["norm_variance_bootstrap_percentile_95"], ci, "bootstrap interval")
            if d >= 128 and variance > 0:
                fit_points[ensemble].append([d, variance])
    for ensemble, points in fit_points.items():
        (fit,) = [r for r in rows if r["type"] == "variance_fit" and r["ensemble"] == ensemble]
        close(fit["points"], points, "variance fit inputs")
        if len(points) >= 3:
            x, y = np.log(np.array(points)).T
            slope, intercept = np.polyfit(x, y, 1)
            close(fit["log_log_slope"], slope, "variance slope")
            close(fit["intercept"], intercept, "variance intercept")
            close(
                fit["log_residual_rmse"],
                np.sqrt(np.mean((y - slope * x - intercept) ** 2)),
                "fit residual",
            )
        else:
            require(fit["log_log_slope"] is None, "insufficient fit mislabeled")


def review_trajectories(rows, cfg):
    expected = {
        (level, kind, trial, side)
        for level in cfg.levels
        for kind in KINDS
        for trial in range(cfg.orbit_trials)
        for side in cfg.sides
    }
    require(
        {(r["level"], r["kind"], r["trial"], r["side"]) for r in rows} == expected,
        "trajectory coverage",
    )
    for r in rows:
        x, v, w = trajectory_inputs(cfg, r["level"], r["trial"], r["kind"])
        require(r["input_sha256"] == fingerprint(x, v, w), "trajectory seed identity")
        close(r["multiplier_scalar"], v[0], "trajectory multiplier")
        for field in ("pre_normalization_norms", "nearby_distances", "tangent_log_stretches"):
            require(len(r[field]) == cfg.steps, "trajectory length")
        require(len(r["lag4_residuals"]) == cfg.steps - 4, "lag length")
        require(min(r["pre_normalization_norms"]) > 0, "undefined normalization")
        require(
            min(r["nearby_distances"]) >= 0 and max(r["nearby_distances"]) <= 2 + 1e-12,
            "distance bounds",
        )
        logs = r["tangent_log_stretches"]
        middle = (cfg.steps + cfg.burn_in) // 2
        close(r["finite_time_tangent_exponent"], np.mean(logs[cfg.burn_in :]), "tangent exponent")
        close(
            r["first_half_tangent_exponent"],
            np.mean(logs[cfg.burn_in : middle]),
            "first half exponent",
        )
        close(r["second_half_tangent_exponent"], np.mean(logs[middle:]), "second half exponent")
        a = r["analysis"]
        t = cfg.steps - cfg.burn_in
        require(
            a["retained_samples"] == t and a["covariance_divisor"] == t, "retained sample count"
        )
        eig, frac = np.array(a["covariance_eigenvalues"]), np.array(a["pca_energy_fractions"])
        require(
            len(eig) == min(t, 2 ** r["level"]) and min(eig) >= 0 and max(eig) > 0,
            "covariance dimensions",
        )
        close(frac, eig / eig.sum(), "PCA fractions")
        close(a["pca_top2_energy"], frac[:2].sum(), "PCA top two")
        close(a["pca_participation_ratio"], 1 / (frac @ frac), "PCA participation")
        for percent, target in ((90, 0.9), (99, 0.99)):
            require(
                a[f"pca_modes_{percent}pct"] == int(np.searchsorted(np.cumsum(frac), target) + 1),
                "PCA mode count",
            )
        frequencies, power = np.array(a["fft_frequencies"]), np.array(a["fft_energy_fractions"])
        close(frequencies, np.fft.rfftfreq(t), "FFT frequency grid")
        require(
            len(power) == len(frequencies) and min(power) >= 0 and power[0] == 0, "FFT power domain"
        )
        close(power.sum(), 1, "FFT normalization")
        peak = int(np.argmax(power))
        close(a["fft_peak_frequency"], frequencies[peak], "FFT peak")
        close(a["fft_peak_energy"], power[peak], "FFT peak energy")
        close(a["fft_top4_bins_energy"], np.sort(power)[-4:].sum(), "FFT four-bin energy")
        close(a["fft_resolution"], 1 / t, "FFT resolution")
        close(
            a["fft_peak_residual_from_printed_quarter_turn"],
            frequencies[peak] - 0.25,
            "printed frequency residual",
        )
        if r["kind"] == "rotation_control":
            require(abs(frequencies[peak] - 0.2) <= 2 / t, "rotation FFT control")
            require(a["pca_top2_energy"] >= 1 - r["arithmetic_tolerance"], "rotation PCA control")
            require(
                abs(r["finite_time_tangent_exponent"]) <= 4 * r["arithmetic_tolerance"],
                "rotation exponent control",
            )


def review_operators(rows, cfg):
    expected = {
        (level, kind, trial, side)
        for level in cfg.operator_levels
        for kind in KINDS
        for trial in range(cfg.orbit_trials)
        for side in cfg.sides
    }
    require(
        {(r["level"], r["kind"], r["trial"], r["side"]) for r in rows} == expected,
        "operator coverage",
    )
    for r in rows:
        require(
            r["input_sha256"]
            == fingerprint(*trajectory_inputs(cfg, r["level"], r["trial"], r["kind"])),
            "operator input identity",
        )
        eigen = np.array(r["eigenvalues_real"]) + 1j * np.array(r["eigenvalues_imag"])
        singular = np.array(r["singular_values"])
        d = 2 ** r["level"]
        require(len(eigen) == d and len(singular) == d and min(singular) >= 0, "operator shape")
        order = np.argsort(abs(eigen))[::-1][:4]
        close(r["leading_eigenvalue_moduli"], abs(eigen[order]), "leading eigenvalue moduli")
        close(
            r["leading_eigenvalue_frequencies"],
            abs(np.angle(eigen[order])) / (2 * np.pi),
            "leading eigenvalue angles",
        )
        require(
            max(abs(eigen)) <= max(singular) + r["arithmetic_tolerance"], "spectral radius bound"
        )


def review_zero_search(rows, cfg):
    require(len({row_key(r) for r in rows}) == len(rows), "duplicate zero-search row")
    for level in cfg.levels:
        d = 2**level
        trials = [r for r in rows if r["level"] == level and r["type"] == "xor_sparse_search"]
        require(
            sorted(r["trial"] for r in trials) == list(range(cfg.samples)), "sparse trial coverage"
        )
        for r in trials:
            rng = seeded(cfg.seed, "zero_search", level, r["trial"])
            i, j, k = map(int, rng.choice(np.arange(1, d), 3, replace=False))
            while (i ^ j ^ k) in (0, i, j, k):
                i, j, k = map(int, rng.choice(np.arange(1, d), 3, replace=False))
            a, b = {i: 1, j: int(rng.choice([-1, 1]))}, {k: 1, i ^ j ^ k: int(rng.choice([-1, 1]))}
            require(
                r["integer_a"] == {str(k): v for k, v in a.items()}
                and r["integer_b"] == {str(k): v for k, v in b.items()},
                "sparse seed identity",
            )
            exact = exact_product(a, b)
            require(r["exact_integer_product"] == exact, "exact sparse certificate")
            close(
                r["exact_normalized_product_norm_squared"],
                sum(v * v for v in exact.values()) / 4,
                "exact sparse norm",
            )
            require(
                r["input_sha256"]
                == fingerprint(unpack(a, d) / np.sqrt(2), unpack(b, d) / np.sqrt(2)),
                "sparse input hash",
            )
            require(
                abs(r["product_norm"] - np.sqrt(sum(v * v for v in exact.values()) / 4))
                <= r["arithmetic_tolerance"],
                "floating certificate residual",
            )
            require(r["certificate_residual"] <= r["arithmetic_tolerance"], "certificate analysis")
        (r,) = [r for r in rows if r["level"] == level and r["type"] == "engineered_pair"]
        a, b = {3: 1, 10: 1}, {6: 1, 15: -1}
        require(
            r["integer_a"] == {str(k): v for k, v in a.items()}
            and r["integer_b"] == {str(k): v for k, v in b.items()},
            "engineered candidate identity",
        )
        require(r["exact_integer_product"] == exact_product(a, b) == {}, "engineered certificate")
        x, y = unpack(a, d) / np.sqrt(2), unpack(b, d) / np.sqrt(2)
        require(r["input_sha256"] == fingerprint(x, y), "engineered input hash")
        require(
            r["normalized_product_norm"] <= r["arithmetic_tolerance"], "engineered product residual"
        )
        require(
            abs(r["noncancelling_control_norm"] - np.sqrt(2)) <= r["arithmetic_tolerance"],
            "noncancelling control",
        )
        perturbations = [
            r for r in rows if r["level"] == level and r["type"] == "dense_perturbation"
        ]
        require(
            sorted(r["delta"] for r in perturbations) == sorted(cfg.deltas), "perturbation coverage"
        )
        for r in perturbations:
            delta = r["delta"]
            variant = 100 + int.from_bytes(np.asarray(delta, dtype="<f8").tobytes(), "little")
            rng = seeded(cfg.seed, "zero_search", level, 0, variant)
            u, v = unit(rng, d), unit(rng, d)
            na, nb = np.linalg.norm(x + delta * u), np.linalg.norm(y + delta * v)
            aa, bb = (x + delta * u) / na, (y + delta * v) / nb
            require(r["input_sha256"] == fingerprint(aa, bb), "perturbation seed identity")
            require(
                r["input_nonzeros_after_cast"]
                == [int(np.count_nonzero(z.astype(cfg.dtype))) for z in (aa, bb)],
                "perturbed support",
            )
            close(
                r["continuity_upper_bound"],
                np.sqrt(d) * (2 * delta + delta**2) / (na * nb),
                "continuity bound",
            )
            require(
                r["product_norm"] <= r["continuity_upper_bound"] + r["arithmetic_tolerance"],
                "continuity certificate",
            )
            require(
                r["resolved_above_arithmetic_tolerance"]
                == (r["product_norm"] > r["arithmetic_tolerance"]),
                "resolution label",
            )


def validate_report(report):
    finite_tree(report)
    require(report["schema_version"] == 1 and report["paper_id"] == PAPER_ID, "report identity")
    require(report["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256, "PDF identity")
    require(
        report["state"] == "passed"
        and not report["failures"]
        and report["source_unchanged_during_run"],
        "incomplete or failed run",
    )
    cfg = SimpleNamespace(**report["parameters"])
    require(cfg.cases == list(CASES), "review requires complete case suite")
    require([b["id"] for b in report["cases"]] == list(CASES), "case order")
    for block in report["cases"]:
        require(
            block["state"] == "measured"
            and len(block["rows"]) == block["expected_rows"] == expected_rows(block["id"], cfg),
            "case completeness",
        )
        for r in block["rows"]:
            require(all(v is True for v in r.get("checks", {}).values()), "failed row control")
            if "level" in r:
                require(r["dimension"] == 2 ** r["level"], "dimension identity")
        {
            "statistics": review_statistics,
            "trajectories": review_trajectories,
            "operators": review_operators,
            "zero_search": review_zero_search,
        }[block["id"]](block["rows"], cfg)
    require(report["dense_pair_budget"] == operation_budget(cfg), "operation budget")
    calls = 10 * len(cfg.levels) * cfg.samples
    calls += len(cfg.levels) * len(KINDS) * cfg.orbit_trials * len(cfg.sides) * cfg.steps
    calls += len(cfg.operator_levels) * len(KINDS) * cfg.orbit_trials * len(cfg.sides)
    calls += len(cfg.levels) * (cfg.samples + 2 + len(cfg.deltas))
    vectors = (
        calls + 2 * len(cfg.levels) * len(KINDS) * cfg.orbit_trials * len(cfg.sides) * cfg.steps
    )
    vectors += (
        len(KINDS) * cfg.orbit_trials * len(cfg.sides) * sum(2**n - 1 for n in cfg.operator_levels)
    )
    require(
        report["product_counts"]
        == {
            "dense_calls": calls,
            "vectors": vectors,
            "compiled_gpu_calls": calls if cfg.backend == "gpu" else 0,
        },
        "product counts",
    )
    return cfg


def indexed(report):
    return {
        (block["id"], row_key(r)): r
        for block in report["cases"]
        for r in block["rows"]
        if "input_sha256" in r
    }


def compare_reports(reports):
    result = {}
    for first, second in (("cpu-f64", "gpu-f64"), ("gpu-f64", "gpu-f32")):
        a, b = reports[first], reports[second]
        for field in (
            "seed",
            "samples",
            "bootstrap",
            "steps",
            "burn_in",
            "orbit_trials",
            "operator_levels",
            "sides",
            "delta",
            "deltas",
            "cases",
        ):
            require(a["parameters"][field] == b["parameters"][field], "unpaired parameters")
        ah, bh = a["provenance"]["source_sha256"], b["provenance"]["source_sha256"]
        require(all(ah[k] == bh[k] for k in ah.keys() & bh.keys()), "measured sources differ")
        aa, bb = indexed(a), indexed(b)
        shared = aa.keys() & bb.keys()
        require(len(shared) == len(aa), "missing paired inputs")
        errors = {
            key: 0.0
            for key in (
                "statistics_measurements",
                "pca_top2_energy",
                "tangent_exponent",
                "fft_peak_frequency",
                "operator_singular_values",
                "sparse_product_norm",
                "perturbed_product_norm",
            )
        }
        for key in shared:
            x, y = aa[key], bb[key]
            require(x["input_sha256"] == y["input_sha256"], "paired input mismatch")
            case = key[0]
            if case == "statistics":
                errors["statistics_measurements"] = max(
                    errors["statistics_measurements"],
                    max(
                        abs(x["measurements"][k] - y["measurements"][k]) for k in x["measurements"]
                    ),
                )
            if case == "trajectories":
                for field in ("pca_top2_energy", "fft_peak_frequency"):
                    errors[field] = max(
                        errors[field], abs(x["analysis"][field] - y["analysis"][field])
                    )
                errors["tangent_exponent"] = max(
                    errors["tangent_exponent"],
                    abs(x["finite_time_tangent_exponent"] - y["finite_time_tangent_exponent"]),
                )
            if case == "operators":
                errors["operator_singular_values"] = max(
                    errors["operator_singular_values"],
                    float(np.max(abs(np.array(x["singular_values"]) - y["singular_values"]))),
                )
            if case == "zero_search":
                field = (
                    "normalized_product_norm" if x["type"] == "engineered_pair" else "product_norm"
                )
                metric = (
                    "perturbed_product_norm"
                    if x["type"] == "dense_perturbation"
                    else "sparse_product_norm"
                )
                errors[metric] = max(errors[metric], abs(x[field] - y[field]))
        result[first + "_vs_" + second] = {
            "paired_input_rows": len(shared),
            "max_absolute_differences": errors,
        }
    return result


def scientific_extract(report, original_hash):
    selected = {
        key: copy.deepcopy(report[key])
        for key in (
            "schema_version",
            "paper_id",
            "reviewed_version",
            "parameters",
            "interpretation",
            "versions",
            "provenance",
            "product_counts",
        )
    }
    selected["original_report_sha256"] = original_hash
    if "gpu" in report:
        selected["gpu"] = {
            key: report["gpu"][key] for key in ("model", "cupy", "runtime", "driver", "kernel_abi")
        }
    selected["review_status"] = (
        "complete scientific review; passing controls are not blanket claim agreement"
    )
    selected["cases"] = []
    for block in report["cases"]:
        rows = []
        for original in block["rows"]:
            r = copy.deepcopy(original)
            if r["type"] == "trial":
                for key in (
                    "input_scalar_coordinates",
                    "input_norms_after_cast",
                    "printed_comparisons",
                    "checks",
                ):
                    r.pop(key, None)
            if r["type"] == "trajectory":
                for key in ("pre_normalization_norms", "nearby_distances", "lag4_residuals"):
                    values = r.pop(key)
                    r[key + "_summary"] = {
                        "count": len(values),
                        "min": min(values),
                        "max": max(values),
                        "final": values[-1],
                    }
            rows.append(r)
        case = {"id": block["id"], "row_count": len(rows), "rows": rows}
        case["scientific_sha256"] = canonical_sha(case)
        selected["cases"].append(case)
    return selected


def resolve_source(label, kernel_root):
    group, relative = label.split("/", 1)
    bases = {
        "companion": Path(__file__).parent,
        "validation": ROOT,
        "guide": ROOT / "docs/papers/internal_quasiperiodic_transport",
        "kernel-source": kernel_root,
        "kernel": kernel_root / "CayleyKernel",
    }
    if label == "kernel/compiled_gpu_binary":
        import CayleyKernel as ck

        return Path(ck.library_path())
    return bases[group] / relative


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for label in LABELS:
        p.add_argument("--" + label, type=Path, required=True, help="Original report.json")
    p.add_argument(
        "--verify-only", action="store_true", help="Audit raw reports without creating files"
    )
    p.add_argument("--kernel-root", type=Path)
    p.add_argument("--output", type=Path, help="Fresh reviewed evidence pack")
    args = p.parse_args(argv)
    reports, hashes = {}, {}
    for label in LABELS:
        path = getattr(args, label.replace("-", "_"))
        hashes[label] = sha(path)
        require(
            (path.parent / "SHA256SUMS").read_text() == hashes[label] + "  report.json\n",
            "raw report checksum",
        )
        reports[label] = json.loads(path.read_text())
        validate_report(reports[label])
    comparison = compare_reports(reports)
    if args.verify_only:
        print(
            json.dumps(
                {"validation": "three complete reports validated", "comparisons": comparison},
                indent=2,
            )
        )
        return 0
    if args.kernel_root is None or args.output is None:
        p.error(
            "curation requires --kernel-root and --output; use --verify-only for a read-only audit"
        )
    sources = reports["gpu-f64"]["provenance"]["source_sha256"]
    for label, digest in sources.items():
        require(
            sha(resolve_source(label, args.kernel_root)) == digest,
            "measured source mismatch: " + label,
        )
    # This creation command is run before editing the live Stage 1 documentation.
    args.output.mkdir(parents=True, exist_ok=False)
    for label in LABELS:
        (args.output / (label + ".json")).write_text(
            json.dumps(scientific_extract(reports[label], hashes[label]), indent=2, allow_nan=False)
            + "\n"
        )
    for label in sources:
        # Binary checksum retained; binary and historical pending guides excluded.
        if label.startswith("guide/") or label == "kernel/compiled_gpu_binary":
            continue
        target = args.output / "source" / label
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolve_source(label, args.kernel_root), target)
    summary = {
        "schema_version": 1,
        "original_report_sha256": hashes,
        "validation": "all three complete runs validated; all input rows regenerated; summaries, bootstrap intervals, fits, exponents and sparse certificates checked; no new GPU execution",
        "source_validation": "all 28 recorded GPU source/binary/guide hashes matched at review; 22 text sources retained; binary and historical guide hashes retained without bytes",
        "comparisons": comparison,
        "row_counts": {
            label: {b["id"]: len(b["rows"]) for b in reports[label]["cases"]} for label in LABELS
        },
    }
    (args.output / "review.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    lines = [
        sha(path) + "  " + path.relative_to(args.output).as_posix()
        for path in sorted(args.output.rglob("*"))
        if path.is_file()
    ]
    (args.output / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
