# SPDX-License-Identifier: Apache-2.0
"""Audit protocol-2 reports and publish scientific evidence without running a GPU.

Keep review.py unchanged: historical evidence identifies that exact reviewer.
All recorded source identities are checked before publication. Only new audit
code is absent from the measured source manifest; it gets its own snapshot.
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from . import experiments, review
from .run import ROOT

# Reject added free-form report metadata instead of accidentally publishing it.
RECORD_KEYS = set(
    """
case residual tolerance passed pairs dimension arithmetic equation expected
incorrect_hermitian_residual level M A E T scope measured expected_M QL direct CC
parameters sample modulus coefficient_algebra left_terms right_terms family
perturbation leaf accumulation input_dtype output_dtype host_ql_seconds reference
error_inf error_precision_epsilon error_precision_unit_roundoff error_2 eta
relative_error reference_norm operand_norm_product paper_tolerance trusted_cpu_error
input_sha256 device_input_sha256 gpu_seconds host_ql_dtype gpu_vs_cpu_primitive
gpu_exact_error
""".split()
)
PARAMETER_KEYS = {"backend", "dtype", "seed", "samples", "max_level", "exact_level"}
PROVENANCE_KEYS = {
    "validation_head",
    "kernel_head",
    "source_sha256",
    "python",
    "kernel_version",
    "cpu_backend",
    "numpy",
    "cpu_native_sha256",
}
GPU_KEYS = {
    "name",
    "cupy",
    "runtime_version",
    "driver_version",
    "abi",
    "compiled_kernel_sha256",
    "host_work",
    "device_input_identity",
}


METRIC_KEYS = {
    "error_inf",
    "error_precision_epsilon",
    "error_precision_unit_roundoff",
    "error_2",
    "eta",
    "relative_error",
    "reference_norm",
    "operand_norm_product",
    "paper_tolerance",
}


def verify_metrics(metric, dtype, dimension):
    review.require(set(metric) == METRIC_KEYS, "Unknown or missing error metric")
    epsilon = float(np.finfo(np.empty((), dtype=dtype).real.dtype).eps)
    review.require(metric["error_precision_epsilon"] == epsilon, "Wrong metric precision")
    review.require(metric["error_precision_unit_roundoff"] == epsilon / 2, "Wrong unit roundoff")
    scale, norm, error = (metric[k] for k in ("operand_norm_product", "reference_norm", "error_2"))
    review.require(scale >= 0 and norm >= 0 and error >= 0, "Negative error or norm")
    review.require(0 <= metric["error_inf"] <= error * (1 + 1e-14), "Inconsistent error norms")
    for name, expected in (
        ("eta", error / (epsilon / 2 * scale) if scale else None),
        ("relative_error", error / norm if norm else None),
        (
            "paper_tolerance",
            (64 if np.dtype(dtype).kind == "c" else 128) * dimension * epsilon * scale,
        ),
    ):
        consistent = (
            metric[name] is None
            if expected is None
            else (
                metric[name] is not None
                and math.isclose(metric[name], expected, rel_tol=4 * epsilon, abs_tol=0)
            )
        )
        review.require(consistent, "Inconsistent derived error metric")


def reject_private_strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            reject_private_strings(key)
            reject_private_strings(item)
    elif isinstance(value, list):
        for item in value:
            reject_private_strings(item)
    elif isinstance(value, str):
        review.require(
            not re.search(
                r"(?:/home/|/Users/|/tmp/|[A-Za-z]:\\|BEGIN .*PRIVATE KEY|sk-[A-Za-z0-9]{20,})",
                value,
            ),
            "Private path or credential pattern in public data",
        )


def fixture_key(row):
    return row["dimension"], row["sample"], row["family"]


def fixture_stream(params):
    rng = np.random.default_rng(params["seed"])
    for level in range(1, params["max_level"] + 1):
        for sample, family, perturbation, a, b in experiments.fixtures(
            rng, 1 << level, params["dtype"], params["samples"]
        ):
            yield ((1 << level, sample, family), perturbation, a, b)


def verify_pair(cpu, gpu):
    """Bind all four QL variants and uploaded device inputs to replayed fixtures."""
    host = {}
    for row in cpu["records"]:
        review.require(set(row) <= RECORD_KEYS, "Unknown measurement metadata")
        if "input_dtype" in row:
            host.setdefault(fixture_key(row), []).append(row)
    device = {}
    for row in gpu["records"]:
        review.require(set(row) <= RECORD_KEYS, "Unknown measurement metadata")
        if row["case"] == "6_gpu_vs_paper_ql":
            device[fixture_key(row)] = row
    expected = {key: (p, a, b) for key, p, a, b in fixture_stream(cpu["parameters"])}
    review.require(set(host) == set(device) == set(expected), "Missing paired fixture")
    for key, (perturbation, a, b) in expected.items():
        digest = experiments.fixture_sha256(a, b)
        review.require(len(host[key]) == 4, "Missing QL variant")
        for row in host[key]:
            review.require(row.get("input_sha256") == digest, "Host fixture fingerprint mismatch")
            review.require(row["perturbation"] == perturbation, "Fixture perturbation mismatch")
            scale = float(np.linalg.norm(a) * np.linalg.norm(b))
            tolerance = (
                (64 if np.iscomplexobj(a) else 128) * len(a) * np.finfo(a.real.dtype).eps * scale
            )
            review.require(row["tolerance"] == float(tolerance), "Numerical tolerance mismatch")
            if row["case"] == "5_rounding_exact":
                verify_metrics({k: row[k] for k in METRIC_KEYS}, row["output_dtype"], len(a))
                verify_metrics(
                    row["trusted_cpu_error"],
                    "complex128" if np.iscomplexobj(a) else "float64",
                    len(a),
                )
        row = device[key]
        review.require(
            row.get("input_sha256") == row.get("device_input_sha256") == digest,
            "Device fixture fingerprint mismatch",
        )
        review.require(row["tolerance"] == host[key][0]["tolerance"], "Device tolerance mismatch")
        if "gpu_exact_error" in row:
            verify_metrics(row["gpu_exact_error"], row["output_dtype"], len(a))
    return {
        "parameters_match": True,
        "source_versions_match": True,
        "host_measurements_equal_without_timings": True,
        "fixture_count": len(expected),
        "all_variants_and_device_readbacks_match_replayed_input_sha256": True,
        "fixture_identity_basis": "canonical little-endian dtype/shape/bytes SHA-256; independently regenerated host fixtures and recorded device-input host readbacks",
    }


def compare_accumulation(cpu):
    pairs = {}
    for row in cpu["records"]:
        if row["case"] == "5_rounding_exact":
            pairs.setdefault((*fixture_key(row), row["leaf"]), {})[row["accumulation"]] = row
    result = {}
    for leaf in (False, True):
        counts = {"blocked_lower_error": 0, "equal_error": 0, "blocked_higher_error": 0}
        for key, rows in pairs.items():
            if key[-1] == leaf:
                delta = rows["blocked"]["error_2"] - rows["sequential"]["error_2"]
                counts[
                    "equal_error"
                    if delta == 0
                    else "blocked_lower_error"
                    if delta < 0
                    else "blocked_higher_error"
                ] += 1
        result["octonion_leaf" if leaf else "level_two_leaf"] = counts
    return result


def witnesses(public):
    result = {
        "description": "Numerical accuracy witnesses; not counterexamples to printed algebraic identities",
        "by_dtype": {},
    }
    for dtype in review.DTYPES:
        run = public["runs"][f"cpu-{dtype}"]
        near = [
            r
            for r in run["records"]
            if r["case"] == "5_rounding_exact" and r["family"] == "near_zero_divisor"
        ]
        chosen = max(near, key=lambda r: r["relative_error"] or 0)
        key = fixture_key(chosen)
        a, b = next((a, b) for k, _, a, b in fixture_stream(run["parameters"]) if k == key)
        review.require(
            experiments.fixture_sha256(a, b) == chosen["input_sha256"],
            "Witness fingerprint mismatch",
        )

        def encode(value):
            return {
                "real_hex": [float(v.real).hex() for v in value],
                "imag_hex": [float(v.imag).hex() for v in value],
            }

        result["by_dtype"][dtype] = {
            "dimension": key[0],
            "sample": key[1],
            "family": key[2],
            "input_sha256": chosen["input_sha256"],
            "left": encode(a),
            "right": encode(b),
            "variants": [
                r for r in run["records"] if r.get("input_sha256") == chosen["input_sha256"]
            ],
            "device_metrics": next(
                r
                for r in public["runs"][f"gpu-{dtype}"]["records"]
                if r["case"] == "6_gpu_vs_paper_ql" and fixture_key(r) == key
            ),
        }
    return result


def build_evidence(reports):
    # This validates file checksums, JSON/JSONL, identities, source bytes,
    # residual/tolerance checks, exact metrics, and CPU/GPU host replay.
    public, summary, origins = review.build_evidence(reports)
    for name, run in public["runs"].items():
        raw = json.loads((reports / name / "report.json").read_text())
        review.require(raw.get("campaign_protocol") == 2, "Expected campaign protocol 2")
        review.require(set(run["parameters"]) == PARAMETER_KEYS, "Unknown run parameters")
        run["campaign_protocol"] = 2
    review.require(set(public["provenance"]) <= PROVENANCE_KEYS, "Unknown source metadata")
    review.require(set(public["gpu"]) == GPU_KEYS, "Unknown device metadata")
    public["schema"] = "cayley-validation/2609.11588v4/reviewed-evidence/2"
    public["measured_reviewer_source_sha256"] = public.pop("reviewer_source_sha256")
    public["reviewer_source_sha256"] = review.sha(Path(__file__))
    public["pair_verification"] = {
        dtype: verify_pair(public["runs"][f"cpu-{dtype}"], public["runs"][f"gpu-{dtype}"])
        for dtype in review.DTYPES
    }
    for dtype in review.DTYPES:
        summary["by_dtype"][dtype]["accumulation_comparisons"] = compare_accumulation(
            public["runs"][f"cpu-{dtype}"]
        )
    data = witnesses(public)
    for value in (public, summary, data):
        reject_private_strings(value)
    return public, summary, data, origins


def publish(reports, output):
    review.require(not output.exists(), "Output directory already exists")
    public, summary, data, originals = build_evidence(reports)
    # Prepare snapshots only from the already verified, relevant source manifest.
    snapshots = {}
    for label, digest in public["provenance"]["source_sha256"].items():
        namespace, relative = label.split("/", 1)
        root = ROOT if namespace == "validation" else review.KERNEL_ROOT
        source = root / relative
        review.require(review.sha(source) == digest, "Source changed during review")
        snapshots["source/" + label] = source.read_bytes()
    snapshots["reviewer/review_campaign.py"] = Path(__file__).read_bytes()
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("measurements.json", public),
        ("summary.json", summary),
        ("witnesses.json", data),
    ):
        (output / name).write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    for relative, content in snapshots.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (output / "README.md").write_text(
        "# Reviewed protocol-2 campaign: 2609.11588v4\n\n"
        f"Reviewed 11 December 2026: eight returned CPU/GPU report sets, {summary['total_records']:,} passing\n"
        f"measurement records, four precisions, {summary['device_comparisons']} device fixture comparisons. Host\n"
        "replay and repeated controls are not independent additional samples.\n\n"
        "- [Findings](../../FINDINGS.md) interpret the finite evidence and limitations.\n"
        "- [measurements.json](measurements.json) retains scientific records, parameters,\n"
        "  versions, source/binary identities, input fingerprints, and original report\n"
        "  file checksums. Timings, timestamps, raw transcripts and local paths are omitted.\n"
        "- [summary.json](summary.json) contains recomputable maxima and summation comparisons.\n"
        "- [witnesses.json](witnesses.json) gives exact hexadecimal binary inputs and\n"
        "  recorded metrics for four near-zero-divisor accuracy witnesses. These are\n"
        "  not counterexamples to the printed algebraic formulas.\n"
        "- [SHA256SUMS](SHA256SUMS) identifies every intended file in this directory.\n\n"
        f"The source/ tree snapshots all {len(public['provenance']['source_sha256'])} recorded validation/kernel source files;\n"
        "reviewer/ snapshots the later protocol-2 auditor. Original reports were read\n"
        "without modification and remain in the ignored validation-output/ tree.\n"
        "The separate historical evidence one directory above is unchanged.\n\n"
        "Each CPU/GPU pair shares 87 regenerated fixture fingerprints, with four host\n"
        "QL variants and one uploaded-device readback per fixture. This checks the\n"
        "reported inputs; it is not independent attestation of compiled execution.\n"
        "All QL calculations, fixtures, references, and metrics were host-side.\n"
        "Only CK.multiply ran on the user's GPU; the reviewer makes no GPU calls.\n\n"
        "Run `sha256sum -c SHA256SUMS` here to verify all published files. From the\n"
        "validation Git root run `python -m pytest -q -m cpu "
        "tests/papers/arxiv_2609_11588v4/` to audit the extracts without raw reports.\n"
        "See [reproduction](../../REPRODUCE.md) for fresh experiment and audit commands.\n"
    )
    files = sorted(p for p in output.rglob("*") if p.is_file())
    (output / "SHA256SUMS").write_text(
        "".join(f"{review.sha(p)}  {p.relative_to(output).as_posix()}\n" for p in files)
    )
    review.require(
        all(
            review.sha(reports / run / name) == digest
            for run, values in originals.items()
            for name, digest in values.items()
        ),
        "Original reports changed during review",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="fresh evidence directory")
    args = parser.parse_args()
    summary = publish(args.reports, args.output)
    print(
        f"Reviewed {summary['total_records']} records; fingerprints verified; originals unchanged."
    )


if __name__ == "__main__":
    main()
