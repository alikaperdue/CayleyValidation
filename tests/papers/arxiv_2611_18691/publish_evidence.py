# SPDX-License-Identifier: Apache-2.0
"""Audit the five returned reports and export reviewed, allowlisted evidence.

This performs no experiments and never writes to the input directories.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

RUNS = (
    "cpu-f64-s261118691",
    "gpu-f64-s261118691",
    "gpu-f32-s261118691",
    "cpu-scan-s261118692",
    "gpu-scan-s261118692",
)
CASES = ("clifford", "stencils", "sieve", "propagator", "characters", "beats", "phase_lift")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def differences(a, b, path=""):
    """Comparable numeric leaf differences; missing/null fields remain separate."""
    result = []
    if isinstance(a, dict) and isinstance(b, dict):
        if "excluded_near_poles" in a and a["excluded_near_poles"] != b["excluded_near_poles"]:
            return result
        for key in sorted(a.keys() & b.keys()):
            if key == "tolerance":
                continue
            result.extend(differences(a[key], b[key], f"{path}/{key}"))
    elif isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)):
            result.extend(differences(x, y, f"{path}/{i}"))
    elif type(a) in (float, int) and type(b) in (float, int):
        result.append(dict(path=path, absolute_difference=abs(a - b)))
    return result


def export(input_root, output):
    validation = Path(__file__).resolve().parents[3]
    reports, raw_hashes = {}, {}
    for name in RUNS:
        folder = input_root / name
        raw = folder / "results.json"
        raw_hashes[name] = sha(raw)
        if (folder / "SHA256SUMS").read_text().strip() != f"{raw_hashes[name]}  results.json":
            raise ValueError(f"checksum mismatch: {name}")
        report = json.loads(raw.read_text())
        if report["paper"] != "2611.18691v1" or report["execution_status"] != "completed":
            raise ValueError(f"wrong paper or incomplete report: {name}")
        if tuple(c["id"] for c in report["experiments"]) != CASES:
            raise ValueError(f"missing or reordered cases: {name}")
        if not all(
            c["status"] == "completed"
            and c["controls"]
            and all(
                x["passed"] and math.isfinite(x["residual"]) and x["residual"] <= x["tolerance"]
                for x in c["controls"]
            )
            for c in report["experiments"]
        ):
            raise ValueError(f"failed or invalid controls: {name}")
        params = report["parameters"]
        scan = "scan" in name
        expected = dict(
            backend="cpu" if name.startswith("cpu") else "gpu",
            precision="float32" if "f32" in name else "float64",
            seed=261118692 if scan else 261118691,
            samples=16 if scan else 8,
            moduli=[32, 64, 128, 256] if scan else [2, 3, 4, 5, 8, 9, 16, 25, 32, 64],
            detunings=[0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001]
            if scan
            else [0.1, 0.01, 0.001, 0.0001],
        )
        if params != expected:
            raise ValueError(f"unexpected parameters: {name}")
        if report.get("supplied_pdf_sha256") != report["reviewed_pdf_sha256"]:
            raise ValueError(f"unverified supplied paper: {name}")
        reports[name] = report
    reference = reports[RUNS[0]]["provenance"]
    if not all(r["provenance"] == reference for r in reports.values()):
        raise ValueError("run provenance differs")
    verified = []
    for label, expected in reference["source_sha256"].items():
        if label.startswith("validation/"):
            if sha(validation / label.removeprefix("validation/")) != expected:
                raise ValueError(f"current source differs: {label}")
            verified.append(label)
    extracts = {}
    for name, r in reports.items():
        keys = (
            "schema_version",
            "paper",
            "reviewed_pdf_sha256",
            "supplied_pdf_sha256",
            "parameters",
            "precision_note",
            "host_work",
            "scientific_scope",
            "tolerances",
            "provenance",
            "software",
            "gpu",
            "execution_status",
            "engine_real_product_calls",
        )
        extract = {k: r[k] for k in keys if k in r}
        extract["original_report_sha256"] = raw_hashes[name]
        extract["experiments"] = [
            {k: c[k] for k in ("id", "status", "measurements", "controls")}
            for c in r["experiments"]
        ]
        encoded = json.dumps(extract)
        if any(x in encoded for x in ("/home/", "/tmp/", "CUDA_VISIBLE_DEVICES", "smithtr@")):
            raise ValueError("private metadata in evidence")
        extracts[name] = extract
    # Refuse reuse; all validation occurs before public writes.
    output.mkdir(parents=True, exist_ok=False)
    index = dict(
        schema_version=1,
        paper="2611.18691v1",
        runs=[],
        verified_current_validation_sources=verified,
        exporter_sha256=sha(Path(__file__)),
        omissions="Elapsed timings and raw terminal output omitted; original reports unchanged",
        binary_provenance="Recorded binary hashes agree across runs; device binaries not independently rebuilt here",
        comparisons=[],
    )
    for name, extract in extracts.items():
        file = output / f"{name}.json"
        write(file, extract)
        controls = [v for c in extract["experiments"] for v in c["controls"]]
        index["runs"].append(
            dict(
                id=name,
                file=file.name,
                sha256=sha(file),
                original_report_sha256=raw_hashes[name],
                controls=len(controls),
                max_control_residual=max(c["residual"] for c in controls),
                max_control_residual_to_tolerance=max(
                    c["residual"] / c["tolerance"] for c in controls
                ),
            )
        )
    for cpu, gpu in ((RUNS[0], RUNS[1]), (RUNS[3], RUNS[4]), (RUNS[0], RUNS[2])):
        a = {c["id"]: c["measurements"] for c in reports[cpu]["experiments"]}
        b = {c["id"]: c["measurements"] for c in reports[gpu]["experiments"]}
        delta = differences(a, b)
        index["comparisons"].append(
            dict(
                cpu=cpu,
                gpu=gpu,
                measurements_identical=a == b,
                max_comparable_numeric_difference=max(
                    delta, key=lambda x: x["absolute_difference"]
                ),
                note="Only common numeric leaves compared; propagator rows with different pole masks excluded entirely",
                different_pole_masks=[
                    i
                    for i, (x, y) in enumerate(
                        zip(a["propagator"]["off_shell"], b["propagator"]["off_shell"])
                    )
                    if x["excluded_near_poles"] != y["excluded_near_poles"]
                ],
            )
        )
    # Exact modular residue histograms give independent certificates of Eq46 discrepancies.
    certificates = []
    for q, a, b in ((64, 43, 19), (128, 117, 69), (256, 95, 183)):
        counts = Counter((a * x + b * pow(x, -1, q)) % q for x in range(q) if math.gcd(x, q) == 1)
        certificates.append(
            dict(
                Q=q,
                a=a,
                b=b,
                phase_residue_counts=dict(sorted(counts.items())),
                definition="K=sum_r count[r] * exp(2*pi*i*r/Q)",
                printed_bound=2 * math.sqrt(q),
            )
        )
    write(output / "character-certificates.json", certificates)
    write(output / "index.json", index)
    files = sorted(output.glob("*.json"))
    (output / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))
    # Detect mutation during export, without changing any original.
    if any(sha(input_root / name / "results.json") != h for name, h in raw_hashes.items()):
        raise ValueError("input changed during export")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.input, args.output)
