# SPDX-License-Identifier: Apache-2.0
"""Extract the reviewed four reports. Reconstruct sign reversals on the host."""

import json

import CayleyKernel as ck
import numpy as np

from . import experiments as ex
from . import run, shell

# Pin the inspected input bytes. The extractor is specific to this campaign.
REPORTS = {
    "cpu-01": "5d971f158b67162626ca5c7de9b63bde8cc2557cfce51d5afea58a34ce15529f",
    "gpu-01": "65685e70121d5209a1c92fca188b2f0896b42f5e0e6a591d8ccbe475ba919a88",
    "cpu-02": "ee1042be036f13bafb54cfa931b3884959d0522be5f7e68db8b3e72a0069cd63",
    "gpu-02": "7adeb2e95c7a502394cd8e08bd6cc7e7af40646ebdf2b15848cdd400fa6ec45d",
}
CAMPAIGNS = [("01", 20261201, 3), ("02", 20261202, 12)]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def load(name, seed, samples):
    directory = run.OUTPUT / name
    path = directory / "report.json"
    require(run.sha(path) == REPORTS[name], "unreviewed input")
    require((directory / "SHA256SUMS").read_text() == REPORTS[name] + "  report.json\n", "checksum")
    data = json.loads(path.read_text())
    require(data["paper"] == run.PAPER and data["schema"] == 1, "identity")
    require(data["state"] == "complete" and not data["failures"], "incomplete")
    p = data["parameters"]
    require((p["backend"], p["seed"], p["samples"]) == (name[:3], seed, samples), "parameters")
    require(
        p["plan"] == [list(item) for item in ex.plan()] and p["radices"] == list(ex.RADICES), "plan"
    )
    require(data["provenance"]["reviewed_pdf_sha256"] == run.PDF_SHA256, "paper")
    rows = data["results"]
    require([(row["case"], row.get("n", row.get("k"))) for row in rows] == ex.plan(), "coverage")
    require(all(row["passed"] for row in rows), "failure")
    return data


def reversals(row, seed):
    """Locate flips using hash-matched replay. Check each target as an integer sum."""
    n = row["n"]
    x, y = ex.inputs("stress", n, seed, row["pairs"])
    outputs = {}
    for dtype in ("float32", "float64"):
        for name in ("ordinary", "eight"):
            out = np.stack(
                shell.product(x.T.astype(dtype), y.T.astype(dtype), name == "eight"), axis=-1
            )
            m = row["measurements"][name + "_" + dtype]
            require(ex.fingerprint(out) == m["output_sha256"], "replay digest")
            if dtype in outputs:
                require(np.array_equal(out, outputs[dtype]), "distinct schedules")
            outputs[dtype] = out
    a, b = outputs["float32"], outputs["float64"]
    require(ex.fingerprint(b) == row["reference_sha256"], "binary64 target")
    flips = []
    for sample, col in np.argwhere(a[:, 1:] * b[:, 1:] < 0):
        j, k = int(sample), int(col) + 1
        # The two inputs are multiples of 2^-12. Index k receives only i XOR (i XOR k).
        numerator = sum(
            ck.twist(i, i ^ k) * int(x[j, i] * 4096) * int(y[j, i ^ k] * 4096) for i in range(n)
        )
        require(numerator / 2**24 == b[j, k], "exact target")
        flips.append(dict(sample=j, coordinate=k, float32=float(a[j, k]), numerator=numerator))
    require(
        len(flips) == row["measurements"]["ordinary_float32"]["imaginary_sign_flips"], "flip count"
    )
    return flips


def extract():
    public = {"report_sha256": REPORTS, "paper": run.PAPER, "campaigns": []}
    for suffix, seed, samples in CAMPAIGNS:
        cpu, gpu = [load(b + "-" + suffix, seed, samples) for b in ("cpu", "gpu")]
        common = {k: v for k, v in cpu["provenance"].items() if k != "cpu_backend"}
        require(all(gpu["provenance"][k] == v for k, v in common.items()), "source mismatch")
        prov = dict(
            **common,
            cpu_backend=cpu["provenance"]["cpu_backend"],
            gpu={
                k: gpu["provenance"][k]
                for k in (
                    "cupy",
                    "cuda_runtime",
                    "compute_capability",
                    "kernel_abi",
                    "library_sha256",
                )
            },
        )
        require(public.setdefault("provenance", prov) == prov, "versions")
        for key in ("backend", "reference"):
            for report in (cpu, gpu):
                del report["parameters"][key]
        require(cpu["parameters"] == gpu["parameters"], "paired parameters")
        cases = []
        for row, device in zip(cpu["results"], gpu["results"], strict=True):
            case = row["case"]
            if case == "stress":
                extra = {
                    "reference_sha256": device.pop("single_reference_sha256"),
                    "comparisons": {
                        key: device["measurements"].pop(key)
                        for key in ("ordinary_vs_gpu32", "eight_vs_gpu32")
                    },
                }
            require(row == device, "paired measurements")
            if case in ("dense", "stress", "basis"):
                x, y = ex.inputs(case, row["n"], seed, samples)
                require(
                    row["pairs"] == len(x) and ex.fingerprint(x, y) == row["input_sha256"], "inputs"
                )
            if case == "stress":
                row["gpu32"] = extra
                row["replayed_sign_reversals"] = reversals(row, seed)
            if case in ("dense", "stress"):
                cases.append(row)
        fixed = [r for r in cpu["results"] if r["case"] in ("schedule", "local", "basis")]
        require(public.setdefault("shared", fixed) == fixed, "seed-independent rows")
        public["campaigns"].append(dict(pair=suffix, parameters=cpu["parameters"], cases=cases))
    return public


if __name__ == "__main__":
    data = extract()
    directory = run.OUTPUT / "reviewed-v1"
    directory.mkdir(exist_ok=False)
    output = directory / "evidence.json"
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (directory / "SHA256SUMS").write_text(run.sha(output) + "  evidence.json\n", encoding="ascii")
