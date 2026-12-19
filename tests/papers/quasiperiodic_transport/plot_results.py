# SPDX-License-Identifier: Apache-2.0
"""Render the public evidence overview from reviewed scientific extracts."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    r = json.loads((args.pack / "gpu-f64.json").read_text())
    blocks = {b["id"]: b["rows"] for b in r["cases"]}
    summaries = [
        x for x in blocks["statistics"] if x["type"] == "summary" and x["ensemble"] == "full"
    ]
    d = [x["dimension"] for x in summaries]
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "qtg-20261211"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    ax = axes[0, 0]
    s = [x["statistics"]["associator_norm"] for x in summaries]
    ax.errorbar(
        d,
        [x["mean"] for x in s],
        yerr=[x["sample_std"] for x in s],
        marker="o",
        capsize=3,
        label="Mean +/- sample SD",
    )
    ax.axhline(np.sqrt(2), color="#b13c36", linestyle="--", label="Printed target sqrt(2)")
    ax.set(
        title="Raw associator: shrinking finite-sample width",
        ylabel="Norm",
        xscale="log",
        xlabel="Dimension D",
    )
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for ensemble, marker in (("full", "o"), ("imaginary", "s")):
        rows = [
            x for x in blocks["statistics"] if x["type"] == "summary" and x["ensemble"] == ensemble
        ]
        ax.loglog(
            [x["dimension"] for x in rows],
            [x["statistics"]["norm_ratio"]["sample_variance"] for x in rows],
            marker=marker,
            label=ensemble,
        )
    ax.loglog(d, 0.5 / np.array(d), linestyle="--", color="gray", label="0.5/D reference")
    ax.set(
        title="Norm-ratio variance: approximate scaling",
        xlabel="Dimension D",
        ylabel="Sample variance",
    )
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for kind, label in (
        ("full", "Full Gaussian"),
        ("imaginary", "Imaginary"),
        ("scalar_biased", "Scalar fixed at 0.5"),
    ):
        rows = [x for x in blocks["trajectories"] if x["kind"] == kind]
        ax.scatter(
            [x["dimension"] for x in rows],
            [x["analysis"]["fft_peak_frequency"] for x in rows],
            label=label,
            alpha=0.8,
        )
    ax.axhline(0.25, color="gray", linestyle="--")
    ax.set(
        title="Frequency depends on multiplier ensemble",
        xscale="log",
        xlabel="Dimension D",
        ylabel="Cycles per multiplication",
    )
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for kind in ("full", "imaginary", "scalar_biased"):
        rows = [x for x in blocks["trajectories"] if x["kind"] == kind]
        ax.scatter(
            [x["dimension"] for x in rows],
            [x["analysis"]["pca_top2_energy"] for x in rows],
            label=kind,
            alpha=0.8,
        )
    ax.set(
        title="Two-mode confinement also occurs below 256",
        xscale="log",
        xlabel="Dimension D",
        ylabel="Top-two covariance energy",
        ylim=(0.98, 1.001),
    )
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle(
        "Quasiperiodic transport: reviewed GPU FP64 evidence\n64 triples per ensemble/dimension; 2 orbits per kind; 192 retained steps",
        fontsize=12,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, metadata={"Date": None})
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
