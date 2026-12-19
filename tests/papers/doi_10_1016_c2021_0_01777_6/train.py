# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch experiment with CayleyKernel-generated rotation decoders."""

import argparse
import json
from pathlib import Path

import CayleyKernel as ck
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tests.support.provenance import source_provenance

from .algebra import (
    decode,
    procrustes,
    projector,
    quadratic_alignment,
    quadratic_decoder,
    unit_samples,
)

HEADS = ("matrix", "quaternion", "signed", "canonical", "r6", "euler", "adjugate", "projector")


def batch(rng, count, decoder, domain, task, target_mode, noise):
    q = unit_samples(rng, count, len(decoder))
    if domain == "positive":
        q = np.abs(q)
    if domain == "hemisphere":
        q = np.where(q[:, :1] < 0, -q, q)
    initial = decode(projector(q), decoder)
    if task == "rotation":
        return initial, initial, q, initial
    x = rng.normal(size=(count, initial.shape[-1], 12))
    x -= x.mean(axis=-1, keepdims=True)
    perturbation = rng.normal(scale=noise, size=x.shape)
    perturbation -= perturbation.mean(axis=-1, keepdims=True)
    u = initial @ x + perturbation
    covariance = x @ u.swapaxes(-1, -2)
    if target_mode == "init":
        return covariance, initial, q, initial
    optimal, _, labels = quadratic_alignment(covariance, decoder)
    return covariance, optimal, labels, initial


def rotation_head(head, output, decoder, upper):
    dimension = decoder.shape[0]
    size = decoder.shape[-1]
    outer = None
    if head == "matrix":
        return output.reshape(-1, size, size), outer
    if head == "r6":
        first, second = output.reshape(-1, 2, 3).unbind(1)
        first = F.normalize(first)
        second = F.normalize(second - (first * second).sum(-1, keepdim=True) * first)
        return torch.stack([first, second, torch.linalg.cross(first, second)], dim=1), outer
    if head == "euler":
        theta, phi, psi = output.unbind(1)
        c, s = theta.cos(), theta.sin()
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        y = torch.stack([c, zero, s, zero, one, zero, -s, zero, c], dim=-1).reshape(-1, 3, 3)

        def z(angle):
            c, s = angle.cos(), angle.sin()
            return torch.stack([c, -s, zero, s, c, zero, zero, zero, one], dim=-1).reshape(-1, 3, 3)

        return z(phi) @ y @ z(psi), outer
    if head in {"adjugate", "projector"}:
        outer = output.new_zeros((len(output), dimension, dimension))
        outer[:, upper[0], upper[1]] = output
        outer[:, upper[1], upper[0]] = output
    else:
        outer = projector(F.normalize(output))
    return torch.einsum("...ij,ijab->...ab", outer, decoder), outer


def metrics(raw, inputs, targets, generating, task):
    rotation = procrustes(raw.swapaxes(-1, -2))
    relative = rotation.swapaxes(-1, -2) @ targets
    result = {
        "rotation_frobenius_sq": float(np.mean(np.sum((rotation - targets) ** 2, axis=(-1, -2)))),
        "raw_frobenius_sq": float(np.mean(np.sum((raw - targets) ** 2, axis=(-1, -2)))),
        "raw_orthogonality_error": float(
            np.mean(
                np.linalg.norm(raw.swapaxes(-1, -2) @ raw - np.eye(raw.shape[-1]), axis=(-1, -2))
            )
        ),
        "raw_det_error": float(np.mean(np.abs(np.linalg.det(raw) - 1))),
    }
    size = raw.shape[-1]
    if size in (2, 3):
        traces = np.trace(relative, axis1=-2, axis2=-1)
        cosine = traces / 2 if size == 2 else (traces - 1) / 2
        angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
        target_trace = np.trace(targets, axis1=-2, axis2=-1)
        target_cosine = target_trace / 2 if size == 2 else (target_trace - 1) / 2
        seam = angle[target_cosine < np.cos(np.deg2rad(170))]
        result.update(
            {
                "angle_deg_mean": float(np.mean(angle)),
                "angle_deg_p95": float(np.percentile(angle, 95)),
                "angle_deg_max": float(np.max(angle)),
                "seam_count": len(seam),
                "seam_angle_deg_mean": float(np.mean(seam)) if len(seam) else None,
            }
        )
    if task == "cloud":
        result["generating_rotation_frobenius_sq"] = float(
            np.mean(np.sum((rotation - generating) ** 2, axis=(-1, -2)))
        )
        optimum = procrustes(inputs)
        excess = 2 * np.trace((optimum - rotation) @ inputs, axis1=-2, axis2=-1)
        result["excess_alignment_sse"] = float(np.mean(excess))
    return result


def experiment(args, head, domain, decoder_np):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dtype = getattr(torch, args.dtype)
    tensor = lambda x: torch.as_tensor(x, dtype=dtype)
    decoder = tensor(decoder_np)
    dimension, _, size, _ = decoder.shape
    upper = np.triu_indices(dimension)
    width = {
        "matrix": size**2,
        "r6": 6,
        "euler": 3,
        "adjugate": len(upper[0]),
        "projector": len(upper[0]),
    }.get(head, dimension)
    model = nn.Sequential(
        nn.Linear(size**2, 128),
        nn.LeakyReLU(),
        nn.Linear(128, 128),
        nn.LeakyReLU(),
        nn.Linear(128, 128),
        nn.LeakyReLU(),
        nn.Linear(128, width),
    ).to(dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    validation_rng = np.random.default_rng(args.seed + 1)
    full = batch(
        validation_rng, args.validation, decoder_np, "full", args.task, args.target, args.noise
    )
    local = batch(
        np.random.default_rng(args.seed + 1),
        args.validation,
        decoder_np,
        "positive",
        args.task,
        args.target,
        args.noise,
    )

    def evaluate(data):
        inputs, targets, _, generating = data
        with torch.no_grad():
            raw, _ = rotation_head(head, model(tensor(inputs).flatten(1)), decoder, upper)
        return metrics(raw.numpy(), inputs, targets, generating, args.task)

    history = []
    for step in range(1, args.steps + 1):
        inputs, targets, labels, _ = batch(
            rng, args.batch, decoder_np, domain, args.task, args.target, args.noise
        )
        output = model(tensor(inputs).flatten(1))
        rotation, outer = rotation_head(head, output, decoder, upper)
        if head == "signed":
            loss = F.mse_loss(output, tensor(labels))
        elif head == "canonical":
            labels = np.where(labels[:, :1] < 0, -labels, labels)
            loss = F.mse_loss(output, tensor(labels))
        elif args.target == "observed":
            # Constant cloud norms are omitted. Use heads with valid rotations.
            loss = -2 * torch.einsum("...ij,...ji->...", rotation, tensor(inputs)).mean()
        elif head == "projector":
            # Sum all entries so off-diagonal entries count twice.
            loss = (
                args.projector_scale
                * (outer - tensor(projector(labels))).square().sum(dim=(-1, -2)).mean()
            )
        else:
            loss = (rotation - tensor(targets)).square().sum(dim=(-1, -2)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step == args.steps or step % args.every == 0:
            history.append(
                {
                    "step": step,
                    "training_objective": float(loss.detach()),
                    "full": evaluate(full),
                    "positive": evaluate(local),
                }
            )
    return {"head": head, "domain": domain, "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=(2, 3, 7), default=3)
    parser.add_argument("--task", choices=("rotation", "cloud"), default="rotation")
    parser.add_argument("--target", choices=("init", "optimal", "observed"), default="init")
    parser.add_argument(
        "--heads", nargs="+", choices=HEADS, default=["matrix", "quaternion", "projector"]
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=("full", "hemisphere", "positive"),
        default=["full", "positive"],
    )
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--every", type=int, default=500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--validation", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--projector-scale", type=float, default=1.0)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.every, args.batch, args.validation) < 1:
        parser.error("steps, every, batch and validation must be positive")
    if not np.isfinite([args.noise, args.lr]).all() or args.noise < 0 or args.lr <= 0:
        parser.error("noise must be finite and nonnegative and lr finite and positive")
    if not np.isfinite(args.projector_scale) or args.projector_scale <= 0:
        parser.error("projector scale must be finite and positive")
    if args.output.exists():
        parser.error("output already exists")
    if args.dimension != 3 and set(args.heads) & {"euler", "r6"}:
        parser.error("Euler and R6 heads require dimension 3")
    if args.task == "rotation" and (args.noise or args.target != "init"):
        parser.error("noise and alternative targets require cloud input")
    if args.target == "observed" and set(args.heads) - {"quaternion", "r6", "euler"}:
        parser.error("observed alignment requires a quaternion, R6 or Euler head")
    if args.target == "optimal" and "signed" in args.heads:
        parser.error("signed labels require generating quaternions, not eigenvector signs")

    torch.set_num_threads(1)
    decoder = quadratic_decoder({2: 2, 3: 4, 7: 8}[args.dimension])
    results = [
        experiment(args, head, domain, decoder) for head in args.heads for domain in args.domains
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = vars(args).copy()
    del settings["output"]
    with args.output.open("x") as stream:
        json.dump(
            {
                "settings": settings,
                "numpy": np.__version__,
                "torch": torch.__version__,
                "kernel_cpu_backend": ck.cpu_backend(),
                **source_provenance([Path(__file__), Path(__file__).with_name("algebra.py")]),
                "experiments": results,
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
