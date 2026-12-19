# SPDX-License-Identifier: Apache-2.0
"""Literal equations (3.7), (A.1)-(A.3); trusted CayleyKernel reference products.

Coefficient axis last; zero unit coordinate retained for imaginary vectors.
Central complex coefficients are never conjugated by the CD involution.
This transparent NumPy schedule does not reproduce fastCD's optimized A/E counts.
"""

from fractions import Fraction

import CayleyKernel as ck
import numpy as np


def sum_terms(a, mode="blocked"):
    if mode == "sequential":
        out = np.zeros(a.shape[:-1], dtype=a.dtype)
        for j in range(a.shape[-1]):
            out = out + a[..., j]
        return out
    if mode != "blocked":
        raise ValueError("unknown accumulation")
    # Blocks of eight, then a balanced tree (Section 5.1).
    blocks = [sum_terms(a[..., j : j + 8], "sequential") for j in range(0, a.shape[-1], 8)]
    if not blocks:
        return np.zeros(a.shape[:-1], dtype=a.dtype)
    while len(blocks) > 1:
        blocks = [
            blocks[j] + blocks[j + 1] if j + 1 < len(blocks) else blocks[j]
            for j in range(0, len(blocks), 2)
        ]
    return blocks[0]


def cross3(a, b):
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        axis=-1,
    )


def leaf_maps(dtype=np.complex128):
    # Columns: x1,x2,x3,h,y1,y2,y3. Ordinary transpose in (A.2).
    e = np.eye(7, dtype=dtype)
    x1, x2, x3, h, y1, y2, y3 = e
    p = -1j * h
    z = x1 + p
    bp, bm, cp, cm = x2 + 1j * y2, x2 - 1j * y2, x3 + 1j * y3, x3 - 1j * y3
    return [
        np.stack(rows)
        for rows in (
            (x1, y1, p),
            (bp + cm, bm - cp, p),
            (z + 1j * y1, bp, cp),
            (z - 1j * y1, bm, cm),
        )
    ]


def leaf(x, y, stats=None, hermitian=False):
    out = np.zeros_like(x)
    for j, mat in enumerate(leaf_maps(x.dtype)):
        a, b = x[..., 1:] @ mat.T, y[..., 1:] @ mat.T
        # Three real cross products: precisely 4*3*6 = 72 real products.
        delta, omega = cross3(a.real, b.real), cross3(a.imag, b.imag)
        w = cross3(a.real + a.imag, b.real + b.imag)
        z = (delta - omega) + 1j * ((w - delta) - omega)
        transpose = mat.conj() if hermitian else mat
        out[..., 1:] += (-1j if j == 0 else 0.5) * (z @ transpose)
    if stats is not None:
        stats["M"] += 72
        stats["leaves"] += 1
    return out


def weights(params, dtype=float):
    w = np.ones(1, dtype=dtype)
    for mu in params:
        w = np.concatenate((w, -mu * w))
    return w


def transport(params, dtype=np.complex128):
    d = np.ones(1, dtype=dtype)
    for mu in params:
        tau = np.sqrt(np.asarray(-mu, dtype=dtype))
        d = np.concatenate((d, tau * d))
    return d


def _b(x, y, params, mode):
    h = x.shape[-1] // 2
    u, v = x[..., :h], y[..., :h]
    gamma, delta = x[..., h : h + 1], y[..., h : h + 1]
    s, t = x[..., h:].copy(), y[..., h:].copy()
    s[..., 0] = t[..., 0] = 0
    if np.iscomplexobj(x):
        # (A.3): three real evaluations of the entire nonrecursive map.
        dr = _b(x.real, y.real, params, mode)
        om = _b(x.imag, y.imag, params, mode)
        ww = _b(x.real + x.imag, y.real + y.imag, params, mode)
        f, g = [(dr[j] - om[j]) + 1j * ((ww[j] - dr[j]) - om[j]) for j in (0, 1)]
    else:
        f, g = np.zeros_like(u), np.zeros_like(u)
        f[..., 1:] = params[-1] * (delta * s[..., 1:] - gamma * t[..., 1:])
        g[..., 1:] = delta * u[..., 1:] - gamma * v[..., 1:]
        g[..., 0] = sum_terms(
            weights(params[:-1], x.dtype)[1:] * (s[..., 1:] * v[..., 1:] - t[..., 1:] * u[..., 1:]),
            mode,
        )
    return f, g, u, v, s, t


def alternating(x, y, params, *, root=False, use_leaf=True, mode="blocked", stats=None):
    n = len(params)
    if n <= 1:
        return np.zeros_like(x)
    if use_leaf and n == 3 and not root:
        d = transport(params, x.dtype)
        return leaf(x * d, y * d, stats) / d
    f, g, u, v, s, t = _b(x, y, params, mode)
    if stats is not None:
        stats["M"] += (6 if root else 18) * (u.shape[-1] - 1)
        stats["nodes"] += 1
    if n == 2:
        return np.concatenate((f, g), axis=-1)
    rho = np.sqrt(
        np.asarray(
            params[-1],
            dtype=np.complex64
            if x.dtype in (np.dtype("float32"), np.dtype("complex64"))
            else np.complex128,
        )
    )
    a, b = u + rho * s, v + rho * t
    if root and params[-1] < 0:
        z = alternating(a, b, params[:-1], use_leaf=use_leaf, mode=mode, stats=stats)
        d, hh = z.real, z.imag / rho.imag
    else:
        recurse_real = root and params[-1] > 0
        if recurse_real:
            a, b = a.real.astype(x.dtype), b.real.astype(y.dtype)
        zp = alternating(
            a, b, params[:-1], root=recurse_real, use_leaf=use_leaf, mode=mode, stats=stats
        )
        am, bm = u - rho * s, v - rho * t
        if recurse_real:
            am, bm = am.real.astype(x.dtype), bm.real.astype(y.dtype)
        zm = alternating(
            am, bm, params[:-1], root=recurse_real, use_leaf=use_leaf, mode=mode, stats=stats
        )
        d, hh = (zp + zm) / 2, (zp - zm) / (2 * rho)
        if root:
            d, hh = d.real, hh.real
    return np.concatenate((d + f, g - hh), axis=-1)


def multiply(a, b, *, params=None, use_leaf=True, mode="blocked", stats=None):
    a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    dim = a.shape[-1]
    if dim < 2 or dim & (dim - 1):
        raise ValueError("power-of-two dimension >= 2 required")
    n = dim.bit_length() - 1
    params = [-1] * n if params is None else list(params)
    if len(params) != n or any(mu == 0 for mu in params):
        raise ValueError("one nonzero parameter per level required")
    if stats is not None:
        stats.update(M=0, nodes=0, leaves=0)
    x, y = a.copy(), b.copy()
    x[..., 0] = y[..., 0] = 0
    z = alternating(
        x, y, params, root=not np.iscomplexobj(a), use_leaf=use_leaf, mode=mode, stats=stats
    )
    out = np.empty_like(z)
    out[..., 0] = a[..., 0] * b[..., 0] - sum_terms(
        weights(params, a.dtype)[1:] * x[..., 1:] * y[..., 1:], mode
    )
    out[..., 1:] = a[..., :1] * y[..., 1:] + b[..., :1] * x[..., 1:] + z[..., 1:]
    if stats is not None:
        stats["M"] += (3 * dim - 2) * (4 if np.iscomplexobj(a) else 1)
    return out


def trusted_product(a, b):
    """CPU primitive extended complex-bilinearly, never Hermitian."""
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        return (
            ck.cpu_multiply(a.real, b.real)
            - ck.cpu_multiply(a.imag, b.imag)
            + 1j * (ck.cpu_multiply(a.real, b.imag) + ck.cpu_multiply(a.imag, b.real))
        )
    return ck.cpu_multiply(a, b)


def exact_product(a, b):
    """Exact binary-input product from trusted basis signs; Gaussian Fractions.

    Returns two Fraction lists, including for real operands. No floating sums.
    """

    def parts(v):
        return [(Fraction(float(z.real)), Fraction(float(z.imag))) for z in v]

    aa, bb = parts(a), parts(b)
    rr, ii = [], []
    for k in range(len(a)):
        r = im = Fraction(0)
        for j, (ar, ai) in enumerate(aa):
            br, bi = bb[k ^ j]
            sign = ck.twist(j, k ^ j)
            r += sign * (ar * br - ai * bi)
            im += sign * (ar * bi + ai * br)
        rr.append(r)
        ii.append(im)
    return rr, ii


def error_metrics(result, a, b, exact):
    rr, ii = exact
    er = np.array([float(Fraction(float(z.real)) - r) for z, r in zip(result, rr)])
    ei = np.array([float(Fraction(float(z.imag)) - i) for z, i in zip(result, ii)])
    err2 = float(np.linalg.norm(np.hypot(er, ei)))
    refnorm = float(np.linalg.norm([complex(float(r), float(i)) for r, i in zip(rr, ii)]))
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    eps = np.finfo(result.real.dtype).eps
    return {
        "error_inf": float(np.max(np.hypot(er, ei))),
        "error_precision_epsilon": float(eps),
        "error_precision_unit_roundoff": float(eps / 2),
        "error_2": err2,
        "eta": err2 / (eps / 2 * scale) if scale else None,
        "relative_error": err2 / refnorm if refnorm else None,
        "reference_norm": refnorm,
        "operand_norm_product": scale,
        "paper_tolerance": (64 if np.iscomplexobj(a) else 128) * len(a) * eps * scale,
    }
