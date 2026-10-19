from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .utils import validate_coords, validate_expression


def spillover_matrix(
    coords: np.ndarray,
    fraction: float,
    length_scale: float,
    *,
    radius: float | None = None,
    sources: np.ndarray | None = None,
    receivers: np.ndarray | None = None,
    sample_labels: np.ndarray | None = None,
) -> sp.csr_matrix:
    """Cell-by-cell transfer matrix ``M`` with ``X_new = M @ X`` (linear expression).

    Each source cell with at least one receiver within ``radius`` (same sample, not
    itself) keeps ``1 - fraction`` of its transcripts and distributes ``fraction`` to
    those receivers with Gaussian weights ``exp(-d^2 / (2 length_scale^2))``. Columns of
    ``M`` sum to one, so per-gene totals are conserved.
    """
    coords = validate_coords(coords)
    n = coords.shape[0]
    f = float(fraction)
    if not 0 <= f < 1:
        raise ValueError("fraction must lie in [0, 1).")
    radius = 3.0 * float(length_scale) if radius is None else float(radius)
    sources = np.ones(n, dtype=bool) if sources is None else np.asarray(sources, dtype=bool)
    receivers = np.ones(n, dtype=bool) if receivers is None else np.asarray(receivers, dtype=bool)
    samples = np.zeros(n, dtype=int) if sample_labels is None else np.asarray(sample_labels)
    rows, cols, vals = [], [], []
    for sample in np.unique(samples):
        src = np.flatnonzero(sources & (samples == sample))
        rec = np.flatnonzero(receivers & (samples == sample))
        if src.size == 0 or rec.size == 0:
            continue
        pairs = cKDTree(coords[src, :2]).sparse_distance_matrix(
            cKDTree(coords[rec, :2]), radius, output_type="coo_matrix"
        )
        i, j, d = src[pairs.row], rec[pairs.col], pairs.data
        keep = i != j
        i, j, d = i[keep], j[keep], d[keep]
        w = np.exp(-0.5 * (d / float(length_scale)) ** 2)
        total = np.bincount(i, weights=w, minlength=n)
        rows.append(j)
        cols.append(i)
        vals.append(f * w / total[i])
    donors = np.zeros(n, dtype=bool)
    if rows:
        rows, cols, vals = map(np.concatenate, (rows, cols, vals))
        donors[np.unique(cols)] = True
    else:
        rows = cols = np.empty(0, dtype=int)
        vals = np.empty(0)
    diagonal = np.where(donors, 1.0 - f, 1.0)
    transfer = sp.coo_matrix((vals, (rows, cols)), shape=(n, n))
    return (sp.diags(diagonal) + transfer).tocsr()


def apply_spillover(
    X,
    coords: np.ndarray,
    *,
    fraction: float = 0.05,
    length_scale: float = 5.0,
    radius: float | None = None,
    sources: np.ndarray | None = None,
    receivers: np.ndarray | None = None,
    sample_labels: np.ndarray | None = None,
    space: str = "log1p",
) -> tuple[Any, dict[str, Any]]:
    """Simulate segmentation spillover: transcripts of nearby cells assigned to a cell.

    ``space="log1p"`` treats ``X`` as log1p expression (e.g. ``logcounts``): transfer
    happens on ``expm1(X)`` and the result is returned on the log1p scale. Negative
    entries (left by additive injection on the log scale) carry no transcripts; they
    stay in place and only the non-negative part is transferred.
    """
    X = validate_expression(X)
    if space not in {"log1p", "linear"}:
        raise ValueError("space must be 'log1p' or 'linear'.")
    M = spillover_matrix(
        coords,
        fraction,
        length_scale,
        radius=radius,
        sources=sources,
        receivers=receivers,
        sample_labels=sample_labels,
    )
    off_diagonal = M - sp.diags(M.diagonal())
    if sp.issparse(X):
        positive = sp.csr_matrix(X, dtype=float, copy=True)
        negative = positive.copy()
        negative.data = np.minimum(negative.data, 0.0)
        positive.data = np.maximum(positive.data, 0.0)
        if space == "log1p":
            positive.data = np.expm1(positive.data)
        out = (M @ positive).tocsr()
        if space == "log1p":
            out.data = np.log1p(out.data)
        out = (out + negative).tocsr()
        out.eliminate_zeros()
        totals = np.asarray(positive.sum(axis=1)).ravel()
        incoming = np.asarray((off_diagonal @ positive).sum(axis=1)).ravel()
    else:
        arr = np.asarray(X, dtype=float)
        positive = np.maximum(arr, 0.0)
        if space == "log1p":
            positive = np.expm1(positive)
        out = np.asarray(M @ positive)
        if space == "log1p":
            out = np.log1p(out)
        out = out + np.minimum(arr, 0.0)
        totals = positive.sum(axis=1)
        incoming = np.asarray(off_diagonal @ positive).sum(axis=1)
    receiving = incoming > 0
    new_totals = M.diagonal() * totals + incoming
    share = np.divide(incoming, new_totals, out=np.zeros_like(incoming), where=new_totals > 0)
    info = {
        "fraction": float(fraction),
        "length_scale": float(length_scale),
        "radius": float(3.0 * length_scale if radius is None else radius),
        "space": space,
        "n_donor_cells": int(np.sum(M.diagonal() < 1.0)),
        "n_receiving_cells": int(receiving.sum()),
        "mean_received_share": float(share[receiving].mean()) if receiving.any() else 0.0,
    }
    return out, info
