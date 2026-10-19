from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .utils import get_rng


def orthonormalize_loadings(loadings: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    loadings = np.asarray(loadings, dtype=float)
    if loadings.ndim == 1:
        loadings = loadings[:, None]
    if loadings.ndim != 2:
        raise ValueError("loadings must be gene x program.")
    support = np.flatnonzero(np.any(np.abs(loadings) > tol, axis=1))
    if support.size < loadings.shape[1]:
        raise ValueError("Too few supported genes for the requested number of programs.")
    Q, R = np.linalg.qr(loadings[support], mode="reduced")
    if np.any(np.abs(np.diag(R)) <= tol):
        raise ValueError("loadings are rank deficient.")
    # Stabilize arbitrary QR signs.
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1
    Q *= signs
    out = np.zeros_like(loadings, dtype=float)
    out[support] = Q
    return out


def loadings_from_supports(
    n_genes: int,
    supports: Sequence[Sequence[int]],
    *,
    positive: bool = False,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    generator = get_rng(rng)
    n_programs = len(supports)
    loadings = np.zeros((n_genes, n_programs), dtype=float)
    used: set[int] = set()
    for k, support in enumerate(supports):
        support = np.asarray(support, dtype=int)
        if support.ndim != 1 or support.size == 0:
            raise ValueError("Every support must contain at least one gene index.")
        if np.any((support < 0) | (support >= n_genes)):
            raise ValueError("A support contains an out-of-range gene index.")
        overlap = used.intersection(support.tolist())
        if overlap:
            raise ValueError(
                "Supports must be disjoint for sparse orthonormal truth; "
                f"overlap contains {sorted(overlap)[:5]}."
            )
        used.update(support.tolist())
        weights = np.abs(generator.normal(size=support.size)) if positive else generator.normal(
            size=support.size
        )
        norm = np.linalg.norm(weights)
        if norm == 0:
            weights[0] = 1.0
            norm = 1.0
        loadings[support, k] = weights / norm
    return loadings


def sparse_loadings(
    n_genes: int,
    n_programs: int = 1,
    genes_per_program: int = 50,
    *,
    gene_pool: Sequence[int] | None = None,
    disjoint: bool = True,
    positive: bool = False,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    if n_genes <= 0 or n_programs <= 0 or genes_per_program <= 0:
        raise ValueError("n_genes, n_programs, and genes_per_program must be positive.")
    generator = get_rng(rng)
    pool = np.arange(n_genes) if gene_pool is None else np.asarray(gene_pool, dtype=int)
    if np.any((pool < 0) | (pool >= n_genes)):
        raise ValueError("gene_pool contains out-of-range indices.")
    if disjoint and n_programs * genes_per_program > pool.size:
        raise ValueError("Not enough genes for disjoint program supports.")

    supports = []
    if disjoint:
        selected = generator.choice(
            pool, size=n_programs * genes_per_program, replace=False
        ).reshape(n_programs, genes_per_program)
        supports = [row for row in selected]
    else:
        for _ in range(n_programs):
            supports.append(generator.choice(pool, size=genes_per_program, replace=False))
        # Overlapping supports are allowed by request, but we cannot guarantee sparse
        # orthogonality. QR would spread loadings over the union, which is intentional.
        raw = np.zeros((n_genes, n_programs), dtype=float)
        for k, support in enumerate(supports):
            raw[support, k] = (
                np.abs(generator.normal(size=genes_per_program))
                if positive
                else generator.normal(size=genes_per_program)
            )
        return orthonormalize_loadings(raw)

    return loadings_from_supports(
        n_genes, supports, positive=positive, rng=generator
    )


def _valid_labels(labels) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.dtype.kind in "fO":
        return np.asarray(
            [not (x is None or (isinstance(x, float) and np.isnan(x))) for x in labels.tolist()]
        )
    return np.ones(labels.shape[0], dtype=bool)


def _averaged_means(X, labels, valid, samples, min_cells, rows=None):
    """Label means per sample (labels with >= min_cells cells), averaged over samples."""
    totals: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    names = np.asarray(labels).astype(str)
    use = valid if rows is None else (valid & rows)
    for sample in np.unique(samples):
        in_sample = use & (samples == sample)
        for label in np.unique(names[in_sample]):
            idx = np.flatnonzero(in_sample & (names == label))
            if idx.size < max(int(min_cells), 1):
                continue
            totals[label] = totals.get(label, 0.0) + np.asarray(X[idx].mean(axis=0)).ravel()
            counts[label] = counts.get(label, 0) + 1
    return {label: totals[label] / counts[label] for label in totals}


def target_expressed_genes(
    X,
    labels,
    target_labels,
    *,
    threshold: float = 0.2,
    sample_labels=None,
    fine_labels=None,
    min_cells: int = 20,
    expression_quantile: float | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Indices of genes the target cells genuinely express (not via contamination).

    A gene is *foreign* when its best target population reaches less than
    ``threshold`` times the best population overall (populations with at least
    ``min_cells`` cells). Populations are labels or, with ``fine_labels``, fine states
    split into those of target cells and those of all other cells. With ``sample_labels``, means
    are averaged over the samples containing the label. This is exactly
    ``tanpopo.data.foreign_gene_mask`` (``tanpopo --exclude-foreign
    [--foreign-label-key]``). Genes must also vary within the target cells of at least
    one sample, as tanpopo requires for a non-zero loading. ``expression_quantile``
    optionally keeps only genes whose best target-population mean is at or above that
    quantile of the remaining pool.
    """
    import scipy.sparse as sp

    labels = np.asarray(labels)
    n = labels.shape[0]
    valid = _valid_labels(labels)
    samples = np.zeros(n, dtype=int) if sample_labels is None else np.asarray(sample_labels)
    targets = {str(x) for x in np.atleast_1d(target_labels)}
    X = sp.csr_matrix(X) if sp.issparse(X) else np.asarray(X, dtype=float)
    in_target = valid & np.isin(labels.astype(str), list(targets))
    if fine_labels is None:
        coarse = _averaged_means(X, labels, valid, samples, min_cells)
        inside = [coarse[label] for label in coarse if label in targets]
        everything = list(coarse.values())
    else:
        fine_labels = np.asarray(fine_labels)
        fine_valid = _valid_labels(fine_labels)
        inside = list(_averaged_means(X, fine_labels, fine_valid, samples, min_cells, rows=in_target).values())
        outside = _averaged_means(X, fine_labels, fine_valid, samples, min_cells, rows=valid & ~in_target)
        everything = inside + list(outside.values())
    if not inside:
        raise ValueError(f"No cells found for target labels {sorted(targets)}.")
    top = np.vstack(everything).max(axis=0)
    target_top = np.vstack(inside).max(axis=0)
    expressed = np.zeros(X.shape[1], dtype=bool)
    for sample in np.unique(samples):
        idx = np.flatnonzero(in_target & (samples == sample))
        if idx.size == 0:
            continue
        sub = X[idx]
        mean = np.asarray(sub.mean(axis=0)).ravel()
        sq = sub.multiply(sub).mean(axis=0) if sp.issparse(sub) else (sub**2).mean(axis=0)
        expressed |= (np.asarray(sq).ravel() - mean**2) > eps
    foreign = (top > 0) & (target_top < float(threshold) * top)
    pool = np.flatnonzero(expressed & ~foreign)
    if expression_quantile is not None and pool.size:
        cutoff = np.quantile(target_top[pool], float(expression_quantile))
        pool = pool[target_top[pool] >= cutoff]
    return pool
