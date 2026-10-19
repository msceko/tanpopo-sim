import json

import numpy as np
import pytest
import scipy.sparse as sp

from tanpopo_sim import (
    apply_spillover,
    expression_subspace_fraction,
    run_recipe,
    scaled_subspace_fractions,
    target_expressed_genes,
)


def _tissue(seed=0, side=24, g=40):
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(np.arange(side), np.arange(side))
    coords = np.c_[xx.ravel(), yy.ravel()].astype(float) * 7.0
    n = coords.shape[0]
    labels = np.where(rng.uniform(size=n) < 0.3, "Imm", "Fib")
    rate = np.full((n, g), 1.5)
    rate[:, 30:] = 0.02
    rate[labels == "Imm", 30:] = 6.0
    rate[labels == "Imm", :10] = 0.05
    X = np.log1p(rng.poisson(rate)).astype(float)
    return X, coords, labels


def test_spillover_conserves_transcripts_and_respects_roles():
    X, coords, labels = _tissue()
    counts = np.expm1(X)
    out, info = apply_spillover(
        sp.csr_matrix(X),
        coords,
        fraction=0.1,
        length_scale=7.0,
        sources=labels == "Imm",
        receivers=labels == "Fib",
    )
    gained = np.expm1(out.toarray()) - counts
    np.testing.assert_allclose(gained.sum(axis=0), 0.0, atol=1e-8)  # per-gene totals kept
    assert np.all(gained[labels == "Imm"] <= 1e-12)  # sources only lose
    assert np.all(gained[labels == "Fib"] >= -1e-12)  # receivers only gain
    assert gained[labels == "Fib", 30:].sum() > 0  # immune transcripts reach fibroblasts
    assert info["n_receiving_cells"] > 0 and 0 < info["mean_received_share"] < 0.5

    # Separate samples never exchange transcripts, and negative log values stay finite.
    samples = np.where(coords[:, 0] < coords[:, 0].mean(), "s1", "s2")
    shifted = X.copy()
    shifted[0, :5] = -0.8
    out2, _ = apply_spillover(
        shifted, coords, fraction=0.2, length_scale=7.0, sample_labels=samples
    )
    assert np.all(np.isfinite(out2))
    left = samples == "s1"
    alone, _ = apply_spillover(shifted[left], coords[left], fraction=0.2, length_scale=7.0)
    np.testing.assert_allclose(out2[left], alone)


def test_target_expressed_pool_matches_tanpopo_exclusion():
    tanpopo_data = pytest.importorskip("tanpopo.data")
    X, coords, labels = _tissue(seed=3)
    X, _ = apply_spillover(X, coords, fraction=0.1, length_scale=7.0)
    samples = np.where(np.arange(X.shape[0]) % 2 == 0, "a", "b")
    fine = np.where(labels == "Fib", np.where(np.arange(X.shape[0]) % 5 == 0, "Fib minor", "Fib major"), "Imm")
    # tanpopo analyses each sample file separately: one W/labels pair per sample.
    Ws = [sp.csr_matrix(X[samples == s]) for s in ("a", "b")]
    labs = [labels[samples == s] for s in ("a", "b")]
    fines = [fine[samples == s] for s in ("a", "b")]
    expressed = tanpopo_data.expressed_gene_mask(Ws, [lab == "Fib" for lab in labs])
    for fine_kw, tp_kw in ((None, None), (fine, fines)):
        pool = target_expressed_genes(X, labels, ["Fib"], sample_labels=samples, fine_labels=fine_kw)
        foreign = tanpopo_data.foreign_gene_mask(Ws, labs, ["Fib"], fine_labels=tp_kw)
        np.testing.assert_array_equal(pool, np.flatnonzero(~foreign & expressed))
        assert not np.isin(np.arange(30, 40), pool).any()


def test_recipe_draws_truth_from_pool_and_records_spillover():
    X, coords, labels = _tissue(seed=4)
    recipe = {
        "seed": 1,
        "components": [
            {
                "name": "fib",
                "kind": "within_type",
                "cell_type_key": "cell_type",
                "target": "Fib",
                "spatial_variance_fraction": 0.7,
                "loadings": {"genes_per_program": 6, "gene_pool": "target_expressed"},
                "field": {"kind": "rff", "length_scale": 40.0},
            },
            {
                "name": "segmentation",
                "kind": "spillover",
                "cell_type_key": "cell_type",
                "source": "Imm",
                "receiver": ["Fib"],
                "fraction": 0.1,
                "length_scale": 7.0,
            },
        ],
    }
    result = run_recipe(X, coords, {"cell_type": labels}, recipe)
    support = result.components["fib"].support_indices
    pool = target_expressed_genes(X, labels, "Fib")
    assert np.isin(support, pool).all()
    assert result.metadata["spillover"]["segmentation"]["n_receiving_cells"] > 0
    assert set(result.components) == {"fib"}


def test_scaled_fraction_at_zero_matches_unscaled():
    X, _, labels = _tissue(seed=5)
    V = np.zeros((X.shape[1], 1))
    V[:4, 0] = 0.5
    rows = np.flatnonzero(labels == "Fib")
    fractions = scaled_subspace_fractions(X, V, rows=rows)
    assert fractions["0"] == pytest.approx(expression_subspace_fraction(X, V, rows=rows))
    assert set(fractions) == {"0", "0.5", "1"}


def test_simulate_tanpopo_evaluate_round_trip(tmp_path):
    ad = pytest.importorskip("anndata")
    workflows = pytest.importorskip("tanpopo.workflows")
    from typer.testing import CliRunner

    from tanpopo_sim.cli import app as sim_app

    X, coords, labels = _tissue(seed=6, side=30)
    adata = ad.AnnData(X=sp.csr_matrix(X))
    adata.var_names = [f"g{i}" for i in range(X.shape[1])]
    adata.obs_names = [f"c{i}" for i in range(X.shape[0])]
    adata.obs["cell_type"] = labels
    adata.obsm["spatial"] = coords
    source = tmp_path / "in.h5ad"
    adata.write_h5ad(source)
    recipe = {
        "components": [
            {
                "name": "fib",
                "kind": "within_type",
                "cell_type_key": "cell_type",
                "target": "Fib",
                "expression_variance_fraction": 0.3,
                "spatial_variance_fraction": 0.9,
                "loadings": {"genes_per_program": 8, "gene_pool": "target_expressed"},
                "field": {"kind": "rff", "length_scale": 50.0},
            },
            {
                "name": "segmentation",
                "kind": "spillover",
                "cell_type_key": "cell_type",
                "source": "Imm",
                "receiver": "Fib",
                "fraction": 0.1,
                "length_scale": 7.0,
            },
        ]
    }
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe))
    sim = tmp_path / "sim.h5ad"
    runner = CliRunner()
    done = runner.invoke(sim_app, ["simulate", str(source), str(sim), "-r", str(recipe_path), "--seed", "2"])
    assert done.exit_code == 0, done.output
    fit = runner.invoke(
        workflows.app,
        ["programs", "-i", str(sim), "-o", str(sim), "--layer", "tanpopo_sim", "--radius", "15",
         "--components", "4", "--label-key", "cell_type", "--labels", "Fib", "--min-counts", "0",
         "--exclude-foreign", "--scale-exponent", "0.5"],
    )
    assert fit.exit_code == 0, fit.output
    args = ["evaluate-subspace", str(sim), "--true-key", "tanpopo_sim_fib_loadings",
            "--estimated-key", "tanpopo_spatial_Fib_gene_loadings"]
    evaluated = runner.invoke(sim_app, args + ["--output-json", str(tmp_path / "e.json")])
    assert evaluated.exit_code == 0, evaluated.output
    report = json.loads((tmp_path / "e.json").read_text())
    assert report["estimated_representation"] == "pattern"
    assert report["n_genes_excluded"] >= 10  # the immune genes carried in by spillover
    assert report["truth_mass_on_excluded_genes"] < 0.05
    assert report["attainable"]["subspace_overlap_all_evaluated_modes"] > 0.8
    runner.invoke(sim_app, args + ["--scale-key", "none", "--output-json", str(tmp_path / "w.json")])
    weights = json.loads((tmp_path / "w.json").read_text())
    assert (
        report["subspace_overlap_all_evaluated_modes"]
        >= weights["subspace_overlap_all_evaluated_modes"] - 1e-9
    )
