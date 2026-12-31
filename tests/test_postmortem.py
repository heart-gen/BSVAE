"""Postmortem stress (degradation, measured covariates) and the adjustment arms of the simulator."""

import json

import numpy as np
import pandas as pd
import pytest

from bsvae.simulation.postmortem import estimate_qsvs, measured_covariates, resolve_params
from bsvae.simulation.scenario import (
    ISOFORM_GENERATOR_DEFAULTS,
    apply_adjustment,
    generate_scenario,
    simulate_params,
)

GENE = dict(family="nb_latent_modules", n_features=600, n_samples=60, n_modules=6, null_fraction=0.1)
ISO = dict(ISOFORM_GENERATOR_DEFAULTS, n_genes=250, n_samples=60, n_modules=6)


def _same(a, b) -> bool:
    return (np.array_equal(a.expr_features_x_samples.values, b.expr_features_x_samples.values)
            and a.covariates.equals(b.covariates) and a.gene_metadata.equals(b.gene_metadata))


@pytest.mark.parametrize("base", [GENE, ISO])
def test_postmortem_none_changes_nothing(base):
    assert _same(simulate_params(dict(base), 5), simulate_params(dict(base, postmortem="none", adjust="none"), 5))


@pytest.mark.parametrize("base", [GENE, ISO])
def test_postmortem_adds_degradation_and_covariates(base):
    r = simulate_params(dict(base, postmortem="severe", confounding="moderate"), 5)
    cov = r.covariates
    assert {"rin", "age", "sex", "pmi"} <= set(cov.columns)
    assert cov["rin"].between(3, 10).all() and set(cov["sex"]) <= {"F", "M"}
    lat = r.extra_truth["postmortem_latents.tsv.gz"]
    assert list(lat.columns[:2]) == ["sample_id", "degradation_1"] and len(lat) == base["n_samples"]
    d = lat["degradation_1"].to_numpy()
    assert np.corrcoef(cov["rin"], d)[0, 1] < -0.3                 # RIN is a noisy, inverse proxy
    assert np.corrcoef(cov["condition"], d)[0, 1] > 0.1            # degradation is linked to diagnosis
    sens = r.gene_metadata["degradation_sensitivity"].to_numpy()
    assert 0.5 < (sens > 0).mean() < 0.95                          # severe preset: 70 % of genes
    assert r.metadata["postmortem"] == "severe" and r.metadata["pm_degradation_sd"] == 0.7
    # the degradation axis explains variance in the affected features only
    X = r.expr_features_x_samples.to_numpy(float)
    X = X - X.mean(1, keepdims=True)
    dz = (d - d.mean()) / d.std()
    var = X.var(1)
    r2 = (X @ dz / len(dz)) ** 2 / var.clip(1e-12)
    keep = var > 0                                                 # constant (all-zero) features carry no signal
    assert np.median(r2[keep & (sens > 0)]) > 3 * max(np.median(r2[keep & (sens == 0)]), 1e-4)


def test_isoform_share_sets_within_gene_agreement():
    def sibling_corr(share):
        r = simulate_params(dict(ISO, n_genes=400, postmortem="moderate", pm_isoform_share=share), 2)
        lat = r.extra_truth["postmortem_latents.tsv.gz"]
        gm = r.gene_metadata
        # each transcript's degradation response is its loading on the first axis; compare dominant vs second isoform
        X = r.expr_features_x_samples.to_numpy(float)
        d = lat["degradation_1"].to_numpy()
        slope = (X - X.mean(1, keepdims=True)) @ ((d - d.mean()) / d.std()) / len(d)
        first = gm.groupby("gene_id").head(2).groupby("gene_id").filter(lambda g: len(g) == 2)
        aff = first.groupby("gene_id")["degradation_sensitivity"].transform("min") > 0
        first = first[aff]
        a = slope[first.index[::2]]; b = slope[first.index[1::2]]
        return np.corrcoef(a, b)[0, 1]
    assert sibling_corr(1.0) > sibling_corr(0.0) + 0.2


def test_complete_isoform_share_gives_siblings_identical_loadings():
    """pm_isoform_share 1: every isoform of a gene has the same degradation loadings (direction and
    sensitivity), so degradation moves siblings together and leaves isoform ratios unchanged."""
    from bsvae.simulation.postmortem import postmortem_effects
    rng = np.random.default_rng(0)
    gene_of_tx = np.repeat(np.arange(150), 3)                      # 150 genes x 3 isoforms
    n = 80
    kw = dict(condition=rng.integers(0, 2, n), batch=np.zeros(n, dtype=int), seed=11, gene_of_feature=gene_of_tx)
    cfg = dict(postmortem="moderate", pm_age_frac=0.0, pm_sex_frac=0.0)   # degradation only
    full = postmortem_effects(n, gene_of_tx.size, cfg=dict(cfg, pm_isoform_share=1.0), **kw)
    sens = full["sensitivity"].reshape(150, 3)
    assert (sens[:, 0] > 0).any() and np.allclose(sens, sens[:, :1])
    eta = full["eta"].reshape(n, 150, 3)
    assert np.allclose(eta, eta[:, :, :1])                         # identical response within each gene
    part = postmortem_effects(n, gene_of_tx.size, cfg=dict(cfg, pm_isoform_share=0.5), **kw)
    s = part["sensitivity"].reshape(150, 3)
    assert not np.allclose(s[s[:, 0] > 0], s[s[:, 0] > 0][:, :1])  # below 1 siblings differ
    # the share does not change the law of a transcript's sensitivity (log-normal, sdlog 0.5)
    for r in (full, part):
        ls = np.log(r["sensitivity"][r["sensitivity"] > 0])
        assert 0.3 < ls.std() < 0.8


def test_gene_level_and_zero_share_loadings_ignore_the_gene_scale():
    """Without siblings (gene level), or at share 0, the sensitivity is the per-feature draw alone."""
    from bsvae.simulation.postmortem import postmortem_effects
    rng = np.random.default_rng(1)
    n, m = 40, 200
    kw = dict(condition=rng.integers(0, 2, n), batch=np.zeros(n, dtype=int), seed=5)
    cfg = dict(postmortem="moderate", pm_isoform_share=0.0)
    flat = postmortem_effects(n, m, cfg=cfg, **kw)                                   # gene level
    ident = postmortem_effects(n, m, cfg=cfg, gene_of_feature=np.arange(m), **kw)   # one transcript per gene
    assert np.array_equal(flat["eta"], ident["eta"])


def test_second_cohort_keeps_loadings_and_redraws_samples():
    a = simulate_params(dict(ISO, postmortem="moderate"), 4)
    b = simulate_params(dict(ISO, postmortem="moderate", sample_seed=77), 4)
    assert np.array_equal(a.gene_metadata["degradation_sensitivity"], b.gene_metadata["degradation_sensitivity"])
    assert not np.array_equal(a.covariates["rin"], b.covariates["rin"])


def test_presets_and_overrides():
    assert resolve_params({"postmortem": "none"}) is None
    p = resolve_params({"postmortem": "moderate", "pm_degradation_sd": 1.1})
    assert p["pm_degradation_sd"] == 1.1 and p["pm_affected_frac"] == 0.5
    with pytest.raises(ValueError):
        simulate_params(dict(GENE, postmortem="extreme"), 1)
    with pytest.raises(ValueError):
        apply_adjustment(simulate_params(dict(GENE), 1), dict(GENE, adjust="everything"), 1)


@pytest.mark.parametrize("base", [GENE, ISO])
def test_adjustment_arms_share_counts_and_remove_measured(base):
    p = dict(base, postmortem="severe", confounding="moderate")
    out = {}
    for adj in ("none", "measured", "measured_qsv"):
        r = simulate_params(dict(p, adjust=adj), 9)
        raw = apply_adjustment(r, dict(p, adjust=adj), 9)
        assert (raw is None) == (adj == "none")
        out[adj] = r
    counts = [o.counts_features_x_samples.values for o in out.values()]
    assert all(np.array_equal(counts[0], c) for c in counts[1:])
    rin = out["none"].covariates["rin"].to_numpy()
    rz = (rin - rin.mean()) / rin.std()

    def mean_abs_corr(r):
        X = r.expr_features_x_samples.to_numpy(float)
        X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True).clip(1e-9)
        return np.abs(X @ rz / len(rz)).mean()
    assert mean_abs_corr(out["measured"]) < 0.02 < mean_abs_corr(out["none"])
    assert out["measured"].metadata["adjust_covariates"] == ["log_libsize", "batch", "rin", "age", "sex"]
    assert out["measured_qsv"].metadata["n_qsv"] >= 1
    # feature means are kept, so the matrix stays on the log scale
    assert np.allclose(out["measured"].expr_features_x_samples.mean(1), out["none"].expr_features_x_samples.mean(1))


def test_measured_qsv_needs_degradation():
    r = simulate_params(dict(GENE, confounding="moderate"), 1)
    with pytest.raises(ValueError, match="degradation model"):
        apply_adjustment(r, dict(GENE, confounding="moderate", adjust="measured_qsv"), 1)
    # measured alone works without postmortem: library size and batch
    r = simulate_params(dict(GENE, confounding="moderate"), 1)
    apply_adjustment(r, dict(GENE, confounding="moderate", adjust="measured"), 1)
    assert r.metadata["adjust_covariates"] == ["log_libsize", "batch"]


def test_measured_covariates_types():
    cov = pd.DataFrame({"condition": [0, 1, 0], "batch": [0, 1, 2], "libsize": [1.0, 2.0, 3.0],
                        "rin": [7.0, 8.0, 6.5], "age": [30.0, 50.0, 70.0], "sex": ["F", "M", "F"]},
                       index=["a", "b", "c"])
    m = measured_covariates(cov, None)
    assert list(m.columns) == ["log_libsize", "batch", "rin", "age", "sex"]
    assert m["batch"].tolist() == ["b0", "b1", "b2"]          # categorical, so it is one-hot encoded


def test_estimate_qsvs_recovers_a_strong_axis():
    rng = np.random.default_rng(0)
    d = rng.normal(size=80)
    sens = np.r_[np.full(100, 2.0), np.zeros(300)]
    X = rng.normal(size=(400, 80)) + sens[:, None] * d[None, :]
    q = estimate_qsvs(pd.DataFrame(X, columns=[f"s{i}" for i in range(80)]), sens, seed=1)
    assert q.shape[1] >= 1 and abs(np.corrcoef(q["qSV1"], d)[0, 1]) > 0.9


def test_generate_scenario_writes_raw_and_truth(tmp_path):
    cfg = {"base_seed": 3, "reps": 1, "generator": dict(ISO, postmortem="moderate", confounding="moderate"),
           "grid": {"adjust": ["none", "measured_qsv"]}, "outputs": {"emit_gnvae_folds": False}}
    from bsvae.simulation.scenario import expand_scenarios
    sids = [s for s, _ in expand_scenarios(cfg)]
    dirs = [generate_scenario(cfg, s, rep=0, outdir=tmp_path) for s in sids]
    plain, adjusted = (d for d in dirs)
    assert not (plain / "expr" / "features_x_samples_raw.tsv.gz").exists()
    assert (adjusted / "expr" / "features_x_samples_raw.tsv.gz").exists()
    assert (adjusted / "truth" / "postmortem_latents.tsv.gz").exists()
    raw = pd.read_csv(adjusted / "expr" / "features_x_samples_raw.tsv.gz", sep="\t", index_col=0)
    first = pd.read_csv(plain / "expr" / "features_x_samples.tsv.gz", sep="\t", index_col=0)
    assert np.allclose(raw.values, first.values)                   # the arms share the unadjusted data
    meta = json.loads((adjusted / "metadata.json").read_text())
    assert meta["summary"]["adjust"] == "measured_qsv" and meta["summary"]["n_qsv"] >= 1
    cov = pd.read_csv(adjusted / "covariates.tsv.gz", sep="\t", index_col=0)
    assert {"rin", "age", "sex", "pmi"} <= set(cov.columns)


def test_artefact_metrics_flags_a_nuisance_module():
    from bsvae.simulation.metrics import artefact_metrics

    rng = np.random.default_rng(3)
    n = 60
    z = rng.normal(size=(n, 2)); d = rng.normal(size=n)
    rows, truth = [], []
    for k in range(2):                                   # two planted modules of 30 features
        for _ in range(30):
            rows.append(2 * z[:, k] + rng.normal(size=n)); truth.append(k)
    for _ in range(30):                                  # 30 null features driven by degradation
        rows.append(2 * d + rng.normal(size=n)); truth.append(-1)
    fids = [f"f{i}" for i in range(90)]
    expr = pd.DataFrame(np.array(rows), index=fids, columns=[f"s{j}" for j in range(n)])
    truth = np.array(truth)
    pred = np.r_[np.zeros(30), np.ones(30), np.full(30, 2)].astype(int)
    nuis = pd.DataFrame({"degradation_1": d, "batch": np.where(np.arange(n) % 2, "b0", "b1")})
    m = artefact_metrics(expr, truth, pred, fids, nuis)
    assert m["n_artefact_modules"] == 1 and m["n_nuisance_modules"] == 1
    assert abs(m["frac_artefact_features"] - 1 / 3) < 1e-9 and m["max_nuisance_assoc"] > 0.8
    # the same module is not an artefact when it is a planted module
    m2 = artefact_metrics(expr, np.r_[truth[:60], np.full(30, 2)], pred, fids, nuis)
    assert m2["n_artefact_modules"] == 0 and m2["n_nuisance_modules"] == 1


def test_harness_scores_artefacts_on_postmortem_scenarios(tmp_path):
    from bsvae.benchmark.harness import run_grid

    cfg = {"base_seed": 3, "reps": 1,
           "generator": dict(ISO, n_genes=120, n_samples=30, n_modules=3, postmortem="severe", confounding="moderate"),
           "grid": {"adjust": ["none"]}, "outputs": {"emit_gnvae_folds": False}}
    bs = {"epochs": 4, "warmup_epochs": 1, "transition_epochs": 1, "hidden_dims": [16], "no_cuda": True}
    df = run_grid(cfg, tmp_path, methods=("bsvae_c6",), seeds=[0], bsvae_cfg=bs)
    assert (df["status"] == "ok").all()
    for c in ("n_artefact_modules", "frac_artefact_features", "max_nuisance_assoc", "p_postmortem", "p_adjust"):
        assert c in df.columns, c
