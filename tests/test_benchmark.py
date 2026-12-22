"""Tests for the BSVAE-vs-WGCNA benchmark harness and grey-aware metrics."""

import json

import numpy as np
import pandas as pd
import pytest

from bsvae.benchmark.harness import evaluate_run, run_grid, summarize
from bsvae.benchmark.runners import MethodResult, run_bsvae, run_wgcna, wgcna_available
from bsvae.simulation.generate import simulate_omics_data
from bsvae.simulation.metrics import (
    ari_nmi_all,
    ari_nmi_assigned,
    best_match_metrics,
    evaluate_labels,
    gene_level_metrics,
    grey_metrics,
    normalize_labels,
)
from bsvae.simulation.scenario import ISOFORM_GENERATOR_DEFAULTS


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_normalize_labels_handles_strings_and_grey():
    assert normalize_labels(["grey", "M1", "M0", "M1"]).tolist() == [-1, 1, 0, 1]
    assert normalize_labels(np.array([2, -1, 0])).tolist() == [2, -1, 0]
    assert normalize_labels(np.array([1.0, np.nan])).tolist() == [1, -1]


def test_assigned_ari_ignores_grey_but_all_ari_does_not():
    t = np.repeat([0, 1, 2], 10)
    p = t.copy()
    p[::5] = -1                      # 20% grey, otherwise perfect
    assert ari_nmi_assigned(t, p)["ari_assigned"] == pytest.approx(1.0)
    assert ari_nmi_assigned(t, p)["n_dropped"] == 6
    assert ari_nmi_all(t, p)["ari_all"] < 1.0


def test_grey_precision_recall():
    t = np.array([-1, -1, 0, 0, 1, 1])
    p = np.array([-1, 0, -1, 0, 1, 1])
    g = grey_metrics(t, p)
    assert g["grey_precision"] == 0.5 and g["grey_recall"] == 0.5
    assert g["frac_true_grey"] == pytest.approx(1 / 3)


def test_best_match_metrics_perfect_and_split():
    t = np.repeat([0, 1], 20)
    assert best_match_metrics(t, t)["mean_best_match_jaccard"] == 1.0
    p = t.copy(); p[:10] = 2            # module 0 split in half
    m = best_match_metrics(t, p)
    assert m["mean_best_match_jaccard"] == pytest.approx(0.75)
    assert m["module_recovery_50"] == 1.0


def test_gene_level_metrics_split_detection():
    tx_ids = ["g1a", "g1b", "g2a", "g2b", "g3a", "g3b", "g3c"]
    tx2gene = {"g1a": "g1", "g1b": "g1", "g2a": "g2", "g2b": "g2", "g3a": "g3", "g3b": "g3", "g3c": "g3"}
    truth_gene = {"g1": 0, "g2": 1, "g3": 1}
    truth_tx = {"g1a": 0, "g1b": 0, "g2a": 1, "g2b": 1, "g3a": 1, "g3b": 1, "g3c": 0}   # g3c switched
    pred = [0, 0, 1, 1, 1, 1, 0]
    m = gene_level_metrics(pred, tx_ids, tx2gene, truth_gene, truth_tx)
    assert m["gene_ari"] == pytest.approx(1.0)
    assert m["n_switched_genes"] == 1 and m["split_detection_rate"] == 1.0
    assert m["isoform_gene_agreement"] == pytest.approx(2 / 3)
    pred_missed = [0, 0, 1, 1, 1, 1, 1]
    assert gene_level_metrics(pred_missed, tx_ids, tx2gene, truth_gene, truth_tx)["split_detection_rate"] == 0.0
    # g1 and g2 have no switched transcript: both kept together → no false split
    assert m["n_unswitched_multi_genes"] == 2 and m["false_split_rate"] == 0.0
    pred_false = [0, 1, 1, 1, 1, 1, 0]     # g1's isoforms spread over two modules
    assert gene_level_metrics(pred_false, tx_ids, tx2gene, truth_gene, truth_tx)["false_split_rate"] == pytest.approx(0.5)
    pred_grey = [0, -1, 1, 1, 1, 1, 0]     # a grey isoform does not count as a split
    assert gene_level_metrics(pred_grey, tx_ids, tx2gene, truth_gene, truth_tx)["false_split_rate"] == 0.0


def test_evaluate_labels_keys():
    t = np.repeat([0, 1], 5); p = t.copy()
    m = evaluate_labels(t, p)
    for k in ("ari_all", "ari_assigned", "grey_recall", "mean_best_match_jaccard", "K_ratio"):
        assert k in m


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def _block_expr():
    X, gt, _ = simulate_omics_data(n_features=240, n_samples=60, n_modules=4,
                                   within_module_correlation=0.9, seed=0)
    expr = pd.DataFrame(X, index=[f"f{i}" for i in range(240)], columns=[f"s{j}" for j in range(60)])
    return expr, gt


def test_run_wgcna_skips_without_rscript(tmp_path, monkeypatch):
    import bsvae.benchmark.runners as r
    monkeypatch.setattr(r, "wgcna_available", lambda: False)
    expr, _ = _block_expr()
    res = run_wgcna(expr, workdir=tmp_path)
    assert res.status == "skipped" and res.labels is None


@pytest.mark.skipif(not wgcna_available(), reason="Rscript/WGCNA not installed")
@pytest.mark.slow
def test_run_wgcna_recovers_blocks(tmp_path):
    expr, gt = _block_expr()
    res = run_wgcna(expr, workdir=tmp_path, network_type="signed")
    assert res.status == "ok", res.message
    assert set(res.labels.index) == set(expr.index)
    assert res.labels.max() >= 1
    m = evaluate_labels(gt, res.labels.reindex(expr.index).values)
    assert m["ari_assigned"] > 0.8
    assert (tmp_path / "eigengenes.csv").exists() and "soft_power" in res.params


@pytest.mark.skipif(not wgcna_available(), reason="Rscript/WGCNA not installed")
@pytest.mark.slow
def test_run_wgcna_fixed_k_forces_resolution(tmp_path):
    expr, _ = _block_expr()
    res = run_wgcna(expr, workdir=tmp_path, network_type="signed", fixed_k=9)
    assert res.status == "ok", res.message
    assert res.labels.nunique() == 9 and res.labels.min() >= 0
    assert res.params["fixed_k"] == 9 and res.params["n_modules"] == 9
    assert (tmp_path / "eigengenes.csv").exists()


def test_run_bsvae_recovers_blocks(tmp_path):
    expr, gt = _block_expr()
    res = run_bsvae(
        expr, n_modules=4, seed=0, workdir=tmp_path,
        train_cfg={"epochs": 25, "warmup_epochs": 8, "transition_epochs": 4, "hidden_dims": [32, 16],
                   "no_cuda": True, "batch_size": 32},
    )
    assert res.status == "ok", res.message
    assert set(res.labels.index) == set(expr.index)
    m = evaluate_labels(gt, res.labels.reindex(expr.index).values)
    assert m["ari_assigned"] > 0.8
    assert res.gamma.shape[0] == 240 and (tmp_path / "modules.csv").exists()


def test_run_bsvae_rejects_unknown_option(tmp_path):
    expr, _ = _block_expr()
    res = run_bsvae(expr, n_modules=4, seed=0, workdir=tmp_path, train_cfg={"not_an_option": 1})
    assert res.status == "failed" and "not_an_option" in res.message


def test_evaluate_run_requires_feature_overlap():
    truth = {"labels": pd.Series([0, 0, 1, 1], index=["a", "b", "c", "d"])}
    res = MethodResult("x", "ok", labels=pd.Series([0, 0, 1, 1], index=["a", "b", "c", "d"]))
    assert evaluate_run(truth, res)["ari_all"] == 1.0
    bad = MethodResult("x", "ok", labels=pd.Series([0, 1], index=["a", "zz"]))
    with pytest.raises(ValueError, match="truth features"):
        evaluate_run(truth, bad)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def test_run_grid_isoform_resume_and_summary(tmp_path):
    cfg = {
        "base_seed": 1, "reps": 1,
        "generator": dict(ISOFORM_GENERATOR_DEFAULTS, n_genes=120, n_samples=30, n_modules=3),
        "grid": {"alpha": [1.0, 0.5]},
        "outputs": {"emit_gnvae_folds": False},
    }
    bs = {"epochs": 6, "warmup_epochs": 2, "transition_epochs": 1, "hidden_dims": [16], "no_cuda": True}
    df = run_grid(cfg, tmp_path, methods=("bsvae",), seeds=[0, 1], bsvae_cfg=bs)
    assert len(df) == 4 and set(df["method"]) == {"bsvae"}
    for col in ("scenario_id", "rep", "seed", "status", "ari_all", "gene_ari", "split_detection_rate", "p_alpha"):
        assert col in df.columns
    assert (df["status"] == "ok").all()
    assert (tmp_path / "summary.tsv").exists()
    s = summarize(df)
    assert len(s) == 2 and (s["n_runs"] == 2).all()
    # Per-run artefacts
    run_dir = tmp_path / "scenarios" / df["scenario_id"].iloc[0] / "rep_000" / "methods" / "bsvae" / "seed_0"
    assert (run_dir / "metrics.json").exists() and (run_dir / "modules.csv").exists()
    # Resume adds no rows; adding a seed adds exactly two.
    df2 = run_grid(cfg, tmp_path, methods=("bsvae",), seeds=[0, 1], bsvae_cfg=bs)
    assert len(df2) == 4
    df3 = run_grid(cfg, tmp_path, methods=("bsvae",), seeds=[0, 1, 2], bsvae_cfg=bs)
    assert len(df3) == 6


@pytest.mark.skipif(not wgcna_available(), reason="Rscript/WGCNA not installed")
def test_wgcna_script_parses():
    import subprocess
    from bsvae.benchmark.runners import WGCNA_SCRIPT
    proc = subprocess.run(["Rscript", "--vanilla", "-e", f'invisible(parse(file="{WGCNA_SCRIPT}"))'],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr


def test_over_cluster_k():
    from bsvae.benchmark.runners import over_cluster_k
    assert over_cluster_k(10) == 30
    assert over_cluster_k(4) == 20          # floor
    assert over_cluster_k(10, factor=1.0, minimum=1) == 10
    assert over_cluster_k(4, n_features=240) == 9     # capped at 25 features per component
    assert over_cluster_k(4, n_features=50) == 4      # never below n_modules


def test_run_bsvae_over_clusters_then_merges(tmp_path):
    expr, gt = _block_expr()
    res = run_bsvae(
        expr, n_modules=4, seed=0, workdir=tmp_path,
        train_cfg={"epochs": 25, "warmup_epochs": 8, "transition_epochs": 4, "hidden_dims": [32, 16],
                   "no_cuda": True, "batch_size": 32},
        over_cluster_factor=3.0,
    )
    assert res.status == "ok", res.message
    assert res.params["n_components_trained"] == 9 and res.params["n_modules_expected"] == 4
    m = evaluate_labels(gt, res.labels.reindex(expr.index).values)
    assert m["ari_assigned"] > 0.8
    assert m["n_modules_pred"] <= 6


def test_switched_isoform_metrics_toy():
    from bsvae.simulation.metrics import switched_isoform_metrics
    st = pd.DataFrame({
        "transcript_id": ["a", "b", "c", "d", "e"],
        "is_switched": [1, 1, 0, 0, 1],
        "tx_module": [2, 3, 0, 0, 2],
    })
    pred = {"a": 0, "b": 1, "c": -1, "d": 0, "e": 0}     # d is a false call; b wrongly separated? no: b→1, a,e→0
    m = switched_isoform_metrics(pred, list(pred), st)
    assert m["n_switched_true"] == 3 and m["n_called"] == 4
    assert m["switched_recall"] == 1.0 and m["switched_precision"] == 0.75
    assert m["switched_ari"] == pytest.approx(1.0)


def test_run_grid_isoform_and_consensus_methods(tmp_path):
    cfg = {
        "base_seed": 1, "reps": 1,
        "generator": dict(ISOFORM_GENERATOR_DEFAULTS, n_genes=150, n_samples=30, n_modules=3, switch_rate=0.3),
        "grid": {"alpha": [1.0]},
        "outputs": {"emit_gnvae_folds": False},
    }
    bs = {"epochs": 6, "warmup_epochs": 2, "transition_epochs": 1, "hidden_dims": [16], "no_cuda": True}
    df = run_grid(cfg, tmp_path, methods=("bsvae_isoform", "bsvae_consensus"), seeds=[0], bsvae_cfg=bs, consensus_runs=2)
    assert set(df["method"]) == {"bsvae_isoform", "bsvae_consensus"}
    assert (df["status"] == "ok").all()
    res = df[df["method"] == "bsvae_isoform"].iloc[0]
    assert np.isfinite(res["switched_recall"]) and "switched_precision" in df.columns
    cons = df[df["method"] == "bsvae_consensus"].iloc[0]
    assert cons["m_n_runs"] == 2 and np.isfinite(cons["ari_all"])


def test_run_grid_regressed_method(tmp_path):
    from bsvae.simulation.scenario import DEFAULT_CONFIG
    cfg = {
        "base_seed": 1, "reps": 1,
        "generator": dict(DEFAULT_CONFIG["generator"], n_features=200, n_samples=40, n_modules=3,
                          confounding="strong", overlap_rate=0.0),
        "grid": {}, "outputs": {"emit_gnvae_folds": False},
    }
    bs = {"epochs": 6, "warmup_epochs": 2, "transition_epochs": 1, "hidden_dims": [16], "no_cuda": True}
    df = run_grid(cfg, tmp_path, methods=("bsvae_regressed",), seeds=[0], bsvae_cfg=bs)
    assert df["method"].tolist() == ["bsvae_regressed"] and (df["status"] == "ok").all()


def test_k_mode_other_than_oracle_is_rejected(tmp_path):
    from bsvae.cli.benchmark import build_parser

    with pytest.raises(ValueError, match="oracle"):
        run_grid({"scenarios": []}, tmp_path, k_mode="sweep")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "--config", "c.yaml", "--outdir", str(tmp_path), "--k-mode", "sweep"])


def test_select_k_reads_both_selections(tmp_path):
    from bsvae.benchmark.kselect import select_k

    csv = tmp_path / "sweep_results.csv"
    csv.write_text(
        "k,val_elbo_mean,val_elbo_std,val_loss_mean,stability_ari_mean,stability_ari_std,reps,out_dir\n"
        "4,0.90,0,0.7,0.40,0.1,3,x\n8,0.88,0,0.7,0.70,0.1,3,x\n12,0.89,0,0.7,0.70,0.1,3,x\n16,0.91,0,0.7,0.50,0.1,3,x\n"
    )
    k, info = select_k(csv, "elbo")
    assert k == 8 and info["k_elbo"] == 8 and info["k_grid"] == [4, 8, 12, 16]
    k2, info2 = select_k(csv, "stability")
    assert k2 == 8 and info2["k_stability"] == 8          # tie at 0.70 broken by the lower ELBO
    assert info2["stability_ari_at_k"] == pytest.approx(0.70)
    csv.write_text("k,val_elbo_mean,val_elbo_std,val_loss_mean,stability_ari_mean,stability_ari_std,reps,out_dir\n"
                   "4,0.90,0,0.7,,,1,x\n8,0.88,0,0.7,,,1,x\n")
    assert select_k(csv, "elbo")[0] == 8
    with pytest.raises(ValueError, match="stability"):
        select_k(csv, "stability")
    with pytest.raises(ValueError, match="oracle"):
        select_k(csv, "oracle")


def test_select_k_bootstrap_applies_the_stability_rule(tmp_path):
    from bsvae.benchmark.kselect import select_k, sweep_name, sweep_results_path

    csv = tmp_path / "sweep_results.csv"
    csv.write_text(
        "k,val_elbo_mean,val_elbo_std,val_loss_mean,stability_ari_mean,stability_ari_std,reps,out_dir\n"
        "4,0.90,0,0.7,0.60,0.1,3,x\n8,0.88,0,0.7,0.40,0.1,3,x\n"
    )
    assert select_k(csv, "bootstrap")[0] == 4 and select_k(csv, "elbo")[0] == 8
    assert sweep_name() == "sweep" and sweep_name("bootstrap") == "sweep_bootstrap"
    assert sweep_results_path("r").parts[-3] == "sweep"
    assert sweep_results_path("r", "bootstrap").parts[-3] == "sweep_bootstrap"


def test_over_cluster_suffix():
    from bsvae.benchmark.harness import _coherent, is_known_method, split_over_cluster

    assert split_over_cluster("bsvae_stability_k_oc2") == ("bsvae_stability_k", 2.0)
    assert split_over_cluster("bsvae_oc4") == ("bsvae", 4.0)
    assert split_over_cluster("bsvae_bootstrap_k_oc2p5") == ("bsvae_bootstrap_k", 2.5)
    assert split_over_cluster("bsvae_stability_k") == ("bsvae_stability_k", None)
    for bad in ("wgcna_oc2", "bsvae_hier_oc2", "bsvae_isoform_oc2", "bsvae_oc0", "bsvae_ocx", "nosuch_oc2"):
        assert split_over_cluster(bad)[1] is None and not is_known_method(bad), bad
    assert is_known_method("bsvae_bootstrap_k") and is_known_method("bsvae_stability_k_oc4")
    assert _coherent("bsvae_stability_k_oc2") and _coherent("bsvae_bootstrap_k") and not _coherent("bsvae_raw_oc2")


def test_fixed_component_suffix():
    from bsvae.benchmark.harness import _coherent, fixed_component_count, is_known_method, split_fixed_components

    assert split_fixed_components("bsvae_c24") == ("bsvae", "c", 24)
    assert split_fixed_components("bsvae_fpc100") == ("bsvae", "fpc", 100)
    assert split_fixed_components("bsvae_raw_c16") == ("bsvae_raw", "c", 16)
    for bad in ("wgcna_c24", "bsvae_stability_k_c24", "bsvae_c0", "bsvae_cx", "bsvae_oc2", "wgcna_k12"):
        assert split_fixed_components(bad)[1] is None, bad
    for bad in ("wgcna_c24", "bsvae_stability_k_c24", "bsvae_c0"):
        assert not is_known_method(bad), bad
    assert is_known_method("bsvae_c24") and is_known_method("bsvae_fpc50")
    assert _coherent("bsvae_c24") and not _coherent("bsvae_raw_c24")
    assert fixed_component_count("c", 24, 3000) == 24
    assert fixed_component_count("fpc", 100, 3000) == 30 and fixed_component_count("fpc", 200, 3000) == 20


def test_run_grid_fixed_component_rows_ignore_k_mode(tmp_path):
    cfg = {
        "base_seed": 3, "reps": 1,
        "generator": dict(ISOFORM_GENERATOR_DEFAULTS, n_genes=120, n_samples=30, n_modules=3),
        "grid": {"alpha": [1.0]},
        "outputs": {"emit_gnvae_folds": False},
    }
    bs = {"epochs": 4, "warmup_epochs": 1, "transition_epochs": 1, "hidden_dims": [16], "no_cuda": True,
          "_k_grid": [2, 3], "_sweep_epochs": 3, "_stability_reps": 2}
    df = run_grid(cfg, tmp_path, methods=("bsvae_c5", "bsvae_fpc40"), seeds=[0, 1], bsvae_cfg=bs, k_mode="stability")
    assert len(df) == 4 and (df["status"] == "ok").all()
    run_dir = tmp_path / "scenarios" / df["scenario_id"].iloc[0] / "rep_000"
    n_feat = len(pd.read_csv(run_dir / "methods" / "bsvae_c5" / "seed_0" / "modules.csv"))
    r = df.set_index(["method", "seed"])
    assert (r.loc["bsvae_c5", "m_n_components_trained"] == 5).all()
    assert (r.loc["bsvae_fpc40", "m_n_components_trained"] == max(20, round(n_feat / 40))).all()
    assert (r.loc["bsvae_c5", "fixed_components"] == 5).all() and set(df["component_rule"]) == {"c", "fpc"}
    # no K sweep: the fixed rows never select K, whatever the run's k_mode
    assert not (run_dir / "methods" / "_ksweep").exists()
    assert "selected_k" not in df.columns or df["selected_k"].isna().all()


def test_method_names_for_k_modes_and_fixed_resolution():
    from bsvae.benchmark.harness import _coherent, is_known_method
    from bsvae.cli.benchmark import build_parser

    assert is_known_method("bsvae_elbo_k") and is_known_method("bsvae_stability_k")
    assert is_known_method("wgcna_k12") and is_known_method("wgcna_k6") and not is_known_method("wgcna_kx")
    assert _coherent("wgcna_k12") and _coherent("bsvae_elbo_k") and not _coherent("wgcna_raw")
    a = build_parser().parse_args(["run", "--config", "c.yaml", "--outdir", "o", "--k-mode", "stability",
                                   "--k-grid", "4,8", "--stability-reps", "2"])
    assert a.k_mode == "stability" and a.k_grid == "4,8" and a.stability_reps == 2


def test_run_grid_data_driven_k_shares_one_sweep(tmp_path):
    from bsvae.benchmark.kselect import sweep_results_path

    cfg = {
        "base_seed": 3, "reps": 1,
        "generator": dict(ISOFORM_GENERATOR_DEFAULTS, n_genes=120, n_samples=30, n_modules=3),
        "grid": {"alpha": [1.0]},
        "outputs": {"emit_gnvae_folds": False},
    }
    bs = {"epochs": 4, "warmup_epochs": 1, "transition_epochs": 1, "hidden_dims": [16], "no_cuda": True,
          "_k_grid": [2, 3], "_sweep_epochs": 3, "_stability_reps": 2}
    df = run_grid(cfg, tmp_path, methods=("bsvae", "bsvae_elbo_k", "bsvae_stability_k"), seeds=[0], bsvae_cfg=bs)
    assert len(df) == 3 and (df["status"] == "ok").all()
    run_dir = tmp_path / "scenarios" / df["scenario_id"].iloc[0] / "rep_000"
    table = sweep_results_path(run_dir)
    assert table.exists()
    sw = pd.read_csv(table)
    assert sorted(sw["k"]) == [2, 3] and sw["stability_ari_mean"].notna().all()
    dk = df[df["method"] != "bsvae"].set_index("method")
    assert set(dk["k_mode"]) == {"elbo", "stability"}
    assert dk["selected_k"].isin([2, 3]).all() and dk["k_elbo"].isin([2, 3]).all()
    oracle = df[df["method"] == "bsvae"].iloc[0]
    assert "k_mode" not in oracle or pd.isna(oracle["k_mode"])
    for m in ("bsvae_elbo_k", "bsvae_stability_k"):
        assert (run_dir / "methods" / m / "seed_0" / "modules.csv").exists()
        p = json.loads((run_dir / "methods" / m / "seed_0" / "metrics.json").read_text())["params"]
        assert p["n_modules_oracle"] == 3 and p["selected_k"] == p["n_modules_expected"]


def test_run_grid_bootstrap_k_and_over_cluster_suffix(tmp_path):
    from bsvae.benchmark.kselect import sweep_results_path
    from bsvae.benchmark.runners import over_cluster_k

    cfg = {
        "base_seed": 3, "reps": 1,
        "generator": dict(ISOFORM_GENERATOR_DEFAULTS, n_genes=120, n_samples=30, n_modules=3),
        "grid": {"alpha": [1.0]},
        "outputs": {"emit_gnvae_folds": False},
    }
    bs = {"epochs": 4, "warmup_epochs": 1, "transition_epochs": 1, "hidden_dims": [16], "no_cuda": True,
          "_k_grid": [2, 3], "_sweep_epochs": 3, "_stability_reps": 2}
    methods = ("bsvae_stability_k", "bsvae_stability_k_oc2", "bsvae_bootstrap_k", "bsvae_oc1")
    df = run_grid(cfg, tmp_path, methods=methods, seeds=[0], bsvae_cfg=bs)
    assert list(df["method"]) == list(methods) and (df["status"] == "ok").all()
    run_dir = tmp_path / "scenarios" / df["scenario_id"].iloc[0] / "rep_000"
    assert sweep_results_path(run_dir).exists() and sweep_results_path(run_dir, "bootstrap").exists()
    boot = json.loads((sweep_results_path(run_dir, "bootstrap").parent / "sweep_summary.json").read_text())
    assert boot["stability_resample"] == "bootstrap"
    r = df.set_index("method")
    assert r.loc["bsvae_bootstrap_k", "k_mode"] == "bootstrap"
    # the two seed-stability rows share one sweep, so they select the same K
    assert r.loc["bsvae_stability_k", "selected_k"] == r.loc["bsvae_stability_k_oc2", "selected_k"]
    # the cached sweep records its wall time once; every row that reads it reports the same value
    assert r.loc["bsvae_stability_k", "sweep_runtime_s"] > 0
    assert r.loc["bsvae_stability_k", "sweep_runtime_s"] == r.loc["bsvae_stability_k_oc2", "sweep_runtime_s"]
    assert r.loc["bsvae_stability_k_oc2", "over_cluster_factor"] == 2.0 and r.loc["bsvae_oc1", "over_cluster_factor"] == 1.0
    assert pd.isna(r.loc["bsvae_stability_k", "over_cluster_factor"])
    # an _oc<F> row trains exactly F x K components (no 20-component floor); the plain rows keep the floor
    n_feat = len(pd.read_csv(run_dir / "methods" / "bsvae_oc1" / "seed_0" / "modules.csv"))
    k_stab = int(r.loc["bsvae_stability_k_oc2", "selected_k"])
    for m, k, f in (("bsvae_stability_k_oc2", k_stab, 2.0), ("bsvae_oc1", 3, 1.0)):
        p = json.loads((run_dir / "methods" / m / "seed_0" / "metrics.json").read_text())["params"]
        assert p["over_cluster_factor"] == f
        assert p["n_components_trained"] == over_cluster_k(k, f, minimum=0, n_features=n_feat)
    assert json.loads((run_dir / "methods" / "bsvae_oc1" / "seed_0" / "metrics.json").read_text())[
        "params"]["n_components_trained"] == 3
    p = json.loads((run_dir / "methods" / "bsvae_stability_k" / "seed_0" / "metrics.json").read_text())["params"]
    assert p["n_components_trained"] == over_cluster_k(k_stab, 3.0, n_features=n_feat)


def test_bsvae_hier_is_deprecated(tmp_path):
    import warnings

    from bsvae.benchmark.harness import is_known_method, run_grid, warn_deprecated_methods
    from bsvae.simulation.scenario import write_isoform_starter_config

    assert is_known_method("bsvae_hier")            # still runs, to reproduce earlier results
    with pytest.warns(FutureWarning, match="bsvae_hier is deprecated"):
        assert warn_deprecated_methods(["bsvae", "bsvae_hier", "bsvae_hier"]) == ["bsvae_hier"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert warn_deprecated_methods(["bsvae", "bsvae_raw", "wgcna", "wgcna_k12"]) == []
    cfg = tmp_path / "iso.json"
    write_isoform_starter_config(cfg)
    with pytest.warns(FutureWarning, match="gene-coherence step"):
        df = run_grid(cfg, tmp_path / "out", methods=["bsvae_raw", "bsvae_hier"], scenario_ids=["none"])
    assert df.empty


def test_confounding_script_default_methods_exclude_deprecated():
    import importlib.util
    from pathlib import Path

    from bsvae.benchmark.harness import DEPRECATED_METHODS

    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_confounding.py"
    spec = importlib.util.spec_from_file_location("benchmark_confounding", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    methods = mod.parse_args([]).methods.split(",")
    assert not set(methods) & set(DEPRECATED_METHODS)
