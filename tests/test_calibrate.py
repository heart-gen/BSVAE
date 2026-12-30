"""bsvae-calibrate: simulator keys, count I/O, summaries, the fit, reference lookup, draws and the CLI."""

import copy
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from bsvae.calibration.draws import make_draws, parse_vary, write_draws
from bsvae.calibration.fit import CALIBRATED_FIXED, calibrate, direct_estimates, fit_isoforms_per_gene
from bsvae.calibration.io import ISOFORM_FAMILY, prepare, read_counts, read_header, select_samples
from bsvae.calibration.reference import (_source_labels, build_reference, expected_recovery, identity_columns,
                                         load_reference)
from bsvae.calibration.report import build_report, data_warnings, regrade, render_markdown
from bsvae.calibration.summaries import summarize
from bsvae.simulation.scenario import (DEFAULT_CONFIG, ISOFORM_STARTER_CONFIG, _nb_inverse_cdf, expand_scenarios,
                                       generate_grid, load_config, simulate_params)

NEW_DISPERSION_KEYS = ("dispersion_intercept", "dispersion_slope", "dispersion_sd", "dispersion_min",
                       "dispersion_max", "eta_clip")


def _gen(family, **kw):
    base = ISOFORM_STARTER_CONFIG if family == ISOFORM_FAMILY else DEFAULT_CONFIG
    g = copy.deepcopy(base["generator"])
    g.update(family=family, n_samples=40, n_modules=5, truth_edge_top_k=0)
    if family == ISOFORM_FAMILY:
        g["n_genes"] = 120
    else:
        g["n_features"] = 200
    g.update(kw)
    return g


def _sim_isoform(tmp_path, n_genes=300, n_samples=60, **kw):
    """Simulated transcript counts and tx2gene written as files, plus the planted generator."""
    gen = _gen(ISOFORM_FAMILY, n_genes=n_genes, n_samples=n_samples, n_modules=6, **kw)
    res = simulate_params(gen, 99)
    counts_path = tmp_path / "counts.tsv.gz"
    res.counts_features_x_samples.to_csv(counts_path, sep="\t")
    t2g_path = tmp_path / "tx2gene.tsv"
    res.extra_truth["tx2gene.tsv"].to_csv(t2g_path, sep="\t", index=False)
    return res, counts_path, t2g_path, gen


# ---------------------------------------------------------------------------
# Simulator keys: defaults reproduce the data exactly
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["nb_latent_modules", ISOFORM_FAMILY])
def test_new_generator_keys_default_to_identical_counts(family):
    full = _gen(family)
    stripped = {k: v for k, v in full.items() if k not in NEW_DISPERSION_KEYS}
    a = simulate_params(full, 7).counts_features_x_samples
    b = simulate_params(stripped, 7).counts_features_x_samples
    pd.testing.assert_frame_equal(a, b)


def test_nb_sampler_option():
    g = _gen("nb_latent_modules")
    a = simulate_params({**g, "nb_sampler": "inverse_cdf"}, 3).counts_features_x_samples.values
    b = simulate_params({**g, "nb_sampler": "inverse_cdf"}, 3).counts_features_x_samples.values
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="nb_sampler"):
        simulate_params({**g, "nb_sampler": "bogus"}, 3)


def test_inverse_cdf_sampler_moments():
    rng = np.random.default_rng(0)
    shape = (200, 200)                                   # samples x features
    # small means (exact Poisson search) and large means (normal approximation)
    for mu0, th0 in [(3.0, 2.0), (40.0, 5.0), (2000.0, 10.0)]:
        x = _nb_inverse_cdf(np.full(shape, mu0), np.full(shape[1], th0), rng)
        assert np.all(x >= 0) and np.all(x == np.round(x))
        assert x.mean() == pytest.approx(mu0, rel=0.03)
        assert x.var() == pytest.approx(mu0 + mu0 ** 2 / th0, rel=0.08)


def test_inverse_cdf_sampler_is_smooth_in_parameters():
    """Common random numbers: a tiny parameter change moves the draws by a tiny amount."""
    g = _gen("nb_latent_modules", nb_sampler="inverse_cdf", eta_clip=20.0)
    a = simulate_params(g, 5).counts_features_x_samples.values
    b = simulate_params({**g, "baseline_log_mean": g["baseline_log_mean"] + 1e-4}, 5).counts_features_x_samples.values
    # each count moves by at most one or in proportion to the shift (exp(1e-4) - 1 ~ 1e-4)
    assert np.all(np.abs(a - b) <= 1 + 2e-4 * a)
    assert np.mean(a != b) < 0.05


# ---------------------------------------------------------------------------
# Count input
# ---------------------------------------------------------------------------

def _toy_counts(n=80, s=6, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.poisson(50, size=(n, s)).astype(float),
                        index=[f"F{i}" for i in range(n)], columns=[f"S{j}" for j in range(s)])


@pytest.mark.parametrize("fmt", ["csv", "tsv", "tsv.gz", "gct", "gct.gz"])
def test_read_counts_formats_and_sample_subset(tmp_path, fmt):
    df = _toy_counts()
    path = tmp_path / f"counts.{fmt}"
    if fmt.startswith("gct"):
        body = df.copy()
        body.insert(0, "Description", "desc")
        text = f"#1.2\n{df.shape[0]}\t{df.shape[1]}\n" + body.to_csv(sep="\t", index_label="Name")
        if fmt.endswith(".gz"):
            with gzip.open(path, "wt") as fh:
                fh.write(text)
        else:
            path.write_text(text)
    else:
        df.to_csv(path, sep="," if fmt == "csv" else "\t", index_label="feature_id")
    assert read_header(path) == list(df.columns)
    pd.testing.assert_frame_equal(read_counts(path), df, check_names=False)
    sub = read_counts(path, ["S4", "S1", "S2"])
    assert list(sub.columns) == ["S4", "S1", "S2"]
    np.testing.assert_array_equal(sub.values, df[["S4", "S1", "S2"]].values)


def test_read_counts_rejects_normalised_input(tmp_path):
    df = np.log2(_toy_counts() + 1)
    path = tmp_path / "log.tsv"
    df.to_csv(path, sep="\t")
    with pytest.raises(ValueError, match="raw counts"):
        read_counts(path)


def test_select_samples():
    cols = [f"S{i}" for i in range(20)]
    assert select_samples(cols, keep={"S1", "S2", "S3", "S9"}, drop={"S9"}) == ["S1", "S2", "S3"]
    a = select_samples(cols, max_samples=5, seed=1)
    assert len(a) == 5 and a == select_samples(cols, max_samples=5, seed=1)
    with pytest.raises(ValueError):
        select_samples(cols, keep={"S1"})


def test_prepare_maps_filters_and_caps():
    rng = np.random.default_rng(1)
    tx = [f"T{i}.{1 + i % 2}" for i in range(400)]
    genes = [f"G{i // 2}" for i in range(400)]          # 200 genes, two transcripts each
    counts = pd.DataFrame(rng.poisson(40, size=(401, 10)).astype(float), index=tx + ["UNMAPPED"],
                          columns=[f"S{j}" for j in range(10)])
    counts.iloc[0] = 0.0                                 # filtered out
    t2g = pd.Series(genes, index=[t.split(".")[0] for t in tx])

    iso = prepare(counts, t2g, min_cpm=1.0, max_genes=None)
    assert iso.family == ISOFORM_FAMILY
    assert iso.info["n_unmapped_features"] == 1
    assert iso.n_features == 399 and iso.n_genes == 200
    assert np.all(np.diff(iso.gene_of_feature) >= 0)     # isoforms of a gene contiguous
    assert iso.isoforms_per_gene().sum() == 399

    gene = prepare(counts, t2g, family="nb_latent_modules", min_cpm=1.0, max_genes=None)
    assert gene.n_features == 200 and gene.gene_of_feature is None
    np.testing.assert_allclose(gene.counts.loc["G1"].values, counts.iloc[2:4].sum().values)

    capped = prepare(counts, t2g, min_cpm=1.0, max_genes=60, seed=3)
    assert capped.n_genes == 60
    assert set(np.bincount(capped.gene_of_feature)) <= {1, 2}   # whole genes kept


# ---------------------------------------------------------------------------
# Summaries and direct estimates
# ---------------------------------------------------------------------------

def test_baseline_is_on_count_scale():
    """The legacy calibration read log CPM; the same counts at 30x depth must shift by log 30."""
    g = _gen("nb_latent_modules", n_features=400, n_samples=80, baseline_log_mean=2.0 + np.log(30.0),
             eta_clip=20.0)
    deep = simulate_params(g, 11).counts_features_x_samples.values
    shallow = np.random.default_rng(0).binomial(deep.astype(np.int64), 1.0 / 30.0).astype(float)
    keep = shallow.sum(axis=1) > 0
    s_deep, s_shallow = summarize(deep[keep]), summarize(shallow[keep])
    assert s_deep["log_mean_mean"] - s_shallow["log_mean_mean"] == pytest.approx(np.log(30.0), abs=0.1)
    d_deep = direct_estimates(s_deep, "nb_latent_modules", g)
    d_shallow = direct_estimates(s_shallow, "nb_latent_modules", g)
    assert d_deep["baseline_log_mean"] - d_shallow["baseline_log_mean"] == pytest.approx(np.log(30.0), abs=0.1)


def test_summaries_detect_signal_and_isoform_structure():
    res = simulate_params(_gen(ISOFORM_FAMILY, n_genes=300, n_samples=80, signal_scale=2.0), 2)
    gi = np.unique(res.gene_metadata["gene_id"].values, return_inverse=True)[1]
    s = summarize(res.counts_features_x_samples.values, gi, null=True)
    assert s["knn_r"] > s["knn_r_null"] + 0.1
    assert 0.5 < s["top_share_median"] < 1.0
    assert s["mean_isoforms"] > 1.0
    s0 = summarize(res.counts_features_x_samples.values, gi, seed=0)
    s1 = summarize(res.counts_features_x_samples.values, gi, seed=0)
    assert s0 == s1


def test_mean_isoforms_matches_simulator():
    from bsvae.calibration.fit import mean_isoforms
    from bsvae.simulation.isoform import _isoform_counts

    for cfg in ({"dist": "geometric", "p": 0.45, "min": 1, "max": 6}, {"dist": "geometric", "p": 0.3, "min": 2, "max": 8},
                {"dist": "uniform", "min": 1, "max": 4}, 3):
        draws = _isoform_counts(cfg, 50000, np.random.default_rng(0))
        assert mean_isoforms(cfg) == pytest.approx(draws.mean(), rel=0.02)


def test_fit_isoforms_per_gene_recovers_p():
    rng = np.random.default_rng(0)
    n_iso = np.minimum(rng.geometric(0.4, size=20000), 6)
    cfg = fit_isoforms_per_gene(n_iso)
    assert cfg["max"] == 6 and cfg["min"] == 1
    assert cfg["p"] == pytest.approx(0.4, abs=0.02)


# ---------------------------------------------------------------------------
# Fit: round trip on simulated data
# ---------------------------------------------------------------------------

TRUTH = dict(baseline_log_mean=4.5, baseline_log_sd=1.2, libsize_log_sd=0.25, dispersion_intercept=0.0,
             dispersion_slope=0.15, dispersion_sd=0.4, signal_scale=1.2)


def _round_trip(family, size, n_samples):
    base = copy.deepcopy((ISOFORM_STARTER_CONFIG if family == ISOFORM_FAMILY else DEFAULT_CONFIG)["generator"])
    truth = {**base, **CALIBRATED_FIXED, **TRUTH, "family": family, "n_samples": n_samples, "n_modules": 8}
    if family == ISOFORM_FAMILY:
        truth.update(n_genes=size, dominant_isoform_frac=0.7, iso_offset_sd=0.5,
                     isoforms_per_gene={"dist": "geometric", "p": 0.5, "min": 1, "max": 5})
    else:
        truth["n_features"] = size
    res = simulate_params(truth, 99)
    t2g = res.extra_truth["tx2gene.tsv"].set_index("transcript_id")["gene_id"] if family == ISOFORM_FAMILY else None
    data = prepare(res.counts_features_x_samples, t2g, min_cpm=0.0, max_genes=None)
    summ = summarize(data.counts.values, data.gene_of_feature, null=True)
    fit = calibrate(data, summ, base, n_modules=8, sim_reps=2, max_iter=20)
    return truth, fit


def _check_round_trip(truth, fit):
    assert fit.converged, fit.message
    assert not fit.misfits(), fit.mismatch()
    p = fit.params
    assert p["baseline_log_mean"] == pytest.approx(truth["baseline_log_mean"], abs=0.3)
    assert p["signal_scale"] == pytest.approx(truth["signal_scale"], rel=0.2)
    assert p["libsize_log_sd"] == pytest.approx(truth["libsize_log_sd"], abs=0.12)
    for k, v in p.items():
        if k in fit.se and k not in fit.weakly_identified:
            assert abs(v - truth[k]) < 3 * fit.se[k] + 0.02, (k, v, truth[k], fit.se[k])
    # the direct estimate is biased by the module signal; the fit removes most of the bias
    assert abs(p["baseline_log_mean"] - truth["baseline_log_mean"]) < abs(
        fit.direct["baseline_log_mean"] - truth["baseline_log_mean"])


def test_round_trip_isoform_family():
    truth, fit = _round_trip(ISOFORM_FAMILY, 600, 120)
    _check_round_trip(truth, fit)
    assert fit.params["dominant_isoform_frac"] == pytest.approx(0.7, abs=0.05)
    assert fit.isoforms_per_gene["p"] == pytest.approx(0.5, abs=0.05)


@pytest.mark.slow
@pytest.mark.parametrize("family,size,n_samples", [("nb_latent_modules", 1500, 150), (ISOFORM_FAMILY, 1500, 150)])
def test_round_trip_larger(family, size, n_samples):
    truth, fit = _round_trip(family, size, n_samples)
    _check_round_trip(truth, fit)


# ---------------------------------------------------------------------------
# Draws, reference and report
# ---------------------------------------------------------------------------

def test_parse_vary():
    assert parse_vary(["null_fraction=0:0.2", "n_modules=12"]) == {"null_fraction": (0.0, 0.2), "n_modules": (12.0, 12.0)}
    with pytest.raises(ValueError):
        parse_vary(["null_fraction"])


@pytest.mark.parametrize("family", ["nb_latent_modules", ISOFORM_FAMILY])
def test_draws_config_expands_and_simulates(tmp_path, family):
    base = ISOFORM_STARTER_CONFIG if family == ISOFORM_FAMILY else DEFAULT_CONFIG
    box = {"signal_scale": (0.8, 2.0), "baseline_log_mean": (3.0, 6.0)}
    vary = {"isoforms_p": (0.4, 0.6)} if family == ISOFORM_FAMILY else {}
    cfg, table = make_draws(family, base, box, n=6, n_samples=[40, 60], n_features=150, seed=1, vary=vary)
    tsv = write_draws(cfg, table, tmp_path / "draws.json")
    assert tsv.exists() and len(pd.read_csv(tsv, sep="\t")) == 6
    scen = expand_scenarios(load_config(tmp_path / "draws.json"))
    assert len(scen) == 7                                # the base scenario plus one per draw
    assert table["signal_scale"].between(0.8, 2.0).all()
    assert sorted(table["n_samples"].unique()) == [40, 60]
    sid, params = scen[1]
    assert sid.endswith("draw_000")
    res = simulate_params(params, 0)
    n_feat, n_samp = res.counts_features_x_samples.shape
    assert n_samp == params["n_samples"]
    assert n_feat == pytest.approx(150, rel=0.25)        # isoform draws are sized by genes
    if family == ISOFORM_FAMILY:
        assert params["isoforms_per_gene"]["dist"] == "geometric"


def _fake_reference(family="nb_latent_modules", n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        ns = float(rng.choice([100, 150, 300, 500]))
        knn = float(rng.uniform(0.3, 0.7))
        lm = float(rng.uniform(3.0, 7.0))
        for method, offset in (("bsvae", 0.0), ("wgcna", -0.1)):
            rows.append({"family": family, "scenario_id": f"S{i:03d}__draw_{i:03d}", "rep": 0, "method": method,
                         "log_n_samples": np.log(ns), "knn_r": knn, "log_mean_mean": lm, "mean_isoforms": 2.0,
                         "ari_assigned": float(np.clip(knn + offset, 0, 1)), "gene_ari": knn})
    return pd.DataFrame(rows)


def test_expected_recovery_inside_and_outside_range():
    ref = _fake_reference()
    inside = expected_recovery({"log_n_samples": np.log(200), "knn_r": 0.5, "log_mean_mean": 5.0},
                               "nb_latent_modules", ref, {"label": "test"})
    assert inside["available"] and not inside["warnings"]
    assert set(inside["methods"]) == {"bsvae", "wgcna"}
    assert 0.3 < inside["methods"]["bsvae"]["ari_assigned"]["median"] < 0.7
    outside = expected_recovery({"log_n_samples": np.log(40), "knn_r": 0.5, "log_mean_mean": 5.0},
                                "nb_latent_modules", ref, {})
    assert any("samples = 40" in w and "outside the benchmarked range" in w for w in outside["warnings"])
    far = expected_recovery({"log_n_samples": np.log(200), "knn_r": 0.95, "log_mean_mean": 12.0},
                            "nb_latent_modules", ref, {})
    assert any("nearest benchmarked draw" in w for w in far["warnings"])
    missing = expected_recovery({"log_n_samples": np.log(200), "knn_r": 0.5, "log_mean_mean": 5.0,
                                 "mean_isoforms": 2.0}, ISOFORM_FAMILY, ref, {})
    assert not missing["available"] and missing["warnings"]


def test_build_reference_joins_results(tmp_path):
    cfg, _ = make_draws("nb_latent_modules", DEFAULT_CONFIG, {"signal_scale": (1.0, 2.0)}, n=3,
                        n_samples=[30], n_features=100, seed=2)
    bench = tmp_path / "bench"
    generate_grid(cfg, bench, reps=1, base_seed=3)
    scen_ids = sorted(p.name for p in (bench / "scenarios").iterdir())
    rows = []
    for i, sid in enumerate(scen_ids):
        for seed in (0, 1):
            rows.append({"scenario_id": sid, "rep": 0, "method": "bsvae", "seed": seed, "status": "ok",
                         "ari_assigned": 0.5 + 0.1 * i + 0.02 * seed})
        rows.append({"scenario_id": sid, "rep": 0, "method": "wgcna", "seed": 0, "status": "failed",
                     "ari_assigned": np.nan})
    pd.DataFrame(rows).to_csv(bench / "results.tsv", sep="\t", index=False)
    ref = build_reference([bench], tmp_path / "ref.tsv", label="unit", notes="test")
    assert len(ref) == len(scen_ids)                     # failed rows dropped
    assert set(ref["draw"]) == {"base", "draw_000", "draw_001", "draw_002"}
    assert ref["ari_assigned"].iloc[0] == pytest.approx(0.51)   # mean over seeds
    loaded, prov = load_reference(tmp_path / "ref.tsv")
    assert prov["label"] == "unit" and len(loaded) == len(ref)
    assert {"knn_r", "log_mean_mean", "log_n_samples", "signal_scale"} <= set(loaded.columns)


def _bench_with_results(path, signal, ari, seed):
    """A benchmark directory of two draws at one signal, with one bsvae result per scenario."""
    cfg, _ = make_draws("nb_latent_modules", DEFAULT_CONFIG, {"signal_scale": (signal, signal + 0.01)}, n=2,
                        n_samples=[30], n_features=100, seed=seed)
    generate_grid(cfg, path, reps=1, base_seed=seed)
    scen_ids = sorted(p.name for p in (path / "scenarios").iterdir())
    pd.DataFrame([{"scenario_id": sid, "rep": 0, "method": "bsvae", "seed": 0, "status": "ok",
                   "ari_assigned": ari} for sid in scen_ids]).to_csv(path / "results.tsv", sep="\t", index=False)
    return scen_ids


def test_build_reference_keeps_colliding_scenario_ids_apart(tmp_path):
    # two benchmarks of the same family number their scenarios identically
    weak, strong = tmp_path / "weak" / "bench", tmp_path / "strong" / "bench"
    ids = _bench_with_results(weak, 0.3, 0.2, seed=2)
    assert _bench_with_results(strong, 3.0, 0.9, seed=5) == ids
    assert _source_labels([weak, strong]) == ["weak/bench", "strong/bench"]
    assert _source_labels([weak, tmp_path / "other"]) == ["bench", "other"]
    with pytest.raises(ValueError, match="more than once"):
        build_reference([weak, weak / "."], tmp_path / "dup.tsv")

    build_reference([weak, strong], tmp_path / "ref.tsv")
    ref, prov = load_reference(tmp_path / "ref.tsv")
    assert prov["sources"] == ["weak/bench", "strong/bench"]
    assert identity_columns(ref) == ["source", "scenario_id", "rep"]
    assert len(ref) == 2 * len(ids) and not ref.duplicated(identity_columns(ref) + ["method"]).any()
    assert prov["families"] == {"nb_latent_modules": 2 * len(ids)}      # every draw counted, none merged away
    by_source = ref.groupby("source")
    assert by_source["knn_r"].mean()["strong/bench"] > by_source["knn_r"].mean()["weak/bench"]

    # a draw looked up at its own summaries returns its own source's score, not one pooled over the
    # other source's scenario of the same id
    for _, row in ref.iterrows():
        rec = expected_recovery(row.to_dict(), "nb_latent_modules", ref, prov, k=1)
        got = rec["methods"]["bsvae"]["ari_assigned"]
        assert rec["n_draws"] == 2 * len(ids) and rec["nearest_distance"] == pytest.approx(0.0)
        assert got["n"] == 1 and got["median"] == pytest.approx(0.2 if row["source"] == "weak/bench" else 0.9)


def test_load_reference_keeps_source_labels_as_text(tmp_path):
    # directory names that pandas would read as the same number, or as a missing value
    scores = {"01": 0.2, "1": 0.9, "NA": 0.5}
    for seed, (name, ari) in enumerate(scores.items()):
        ids = _bench_with_results(tmp_path / name, 0.3 + 1.2 * seed, ari, seed=seed + 2)
    built = build_reference([tmp_path / name for name in scores], tmp_path / "ref.tsv")
    ref, prov = load_reference(tmp_path / "ref.tsv")
    assert prov["sources"] == list(scores)
    assert ref["source"].tolist() == built["source"].tolist() and set(ref["source"]) == set(scores)
    assert ref.drop_duplicates(identity_columns(ref)).shape[0] == len(scores) * len(ids)
    for _, row in ref.iterrows():
        rec = expected_recovery(row.to_dict(), "nb_latent_modules", ref, prov, k=1)
        got = rec["methods"]["bsvae"]["ari_assigned"]
        assert rec["n_draws"] == len(scores) * len(ids)
        assert got["n"] == 1 and got["median"] == pytest.approx(scores[row["source"]])


def test_load_reference_warns_on_collided_table(tmp_path, caplog):
    ref = pd.concat([_fake_reference(n=5), _fake_reference(n=5, seed=1)], ignore_index=True)
    ref.to_csv(tmp_path / "ref.tsv", sep="\t", index=False)
    with caplog.at_level("WARNING", logger="bsvae.calibration.reference"):
        load_reference(tmp_path / "ref.tsv")
    assert "scenario ids collide" in caplog.text
    caplog.clear()
    _fake_reference(n=5).to_csv(tmp_path / "ok.tsv", sep="\t", index=False)
    with caplog.at_level("WARNING", logger="bsvae.calibration.reference"):
        load_reference(tmp_path / "ok.tsv")
    assert not caplog.text


def test_packaged_reference_covers_both_families():
    ref, prov = load_reference()
    assert ref is not None, "src/bsvae/calibration/data/recovery_reference.tsv is missing"
    assert prov.get("label") == "starter"
    for family in ("nb_latent_modules", ISOFORM_FAMILY):
        sub = ref[(ref["family"] == family) & (ref["method"] == "bsvae")]
        assert len(sub) >= 20 and sub["ari_assigned"].notna().all()
        rec = expected_recovery(sub.iloc[0].to_dict(), family, ref, prov)
        assert rec["available"] and "bsvae" in rec["methods"]


def test_report_warnings_and_regrade():
    res = simulate_params(_gen("nb_latent_modules", n_samples=30), 4)
    data = prepare(res.counts_features_x_samples, None, min_cpm=0.0, max_genes=None)
    summ = summarize(data.counts.values, null=True)
    direct = direct_estimates(summ, data.family, DEFAULT_CONFIG["generator"])
    d_warn = data_warnings(data, summ, tx2gene_given=False)
    assert any("Only 30 samples" in w for w in d_warn)
    rec = expected_recovery(summ, data.family, None, {})
    rep = build_report(stage="pre-tuning", inputs={"counts": "x.tsv"}, data=data, data_summ=summ, direct=direct,
                       recovery=rec, data_warnings=d_warn, fixed={"n_modules": 5})
    assert any("No recovery reference" in w for w in rep["warnings"])
    md = render_markdown(rep)
    assert "Expected recovery before tuning" in md and "Only 30 samples" in md
    rep2 = regrade(json.loads(json.dumps(rep, default=float)), _fake_reference(), {"label": "fake"})
    assert rep2["expected_recovery"]["available"]
    assert any("samples = 30" in w for w in rep2["warnings"])
    assert any("Only 30 samples" in w for w in rep2["warnings"])   # data warnings kept


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_fit_writes_config_generate_grid_accepts(tmp_path):
    from bsvae.cli.calibrate import main, parse_args

    res, counts_path, t2g_path, _ = _sim_isoform(tmp_path)
    ref = _fake_reference(ISOFORM_FAMILY)
    ref.to_csv(tmp_path / "ref.tsv", sep="\t", index=False)
    (tmp_path / "ref.json").write_text(json.dumps({"label": "fake"}))

    out = tmp_path / "pre"
    assert main(parse_args(["fit", "--counts", str(counts_path), "--tx2gene", str(t2g_path), "--outdir", str(out),
                            "--reference", str(tmp_path / "ref.tsv"), "--report-only", "--min-cpm", "0"])) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["stage"] == "pre-tuning" and not (out / "calibrated_config.json").exists()
    assert rep["expected_recovery"]["available"]
    assert any("samples = 60" in w for w in rep["warnings"])          # below the reference's 100

    # a base config that enables confounding and dropout, which the fit simulates without
    base = copy.deepcopy(ISOFORM_STARTER_CONFIG)
    base["generator"].update(confounding="moderate", dropout_mode="high", dropout_target=0.4)
    (tmp_path / "base.json").write_text(json.dumps(base))
    out = tmp_path / "fit"
    assert main(parse_args(["fit", "--counts", str(counts_path), "--tx2gene", str(t2g_path), "--outdir", str(out),
                            "--min-cpm", "0", "--n-modules", "6", "--max-iter", "1", "--sim-reps", "1",
                            "--max-samples", "50", "--base-config", str(tmp_path / "base.json")])) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["stage"] == "fitted" and rep["fit"]["iterations"] <= 1
    assert any("confounding = moderate, dropout_mode = high" in w for w in rep["warnings"])
    for name in ("report.md", "summaries.tsv", "fit_history.tsv", "calibrated_config.json"):
        assert (out / name).exists(), name
    cfg = load_config(out / "calibrated_config.json")
    gen = cfg["generator"]
    assert gen["family"] == ISOFORM_FAMILY and "nb_sampler" not in gen
    # the exported observation model is the fitted one, not the base config's
    assert gen["confounding"] == "none" and gen["dropout_mode"] == "off"
    assert gen["truth_edge_top_k"] == ISOFORM_STARTER_CONFIG["generator"].get("truth_edge_top_k", 25)
    assert cfg["grid"] == {"n_samples": [50]}
    cfg["reps"] = 1
    sim_dir = tmp_path / "resim"
    generate_grid(cfg, sim_dir, reps=1, base_seed=1)
    produced = list(sim_dir.glob("scenarios/*/rep_000/expr/features_x_samples.tsv.gz"))
    assert len(produced) == 1
    assert pd.read_csv(produced[0], sep="\t", index_col=0).shape[1] == 50

    assert main(parse_args(["report", "--fit-dir", str(out), "--reference", str(tmp_path / "ref.tsv")])) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["expected_recovery"]["available"] and "regraded" in rep


def test_cli_draws_from_fits(tmp_path):
    from bsvae.cli.calibrate import main, parse_args

    fit_dir = tmp_path / "fit"
    fit_dir.mkdir()
    params = {"baseline_log_mean": 5.0, "baseline_log_sd": 1.3, "libsize_log_sd": 0.3, "dispersion_intercept": -0.5,
              "dispersion_slope": 0.2, "dispersion_sd": 0.3, "signal_scale": 1.2}
    se = {k: 0.1 for k in params}
    (fit_dir / "report.json").write_text(json.dumps({"data": {"family": "nb_latent_modules"},
                                                     "fit": {"params": params, "se": se}}))
    out = tmp_path / "draws.json"
    assert main(parse_args(["draws", "--fits", str(fit_dir), "--base-config", "", "--n", "8", "--n-samples", "50,80",
                            "--n-features", "120", "--vary", "null_fraction=0:0.1", "--out", str(out)])) == 0
    cfg = load_config(out)
    assert len(cfg["stress"]) == 8
    sig = [d["signal_scale"] for d in cfg["stress"]]
    assert min(sig) >= 1.2 - 2 * 0.1 * 1.6 - 1e-6 and max(sig) <= 1.2 + 2 * 0.1 * 1.6 + 1e-6
    assert all(0.0 <= d["null_fraction"] <= 0.1 for d in cfg["stress"])
