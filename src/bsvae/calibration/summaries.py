"""
Summaries of a raw count matrix, computed identically on real data and on simulations.

Every summary is on the count scale: counts are divided by DESeq-style
median-of-ratios size factors with geometric mean 1, so the simulator's
baseline ``alpha`` is the log count at a typical library.  (The legacy GTEx
calibration fitted the baseline on the log-CPM scale, which made simulated
libraries about 14 reads per gene.)

=====================  ======================================================
summary                definition
=====================  ======================================================
log_mean_mean/_sd      mean / SD over genes of log(mean normalised count)
libsize_log_sd         SD of log size factors
disp_level/_slope      OLS of log method-of-moments theta on centred log mean
disp_resid_sd          residual SD of that fit (feature level)
knn_r                  median over query features of the mean of their top-k
                       Pearson correlations among a fixed-size random set of
                       candidate features (log2 normalised expression);
                       independent of the total feature count
knn_r_null             the same after permuting samples within each feature
within_r               mean within-module Pearson r (simulations with truth)
top_share_median       median top-isoform share of multi-isoform genes
log_top_second_*       median and scaled MAD of log(top / second isoform)
mean_isoforms          mean features per gene (isoform family)
pc_var_share           variance share of the first PCs (diagnostic)
log_max_norm           log of the largest normalised count (sets the
                       calibrated simulator's ``eta_clip``)
=====================  ======================================================
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from bsvae.simulation.scenario import normalize_counts
from bsvae.utils.preprocess import size_factors

TOP_K = 10
KNN_CANDIDATES = 1000
KNN_QUERIES = 500
N_PCS = 5

SUMMARY_SETTINGS = {"top_k": TOP_K, "knn_candidates": KNN_CANDIDATES, "knn_queries": KNN_QUERIES,
                    "n_pcs": N_PCS, "size_factors": "median_ratio",
                    "expression": "log2(median-ratio normalised CPM-scale + 1)"}


def _gene_sums(norm: np.ndarray, gene_of_feature: np.ndarray) -> np.ndarray:
    from scipy import sparse

    n_genes = int(gene_of_feature.max()) + 1
    F = norm.shape[0]
    A = sparse.csr_matrix((np.ones(F), (gene_of_feature, np.arange(F))), shape=(n_genes, F))
    return np.asarray(A @ norm)


def _standardize_rows(Y: np.ndarray) -> np.ndarray:
    Yc = Y - Y.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(Yc, axis=1, keepdims=True)
    return Yc / np.maximum(nrm, 1e-12)


def _knn_r(Y: np.ndarray, rng: np.random.Generator, top_k: int, n_candidates: int, n_queries: int) -> float:
    valid = np.where(Y.std(axis=1) > 1e-8)[0]
    if valid.size < top_k + 2:
        return float("nan")
    cand = rng.permutation(valid)[: min(n_candidates, valid.size)]
    Z = _standardize_rows(Y[cand])
    nq = min(n_queries, cand.size)
    R = Z[:nq] @ Z.T
    R[np.arange(nq), np.arange(nq)] = -np.inf
    k = min(top_k, cand.size - 1)
    top = np.partition(R, -k, axis=1)[:, -k:]
    return float(np.median(top.mean(axis=1)))


def _within_r(Y: np.ndarray, labels: np.ndarray) -> float:
    Z = _standardize_rows(Y)
    means = []
    for k in np.unique(labels):
        if k < 0:
            continue
        idx = np.where(labels == k)[0]
        if idx.size < 2:
            continue
        s = Z[idx].sum(axis=0)
        n = idx.size
        means.append((float(s @ s) - float((Z[idx] ** 2).sum())) / (n * (n - 1)))
    return float(np.mean(means)) if means else float("nan")


def _residualize(Y: np.ndarray, design: np.ndarray) -> np.ndarray:
    Yc = Y - Y.mean(axis=1, keepdims=True)
    beta, *_ = np.linalg.lstsq(design, Yc.T, rcond=None)
    return Yc - (design @ beta).T


def summarize(
    counts: np.ndarray,
    gene_of_feature: Optional[np.ndarray] = None,
    *,
    design: Optional[np.ndarray] = None,
    truth_labels: Optional[np.ndarray] = None,
    null: bool = False,
    seed: int = 0,
    top_k: int = TOP_K,
    n_candidates: int = KNN_CANDIDATES,
    n_queries: int = KNN_QUERIES,
    n_pcs: int = N_PCS,
) -> Dict[str, float]:
    """
    Summaries of a features × samples raw count matrix (see module docstring).

    ``gene_of_feature`` (int gene index per feature) marks transcript-level data:
    gene-level summaries then use the summed transcripts and the isoform summaries
    are added.  ``design`` (samples × p) is regressed out of the log expression
    before the co-expression and PC summaries.  ``null`` adds ``knn_r_null``.
    """
    X = np.asarray(counts, dtype=np.float64)
    F, S = X.shape
    out: Dict[str, float] = {"n_samples": float(S), "n_features": float(F),
                             "log_n_samples": float(np.log(S))}

    sf = size_factors(X, "median_ratio")
    norm = X / sf[None, :]
    out["libsize_log_sd"] = float(np.std(np.log(sf), ddof=1))

    out["log_max_norm"] = float(np.log(max(float(norm.max()), 1.0)))
    gene_norm = norm if gene_of_feature is None else _gene_sums(norm, np.asarray(gene_of_feature, dtype=int))
    gm = gene_norm.mean(axis=1)
    lm = np.log(gm[gm > 0])
    out["n_genes"] = float(gene_norm.shape[0])
    out["log_mean_mean"] = float(lm.mean())
    out["log_mean_sd"] = float(lm.std(ddof=1))

    # Feature-level method-of-moments dispersion, Poisson part removed with the
    # size-factor-weighted mean (var of x/s is mu * mean(1/s) + mu^2 / theta).
    m = norm.mean(axis=1)
    v = norm.var(axis=1, ddof=1)
    excess = v - m * float(np.mean(1.0 / sf))
    pos = m > 0
    od = pos & (excess > 0)
    out["frac_underdispersed"] = float(1.0 - od.sum() / max(1, pos.sum()))
    if od.sum() >= 10:
        log_theta = np.log(np.clip(m[od] ** 2 / excess[od], 1e-3, 1e4))
        x = np.log(m[od])
        center = float(x.mean())
        xc = x - center
        level = float(log_theta.mean())
        slope = float((xc @ (log_theta - level)) / max(float(xc @ xc), 1e-12))
        resid = log_theta - level - slope * xc
        out["disp_level"], out["disp_slope"] = level, slope
        out["disp_resid_sd"] = float(resid.std(ddof=1))
        out["disp_center"] = center
    else:
        out["disp_level"] = out["disp_slope"] = out["disp_resid_sd"] = out["disp_center"] = float("nan")

    Y = normalize_counts(X.T, method="median_ratio").T
    if design is not None:
        Y = _residualize(Y, np.asarray(design, dtype=np.float64))
    rng = np.random.default_rng(seed)
    out["knn_r"] = _knn_r(Y, rng, top_k, n_candidates, n_queries)
    if null:
        rng_p = np.random.default_rng(seed + 1)
        Yp = np.take_along_axis(Y, rng_p.random(Y.shape).argsort(axis=1), axis=1)
        out["knn_r_null"] = _knn_r(Yp, np.random.default_rng(seed), top_k, n_candidates, n_queries)
    if truth_labels is not None:
        out["within_r"] = _within_r(Y, np.asarray(truth_labels))

    valid = Y.std(axis=1) > 1e-8
    Z = _standardize_rows(Y[valid])
    eig = np.sort(np.linalg.eigvalsh(Z.T @ Z))[::-1]
    out["pc_var_share"] = float(eig[:n_pcs].sum() / max(eig.sum(), 1e-12))

    if gene_of_feature is not None:
        g = np.asarray(gene_of_feature, dtype=int)
        sizes = np.bincount(g)
        sizes = sizes[sizes > 0]
        out["mean_isoforms"] = float(sizes.mean())
        out["p99_isoforms"] = float(np.quantile(sizes, 0.99))
        out["frac_multi_isoform"] = float((sizes >= 2).mean())
        order = np.lexsort((-m, g))
        gs, ms = g[order], m[order]
        starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
        counts_per = np.diff(np.r_[starts, gs.size])
        multi = starts[counts_per >= 2]
        if multi.size >= 10:
            tot = np.bincount(g, weights=m)
            top, second = ms[multi], ms[multi + 1]
            share = top / np.maximum(tot[gs[multi]], 1e-12)
            ratio = np.log(np.clip(top / np.maximum(second, 1e-12), 1.0, 1e3))
            med = float(np.median(ratio))
            out["top_share_median"] = float(np.median(share))
            out["log_top_second_median"] = med
            out["log_top_second_mad"] = float(1.4826 * np.median(np.abs(ratio - med)))
        else:
            out["top_share_median"] = out["log_top_second_median"] = out["log_top_second_mad"] = float("nan")
    return out


__all__ = ["KNN_CANDIDATES", "KNN_QUERIES", "N_PCS", "SUMMARY_SETTINGS", "TOP_K", "summarize"]
