"""
Postmortem-tissue stress for both simulator families: RNA degradation, the measured sample
covariates of a postmortem brain cohort and their link to diagnosis and batch, and the
adjustments a user applies to the matrix before training.

Generator keys (``generator`` or ``grid`` of a scenario config):

postmortem
    ``"none"`` (default), ``"moderate"`` or ``"severe"``: a preset for the ``pm_*`` keys below,
    any of which a config can override. ``"none"`` leaves the simulator's output unchanged.
pm_degradation_sd
    Log-scale effect of one SD of the hidden degradation state on a feature of median
    sensitivity (moderate 0.35, severe 0.7).
pm_degradation_dims
    Number of degradation axes (default 2). The first is the hidden degradation state; the
    others are partly related to it (correlation 0.5), as different transcripts decay at different
    rates, so a single RIN term cannot remove the whole effect.
pm_affected_frac
    Fraction of genes whose transcripts respond to degradation (moderate 0.5, severe 0.7).
pm_isoform_share
    Transcript level: share of a transcript's degradation response it has in common with the other
    isoforms of its gene, in both the direction of its loadings and its log sensitivity (default 0.5;
    1 gives every isoform of a gene the same loadings, so the response is gene-level and degradation
    leaves isoform ratios unchanged). Below 1, degradation shifts isoform ratios within a gene, which
    resembles isoform switching.
pm_sensitivity_sdlog
    Spread (log scale) of the per-feature sensitivity, so a few transcripts are far more sensitive
    than most (default 0.5). At transcript level the gene part of the log sensitivity has the same
    spread, so each transcript's sensitivity follows the same log-normal law at any share.
pm_condition_corr
    Correlation of the hidden degradation state with the condition (diagnosis) label
    (moderate 0.2, severe 0.4).
pm_batch_shift
    SD of the per-batch mean of the hidden degradation state (moderate 0.3, severe 0.6); acts only
    when the scenario has batches (``confounding`` moderate or strong).
pm_rin_corr
    Correlation of the measured RIN with the hidden degradation state (default 0.6): RIN is a noisy
    proxy, so regressing it out removes only part of the degradation signal.
pm_age_frac, pm_age_sd
    Fraction of features with an age effect and its log-scale SD per SD of age (0.10, 0.15).
pm_sex_frac, pm_sex_sd
    Fraction of features with a sex effect and its log-scale SD (0.01, 1.5).

The measured covariates ``rin``, ``age``, ``sex`` and ``pmi`` are added to ``covariates.tsv.gz``
(PMI follows the degradation state, correlation about 0.3, and has no effect of its own). The hidden
degradation axes go to ``truth/postmortem_latents.tsv.gz`` and each feature's sensitivity (the norm
of its degradation loadings) to the ``degradation_sensitivity`` column of ``gene_metadata``.

The presets are placeholders until calibrated against a real cohort's variance partition (share of
variance explained by RIN, the qSVs and batch); a calibrated config overrides the ``pm_*`` keys.

adjust
    ``"none"`` (default), ``"measured"`` or ``"measured_qsv"``: what the user removes before
    training, applied to the simulated log-expression after it is generated (so arms that differ
    only in ``adjust`` have identical counts).

    * ``measured``: regress the measured covariates out of every feature, keeping each feature's
      mean: log library size, batch (as categories) when the scenario has batches, and RIN, age and
      sex when ``postmortem`` is on. Condition is biology and is not removed.
    * ``measured_qsv``: as ``measured``, plus quality surrogate variables estimated as in qSVA. A
      separate degradation experiment ranks features by sensitivity (the true sensitivity seen with
      log-normal noise, ``qsv_rank_noise``, default 0.5); the top ``qsv_n_features`` (default 5 % of
      features, at least 50 and at most 1,000) are standardised, and their leading principal
      components above the Marchenko–Pastur edge (at most ``qsv_max``, default 10; at least one) are
      the qSVs. As in qSVA, the qSVs can also carry module signal: with 20 % of features they are
      mostly module factors at the preset effect sizes (gene level, 12 modules: the members' median
      R² with their module factor falls from 0.38 to 0.001), with 5 % they remove the degradation
      axis and keep most of it (0.35). Real qSVA uses about 1,000 regions of several hundred
      thousand.

    The unadjusted matrix is kept as ``expr/features_x_samples_raw.tsv.gz``.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

POSTMORTEM_LEVELS = ("none", "moderate", "severe")
ADJUST_LEVELS = ("none", "measured", "measured_qsv")

PM_PRESETS: Dict[str, Dict] = {
    "moderate": {
        "pm_degradation_sd": 0.35, "pm_affected_frac": 0.5, "pm_condition_corr": 0.2, "pm_batch_shift": 0.3,
    },
    "severe": {
        "pm_degradation_sd": 0.7, "pm_affected_frac": 0.7, "pm_condition_corr": 0.4, "pm_batch_shift": 0.6,
    },
}
PM_COMMON: Dict = {
    "pm_degradation_dims": 2, "pm_isoform_share": 0.5, "pm_sensitivity_sdlog": 0.5, "pm_rin_corr": 0.6,
    "pm_age_frac": 0.10, "pm_age_sd": 0.15, "pm_sex_frac": 0.01, "pm_sex_sd": 1.5,
}
_SALT = 0x504D   # "PM": the postmortem draws use their own streams, so the other streams are unchanged


def postmortem_level(cfg: Dict) -> str:
    level = str(cfg.get("postmortem", "none"))
    if level not in POSTMORTEM_LEVELS:
        raise ValueError(f"postmortem must be one of {POSTMORTEM_LEVELS} (got {level!r})")
    return level


def resolve_params(cfg: Dict) -> Optional[Dict]:
    """The ``pm_*`` settings for the scenario's level, with config overrides; None when off."""
    level = postmortem_level(cfg)
    if level == "none":
        return None
    out = {**PM_COMMON, **PM_PRESETS[level]}
    out.update({k: cfg[k] for k in cfg if k.startswith("pm_")})
    out["postmortem"] = level
    return out


def _std(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x - x.mean()


def postmortem_effects(
    n_samples: int,
    n_features: int,
    *,
    cfg: Dict,
    condition: np.ndarray,
    batch: np.ndarray,
    seed: int,
    sample_seed: Optional[int] = None,
    gene_of_feature: Optional[np.ndarray] = None,
) -> Optional[Dict]:
    """
    Log-mean effects (samples × features) of degradation, age and sex, the measured covariates and
    the hidden degradation axes; None when ``postmortem`` is ``"none"``.

    Feature-level draws (who is affected, loadings) come from ``seed``; sample-level draws (the
    degradation state, RIN, age, sex, PMI) from ``sample_seed`` when given, so a second cohort of
    the same truth keeps the loadings and redraws the samples.
    """
    p = resolve_params(cfg)
    if p is None:
        return None
    rf = np.random.default_rng([int(seed), _SALT, 0])
    rsm = np.random.default_rng([int(sample_seed if sample_seed is not None else seed), _SALT, 1])
    n_dims = max(1, int(p["pm_degradation_dims"]))

    # Hidden degradation state: linked to condition and to batch, unit variance.
    rho = float(np.clip(p["pm_condition_corr"], -0.95, 0.95))
    d0 = np.sqrt(1.0 - rho ** 2) * rsm.normal(size=n_samples) + rho * _std(condition.astype(float))
    n_batch = int(batch.max()) + 1 if batch.size else 1
    if n_batch > 1 and float(p["pm_batch_shift"]) > 0:
        d0 = d0 + rsm.normal(0.0, float(p["pm_batch_shift"]), size=n_batch)[batch]
    d0 = _std(d0)
    D = np.empty((n_samples, n_dims))
    D[:, 0] = d0
    for j in range(1, n_dims):
        D[:, j] = _std(0.5 * d0 + np.sqrt(0.75) * rsm.normal(size=n_samples))
    dim_weight = np.array([1.0] + [0.5] * (n_dims - 1))

    # Feature loadings: genes are affected or not; at transcript level isoforms of a gene share part
    # of their response; a log-normal scale gives a heavy-tailed sensitivity. Both the direction and
    # the log scale are split between a gene part and a transcript part in proportion
    # pm_isoform_share, so 1 gives every isoform of a gene the same loading (degradation then leaves
    # isoform ratios unchanged) and each transcript's sensitivity keeps the same log-normal law.
    has_siblings = gene_of_feature is not None
    if gene_of_feature is None:
        gene_of_feature = np.arange(n_features)
    n_genes = int(gene_of_feature.max()) + 1 if n_features else 0
    affected_gene = rf.random(n_genes) < float(p["pm_affected_frac"])
    share = float(np.clip(p["pm_isoform_share"], 0.0, 1.0))
    G = rf.normal(size=(n_genes, n_dims))
    iso = rf.normal(size=(n_features, n_dims))
    B = np.sqrt(share) * G[gene_of_feature] + np.sqrt(1.0 - share) * iso
    sdlog = float(p["pm_sensitivity_sdlog"])
    log_scale = rf.normal(0.0, sdlog, size=n_features)
    if has_siblings and share > 0:
        # the gene part has its own stream, so the draws after it (age, sex) are unchanged
        gene_log_scale = np.random.default_rng([int(seed), _SALT, 2]).normal(0.0, sdlog, size=n_genes)
        log_scale = np.sqrt(share) * gene_log_scale[gene_of_feature] + np.sqrt(1.0 - share) * log_scale
    scale = np.exp(log_scale)
    B *= scale[:, None]
    B[~affected_gene[gene_of_feature]] = 0.0
    eta = float(p["pm_degradation_sd"]) * (D * dim_weight) @ B.T

    # Measured covariates.
    r = float(np.clip(p["pm_rin_corr"], 0.0, 1.0))
    rin = np.clip(np.round(7.5 - 0.9 * (r * d0 + np.sqrt(1.0 - r ** 2) * rsm.normal(size=n_samples)), 1), 3.0, 10.0)
    age = np.round(rsm.uniform(17.0, 90.0, size=n_samples), 1)
    sex = np.where(rsm.random(n_samples) < 0.5, "F", "M")
    pmi = np.round(np.exp(np.log(24.0) + 0.6 * (0.3 * d0 + np.sqrt(1.0 - 0.09) * rsm.normal(size=n_samples))), 1)

    age_aff = rf.random(n_features) < float(p["pm_age_frac"])
    age_eff = np.where(age_aff, rf.normal(0.0, float(p["pm_age_sd"]), size=n_features), 0.0)
    sex_aff = rf.random(n_features) < float(p["pm_sex_frac"])
    sex_eff = np.where(sex_aff, rf.normal(0.0, float(p["pm_sex_sd"]), size=n_features), 0.0)
    eta = eta + _std(age)[:, None] * age_eff[None, :] + (sex == "M").astype(float)[:, None] * sex_eff[None, :]

    covariates = pd.DataFrame({"rin": rin, "age": age, "sex": sex, "pmi": pmi})
    latents = pd.DataFrame(D, columns=[f"degradation_{j + 1}" for j in range(n_dims)])
    return {
        "eta": eta,
        "covariates": covariates,
        "latents": latents,
        "sensitivity": np.sqrt((B ** 2).sum(axis=1)),
        "params": p,
    }


# ---------------------------------------------------------------------------
# Adjustment before training
# ---------------------------------------------------------------------------

def adjust_level(cfg: Dict) -> str:
    level = str(cfg.get("adjust", "none"))
    if level not in ADJUST_LEVELS:
        raise ValueError(f"adjust must be one of {ADJUST_LEVELS} (got {level!r})")
    return level


def measured_covariates(covariates: pd.DataFrame, counts: Optional[pd.DataFrame]) -> pd.DataFrame:
    """The covariates a user would regress out: log library size, batch (categorical, when it varies),
    RIN, age and sex (when present). Samples in rows."""
    cov = pd.DataFrame(index=covariates.index)
    if counts is not None:
        cov["log_libsize"] = np.log(counts.sum(axis=0).reindex(covariates.index).to_numpy(dtype=float) + 1.0)
    elif "libsize" in covariates:
        cov["log_libsize"] = np.log(covariates["libsize"].to_numpy(dtype=float))
    if "batch" in covariates and covariates["batch"].nunique() > 1:
        cov["batch"] = "b" + covariates["batch"].astype(int).astype(str)
    for c in ("rin", "age", "sex"):
        if c in covariates:
            cov[c] = covariates[c]
    return cov


def _mp_edge(n_samples: int, n_features: int) -> float:
    """Marchenko–Pastur upper edge of the eigenvalues of a standardised n × p matrix's covariance."""
    return (1.0 + np.sqrt(n_features / max(n_samples, 1))) ** 2


def estimate_qsvs(
    expr: pd.DataFrame,
    sensitivity: np.ndarray,
    *,
    seed: int,
    n_features: Optional[int] = None,
    rank_noise: float = 0.5,
    max_qsv: int = 10,
) -> pd.DataFrame:
    """qSVA-style quality surrogate variables (samples × qSVs) from the features a separate
    degradation experiment ranks as most sensitive (the true sensitivity seen with log-normal noise)."""
    rng = np.random.default_rng([int(seed), _SALT, 2])
    n_feat = expr.shape[0]
    k = int(n_features) if n_features else int(min(1000, max(50, round(0.05 * n_feat))))
    k = max(2, min(k, n_feat))
    seen = np.asarray(sensitivity, dtype=float) * np.exp(rng.normal(0.0, float(rank_noise), size=n_feat))
    top = np.argsort(seen)[::-1][:k]
    X = expr.to_numpy(dtype=float)[top].T                 # samples × selected features
    X = X - X.mean(axis=0)
    sd = X.std(axis=0)
    X = X[:, sd > 0] / sd[sd > 0]
    n, p = X.shape
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    eig = s ** 2 / n
    n_sv = int(np.clip((eig > _mp_edge(n, p)).sum(), 1, int(max_qsv)))
    qsv = u[:, :n_sv] * s[:n_sv]
    return pd.DataFrame(qsv, index=expr.columns, columns=[f"qSV{j + 1}" for j in range(n_sv)])


def adjust_expression(
    expr: pd.DataFrame,
    covariates: pd.DataFrame,
    counts: Optional[pd.DataFrame],
    *,
    level: str,
    sensitivity: Optional[np.ndarray],
    seed: int,
    cfg: Optional[Dict] = None,
) -> tuple[pd.DataFrame, Dict]:
    """The features × samples matrix after the user's adjustment, and what was removed."""
    from bsvae.utils.preprocess import regress_covariates

    cfg = cfg or {}
    if level == "none":
        return expr, {"adjust": "none"}
    cov = measured_covariates(covariates, counts)
    info: Dict = {"adjust": level, "adjust_covariates": list(cov.columns)}
    if level == "measured_qsv":
        if sensitivity is None or not np.any(sensitivity > 0):
            raise ValueError("adjust 'measured_qsv' needs a degradation model (postmortem moderate or severe)")
        qsv = estimate_qsvs(
            expr, sensitivity, seed=seed, n_features=cfg.get("qsv_n_features"),
            rank_noise=float(cfg.get("qsv_rank_noise", 0.5)), max_qsv=int(cfg.get("qsv_max", 10)),
        )
        cov = pd.concat([cov, qsv.reindex(cov.index)], axis=1)
        info["n_qsv"] = int(qsv.shape[1])
    if cov.shape[1] == 0:
        return expr, {**info, "adjust_covariates": []}
    return regress_covariates(expr, cov, keep_mean=True), info


__all__ = ["POSTMORTEM_LEVELS", "ADJUST_LEVELS", "PM_PRESETS", "postmortem_level", "resolve_params",
           "postmortem_effects", "adjust_level", "measured_covariates", "estimate_qsvs", "adjust_expression"]
