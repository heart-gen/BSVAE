"""
Simulation-matched calibration of the count simulator.

Each calibrated parameter is paired with one data summary
(:mod:`bsvae.calibration.summaries`).  Starting from direct estimates, the
parameters are moved until the same summaries computed on simulated counts
match the data.  Simulations run at the data's dimensions, average a fixed set
of seeds and draw negative-binomial counts by inverse CDFs, so the mismatch is
a deterministic, smooth function of the parameters (common random numbers).

* Mismatches are measured in Monte Carlo SDs of one simulated replicate (the
  spread a second dataset from the same simulator would show).
* A weak Gaussian prior around the starting values (``PRIOR_SD``) keeps
  parameters the summaries barely constrain from drifting along flat
  directions; well-identified parameters are unaffected by it.  A parameter
  whose posterior SD stays above half its prior SD is reported as weakly
  identified.
* A warm start by iterated bias correction on the near-identity parameters,
  then Levenberg-Marquardt on the regularised objective; the Jacobian is
  recomputed by finite differences when progress slows, and Broyden-updated
  otherwise.  The fit stops when every fitted summary is within ``tol`` (0.5)
  Monte Carlo SDs or the objective is stationary.  A summary more than
  ``MISFIT_SD`` (2) SDs away after the fit is a misfit: the simulator does not
  reproduce it.
* Standard errors: ``(J'J / (1 + 1/R) + P)^-1`` with R replicates per
  evaluation and P the prior precision (indirect-inference variance).
  ``bootstrap`` adds intervals from sample bootstraps mapped through the final
  Jacobian (linearised, no further simulation).

The calibration conditions on the keys it does not fit (module count, module
sizes, null fraction, switching, factor correlation), which come from the base
config.  Batch confounding and dropout are the exception: the calibration
simulations run without them whatever the base config says
(``FIT_OBSERVATION``), and the calibrated config carries those settings, so it
simulates the observation model the fit was matched on.
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from bsvae.calibration.io import ISOFORM_FAMILY, CalibrationData
from bsvae.calibration.summaries import summarize

logger = logging.getLogger(__name__)

GENE_PARAMS = ["baseline_log_mean", "baseline_log_sd", "libsize_log_sd",
               "dispersion_intercept", "dispersion_slope", "dispersion_sd", "signal_scale"]
ISOFORM_PARAMS = GENE_PARAMS + ["dominant_isoform_frac", "iso_offset_sd"]

PAIRED_SUMMARY = {
    "baseline_log_mean": "log_mean_mean",
    "baseline_log_sd": "log_mean_sd",
    "libsize_log_sd": "libsize_log_sd",
    "dispersion_intercept": "disp_level",
    "dispersion_slope": "disp_slope",
    "dispersion_sd": "disp_resid_sd",
    "signal_scale": "knn_r",
    "dominant_isoform_frac": "top_share_median",
    "iso_offset_sd": "log_top_second_mad",
}

# ``dominant_isoform_frac`` below 0.5 would no longer make the rank-0 isoform the largest.
BOUNDS = {
    "baseline_log_mean": (-5.0, 15.0),
    "baseline_log_sd": (0.05, 5.0),
    "libsize_log_sd": (0.0, 2.0),
    "dispersion_intercept": (-8.0, 8.0),
    "dispersion_slope": (-2.0, 2.0),
    "dispersion_sd": (0.0, 3.0),
    "signal_scale": (0.0, 10.0),
    "dominant_isoform_frac": (0.5, 0.99),
    "iso_offset_sd": (0.0, 3.0),
}

FD_STEP = {
    "baseline_log_mean": 0.3,
    "baseline_log_sd": 0.15,
    "libsize_log_sd": 0.05,
    "dispersion_intercept": 0.3,
    "dispersion_slope": 0.1,
    "dispersion_sd": 0.2,
    "signal_scale": 0.25,
    "dominant_isoform_frac": 0.05,
    "iso_offset_sd": 0.15,
}

# Weak prior around the starting values: wide for what the data pins down, of the order of
# a plausible range for what it does not.
PRIOR_SD = {
    "baseline_log_mean": 3.0,
    "baseline_log_sd": 1.0,
    "libsize_log_sd": 0.3,
    "dispersion_intercept": 2.0,
    "dispersion_slope": 0.3,
    "dispersion_sd": 0.3,
    "signal_scale": 2.0,
    "dominant_isoform_frac": 0.2,
    "iso_offset_sd": 0.3,
}

# Written into calibrated configs (not defaults of existing configs): wider dispersion bounds and
# a log-mean clip above what real sequencing depth reaches.  ``calibrate`` replaces ``eta_clip``
# by the data's own ceiling (log of its largest normalised count), so the log-linear signal
# cannot produce counts the data never shows.
CALIBRATED_FIXED = {"dispersion": "heterogeneous", "dispersion_min": 0.05, "dispersion_max": 200.0,
                    "eta_clip": 20.0}
ETA_CLIP_MARGIN = 0.25
# Observation settings of every calibration simulation, overriding the base config.  The
# summaries are matched without batch confounding or dropout, so a calibrated config that
# restored the base values would simulate a different model from the one that was fitted.
FIT_OBSERVATION = {"confounding": "none", "dropout_mode": "off"}

SIGNAL_SCAN = (0.5, 1.0, 2.0, 3.5)
MISFIT_SD = 2.0
WEAK_ID_RATIO = 0.5
# Parameters whose own summary responds about one-for-one; the others wait for the joint fit.
WARM_START_PARAMS = ("baseline_log_mean", "baseline_log_sd", "signal_scale", "dispersion_level",
                     "dominant_isoform_frac")
ISOFORM_SHARE_PARAMS = ("dominant_isoform_frac", "iso_offset_sd")

# Internally the dispersion trend is fitted as its level at the data's mean log mean
# (``dispersion_level``) and its slope: the intercept at alpha = 0 lies far from the data and
# would trade off against the slope.
_INTERNAL = {"dispersion_intercept": "dispersion_level"}
_PUBLIC = {v: k for k, v in _INTERNAL.items()}
for _d in (BOUNDS, FD_STEP, PRIOR_SD):
    _d["dispersion_level"] = _d["dispersion_intercept"]
_SUMMARY_INTERNAL = {**PAIRED_SUMMARY, "dispersion_level": "disp_level"}


def params_for(family: str) -> List[str]:
    return list(ISOFORM_PARAMS if family == ISOFORM_FAMILY else GENE_PARAMS)


def _clipped_geometric_mean(p: float, mx: int) -> float:
    k = np.arange(1, mx)
    return float((k * p * (1 - p) ** (k - 1)).sum() + mx * (1 - p) ** (mx - 1))


def mean_isoforms(cfg) -> float:
    """Expected isoforms per gene of an ``isoforms_per_gene`` setting (as the simulator draws them)."""
    if isinstance(cfg, (int, float, np.integer, np.floating)):
        return float(cfg)
    cfg = dict(cfg or {})
    lo, hi = int(cfg.get("min", 1)), int(cfg.get("max", 6))
    if str(cfg.get("dist", "geometric")) == "uniform":
        return 0.5 * (lo + hi)
    # geometric draws shifted to start at ``min`` and clipped at ``max``
    return (lo - 1) + _clipped_geometric_mean(float(cfg.get("p", 0.45)), hi - lo + 1)


def fit_isoforms_per_gene(n_iso: np.ndarray) -> Dict:
    """
    ``isoforms_per_gene`` for the simulator: geometric draws clipped to [1, max] with
    ``max`` the 99th percentile of the data, and ``p`` matching the data's mean.
    """
    from scipy.optimize import brentq

    n_iso = np.asarray(n_iso)
    n_iso = n_iso[n_iso > 0]
    mx = int(max(2, math.ceil(float(np.quantile(n_iso, 0.99)))))
    target = float(np.minimum(n_iso, mx).mean())

    def clipped_mean(p: float) -> float:
        return _clipped_geometric_mean(p, mx)

    lo, hi = 1e-4, 0.9999
    if target <= clipped_mean(hi):
        p = hi
    elif target >= clipped_mean(lo):
        p = lo
    else:
        p = brentq(lambda q: clipped_mean(q) - target, lo, hi)
    return {"dist": "geometric", "p": round(float(p), 4), "min": 1, "max": mx}


def direct_estimates(summ: Dict[str, float], family: str, base_generator: Dict) -> Dict[str, float]:
    """
    Naive estimates from the data summaries alone (the pre-tuning values).  Means and
    spreads are read off the data, which the module signal inflates; the dispersion slope
    and noise, the signal and the isoform offset start at the base config's values.
    """
    level = summ.get("disp_level", float("nan"))
    center = summ.get("disp_center", float("nan"))
    slope = float(base_generator.get("dispersion_slope", 0.3))
    est = {
        "baseline_log_mean": summ["log_mean_mean"],
        "baseline_log_sd": summ["log_mean_sd"],
        "libsize_log_sd": summ["libsize_log_sd"],
        "dispersion_slope": slope,
        "dispersion_intercept": (level - slope * center) if np.isfinite(level) and np.isfinite(center)
        else float(base_generator.get("dispersion_intercept", -0.5)),
        "dispersion_sd": float(base_generator.get("dispersion_sd", 0.3)),
        "signal_scale": float(base_generator.get("signal_scale", 1.9)),
    }
    if family == ISOFORM_FAMILY:
        ts = summ.get("top_share_median", float("nan"))
        est["dominant_isoform_frac"] = float(ts) if np.isfinite(ts) else float(base_generator.get("dominant_isoform_frac", 0.6))
        est["iso_offset_sd"] = float(base_generator.get("iso_offset_sd", 0.3))
    return {k: float(np.clip(v, *BOUNDS[k])) for k, v in est.items()}


@dataclass
class FitResult:
    family: str
    params: Dict[str, float]                 # fitted generator values
    direct: Dict[str, float]                 # pre-tuning direct estimates
    se: Dict[str, float]                     # posterior standard errors
    isoforms_per_gene: Optional[Dict]
    data_summaries: Dict[str, float]
    sim_summaries: Dict[str, float]
    target: Dict[str, float]
    scale: Dict[str, float]
    converged: bool
    message: str
    iterations: int
    n_simulations: int
    weakly_identified: List[str]
    at_bounds: List[str]
    history: List[Dict] = field(default_factory=list)
    bootstrap: Optional[List[Dict[str, float]]] = None
    generator: Dict = field(default_factory=dict)

    def mismatch(self) -> Dict[str, float]:
        """Data minus fitted simulation, in Monte Carlo SDs of one replicate."""
        return {k: (self.target[k] - self.sim_summaries.get(k, np.nan)) / self.scale[k] for k in self.target}

    def misfits(self) -> List[str]:
        return [k for k, v in self.mismatch().items() if not np.isfinite(v) or abs(v) > MISFIT_SD]


class _SimulatorMatch:
    """Simulate at the data's dimensions and summarise, with common random numbers."""

    def __init__(self, data: CalibrationData, base_generator: Dict, n_modules: int, seeds: List[int],
                 design: Optional[np.ndarray], use_within_r: bool, isoforms_per_gene: Optional[Dict],
                 eta_clip: Optional[float] = None):
        self.family, self.seeds, self.design = data.family, list(seeds), design
        self.use_within_r = use_within_r
        gen = copy.deepcopy(base_generator)
        gen.update(CALIBRATED_FIXED)
        if eta_clip is not None:
            gen["eta_clip"] = round(float(eta_clip), 3)
        gen.update({"family": data.family, "n_samples": data.n_samples, "n_modules": int(n_modules),
                    "truth_edge_top_k": 0, **FIT_OBSERVATION})
        if data.family == ISOFORM_FAMILY:
            gen["n_genes"] = data.n_genes
            gen.pop("n_features", None)
            gen["isoforms_per_gene"] = isoforms_per_gene
        else:
            gen["n_features"] = data.n_features
        self.base = gen
        self.n_sims = 0

    def generator(self, theta: Dict[str, float]) -> Dict:
        g = copy.deepcopy(self.base)
        g.update({k: float(v) for k, v in theta.items()})
        return g

    def summaries_per_seed(self, theta: Dict[str, float], seeds: Optional[List[int]] = None) -> List[Dict[str, float]]:
        from bsvae.simulation.scenario import simulate_params

        out = []
        for s in (seeds or self.seeds):
            # inverse-CDF NB draws keep the noise common across parameter values
            res = simulate_params({**self.generator(theta), "nb_sampler": "inverse_cdf"}, int(s))
            self.n_sims += 1
            gi = None
            if self.family == ISOFORM_FAMILY:
                gi = np.unique(res.gene_metadata["gene_id"].values, return_inverse=True)[1]
            labels = res.modules_hard["module"].values if self.use_within_r else None
            out.append(summarize(res.counts_features_x_samples.values, gi, design=self.design,
                                 truth_labels=labels, seed=int(s)))
        return out

    def summaries(self, theta: Dict[str, float]) -> Dict[str, float]:
        per = self.summaries_per_seed(theta)
        return {k: float(np.nanmean([p[k] for p in per])) for k in per[0]}


def _clip(theta: Dict[str, float]) -> Dict[str, float]:
    return {k: float(np.clip(v, *BOUNDS[k])) for k, v in theta.items()}


def _bias_correction_step(theta: Dict[str, float], s: Dict[str, float], target: Dict[str, float],
                          summ_of: Dict[str, str], scan_x: np.ndarray, scan_y: np.ndarray,
                          skip: tuple = ()) -> Dict[str, float]:
    """One round of iterated bias correction: each near-identity parameter moves by its own mismatch."""
    th = dict(theta)
    for n in th:
        if n not in WARM_START_PARAMS or n in skip:
            continue
        k = summ_of[n]
        if n == "signal_scale":
            # shift along the scan curve by the current mismatch
            order = np.argsort(scan_y)
            here = float(np.interp(s[k], scan_y[order], scan_x[order]))
            want = float(np.interp(target[k], scan_y[order], scan_x[order]))
            th[n] = th[n] + (want - here)
        elif n == "baseline_log_sd":
            th[n] = float(np.sqrt(max(th[n] ** 2 + target[k] ** 2 - s[k] ** 2, 0.0)))
        else:
            th[n] = th[n] + (target[k] - s[k])
    return _clip(th)


def calibrate(
    data: CalibrationData,
    data_summaries: Dict[str, float],
    base_generator: Dict,
    *,
    n_modules: int,
    design: Optional[np.ndarray] = None,
    target_r: Optional[float] = None,
    sim_reps: int = 2,
    max_iter: int = 20,
    tol: float = 0.5,
    seed: int = 13,
    bootstrap: int = 0,
    warm_rounds: int = 3,
    progress: Optional[Callable[[str], None]] = None,
) -> FitResult:
    """Fit the simulator to ``data`` (see module docstring)."""
    say = progress or (lambda msg: logger.info(msg))
    family = data.family
    public = params_for(family)
    if family == ISOFORM_FAMILY and not np.isfinite(data_summaries.get("top_share_median", np.nan)):
        public = [n for n in public if n not in ISOFORM_SHARE_PARAMS]
        say("too few multi-isoform genes to fit isoform shares; dominant_isoform_frac and iso_offset_sd "
            "stay at the base values")
    names = [_INTERNAL.get(n, n) for n in public]
    summ_of = dict(_SUMMARY_INTERNAL)
    if target_r is not None:
        summ_of["signal_scale"] = "within_r"
    tkeys = [summ_of[n] for n in names]
    target = {k: (float(target_r) if k == "within_r" else float(data_summaries[k])) for k in tkeys}
    bad = [k for k, v in target.items() if not np.isfinite(v)]
    if bad:
        raise ValueError(f"Data summaries are not finite: {bad}")

    iso_cfg = fit_isoforms_per_gene(data.isoforms_per_gene()) if family == ISOFORM_FAMILY else None
    direct = direct_estimates(data_summaries, family, base_generator)
    center = data_summaries.get("disp_center", float("nan"))
    center = float(center) if np.isfinite(center) else direct["baseline_log_mean"]
    eta_clip = None
    if np.isfinite(data_summaries.get("log_max_norm", np.nan)):
        eta_clip = float(data_summaries["log_max_norm"]) + ETA_CLIP_MARGIN
    seeds = [int(seed) + 1000 * r for r in range(max(1, int(sim_reps)))]
    sim = _SimulatorMatch(data, base_generator, n_modules, seeds, design, target_r is not None, iso_cfg,
                          eta_clip=eta_clip)
    fixed_extra = {n: direct[n] for n in direct if n not in public}

    def to_internal(pub: Dict[str, float]) -> Dict[str, float]:
        th = {n: pub[n] for n in public if n != "dispersion_intercept"}
        th["dispersion_level"] = pub["dispersion_intercept"] + pub["dispersion_slope"] * center
        return _clip(th)

    def full(th: Dict[str, float]) -> Dict[str, float]:
        out = {**fixed_extra, **th}
        out["dispersion_intercept"] = out.pop("dispersion_level") - out["dispersion_slope"] * center
        return out

    theta = to_internal(direct)
    prior_mean = np.array([theta[n] for n in names])
    prior_prec = np.array([1.0 / PRIOR_SD[n] ** 2 for n in names])

    # Signal start: scan a few values with the other parameters at their direct estimates.
    sig_key = summ_of["signal_scale"]
    scan = [(ss, sim.summaries(full({**theta, "signal_scale": ss}))[sig_key]) for ss in SIGNAL_SCAN]
    xs, ys = np.array([a for a, _ in scan]), np.array([b for _, b in scan])
    order = np.argsort(ys)
    theta["signal_scale"] = float(np.clip(np.interp(target[sig_key], ys[order], xs[order]), *BOUNDS["signal_scale"]))
    say(f"signal scan {', '.join(f'{a:.1f}->{b:.3f}' for a, b in scan)}; start signal_scale={theta['signal_scale']:.3f}")

    # Warm start (iterated bias correction); the isoform shares wait one round for the signal.
    for rnd in range(int(warm_rounds)):
        s = sim.summaries(full(theta))
        theta = _bias_correction_step(theta, s, target, summ_of, xs, ys,
                                      skip=ISOFORM_SHARE_PARAMS if rnd == 0 else ())
    say("warm start " + ", ".join(f"{n}={v:.3f}" for n, v in full(theta).items()))

    # Monte Carlo SD of one replicate at the warm start (fit seeds plus three more).
    mc_seeds = seeds + [int(seed) + 1000 * r for r in range(len(seeds), len(seeds) + 3)]
    per = sim.summaries_per_seed(full(theta), mc_seeds)
    s_cur = {k: float(np.nanmean([p[k] for p in per[: len(seeds)]])) for k in per[0]}
    scale = {k: max(float(np.nanstd([p[k] for p in per], ddof=1)), 1e-3, 0.01 * abs(target[k])) for k in tkeys}

    def resid(s):
        return np.array([(target[k] - s[k]) / scale[k] for k in tkeys])

    def vec(th):
        return np.array([th[n] for n in names])

    def objective(rv, th):
        d = vec(th) - prior_mean
        return float(rv @ rv + (prior_prec * d) @ d)

    def worst(rv):
        return float(np.max(np.abs(rv)))

    def jacobian(th, s0):
        J = np.zeros((len(tkeys), len(names)))
        for j, n in enumerate(names):
            h = FD_STEP[n] if th[n] + FD_STEP[n] <= BOUNDS[n][1] else -FD_STEP[n]
            s1 = sim.summaries(full(_clip({**th, n: th[n] + h})))
            J[:, j] = [(s1[k] - s0[k]) / scale[k] / h for k in tkeys]
        return J

    say(f"finite-difference Jacobian over {len(names)} parameters")
    J = jacobian(theta, s_cur)
    r = resid(s_cur)
    logger.debug("start mismatch %s", np.round(r, 2).tolist())
    history = [{"iteration": 0, **full(theta), "max_abs_mismatch": worst(r)}]
    converged, message, it = False, "", 0
    max_step = np.array([4.0 * FD_STEP[n] for n in names])
    P = np.diag(prior_prec)
    mu, refreshed = 0.01, True
    while True:
        if worst(r) < tol:
            converged, message = True, f"every fitted summary within {tol:g} Monte Carlo SD"
            break
        if it >= int(max_iter):
            message = f"not converged after {max_iter} iterations"
            break
        it += 1
        # Levenberg-Marquardt step on the prior-regularised objective, within the trust region
        H = J.T @ J + P
        g = J.T @ r - prior_prec * (vec(theta) - prior_mean)
        dscale = np.maximum(np.diag(H), 1e-12)
        obj0 = objective(r, theta)
        accepted = False
        for _ in range(6):
            step = np.clip(np.linalg.solve(H + mu * np.diag(dscale), g), -max_step, max_step)
            th_new = _clip({n: theta[n] + step[j] for j, n in enumerate(names)})
            s_new = sim.summaries(full(th_new))
            r_new = resid(s_new)
            if objective(r_new, th_new) < obj0:
                accepted = True
                mu = max(mu / 3.0, 1e-6)
                break
            mu *= 4.0
        if not accepted:
            if not refreshed:
                say("no step reduced the mismatch; recomputing the Jacobian")
                J, mu, refreshed = jacobian(theta, s_cur), 0.01, True
                continue
            converged, message = True, "objective stationary (no step reduces it)"
            break
        gain = 1.0 - objective(r_new, th_new) / max(obj0, 1e-12)
        dth = vec(th_new) - vec(theta)
        ds = np.array([(s_new[k] - s_cur[k]) / scale[k] for k in tkeys])
        if dth @ dth > 0:
            J = J + np.outer(ds - J @ dth, dth) / float(dth @ dth)       # Broyden update
        was_fresh = refreshed
        theta, s_cur, r, refreshed = th_new, s_new, r_new, False
        history.append({"iteration": it, **full(theta), "max_abs_mismatch": worst(r)})
        say(f"iteration {it}: max |mismatch| {worst(r):.2f} MC SD")
        logger.debug("iteration %d mismatch %s", it, np.round(r, 2).tolist())
        if gain < 0.02 and was_fresh:
            converged, message = True, "objective stationary (local optimum)"
            break
        if gain < 0.25 and worst(r) >= tol:
            # slow progress: the Broyden-updated Jacobian has drifted; recompute it here
            J, mu, refreshed = jacobian(theta, s_cur), 0.01, True

    if not refreshed:
        J = jacobian(theta, s_cur)
    cov = np.linalg.pinv(J.T @ J / (1.0 + 1.0 / len(seeds)) + P)
    se_int = {n: float(np.sqrt(max(cov[j, j], 0.0))) for j, n in enumerate(names)}
    se = {_PUBLIC.get(n, n): se_int[n] for n in names}
    if "dispersion_level" in names and "dispersion_slope" in names:
        a, b = names.index("dispersion_level"), names.index("dispersion_slope")
        var = cov[a, a] + center ** 2 * cov[b, b] - 2 * center * cov[a, b]
        se["dispersion_intercept"] = float(np.sqrt(max(var, 0.0)))
    weak = [_PUBLIC.get(n, n) for n in names if se_int[n] > WEAK_ID_RATIO * PRIOR_SD[n]]
    at_bounds = [_PUBLIC.get(n, n) for n in names
                 if math.isclose(theta[n], BOUNDS[n][0], abs_tol=1e-6) or math.isclose(theta[n], BOUNDS[n][1], abs_tol=1e-6)]
    if weak:
        say("weakly identified (estimate stays near its starting value): " + ", ".join(weak))

    boot = None
    if bootstrap and bootstrap > 0:
        boot = [full(th) for th in _linearised_bootstrap(data, data_summaries, design, theta, names, tkeys,
                                                          scale, J, P, int(bootstrap), seed)]

    params = full(theta)
    result = FitResult(
        family=family, params=params, direct=direct, se=se, isoforms_per_gene=iso_cfg,
        data_summaries=dict(data_summaries), sim_summaries=s_cur, target=target, scale=scale,
        converged=converged, message=message, iterations=it, n_simulations=sim.n_sims,
        weakly_identified=weak, at_bounds=at_bounds, history=history, bootstrap=boot,
    )
    result.generator = sim.generator(params)
    return result


def _linearised_bootstrap(data, data_summaries, design, theta, names, tkeys, scale, J, P, B, seed
                          ) -> List[Dict[str, float]]:
    """Resample samples, recompute the data summaries and map their deviation through J."""
    rng = np.random.default_rng(int(seed) + 77)
    X = data.counts.values
    S = X.shape[1]
    A = np.linalg.pinv(J.T @ J + P) @ J.T
    out = []
    for _ in range(B):
        idx = rng.integers(0, S, size=S)
        Xb = X[:, idx]
        keep = Xb.sum(axis=1) > 0
        gi = None
        if data.gene_of_feature is not None:
            gi = np.unique(data.gene_of_feature[keep], return_inverse=True)[1]
        sb = summarize(Xb[keep], gi, design=None if design is None else design[idx], seed=int(seed))
        dev = np.nan_to_num(np.array([(sb[k] - data_summaries[k]) / scale[k] if k != "within_r" else 0.0
                                      for k in tkeys]))
        step = A @ dev
        out.append(_clip({n: theta[n] + float(step[j]) for j, n in enumerate(names)}))
    return out


__all__ = ["BOUNDS", "CALIBRATED_FIXED", "FitResult", "GENE_PARAMS", "ISOFORM_PARAMS", "MISFIT_SD", "PAIRED_SUMMARY",
           "PRIOR_SD", "calibrate", "direct_estimates", "fit_isoforms_per_gene", "mean_isoforms", "params_for"]
