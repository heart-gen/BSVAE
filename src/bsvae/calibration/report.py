"""
The calibration report (``report.json`` and ``report.md``).

It is written twice: first before any tuning, from the data summaries and the direct
estimates, with the expected recovery at the data's sample size and signal and the range
warnings; then again after the simulation-matched fit, with the fitted parameters, their
standard errors and the fit diagnostics.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from bsvae.calibration.io import ISOFORM_FAMILY, CalibrationData
from bsvae.calibration.reference import KEY_LABELS

MIN_SAMPLES = 50
PC_EXCESS = 0.05          # absolute excess of data over simulated top-PC variance share
PC_RATIO = 1.5

SUMMARY_LABELS = {
    "log_mean_mean": "mean log count (genes)",
    "log_mean_sd": "SD of log count (genes)",
    "libsize_log_sd": "SD of log size factor",
    "disp_level": "log dispersion level",
    "disp_slope": "log dispersion slope",
    "disp_resid_sd": "log dispersion residual SD",
    "knn_r": "top-k neighbour r",
    "within_r": "within-module r",
    "top_share_median": "median top-isoform share",
    "log_top_second_mad": "MAD log(top/second isoform)",
    "pc_var_share": "variance on first 5 PCs",
}
METRIC_LABELS = {"ari_assigned": "assigned-only ARI", "nmi_assigned": "assigned-only NMI",
                 "gene_ari": "gene-level ARI", "split_detection_rate": "switch (split) detection",
                 "false_split_rate": "false splits"}


def _f(v, digits=3) -> str:
    if v is None:
        return "–"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(v):
        return "–"
    return f"{v:.{digits}g}" if abs(v) >= 1000 or abs(v) < 1e-3 and v != 0 else f"{v:.{digits}f}"


def data_warnings(data: CalibrationData, summ: Dict[str, float], tx2gene_given: bool) -> List[str]:
    """Checks that need nothing but the data."""
    w = []
    if data.n_samples < MIN_SAMPLES:
        w.append(f"Only {data.n_samples} samples: module recovery and the isoform scan are unreliable below "
                 f"about {MIN_SAMPLES} samples in every benchmark so far.")
    info = data.info
    if info.get("library_size_min", 0) > 0 and info["library_size_max"] / info["library_size_min"] > 10:
        w.append(f"Library sizes differ more than tenfold ({_f(info['library_size_min'], 3)} to "
                 f"{_f(info['library_size_max'], 3)}); check for failed samples before calibrating.")
    if summ.get("frac_underdispersed", 0.0) > 0.25:
        w.append(f"{100 * summ['frac_underdispersed']:.0f} % of features have less variance than Poisson; "
                 "the input may be normalised or rounded expression rather than raw counts.")
    null = summ.get("knn_r_null", np.nan)
    if np.isfinite(null) and summ["knn_r"] - null < 0.05:
        w.append(f"Co-expression barely exceeds noise at this sample size (top-k neighbour r {summ['knn_r']:.3f} "
                 f"vs {null:.3f} with samples permuted within features): modules will be hard to recover.")
    if not tx2gene_given and data.family != ISOFORM_FAMILY:
        ids = list(data.counts.index[:50])
        if sum(str(i).startswith(("ENST", "ENSMUST")) for i in ids) > 25:
            w.append("Feature IDs look like transcripts but no --tx2gene was given; they were calibrated as "
                     "genes. Pass --tx2gene for the transcript-level family.")
    return w


def fit_warnings(fit, data_summ: Dict[str, float]) -> List[str]:
    w = []
    if not fit.converged:
        w.append(f"The fit did not converge: {fit.message}.")
    mm = fit.mismatch()
    bad = fit.misfits()
    if bad:
        w.append("The fitted simulator does not reproduce " + ", ".join(
            f"{SUMMARY_LABELS.get(k, k)} ({mm[k]:+.1f} MC SD)" for k in bad) + ".")
    for n in fit.at_bounds:
        w.append(f"{n} stopped at a bound ({_f(fit.params[n])}): the summaries ask for a value outside the "
                 "simulator's range.")
    if fit.weakly_identified:
        w.append("Weakly identified by the summaries (the estimate stays near its starting value; read its SE): "
                 + ", ".join(fit.weakly_identified) + ".")
    d, s = data_summ.get("pc_var_share", np.nan), fit.sim_summaries.get("pc_var_share", np.nan)
    if np.isfinite(d) and np.isfinite(s) and d - s > PC_EXCESS and d > PC_RATIO * s:
        w.append(f"The first 5 PCs carry {100 * d:.0f} % of the data's variance but {100 * s:.0f} % in the fitted "
                 "simulation: the data has structure the simulator lacks (batch, cell-type composition, "
                 "technical factors). Pass --covariates, or treat the calibrated signal as an upper bound.")
    return w


def compose_warnings(rep: Dict) -> List[str]:
    groups = rep.get("warning_groups", {})
    rec = list(rep.get("expected_recovery", {}).get("warnings", []))
    if rep.get("recovery_check"):
        # the simulation check was run: drop the advice to run it
        rec = [w.replace("; run with --recovery-reps for a simulation check.", ".") for w in rec]
    return list(groups.get("data", [])) + rec + list(groups.get("fit", []))


def build_report(*, stage: str, inputs: Dict, data: CalibrationData, data_summ: Dict[str, float],
                 direct: Dict[str, float], recovery: Dict, data_warnings: List[str], fixed: Dict,
                 fit=None, fit_warnings: Optional[List[str]] = None, bootstrap_intervals: Optional[Dict] = None,
                 recovery_check: Optional[Dict] = None, config_path: Optional[str] = None) -> Dict:
    from bsvae import __version__ as bsvae_version  # type: ignore[attr-defined]

    rep = {
        "stage": stage,
        "created": datetime.now().isoformat(timespec="seconds"),
        "bsvae_version": str(bsvae_version),
        "inputs": inputs,
        "data": {**data.info, "family": data.family},
        "data_summaries": data_summ,
        "direct_estimates": direct,
        "expected_recovery": recovery,
        "warning_groups": {"data": list(data_warnings), "fit": list(fit_warnings or [])},
        "fixed_parameters": fixed,
        "calibrated_config": config_path,
    }
    if fit is not None:
        rep["fit"] = {
            "converged": fit.converged, "message": fit.message, "iterations": fit.iterations,
            "n_simulations": fit.n_simulations, "params": fit.params, "se": fit.se,
            "isoforms_per_gene": fit.isoforms_per_gene, "weakly_identified": fit.weakly_identified,
            "at_bounds": fit.at_bounds, "sim_summaries": fit.sim_summaries, "target": fit.target,
            "scale": fit.scale, "mismatch_mc_sd": fit.mismatch(), "misfits": fit.misfits(),
            "bootstrap_intervals": bootstrap_intervals,
        }
    if recovery_check is not None:
        rep["recovery_check"] = recovery_check
    rep["warnings"] = compose_warnings(rep)
    return rep


def regrade(rep: Dict, ref, provenance: Dict) -> Dict:
    """Recompute the expected recovery of an existing report against another reference table."""
    from bsvae.calibration.reference import expected_recovery

    rep = dict(rep)
    rep["expected_recovery"] = expected_recovery(rep["data_summaries"], rep["data"]["family"], ref, provenance)
    rep["warnings"] = compose_warnings(rep)
    rep["regraded"] = datetime.now().isoformat(timespec="seconds")
    return rep


def _recovery_md(rec: Dict) -> List[str]:
    lines = []
    if not rec.get("available"):
        lines.append("Not available (see warnings).")
        return lines
    prov = rec.get("provenance", {})
    label = prov.get("label", "custom")
    lines.append(f"From the {rec['k']} benchmarked draws (of {rec['n_draws']}) nearest to this data in sample "
                 "size, co-expression, depth" + (" and isoforms per gene" if "mean_isoforms" in rec.get("ranges", {}) else "")
                 + f": median (10–90 %). Reference: `{label}`, built {prov.get('created', '?')}.")
    if prov.get("notes"):
        lines.append("")
        lines.append(f"Reference notes: {str(prov['notes']).strip()}")
    dn, rn = rec.get("data_n_features"), rec.get("draw_n_features")
    if dn and rn and max(dn / rn, rn / dn) > 1.5:
        lines.append("")
        lines.append(f"The nearest draws were simulated at about {rn:.0f} features and this data has {dn:.0f}; "
                     "recovery also depends on the feature count, so read these as the expectation at the "
                     "draws' size (`--recovery-reps` simulates at this data's parameters).")
    if label == "starter":
        lines.append("")
        lines.append("> The packaged reference is a **starter** table (laptop-size draws, one replicate each). "
                     "Treat these numbers as indicative until it is replaced by the full study.")
    lines.append("")
    metrics = [m for m in METRIC_LABELS if any(m in v for v in rec["methods"].values())]
    lines.append("| method | " + " | ".join(METRIC_LABELS[m] for m in metrics) + " |")
    lines.append("|---|" + "---|" * len(metrics))
    for method, res in sorted(rec["methods"].items()):
        cells = []
        for m in metrics:
            r = res.get(m)
            cells.append("–" if r is None else f"{r['median']:.2f} ({r['q10']:.2f}–{r['q90']:.2f})")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    if rec.get("ranges"):
        lines.append("")
        lines.append("| lookup key | data | benchmarked range |")
        lines.append("|---|---|---|")
        for key, r in rec["ranges"].items():
            val, lo, hi = r["data"], r["min"], r["max"]
            fmt = _f
            if key == "log_n_samples":
                val, lo, hi = np.exp(val), np.exp(lo), np.exp(hi)
                fmt = lambda v: f"{v:.0f}"  # noqa: E731
            flag = "" if r["inside"] else " **outside**"
            lines.append(f"| {KEY_LABELS.get(key, key)} | {fmt(val)}{flag} | {fmt(lo)} – {fmt(hi)} |")
    return lines


def render_markdown(rep: Dict) -> str:
    fit = rep.get("fit")
    data = rep["data"]
    inp = rep["inputs"]
    L = ["# bsvae-calibrate report", ""]
    L.append("**Stage:** " + ("after the simulation-matched fit" if fit else
                              "before tuning (data summaries and direct estimates only)") +
             f" · bsvae {rep['bsvae_version']} · {rep['created']}")
    L.append("")
    L.append("## Input")
    L.append("")
    L.append(f"- counts: `{inp.get('counts')}`" + (f"; tx2gene: `{inp['tx2gene']}`" if inp.get("tx2gene") else ""))
    L.append(f"- family: `{data['family']}`; {data['n_samples']} samples; "
             f"{data['n_features']} features in {data['n_genes']} genes after the filter "
             f"(mean CPM ≥ {data['min_cpm']:g}; {data['n_features_passing_filter']} passed of "
             f"{data['n_input_features']}" + (f"; capped at {data['subsampled_genes']} genes" if data.get("subsampled_genes") else "")
             + (f"; {data['n_unmapped_features']} not in tx2gene" if data.get("n_unmapped_features") else "") + ")")
    L.append(f"- library size: median {_f(data['library_size_median'], 3)}, range "
             f"{_f(data['library_size_min'], 3)} – {_f(data['library_size_max'], 3)}")
    if inp.get("covariates"):
        L.append(f"- covariates regressed from log expression before the co-expression summary: `{inp['covariates']}`")
    L.append("")
    L.append("## Expected recovery before tuning")
    L.append("")
    L.extend(_recovery_md(rep["expected_recovery"]))
    L.append("")
    L.append("## Warnings")
    L.append("")
    L.extend([f"- {w}" for w in rep["warnings"]] or ["- None."])
    L.append("")
    ds = rep["data_summaries"]
    null = ds.get("knn_r_null")
    L.append("## Data summaries")
    L.append("")
    if null is not None and np.isfinite(null):
        L.append(f"Co-expression: top-k neighbour r {ds['knn_r']:.3f}; with samples permuted within features "
                 f"{null:.3f}.")
        L.append("")
    if fit:
        L.append("| summary | data | fitted simulation | mismatch (MC SD) |")
        L.append("|---|---|---|---|")
        for k in list(fit["target"]) + ["pc_var_share"]:
            mm = fit["mismatch_mc_sd"].get(k)
            L.append(f"| {SUMMARY_LABELS.get(k, k)} | {_f(fit['target'].get(k, ds.get(k)))} | "
                     f"{_f(fit['sim_summaries'].get(k))} | {_f(mm, 2) if mm is not None else 'diagnostic'} |")
    else:
        L.append("| summary | data |")
        L.append("|---|---|")
        for k in SUMMARY_LABELS:
            if k in ds:
                L.append(f"| {SUMMARY_LABELS[k]} | {_f(ds[k])} |")
    L.append("")
    L.append("## Parameters")
    L.append("")
    direct = rep["direct_estimates"]
    if fit:
        boot = fit.get("bootstrap_intervals") or {}
        L.append("| parameter | direct (before tuning) | fitted | SE | bootstrap 5–95 % | note |")
        L.append("|---|---|---|---|---|---|")
        for n, v in fit["params"].items():
            note = "; ".join(x for x in ("weakly identified" if n in fit["weakly_identified"] else "",
                                         "at bound" if n in fit["at_bounds"] else "") if x)
            b = boot.get(n)
            L.append(f"| {n} | {_f(direct.get(n))} | {_f(v)} | {_f(fit['se'].get(n))} | "
                     f"{(_f(b[0]) + ' – ' + _f(b[1])) if b else '–'} | {note} |")
        if fit.get("isoforms_per_gene"):
            L.append("")
            L.append(f"`isoforms_per_gene`: {json.dumps(fit['isoforms_per_gene'])} (fitted directly to the "
                     "data's isoforms per gene).")
        L.append("")
        L.append("## Fit")
        L.append("")
        L.append(f"{'Converged' if fit['converged'] else 'Not converged'}: {fit['message']}; "
                 f"{fit['iterations']} iterations, {fit['n_simulations']} simulations.")
    else:
        L.append("Direct estimates: means and spreads read off the data, which the module signal inflates "
                 "(the fit corrects them); the dispersion slope and noise, the signal and the isoform offset "
                 "start at the base config's values.")
        L.append("")
        L.append("| parameter | direct |")
        L.append("|---|---|")
        for n, v in direct.items():
            L.append(f"| {n} | {_f(v)} |")
    L.append("")
    L.append("## Fixed, not fitted")
    L.append("")
    L.append("The calibrated signal is conditional on these settings, which the summaries cannot identify "
             "(taken from the base config; change them with `--base-config` or `--n-modules`): "
             + ", ".join(f"`{k}` = {json.dumps(v)}" for k, v in rep["fixed_parameters"].items()) + ".")
    if rep.get("recovery_check"):
        rc = rep["recovery_check"]
        L.append("")
        L.append("## Recovery at the calibrated parameters (simulation check)")
        L.append("")
        L.append(f"{rc.get('reps')} replicate(s) at {rc.get('n_features')} features, harness defaults, oracle K: "
                 "median (min–max).")
        L.append("")
        L.append("| method | " + " | ".join(METRIC_LABELS[m] for m in rc["metrics"]) + " |")
        L.append("|---|" + "---|" * len(rc["metrics"]))
        for method, res in rc["methods"].items():
            L.append(f"| {method} | " + " | ".join(
                "–" if res.get(m) is None else f"{res[m]['median']:.2f} ({res[m]['min']:.2f}–{res[m]['max']:.2f})"
                for m in rc["metrics"]) + " |")
    if rep.get("calibrated_config"):
        L.append("")
        L.append("## Next")
        L.append("")
        L.append(f"Simulate at the calibrated parameters: `bsvae-simulate generate-grid --config "
                 f"{rep['calibrated_config']} --outdir <dir>`. The config simulates at the calibration's "
                 "sample and feature counts; the fitted signal depends on both and on the fixed settings above.")
    L.append("")
    return "\n".join(L)


def write_report(outdir: str | Path, rep: Dict) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "report.json").write_text(json.dumps(rep, indent=2, default=_json_default), encoding="utf-8")
    (outdir / "report.md").write_text(render_markdown(rep), encoding="utf-8")


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


__all__ = ["build_report", "compose_warnings", "data_warnings", "fit_warnings", "regrade", "render_markdown",
           "write_report"]
