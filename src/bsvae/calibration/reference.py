"""
Recovery reference: benchmark results over plausible parameter draws, looked up by the
data summaries a user's matrix has before any tuning.

A reference is a long table with one row per (source, scenario, replicate, method): the
draw's simulator parameters, the summaries of its simulated counts (computed by
:func:`bsvae.calibration.summaries.summarize`, so they are comparable with a user's data)
and the recovery metrics of ``bsvae-benchmark run``.  ``source`` labels the benchmark
directory a row came from: scenario ids restart in every benchmark (``S001__draw_000``
...), so a draw is identified by (source, scenario_id, rep), never by the scenario id
alone.  A JSON file next to it records its provenance.  The packaged table lives in
``bsvae/calibration/data``.

Lookup: the k nearest draws of the same family in standardised (log n_samples, knn_r,
log_mean_mean[, mean_isoforms]) give the median and 10-90 % range of each metric.  The
data is outside the benchmarked range when a key lies outside the draws' min-max, or when
its nearest draw is farther than the 95th percentile of the draws' own nearest-neighbour
distances.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from bsvae.calibration.io import ISOFORM_FAMILY
from bsvae.calibration.summaries import SUMMARY_SETTINGS, summarize

logger = logging.getLogger(__name__)

LOOKUP_KEYS = {
    "nb_latent_modules": ["log_n_samples", "knn_r", "log_mean_mean"],
    "nb_isoform_modules": ["log_n_samples", "knn_r", "log_mean_mean", "mean_isoforms"],
}
KEY_LABELS = {"log_n_samples": "samples", "knn_r": "top-k neighbour r", "log_mean_mean": "mean log count",
              "mean_isoforms": "isoforms per gene"}
METRICS = ["ari_assigned", "nmi_assigned", "gene_ari", "split_detection_rate", "false_split_rate"]
SUMMARY_COLUMNS = ["n_samples", "n_features", "n_genes", "log_n_samples", "log_mean_mean", "log_mean_sd",
                   "libsize_log_sd", "disp_level", "disp_slope", "disp_resid_sd", "knn_r", "pc_var_share",
                   "mean_isoforms", "top_share_median", "log_top_second_mad"]
PARAM_COLUMNS = ["n_samples", "n_modules", "signal_scale", "baseline_log_mean", "baseline_log_sd",
                 "libsize_log_sd", "dispersion_intercept", "dispersion_slope", "dispersion_sd",
                 "null_fraction", "factor_corr", "overlap_rate", "switch_rate", "alpha",
                 "dominant_isoform_frac", "iso_offset_sd", "isoforms_p"]

PACKAGED_TABLE = "recovery_reference.tsv"
PACKAGED_PROVENANCE = "recovery_reference.json"


def packaged_reference_path() -> Path:
    return Path(str(resources.files("bsvae.calibration").joinpath("data", PACKAGED_TABLE)))


def load_reference(path: Optional[str | Path] = None) -> Tuple[Optional[pd.DataFrame], Dict]:
    """The reference table and its provenance (``(None, {})`` when no table is available)."""
    p = Path(path) if path is not None else packaged_reference_path()
    if not p.exists():
        return None, {}
    df = pd.read_csv(p, sep="\t")
    if "source" in df:
        # source labels are directory names: read them as written, so that "01" and "1" stay two sources
        # and "NA" stays a label. Only switching the missing-value filter off does that on every pandas
        # (a dtype keeps mapping "NA" to missing, and so does a converter from pandas 3), and the filter
        # is per read, so the column is read on its own.
        df["source"] = pd.read_csv(p, sep="\t", usecols=["source"], dtype=str, na_filter=False)["source"]
    if "source" not in df and df.duplicated(["family", "scenario_id", "rep", "method"]).any():
        logger.warning("%s has no source column and repeats (scenario_id, rep, method): it was combined from "
                       "several benchmark directories whose scenario ids collide, so recovery scores are "
                       "matched to the wrong draws. Rebuild it with `bsvae-calibrate build-reference`.", p)
    prov_path = p.with_suffix(".json")
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    prov.setdefault("path", str(p))
    return df, prov


def identity_columns(ref: pd.DataFrame) -> List[str]:
    """The columns that identify one simulated draw (tables built before ``source`` existed lack it)."""
    return (["source"] if "source" in ref.columns else []) + ["scenario_id", "rep"]


def _draw_table(ref: pd.DataFrame, family: str) -> pd.DataFrame:
    sub = ref[ref["family"] == family]
    keys, ident = LOOKUP_KEYS[family], identity_columns(ref)
    return sub.drop_duplicates(ident)[ident + keys].dropna(subset=keys).reset_index(drop=True)


def expected_recovery(summaries: Dict[str, float], family: str, ref: Optional[pd.DataFrame],
                      provenance: Optional[Dict] = None, k: int = 10) -> Dict:
    """Expected recovery at the data's summaries, with range warnings (see module docstring)."""
    out: Dict = {"available": False, "provenance": provenance or {}, "warnings": [], "methods": {}}
    if ref is None or ref.empty or family not in set(ref["family"]):
        out["warnings"].append("No recovery reference for this family is available, so expected recovery "
                               "cannot be shown; run with --recovery-reps for a simulation check.")
        return out
    keys = LOOKUP_KEYS[family]
    draws = _draw_table(ref, family)
    q = np.array([float(summaries.get(kk, np.nan)) for kk in keys])
    if not np.all(np.isfinite(q)) or len(draws) < 3:
        out["warnings"].append("The reference has too few draws, or the data summaries are not finite.")
        return out
    X = draws[keys].values.astype(float)
    sd = X.std(axis=0, ddof=1)
    sd[sd <= 0] = 1.0
    Z, zq = (X - X.mean(axis=0)) / sd, (q - X.mean(axis=0)) / sd
    dist = np.sqrt(((Z - zq) ** 2).sum(axis=1))
    kk = int(min(k, len(draws)))
    nn = np.argsort(dist)[:kk]
    # The draws' own nearest-neighbour distances calibrate "far".
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(D, np.inf)
    nn_ref = D.min(axis=1)
    far = float(np.quantile(nn_ref, 0.95))

    ranges = {}
    for j, key in enumerate(keys):
        lo, hi = float(X[:, j].min()), float(X[:, j].max())
        ranges[key] = {"data": float(q[j]), "min": lo, "max": hi, "inside": bool(lo <= q[j] <= hi)}
        if not lo <= q[j] <= hi:
            val, a, b = q[j], lo, hi
            if key == "log_n_samples":
                val, a, b = np.exp(val), np.exp(lo), np.exp(hi)
            out["warnings"].append(
                f"{KEY_LABELS.get(key, key)} = {val:.3g} is outside the benchmarked range [{a:.3g}, {b:.3g}]; "
                "expected recovery is extrapolated.")
    out["ranges"] = ranges
    out["nearest_distance"] = float(dist[nn[0]])
    out["far_threshold"] = far
    if dist[nn[0]] > far:
        out["warnings"].append(
            f"The data's nearest benchmarked draw is {dist[nn[0]]:.2f} standardised units away, beyond the "
            f"95th percentile of the reference's own spacing ({far:.2f}): no benchmarked setting resembles "
            "this data closely.")

    ident = identity_columns(ref)
    rows = ref[(ref["family"] == family)].merge(draws.iloc[nn][ident], on=ident)
    for method, grp in rows.groupby("method"):
        res = {}
        for m in METRICS:
            if m in grp and grp[m].notna().any():
                v = grp[m].dropna().values.astype(float)
                res[m] = {"median": float(np.median(v)), "q10": float(np.quantile(v, 0.1)),
                          "q90": float(np.quantile(v, 0.9)), "n": int(v.size)}
        out["methods"][str(method)] = res
    if "n_features" in rows and rows["n_features"].notna().any():
        out["draw_n_features"] = float(rows["n_features"].median())
    if np.isfinite(summaries.get("n_features", np.nan)):
        out["data_n_features"] = float(summaries["n_features"])
    out["available"] = True
    out["k"] = kk
    out["n_draws"] = int(len(draws))
    return out


# ---------------------------------------------------------------------------
# Building a reference from benchmark runs
# ---------------------------------------------------------------------------

def _flatten_params(params: Dict) -> Dict:
    row = {c: params.get(c, np.nan) for c in PARAM_COLUMNS if c != "isoforms_p"}
    iso = params.get("isoforms_per_gene")
    row["isoforms_p"] = float(iso.get("p", np.nan)) if isinstance(iso, dict) else np.nan
    return row


def _draw_name(scenario_id: str) -> str:
    parts = scenario_id.split("__", 1)
    return parts[1] if len(parts) == 2 and parts[1] else "base"


def scenario_rows(bench_dir: str | Path, seed: int = 0) -> List[Dict]:
    """Parameters and data summaries of every scenario replicate in a benchmark output directory."""
    bench_dir = Path(bench_dir)
    rows = []
    for meta_path in sorted(bench_dir.glob("scenarios/*/rep_*/metadata.json")):
        run_dir = meta_path.parent
        meta = json.loads(meta_path.read_text())
        params = meta.get("parameters", {})
        counts_path = run_dir / "expr" / "counts_features_x_samples.tsv.gz"
        if not counts_path.exists():
            logger.warning("%s has no counts file; skipped", run_dir)
            continue
        counts = pd.read_csv(counts_path, sep="\t", index_col=0)
        gi = None
        family = str(params.get("family", "nb_latent_modules"))
        t2g_path = run_dir / "truth" / "tx2gene.tsv"
        if family == ISOFORM_FAMILY and t2g_path.exists():
            t2g = pd.read_csv(t2g_path, sep="\t").set_index("transcript_id")["gene_id"]
            gi = np.unique(t2g.reindex(counts.index.astype(str)).values.astype(str), return_inverse=True)[1]
        summ = summarize(counts.values, gi, seed=seed)
        row = {"family": family, "scenario_id": meta["scenario_id"], "rep": int(meta["rep"]),
               "draw": _draw_name(meta["scenario_id"]), **_flatten_params(params)}
        row.update({f"{c}": summ.get(c, np.nan) for c in SUMMARY_COLUMNS})
        # the planted parameter and the data summary share a name (n_samples, libsize_log_sd):
        # the summary wins, the planted value is kept with a prefix
        for c in ("n_samples", "libsize_log_sd"):
            row[f"param_{c}"] = params.get(c, np.nan)
        rows.append(row)
    return rows


def _source_labels(bench_dirs: Sequence[str | Path]) -> List[str]:
    """A distinct label per benchmark directory: its name, with parent directories where names repeat."""
    paths = [Path(d).resolve() for d in bench_dirs]
    repeated = sorted({str(p) for p in paths if paths.count(p) > 1})
    if repeated:
        raise ValueError(f"Benchmark directory given more than once: {', '.join(repeated)}")
    depth = [1] * len(paths)
    while True:
        labels = ["/".join(p.parts[-k:]) for p, k in zip(paths, depth)]
        clash = [i for i, lab in enumerate(labels) if labels.count(lab) > 1 and depth[i] < len(paths[i].parts)]
        if not clash:
            return labels
        for i in clash:
            depth[i] += 1


def build_reference(bench_dirs: Sequence[str | Path], out: str | Path, *, label: str = "custom",
                    methods: Optional[Iterable[str]] = None, notes: str = "") -> pd.DataFrame:
    """Join scenario summaries with ``results.tsv`` metrics (mean over method seeds) into a reference.

    Every row carries the ``source`` label of its benchmark directory, so draws of different
    directories stay apart although their scenario ids repeat.
    """
    parts = []
    sources = _source_labels(bench_dirs)
    for d, source in zip(bench_dirs, sources):
        d = Path(d)
        res_path = d / "results.tsv"
        if not res_path.exists():
            raise FileNotFoundError(f"{res_path} not found (is {d} a bsvae-benchmark run directory?)")
        res = pd.read_csv(res_path, sep="\t")
        if "status" in res:
            res = res[res["status"].fillna("ok") == "ok"]
        if methods is not None:
            res = res[res["method"].isin(list(methods))]
        metric_cols = [m for m in METRICS if m in res]
        agg = res.groupby(["scenario_id", "rep", "method"], as_index=False)[metric_cols].mean()
        scen = pd.DataFrame(scenario_rows(d))
        if scen.empty:
            raise ValueError(f"No scenario replicates with counts under {d}/scenarios")
        part = scen.merge(agg, on=["scenario_id", "rep"], how="inner")
        part.insert(1, "source", source)
        parts.append(part)
    ref = pd.concat(parts, ignore_index=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(out, sep="\t", index=False)
    from bsvae import __version__ as bsvae_version  # type: ignore[attr-defined]

    prov = {
        "label": label,
        "created": date.today().isoformat(),
        "bsvae_version": str(bsvae_version),
        "sources": sources,
        "families": {f: int(ref[ref["family"] == f].drop_duplicates(identity_columns(ref)).shape[0])
                     for f in sorted(ref["family"].unique())},
        "methods": sorted(ref["method"].unique().tolist()),
        "metrics": [m for m in METRICS if m in ref],
        "lookup_keys": LOOKUP_KEYS,
        "summary_settings": SUMMARY_SETTINGS,
        "notes": notes,
    }
    out.with_suffix(".json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return ref


__all__ = ["LOOKUP_KEYS", "METRICS", "build_reference", "expected_recovery", "identity_columns",
           "load_reference", "packaged_reference_path", "scenario_rows"]
