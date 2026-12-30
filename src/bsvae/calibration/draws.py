"""
Plausible parameter draws for benchmark studies.

The box of each calibrated parameter is spanned by one or more fits (``report.json`` of
``bsvae-calibrate fit``, for example one per tissue or brain region): their fitted values,
+-2 standard errors and bootstrap intervals, widened by ``widen`` times the box width (at
least a per-parameter minimum width).  Parameters the data cannot identify (module count,
null fraction, factor correlation, overlap, switching) get ranges from ``DEFAULT_VARY``,
overridden by ``vary``.  Draws are a Latin hypercube over the box, with sample sizes
assigned in balanced rotation.

The output is an ordinary scenario config with one ``stress`` entry per draw
(``draw_000`` ...), so ``bsvae-simulate generate-grid`` and ``bsvae-benchmark run`` use it
unchanged.  As with every config, the generator block itself is also run once as the
scenario ``S001__`` (labelled ``base`` in a reference).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from bsvae.calibration.fit import BOUNDS, CALIBRATED_FIXED, mean_isoforms, params_for
from bsvae.calibration.io import GENE_FAMILY, ISOFORM_FAMILY

DEFAULT_VARY: Dict[str, Dict[str, Tuple[float, float]]] = {
    GENE_FAMILY: {"n_modules": (8, 30), "null_fraction": (0.0, 0.2), "factor_corr": (0.0, 0.3),
                  "overlap_rate": (0.0, 0.2)},
    ISOFORM_FAMILY: {"n_modules": (8, 24), "null_fraction": (0.05, 0.25), "factor_corr": (0.0, 0.4),
                     "switch_rate": (0.05, 0.3), "alpha": (0.5, 1.0)},
}
INTEGER_KEYS = {"n_modules"}
VARY_BOUNDS = {"n_modules": (2, 200), "null_fraction": (0.0, 0.9), "factor_corr": (0.0, 0.95),
               "overlap_rate": (0.0, 0.9), "switch_rate": (0.0, 1.0), "alpha": (0.0, 1.0),
               "isoforms_p": (0.05, 0.99)}
MIN_WIDTH = {"baseline_log_mean": 0.5, "baseline_log_sd": 0.2, "libsize_log_sd": 0.1,
             "dispersion_intercept": 0.5, "dispersion_slope": 0.1, "dispersion_sd": 0.2,
             "signal_scale": 0.4, "dominant_isoform_frac": 0.1, "iso_offset_sd": 0.2, "isoforms_p": 0.1}


def parse_vary(items: Optional[Sequence[str]]) -> Dict[str, Tuple[float, float]]:
    """``["key=lo:hi", ...]`` (``key=v`` fixes the key)."""
    out: Dict[str, Tuple[float, float]] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--vary expects key=lo:hi, got {item!r}")
        key, rng = item.split("=", 1)
        parts = rng.split(":")
        if len(parts) == 1:
            lo = hi = float(parts[0])
        elif len(parts) == 2:
            lo, hi = float(parts[0]), float(parts[1])
        else:
            raise ValueError(f"--vary expects key=lo:hi, got {item!r}")
        if hi < lo:
            raise ValueError(f"--vary {key}: upper bound below lower bound")
        out[key.strip()] = (lo, hi)
    return out


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """n points in [0, 1]^d, one per stratum in every dimension."""
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


def box_from_fits(reports: Sequence[Dict], widen: float = 0.25) -> Dict[str, Tuple[float, float]]:
    """Per-parameter box spanned by fitted values, +-2 SE and bootstrap intervals, widened."""
    if not reports:
        return {}
    family = reports[0]["data"]["family"]
    if any(r["data"]["family"] != family for r in reports):
        raise ValueError("All fits given to draws must be of the same family")
    names = params_for(family) + (["isoforms_p"] if family == ISOFORM_FAMILY else [])
    box = {}
    for n in names:
        vals = []
        for r in reports:
            fit = r.get("fit")
            if fit is None:
                raise ValueError("draws needs fitted reports (run bsvae-calibrate fit without --report-only)")
            if n == "isoforms_p":
                vals.append(float(fit["isoforms_per_gene"]["p"]))
                continue
            v = float(fit["params"][n])
            se = fit.get("se", {}).get(n)
            vals.append(v)
            if se is not None and np.isfinite(se):
                vals.extend([v - 2 * se, v + 2 * se])
            b = (fit.get("bootstrap_intervals") or {}).get(n)
            if b:
                vals.extend(b)
        lo, hi = float(min(vals)), float(max(vals))
        width = max(hi - lo, MIN_WIDTH.get(n, 0.1))
        mid = 0.5 * (lo + hi)
        lo, hi = mid - 0.5 * width * (1 + 2 * widen), mid + 0.5 * width * (1 + 2 * widen)
        blo, bhi = BOUNDS.get(n, VARY_BOUNDS.get(n, (-np.inf, np.inf)))
        box[n] = (float(max(lo, blo)), float(min(hi, bhi)))
    return box


def make_draws(family: str, base_config: Dict, box: Dict[str, Tuple[float, float]], *, n: int,
               n_samples: Sequence[int], n_features: int, seed: int = 13,
               vary: Optional[Dict[str, Tuple[float, float]]] = None,
               max_isoforms: Optional[int] = None) -> Tuple[Dict, pd.DataFrame]:
    """A scenario config with ``n`` draws as stress entries, and the table of draws."""
    rng = np.random.default_rng(int(seed))
    ranges = dict(box)
    for k, v in DEFAULT_VARY[family].items():
        ranges.setdefault(k, v)
    for k, v in (vary or {}).items():
        ranges[k] = v
    keys = sorted(ranges)
    U = latin_hypercube(int(n), len(keys), rng)
    sizes = [int(n_samples[i % len(n_samples)]) for i in rng.permutation(int(n))]

    gen = copy.deepcopy(base_config.get("generator", {}))
    gen.update(CALIBRATED_FIXED)
    gen["family"] = family
    gen["truth_edge_top_k"] = int(gen.get("truth_edge_top_k", 25))
    iso_max = None
    if family == ISOFORM_FAMILY:
        # the isoform family is sized by genes: each draw gets the gene count whose expected
        # transcript count is n_features
        from bsvae.simulation.scenario import ISOFORM_GENERATOR_DEFAULTS

        gen.pop("n_features", None)
        gen.setdefault("isoforms_per_gene", copy.deepcopy(ISOFORM_GENERATOR_DEFAULTS["isoforms_per_gene"]))
        iso_max = int(max_isoforms or dict(gen["isoforms_per_gene"]).get("max", 6))
        gen["n_genes"] = max(50, int(round(int(n_features) / mean_isoforms(gen["isoforms_per_gene"]))))
    else:
        gen.pop("n_genes", None)
        gen["n_features"] = int(n_features)
    stress, rows = [], []
    for i in range(int(n)):
        entry = {"name": f"draw_{i:03d}", "n_samples": sizes[i]}
        for j, k in enumerate(keys):
            lo, hi = ranges[k]
            val = lo + U[i, j] * (hi - lo)
            entry[k] = int(round(val)) if k in INTEGER_KEYS else round(float(val), 4)
        if family == ISOFORM_FAMILY:
            p = entry.pop("isoforms_p", None)
            if p is not None:
                entry["isoforms_per_gene"] = {"dist": "geometric", "p": float(p), "min": 1, "max": iso_max}
            entry["n_genes"] = max(50, int(round(int(n_features) / mean_isoforms(
                entry.get("isoforms_per_gene", gen["isoforms_per_gene"])))))
        stress.append(entry)
        row = {"draw": entry["name"], **{k: v for k, v in entry.items() if k not in ("name", "isoforms_per_gene")}}
        if "isoforms_per_gene" in entry:
            row["isoforms_p"] = entry["isoforms_per_gene"]["p"]
        rows.append(row)
    cfg = {
        "version": 2,
        "base_seed": int(seed),
        "reps": 1,
        "generator": gen,
        "grid": {},
        "stress": stress,
        "outputs": {"emit_wgcna_matrix": True, "emit_gnvae_folds": False, "gnvae_n_folds": 10, "emit_counts": True},
        "draws": {"n": int(n), "seed": int(seed), "ranges": {k: list(v) for k, v in ranges.items()},
                  "n_samples": [int(s) for s in n_samples], "n_features": int(n_features)},
    }
    return cfg, pd.DataFrame(rows)


def write_draws(cfg: Dict, table: pd.DataFrame, out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tsv = out.with_name(out.stem + "_draws.tsv")
    table.to_csv(tsv, sep="\t", index=False)
    return tsv


__all__ = ["DEFAULT_VARY", "box_from_fits", "latin_hypercube", "make_draws", "parse_vary", "write_draws"]
