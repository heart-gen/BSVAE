"""
bsvae-calibrate — fit the count simulator to real data and report expected recovery.

Usage
-----
bsvae-calibrate fit --counts counts.tsv.gz [--tx2gene tx2gene.tsv] --outdir cal/
bsvae-calibrate report --fit-dir cal/ [--reference ref.tsv]
bsvae-calibrate draws --fits cal_a cal_b --n 200 --out draws.json
bsvae-calibrate build-reference --bench-dir bench/ --out ref.tsv
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from bsvae.cli._common import read_id_file, setup_logging

# Generator keys the summaries cannot identify; the fitted signal is conditional on them.
FIXED_KEYS = ("module_size_distribution", "null_fraction", "factor_corr", "overlap_rate", "hub_fraction",
              "hub_multiplier", "switch_rate", "alpha", "usage_rate", "normalization")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bsvae-calibrate", description=__doc__.split("Usage")[0].strip())
    subs = p.add_subparsers(dest="command", required=True)

    f = subs.add_parser("fit", help="Fit the simulator to a raw count matrix and write the report.")
    f.add_argument("--counts", required=True,
                   help="Raw counts: features x samples for CSV/TSV/GCT (gzipped or not) and HDF5; "
                        ".h5ad keeps AnnData's samples x features layout (transposed on load).")
    f.add_argument("--tx2gene", default=None,
                   help="Transcript-to-gene mapping (TSV/CSV). With it, transcripts are calibrated in the "
                        "nb_isoform_modules family (or summed to genes with --family nb_latent_modules).")
    f.add_argument("--keep-tx-version", action="store_true", default=False,
                   help="Do not strip version suffixes when matching tx2gene to feature IDs.")
    f.add_argument("--samples", default=None, help="Use these samples only (file with one sample id per line).")
    f.add_argument("--exclude-samples", default=None, help="Drop these samples (file with one sample id per line).")
    f.add_argument("--max-samples", type=int, default=None,
                   help="Seeded random subset of at most this many samples (default: all).")
    f.add_argument("--family", choices=["auto", "nb_latent_modules", "nb_isoform_modules"], default="auto",
                   help="Simulator family (default: auto, the isoform family when --tx2gene is given).")
    f.add_argument("--min-cpm", type=float, default=1.0,
                   help="Keep features with mean CPM at least this, at the simulated level (default: 1.0).")
    f.add_argument("--max-genes", type=int, default=5000,
                   help="Cap on genes, by a seeded random subset of whole genes (default: 5000).")
    f.add_argument("--base-config", default=None,
                   help="Scenario config whose generator supplies the keys that are not fitted "
                        "(default: the family's bsvae-simulate init-config starter).")
    f.add_argument("--n-modules", type=int, default=None,
                   help="Module count of the calibration simulations (default: the base config's).")
    f.add_argument("--covariates", default=None,
                   help="Sample covariates (TSV/CSV, samples x covariates, first column = sample id), "
                        "regressed from log expression before the co-expression summaries.")
    f.add_argument("--covariate-columns", default=None, help="Comma list of covariate columns (default: all).")
    f.add_argument("--target-r", type=float, default=None,
                   help="Match the simulated within-module Pearson r to this value instead of the data's "
                        "top-k neighbour correlation (the old calibrate_nb_from_gtex.py behaviour).")
    f.add_argument("--sim-reps", type=int, default=2,
                   help="Simulated replicates averaged per evaluation (default: 2).")
    f.add_argument("--max-iter", type=int, default=20, help="Maximum fit iterations (default: 20).")
    f.add_argument("--tol", type=float, default=0.5,
                   help="Stop when every fitted summary is within this many Monte Carlo SDs (default: 0.5).")
    f.add_argument("--bootstrap", type=int, default=0,
                   help="Sample bootstraps for parameter intervals (linearised; default: 0).")
    f.add_argument("--reference", default=None,
                   help="Recovery reference table (default: the packaged table).")
    f.add_argument("--report-only", action="store_true", default=False,
                   help="Write the pre-tuning report (data summaries, direct estimates, expected recovery, "
                        "warnings) and stop before the simulation-matched fit.")
    f.add_argument("--recovery-reps", type=int, default=0,
                   help="Also simulate this many replicates at the calibrated parameters and run the methods "
                        "on them (default: 0, off).")
    f.add_argument("--recovery-methods", default="bsvae",
                   help="Comma list of methods for --recovery-reps (default: bsvae).")
    f.add_argument("--recovery-features", type=int, default=2000,
                   help="Feature count of the --recovery-reps simulations (default: 2000).")
    f.add_argument("--seed", type=int, default=13, help="Seed (default: 13).")
    f.add_argument("--outdir", required=True)
    f.add_argument("--no-cuda", action="store_true", default=False)
    f.add_argument("--log-level", default="info")

    r = subs.add_parser("report", help="Re-grade an existing fit against another recovery reference.")
    r.add_argument("--fit-dir", required=True, help="Output directory of bsvae-calibrate fit.")
    r.add_argument("--reference", default=None, help="Reference table (default: the packaged table).")
    r.add_argument("--log-level", default="info")

    d = subs.add_parser("draws", help="Sample plausible parameter draws as a scenario config.")
    d.add_argument("--fits", nargs="*", default=[],
                   help="Output directories of bsvae-calibrate fit (one per dataset, tissue or region).")
    d.add_argument("--family", choices=["nb_latent_modules", "nb_isoform_modules"], default=None,
                   help="Family when no --fits are given.")
    d.add_argument("--base-config", default=None,
                   help="Base scenario config (default: the first fit's calibrated config, else the family starter).")
    d.add_argument("--n", type=int, default=200, help="Number of draws (default: 200).")
    d.add_argument("--n-samples", default="100,150,300,500",
                   help="Comma list of sample sizes, assigned in balanced rotation (default: 100,150,300,500).")
    d.add_argument("--n-features", type=int, default=1500, help="Features per draw (default: 1500).")
    d.add_argument("--widen", type=float, default=0.25,
                   help="Widen the fitted box by this fraction of its width on each side (default: 0.25).")
    d.add_argument("--vary", action="append", default=[],
                   help="key=lo:hi range for any generator key (repeatable); key=v fixes it.")
    d.add_argument("--seed", type=int, default=13, help="Seed (default: 13).")
    d.add_argument("--out", required=True, help="Output scenario config (JSON); a _draws.tsv is written beside it.")
    d.add_argument("--log-level", default="info")

    b = subs.add_parser("build-reference", help="Build a recovery reference from bsvae-benchmark run outputs.")
    b.add_argument("--bench-dir", action="append", required=True,
                   help="bsvae-benchmark run output directory (repeatable).")
    b.add_argument("--out", required=True, help="Reference table (TSV); provenance JSON is written beside it.")
    b.add_argument("--label", default="custom", help="Provenance label (default: custom).")
    b.add_argument("--methods", default=None, help="Comma list of methods to keep (default: all).")
    b.add_argument("--notes", default="", help="Free-text provenance note.")
    b.add_argument("--log-level", default="info")
    return p


def parse_args(argv=None):
    return build_parser().parse_args(argv)


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------

def _base_config(path: Optional[str], family: str) -> Dict:
    from bsvae.simulation.scenario import (DEFAULT_CONFIG, ISOFORM_GENERATOR_DEFAULTS, ISOFORM_STARTER_CONFIG,
                                           load_config)

    if path:
        cfg = load_config(path)
    else:
        cfg = copy.deepcopy(ISOFORM_STARTER_CONFIG if family == "nb_isoform_modules" else DEFAULT_CONFIG)
    gen = dict(cfg.get("generator", {}))
    if family == "nb_isoform_modules":
        gen = {**ISOFORM_GENERATOR_DEFAULTS, **gen}
    gen["family"] = family
    cfg["generator"] = gen
    return cfg


def _observation_warnings(base_gen: Dict) -> List[str]:
    """Say so when the base config enables confounding or dropout, which the fit switches off."""
    from bsvae.calibration.fit import FIT_OBSERVATION

    changed = {k: base_gen[k] for k, v in FIT_OBSERVATION.items() if str(base_gen.get(k, v)) != v}
    if not changed:
        return []
    return ["The base config sets " + ", ".join(f"{k} = {v}" for k, v in changed.items()) + "; the calibration "
            "simulates without batch confounding or dropout, so the fit and calibrated_config.json use "
            + ", ".join(f"{k} = {v}" for k, v in FIT_OBSERVATION.items()) + ". Add them back as grid or "
            "stress entries of the calibrated config to benchmark with them."]


def _design(path: Optional[str], columns: Optional[str], samples: List[str]) -> Optional[np.ndarray]:
    if not path:
        return None
    from bsvae.utils.preprocess import design_matrix

    sep = "," if path.lower().endswith((".csv", ".csv.gz")) else "\t"
    cov = pd.read_csv(path, sep=sep, index_col=0)
    cov.index = cov.index.astype(str)
    missing = [s for s in samples if s not in cov.index]
    if missing:
        raise ValueError(f"{len(missing)} samples have no covariate row (e.g. {missing[:3]})")
    cols = [c.strip() for c in columns.split(",")] if columns else None
    return design_matrix(cov.loc[samples], cols).values.astype(np.float64)


def _bootstrap_intervals(boot: Optional[List[Dict[str, float]]]) -> Optional[Dict[str, List[float]]]:
    if not boot:
        return None
    df = pd.DataFrame(boot)
    return {c: [float(df[c].quantile(0.05)), float(df[c].quantile(0.95))] for c in df.columns}


def calibrated_config(fit, base_cfg: Dict, data, inputs: Dict) -> Dict:
    """A scenario config that simulates at the calibrated parameters and the calibration's dimensions."""
    from bsvae.calibration.fit import CALIBRATED_FIXED, FIT_OBSERVATION

    gen = copy.deepcopy(base_cfg["generator"])
    gen.update(CALIBRATED_FIXED)
    gen["eta_clip"] = float(fit.generator.get("eta_clip", CALIBRATED_FIXED["eta_clip"]))
    # the observation model the fit simulated, not the base config's
    gen.update({k: fit.generator.get(k, v) for k, v in FIT_OBSERVATION.items()})
    gen.update({k: round(float(v), 4) for k, v in fit.params.items()})
    gen["family"] = data.family
    gen["n_modules"] = int(fit.generator["n_modules"])
    if data.family == "nb_isoform_modules":
        gen["n_genes"] = int(data.n_genes)
        gen.pop("n_features", None)
        gen["isoforms_per_gene"] = fit.isoforms_per_gene
    else:
        gen["n_features"] = int(data.n_features)
    gen.pop("n_samples", None)
    cfg = {
        "version": int(base_cfg.get("version", 2)),
        "base_seed": int(base_cfg.get("base_seed", 13)),
        "reps": int(base_cfg.get("reps", 5)),
        "generator": gen,
        "grid": {"n_samples": [int(data.n_samples)]},
        "stress": [],
        "outputs": base_cfg.get("outputs", {"emit_wgcna_matrix": True, "emit_gnvae_folds": False}),
        "calibration": {"report": "report.json", "family": data.family, **{k: v for k, v in inputs.items() if v}},
    }
    return cfg


def _recovery_check(cfg: Dict, data, args, logger) -> Dict:
    from bsvae.benchmark.harness import run_grid
    from bsvae.calibration.reference import METRICS
    from bsvae.utils.helpers import get_device

    rc = copy.deepcopy(cfg)
    gen = rc["generator"]
    if data.family == "nb_isoform_modules":
        mean_iso = data.n_features / max(1, data.n_genes)
        gen["n_genes"] = int(min(data.n_genes, max(50, round(args.recovery_features / mean_iso))))
        n_feat = int(round(gen["n_genes"] * mean_iso))
    else:
        gen["n_features"] = int(min(data.n_features, args.recovery_features))
        n_feat = gen["n_features"]
    rc["reps"] = int(args.recovery_reps)
    rc["outputs"] = {"emit_wgcna_matrix": True, "emit_gnvae_folds": False, "emit_counts": True}
    methods = [m.strip() for m in args.recovery_methods.split(",") if m.strip()]
    logger.info("Recovery check: %d replicate(s), methods %s, about %d features", rc["reps"], methods, n_feat)
    df = run_grid(rc, Path(args.outdir) / "recovery_check", methods=methods, reps=rc["reps"], seeds=[0],
                  device=get_device(not args.no_cuda))
    out = {"reps": int(args.recovery_reps), "n_features": n_feat, "metrics": [], "methods": {}}
    if df.empty:
        return out
    ok = df[df["status"] == "ok"] if "status" in df else df
    metrics = [m for m in METRICS if m in ok and ok[m].notna().any()]
    out["metrics"] = metrics
    for method, grp in ok.groupby("method"):
        out["methods"][str(method)] = {
            m: {"median": float(grp[m].median()), "min": float(grp[m].min()), "max": float(grp[m].max())}
            for m in metrics if grp[m].notna().any()}
    return out


def run_fit(args) -> int:
    logger = setup_logging(args.log_level, name="bsvae.calibrate")
    from bsvae.calibration.fit import calibrate, direct_estimates
    from bsvae.calibration.io import prepare, read_counts, read_header, select_samples
    from bsvae.calibration.reference import expected_recovery, load_reference
    from bsvae.calibration.report import build_report, data_warnings, fit_warnings, write_report
    from bsvae.calibration.summaries import summarize

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    header = read_header(args.counts)
    keep = read_id_file(args.samples) if args.samples else None
    drop = read_id_file(args.exclude_samples) if args.exclude_samples else None
    samples = select_samples(header, keep, drop, args.max_samples, args.seed)
    logger.info("Reading %d of %d samples from %s", len(samples), len(header), args.counts)
    counts = read_counts(args.counts, samples)

    tx2gene = None
    if args.tx2gene:
        from bsvae.utils.hierarchy import load_tx2gene
        tx2gene = load_tx2gene(path=args.tx2gene, feature_ids=list(counts.index), keep_version=args.keep_tx_version,
                               logger=logger)
    data = prepare(counts, tx2gene, family=args.family, min_cpm=args.min_cpm, max_genes=args.max_genes,
                   seed=args.seed, keep_version=args.keep_tx_version)
    del counts
    logger.info("Calibration data: family %s, %d features in %d genes x %d samples",
                data.family, data.n_features, data.n_genes, data.n_samples)
    design = _design(args.covariates, args.covariate_columns, list(data.counts.columns))
    summ = summarize(data.counts.values, data.gene_of_feature, design=design, null=True, seed=args.seed)

    base_cfg = _base_config(args.base_config, data.family)
    base_gen = base_cfg["generator"]
    n_modules = int(args.n_modules or base_gen.get("n_modules", 20))
    direct = direct_estimates(summ, data.family, base_gen)
    ref, prov = load_reference(args.reference)
    recovery = expected_recovery(summ, data.family, ref, prov)
    d_warn = data_warnings(data, summ, tx2gene is not None) + _observation_warnings(base_gen)
    fixed = {"n_modules": n_modules, **{k: base_gen[k] for k in FIXED_KEYS if k in base_gen}}
    inputs = {"counts": args.counts, "tx2gene": args.tx2gene, "samples": args.samples,
              "exclude_samples": args.exclude_samples, "max_samples": args.max_samples,
              "covariates": args.covariates, "base_config": args.base_config, "seed": args.seed,
              "target_r": args.target_r}

    rep = build_report(stage="pre-tuning", inputs=inputs, data=data, data_summ=summ, direct=direct,
                       recovery=recovery, data_warnings=d_warn, fixed=fixed)
    write_report(outdir, rep)
    logger.info("Pre-tuning report: %s", outdir / "report.md")
    for w in rep["warnings"]:
        logger.warning(w)
    if args.report_only:
        return 0

    fit = calibrate(data, summ, base_gen, n_modules=n_modules, design=design, target_r=args.target_r,
                    sim_reps=args.sim_reps, max_iter=args.max_iter, tol=args.tol, seed=args.seed,
                    bootstrap=args.bootstrap, progress=logger.info)
    boot_iv = _bootstrap_intervals(fit.bootstrap)
    cfg = calibrated_config(fit, base_cfg, data, inputs)
    cfg_path = outdir / "calibrated_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    keys = list(fit.target) + [k for k in ("pc_var_share", "knn_r_null") if k not in fit.target]
    mm = fit.mismatch()
    pd.DataFrame({"summary": keys, "data": [summ.get(k, fit.target.get(k)) for k in keys],
                  "simulation": [fit.sim_summaries.get(k, np.nan) for k in keys],
                  "mismatch_mc_sd": [mm.get(k, np.nan) for k in keys],
                  "mc_sd": [fit.scale.get(k, np.nan) for k in keys]}).to_csv(outdir / "summaries.tsv", sep="\t", index=False)
    pd.DataFrame(fit.history).to_csv(outdir / "fit_history.tsv", sep="\t", index=False)
    if fit.bootstrap:
        pd.DataFrame(fit.bootstrap).to_csv(outdir / "bootstrap.tsv", sep="\t", index=False)

    rc = _recovery_check(cfg, data, args, logger) if args.recovery_reps and args.recovery_reps > 0 else None
    rep = build_report(stage="fitted", inputs=inputs, data=data, data_summ=summ, direct=direct, recovery=recovery,
                       data_warnings=d_warn, fixed=fixed, fit=fit, fit_warnings=fit_warnings(fit, summ),
                       bootstrap_intervals=boot_iv, recovery_check=rc, config_path=str(cfg_path))
    write_report(outdir, rep)
    for w in rep["warning_groups"]["fit"]:
        logger.warning(w)
    logger.info("Calibrated config: %s; report: %s", cfg_path, outdir / "report.md")
    return 0


def run_report(args) -> int:
    logger = setup_logging(args.log_level, name="bsvae.calibrate")
    from bsvae.calibration.reference import load_reference
    from bsvae.calibration.report import regrade, write_report

    fit_dir = Path(args.fit_dir)
    rep = json.loads((fit_dir / "report.json").read_text())
    ref, prov = load_reference(args.reference)
    rep = regrade(rep, ref, prov)
    write_report(fit_dir, rep)
    logger.info("Re-graded %s against %s", fit_dir / "report.md", prov.get("path", "no reference"))
    return 0


def run_draws(args) -> int:
    logger = setup_logging(args.log_level, name="bsvae.calibrate")
    from bsvae.calibration.draws import box_from_fits, make_draws, parse_vary, write_draws
    from bsvae.simulation.scenario import load_config

    reports = [json.loads((Path(d) / "report.json").read_text()) for d in args.fits]
    if reports:
        family = reports[0]["data"]["family"]
        if args.family and args.family != family:
            raise SystemExit(f"--family {args.family} does not match the fits ({family})")
    elif args.family:
        family = args.family
    else:
        raise SystemExit("draws needs --fits or --family")
    if args.base_config:
        base = load_config(args.base_config)
    elif args.fits and (Path(args.fits[0]) / "calibrated_config.json").exists():
        base = load_config(Path(args.fits[0]) / "calibrated_config.json")
    else:
        base = _base_config(None, family)
    box = box_from_fits(reports, widen=args.widen)
    sizes = [int(s) for s in args.n_samples.split(",") if s.strip()]
    cfg, table = make_draws(family, base, box, n=args.n, n_samples=sizes, n_features=args.n_features,
                            seed=args.seed, vary=parse_vary(args.vary))
    tsv = write_draws(cfg, table, args.out)
    logger.info("Wrote %d draws to %s (%s)", args.n, args.out, tsv)
    return 0


def run_build_reference(args) -> int:
    logger = setup_logging(args.log_level, name="bsvae.calibrate")
    from bsvae.calibration.reference import build_reference, identity_columns

    methods = [m.strip() for m in args.methods.split(",")] if args.methods else None
    ref = build_reference(args.bench_dir, args.out, label=args.label, methods=methods, notes=args.notes)
    logger.info("Reference: %d rows, %d draws -> %s", len(ref), ref.drop_duplicates(identity_columns(ref)).shape[0],
                args.out)
    return 0


def main(args) -> int:
    return {"fit": run_fit, "report": run_report, "draws": run_draws,
            "build-reference": run_build_reference}[args.command](args)


def cli() -> None:
    sys.exit(main(parse_args()))


if __name__ == "__main__":
    cli()
