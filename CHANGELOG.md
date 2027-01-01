# Changelog

Versions follow the git tags (`vX.Y.Z`). Benchmark results quoted here are simulation results; the full tables and the scripts that produce them are described in [docs/benchmarking.md](docs/benchmarking.md).

## 0.5.0 - 2026-12-31

Defaults change in this release: the number of components `bsvae-train` trains (now set by feature level), per-feature input normalisation on `bsvae-train` and `bsvae-sweep-k`, and how `bsvae-sweep-k` selects `K` and sizes its final fit (see Changed). The simulator's defaults do not change.

### Added

* `skills/bsvae/SKILL.md`, an Agent Skill for AI coding assistants: installation, the input contract, the core and transcript-level workflows, the component-count default, how to read the outputs and get calibrated isoform-specific calls, and the common silent mistakes. The README and the documentation index say how to install it.
* `bsvae-calibrate`, which fits the count simulator to a real raw-count matrix and reports what to expect before any tuning. `fit` reads CSV/TSV/GCT (gzipped or not) or HDF5/h5ad counts, loading only the selected samples (`--samples`, `--exclude-samples`, `--max-samples`). It maps transcripts with `--tx2gene` for the transcript-level `nb_isoform_modules` family, filters at the simulated level and caps whole genes. It then writes a pre-tuning report: count-scale data summaries, direct estimates, data warnings, and the expected recovery (BSVAE and WGCNA assigned ARI, gene ARI, switch detection) at the data's sample size, co-expression strength and depth, looked up in a packaged reference table. The report warns when the data lies outside the benchmarked range. After that it fits the simulator by matching the same summaries on simulated counts (common random numbers, Levenberg-Marquardt) and writes `calibrated_config.json`, which `bsvae-simulate generate-grid` and `bsvae-benchmark run` take as is. The fit reports standard errors, misfits and weakly identified parameters, with optional bootstrap intervals and an opt-in simulation check of recovery at the fitted parameters (`--recovery-reps`). `report` re-grades a fit against another reference; `draws` samples plausible parameter sets around one or more fits as a scenario config; `build-reference` turns `bsvae-benchmark run` outputs into a reference table. The packaged reference is a starter table (31 draws per family, one replicate each, 100-500 samples, about 1,500 features) and the report says so. See [docs/cli.md](docs/cli.md#bsvae-calibrate).
* Simulator generator keys `dispersion_intercept`, `dispersion_slope`, `dispersion_sd`, `dispersion_min`, `dispersion_max` (the heterogeneous dispersion trend, formerly constants) and `eta_clip` (the clip on the log mean, formerly 10). Their defaults are the old constants, so existing configs and seeds give byte-identical counts. `nb_sampler: inverse_cdf` (opt-in; default `numpy`) draws negative-binomial counts by inverse CDFs, so the same seed gives counts that move smoothly with the parameters. The calibration fit relies on it.
* `bsvae-sweep-k --stability-resample bootstrap`: each stability replicate also trains on a bootstrap resample of the samples (columns, drawn with replacement), and its held-out features are assigned through the same resample, so the stability score reflects sampling variation as well as the initialisation seed. The default (`seed`) is unchanged.
* Harness method `bsvae_bootstrap_k` and `--k-mode bootstrap`: K chosen by the stability rule on a bootstrap sweep, cached beside the seed sweep (`<run_dir>/methods/_ksweep/sweep_bootstrap`).
* Harness method suffix `_oc<F>` for the BSVAE methods (`bsvae_oc2`, `bsvae_stability_k_oc4`, `bsvae_oc2p5` = 2.5): trains exactly F times the module count, without the 20-component floor that `over_cluster_k` otherwise applies, under the row's own output directory, so several over-clustering factors can run on one dataset and share its K sweep. Rows record `over_cluster_factor`. `run_bsvae` gains `min_components` (default 20, the previous fixed floor).
* Simulator: postmortem stress for both families (`bsvae.simulation.postmortem`). `postmortem: moderate | severe` adds RNA degradation along two partly related axes with a heavy-tailed sensitivity that isoforms of a gene share in proportion `pm_isoform_share` (direction and log sensitivity alike, so 1 gives a gene-level response), linked to the condition label and to batch; a measured RIN that is a noisy proxy of it; and age and sex effects (`pm_*` keys override the presets, which are uncalibrated placeholders). `adjust: measured | measured_qsv` applies the user's adjustment before training (regress the measured covariates; also qSVA-style quality surrogate variables). The draws use streams of their own, so a scenario without these keys is unchanged.
* Harness method suffixes `_c<N>` (exactly N components) and `_fpc<M>` (one component per M features, at least 20), which ignore the module count and `--k-mode`, for comparing data-free component-count defaults with the K sweep. On scenarios with injected nuisance factors (the hidden degradation axes, or batch when it varies) the harness also scores artefact modules (`bsvae.simulation.metrics.artefact_metrics`): predicted modules whose eigengene follows a nuisance factor (|r| or correlation ratio at least 0.5) and that match no planted module (best Jaccard below 0.5); columns `n_nuisance_modules`, `n_artefact_modules`, `frac_artefact_features`, `max_nuisance_assoc`. The cached K sweep records its wall time (`sweep_runtime.json` beside its table), and the rows that use it report it as `sweep_runtime_s`.

### Removed

* `scripts/calibrate_nb_from_gtex.py`, replaced by `bsvae-calibrate fit`. `scripts/gtex_calibrated_params.json` is kept as the record of where `DEFAULT_CONFIG` came from.

### Known issues

* The legacy GTEx calibration behind `DEFAULT_CONFIG` divided by library size twice. Its `baseline_log_mean` (2.64) is therefore on the log-CPM scale, about 14 reads per gene at a typical library, rather than log counts; its NB size θ was biased low; and `signal_scale` was fitted to an assumed within-module correlation of 0.45. On counts with known depth it returned 4.49 at 1x and 4.43 at 30x depth, where the true values were 4.99 and 8.37. Benchmarks run with the defaults were therefore simulated at shallow depth. The defaults are not changed here: a change waits for a pre-registered study over many calibrated parameter draws, confirmed on semi-synthetic data. To benchmark at real depth now, calibrate with `bsvae-calibrate fit` and use its config.

### Changed

* `bsvae-train` sets the number of Gaussian-mixture components by feature level when `--n-modules` is not given (it was 20 for both): 24 on transcript-level input at any size, and on gene-level input 32 × (genes / 3,000)^0.5, snapped on a log grid (16, 24, 32, 48, 64, 96, 128, 192, 256) and never below 32, so 32 below 4,500 genes, 64 at 10,000 and 96 at 20,000 (`bsvae.cli._common.default_components`). The level is the new `--feature-level gene|transcript`; without it, input given with `--tx2gene` counts as transcript level. An explicit `--n-modules` is used as given, and the saved metadata records the count and the level (`n_modules`, `feature_level`). The benchmark's K-default study chose these on simulated data with long-tailed module sizes, clean, with batch effects and under postmortem-like RNA degradation. At 3,000 features with 12 or 24 planted modules (150 samples), 32 (genes) and 24 (transcripts) scored on held-out replicates on average 0.008 and 0.005 ARI below the best fixed count for each dataset, and choosing `K` by seed stability with `bsvae-sweep-k` did no better (0.018 and 0.003 ARI lower). At the size of real data (about 133,000 transcripts or 20,000 genes, 48 or 160 planted modules, 150 or 350 samples), 24 was still the best fixed count for transcripts, whereas for genes 96 to 128 components were best and 32 scored 0.065 ARI below the rule's 96; gene counts between 3,000 and 20,000 were not simulated, and the rule interpolates between them. The documented workflow therefore trains with the defaults, and the sweep is optional. A command that relied on the old default now trains a different number of components; `--n-modules 20` restores it. The Python API (`GMMModuleVAE(n_modules=...)`) is unchanged.
* `bsvae-train` and `bsvae-sweep-k` now z-score each feature profile across samples before encoding by default; `--no-normalize-input` turns it off and restores the earlier default. The benchmark harness and the benchmark study's real-data analysis always trained this way (`bsvae.benchmark.runners.BSVAE_DEFAULTS`). `--normalize-input` is still accepted, so existing commands behave as before; a run that relied on the old default without the flag now trains on standardised profiles. A saved model keeps the setting it was trained with. The Python API default (`GMMModuleVAE(normalize_input=False)`) is unchanged.
* `scripts/benchmark_confounding.py` no longer runs `bsvae_hier` by default.
* `bsvae-sweep-k` selects `K` by seed stability by default. `--stability-reps` now defaults to 3 (it was 1, which selects by held-out ELBO), so the selected `K` is the one whose held-out assignments agree best across three seed replicates; the sweep trains three times as many models. `--stability-reps 1` restores held-out-ELBO selection. The benchmark harness passes `--stability-reps` explicitly and is unaffected; a command that relied on the old default without the flag now selects by stability.
* The `bsvae-sweep-k` final fit (`--train-final`, on by default) trains `max(--min-components, --over-cluster-factor × K)` components (new options, defaults 20 and 3; capped at one component per 25 features), the rule the benchmark harness applies (`bsvae.benchmark.runners.over_cluster_k`), under `final_k<components>/` instead of `final_k<K>/`. This applies to both selection rules. `sweep_summary.json` records the count as `final_n_components`, also with `--no-train-final`. `--over-cluster-factor 1 --min-components 0` trains the selected `K` as before. The selected `K` is the base of the over-clustering, not the module count: on the transcript-level recovery simulations, which plant 12 modules, stability selected 4–8, and the benchmark's `bsvae_stability_k` row trains 3 × that `K` (at least 20).

### Deprecated

* The harness method `bsvae_hier`. It trains with the hierarchical loss (`--hier-strength 0.05`, gene-grouped batches) but is scored without the gene-coherence step that `bsvae` applies, so a `bsvae_hier` − `bsvae` difference mixes the loss with the coherence step; the like-for-like comparison is with `bsvae_raw`. `run_grid` (and so `bsvae-benchmark run`) now issues a `FutureWarning` and a log warning when it is requested (`DEPRECATED_METHODS`, `warn_deprecated_methods`); it still runs, so earlier results can be reproduced, and will be removed in a later release. To benchmark the hierarchical loss, run `bsvae` and `bsvae_raw` with `--hier-strength 0.05 --isoform-stratified` in a separate output directory.

### Fixed

* Module eigengenes (`bsvae.networks.postprocess`, used by module merging, kME reassignment and the soft eigengenes) no longer fail with `LinAlgError: SVD did not converge`. NumPy's default LAPACK driver (gesdd) occasionally fails to converge on a finite module matrix; the SVD now retries with the gesvd driver and logs a warning. A matrix that gesdd handles gives the same eigengene as before. Seen in about 2% of BSVAE fits on simulated data adjusted for measured covariates and quality surrogate variables (`adjust: measured_qsv`), where a whole fit failed.

## 0.4.4 - 2026-11-06

Benchmark-script release for the rare-isoform figure, with two fixes for pandas copy-on-write (the pandas 3 default). No default of a production command changes.

### Fixed

* `bsvae-networks target-genes-combine` / `combine_target_tests` with `--correlation empirical` (the default) wrote the unit diagonal of the between-cohort correlation into `DataFrame.values`, which is read-only under copy-on-write and raised `ValueError: underlying array is read-only` with pandas 3; it now writes into a copy.
* `isoform_specific_calls(residualize_eigengenes=False)` updated a read-only `.values` view during the leave-one-gene-out pass and raised under copy-on-write; the kME matrix is now a writable copy. The default (`residualize_eigengenes=True`) was not affected.
* `tests/test_copy_on_write.py` runs both paths with copy-on-write switched on, so the pandas 2 CI rows guard them, and the test workflow gains a Python 3.12 row with pandas 3 as an informational compatibility check (it cannot fail the run). The dependency pin stays `pandas >=2.3.2,<3.0.0` until that row is green; the full test suite passes locally with pandas 3.1.1.

### Changed

* `scripts/benchmark_rare_isoforms.py` scores the residual scan with the production call rule by default: a call is BH FDR < `--alpha` (0.05) with no effect-size floor (`--min-kme`, default 0; previously the scan's 0.3 floor applied), log library size regressed out of residuals and eigengenes (`--covariates libsize|none`, default `libsize`, the covariate of `benchmark_calibration.py`), and optional target-module exclusion (`--max-target-corr`). Each stratum reports `n_called`, `n_called_high_kme` and `frac_calls_high_kme`, the share *of calls* with |kME| >= 0.3 (a confidence tier, never a filter; NaN for a stratum without calls), beside the recall in `called`. `--n-genes` and `--n-modules` size the scenarios (defaults 600 and 10, unchanged).
* The script writes `<outdir>/<scenario>/seed_<s>/<variant>/per_isoform.tsv.gz` (truth flags, abundance tercile of the switched isoforms, residual kME, p, q, call) so calls can be re-graded downstream, and records the settings (`n_samples`, `n_genes`, `n_modules`, `epochs`, `min_kme`, `alpha`, `covariates`, `max_target_corr`) on every row of `results.tsv` and `oracle_ceiling.tsv`.

## 0.4.3 - 2026-11-04

Benchmark harness release for the resolution comparisons: BSVAE with a data-driven K, WGCNA at a fixed resolution, a timeout for the external comparison methods, and a stratum-fitted null for the residual-scan benchmark scripts. No default of a production command changes.

### Added

* `bsvae-benchmark run --k-mode oracle|elbo|stability` (default `oracle`, the planted module count) with `--k-grid` (default `4,6,8,12,16,24,32`), `--sweep-epochs` (default 60) and `--stability-reps` (default 3): `bsvae.benchmark.kselect` runs one `bsvae-sweep-k` per dataset, cached under `<run_dir>/methods/_ksweep` and file-locked so concurrent rows share it, and selects K by held-out ELBO or by assignment stability across replicates. The methods `bsvae_elbo_k` and `bsvae_stability_k` force their mode and plain `bsvae` follows `--k-mode`; `selected_k`, `k_elbo`, `k_stability`, `stability_ari_at_k` and `val_elbo_range` are written to `metrics.json` and the results table.
* `wgcna_k<N>` (any N): WGCNA at a forced resolution. `run_wgcna(fixed_k=)` / `wgcna.R --fixed-k` replace the dynamic tree cut by a spectral clustering of the TOM (normalised Laplacian, N leading eigenvectors, k-means with 20 restarts; no merge step, no size floor), which gives N balanced clusters on both simulation families. A static cut, PAM and Ward.D2 on the TOM dissimilarity were tried first; each peels singletons or leaves one giant cluster on one of the families.
* `bsvae-benchmark run --method-timeout SECONDS` for the external method processes (`acorde`, `twn`; default unchanged at 7,200 s). TWN at 2,662 transcripts runs 1–2.5 h single-threaded.
* `isoform_specific_calls(null="stratum")` / `cross_fit_calls(null="stratum")`: an empirical null of the best-of-m statistic fitted per selection stratum (`label_discordant`) by `stratum_empirical_null`, which fits a stratum-specific scale on the 60th and 80th percentiles of the statistic. The default `null="analytic"` is unchanged; `scripts/benchmark_defaults.py --null` exposes it and records it per row.
* Benchmark scripts: `benchmark_pooling.py` passes `--min-kme` to the combiner (the pooled call used the combiner's 0.25 default regardless of the per-region floor) and records `min_kme`; `benchmark_calibration.py` records `max_target_corr`; `benchmark_kme_preservation.py` replaces the three WGCNA settings that gave identical modules with a grid over deep split, merge height and minimum module size plus the forced resolutions `k16` and `k32`, and writes size-matched pairs for every WGCNA resolution.

## 0.4.2 - 2026-10-23

### Fixed

* `target-genes` on matrices whose feature IDs carry versions (GENCODE `ENST….N`): `resolve_target_transcripts` returned version-stripped IDs, which matched no row of the matrix, so `target_gene_tests` returned an empty table and the command failed with `KeyError: 'called'` (or `'gene_id'` with `--bed`). The resolved targets now keep the matrix's own feature IDs.

## 0.4.1 - 2026-10-17

### Added

* `target-genes --max-target-corr R` (and `target_gene_tests(max_target_corr=...)`): exclude as targets the modules whose eigengene correlates with the gene's own module above `R`, as `isoform-specific` already does. The exclusion applies to the observed best module and inside the permutation, matched and analytic nulls. The output gains `n_targets`, the number of eligible target modules; an isoform with none gets `best_other_module = -1` and `p_value = 1`.

## 0.4.0 - 2026-10-17

Transcript-level review: gene-coherent modules and a calibrated isoform-specific residual scan as two independent outputs, targeted-gene and cross-cohort tests, WGCNA-style post-processing, a benchmark harness with comparison methods, and a set of training correctness fixes.

### Highlights

* **Two outputs at transcript level.** `extract-modules --expr --tx2gene` writes module assignments annotated by the gene-coherence policy (default; `--no-gene-coherence` to disable) and the isoform-specific residual scan over every multi-isoform transcript (`isoform_specific.csv`; `--no-isoform-calls` to skip). `modules_raw.csv` keeps the labels before the policy. A transcript's module label never decides whether it is tested.
* **Calibrated residual scan.** `--loo-eigengene {approx,exact,off}` removes a transcript's own gene from the eigengene it is tested against (default `approx`); `--covariates` regresses technical covariates out of the residuals and eigengenes; `--max-target-corr` excludes target modules that are split components of the gene's own module. Cross-fitting (`isoform-specific --folds`, with `--samples` / `--exclude-samples` on `bsvae-train` and `extract-modules`) scores each fold against modules learned without it. On the simulations these bring the null type-I error to about 0.05; the shipped defaults were not shown to meet a pre-registered type-I bound in every simulated cell, so treat `called` as an FDR-controlled ranking to confirm on held-out samples or another region.
* **Targeted genes and cross-cohort evidence.** `target-genes` tests the isoforms of candidate genes or GWAS loci (gene list, transcript list or BED) against the transcriptome-wide modules, with a permutation, matched or analytic null and an optional case/control interaction test. `target-genes-combine` pools tables across cohorts, tissues or regions with Stouffer's method and Strube's correction for shared donors (`--correlation empirical`, `--min-called`, `--min-cohorts`).
* **New `bsvae-networks` commands:** `consensus-modules` (majority vote over seeds with a stability score), `isoform-specific`, `isoform-residuals`, `target-genes`, `target-genes-combine`, `module-quality` (kME, GMT enrichment, preservation in a second dataset) and `regress-covariates`.
* **WGCNA-style post-processing** of GMM assignments (`bsvae.networks.postprocess`): grey class (`--min-gamma`), minimum module size, eigengene-correlation merging, kME; on by default in `extract-modules` and `bsvae-simulate benchmark`. Train with about three times the expected module count and let post-processing merge back.
* **`bsvae-benchmark`** (new entry point): resumable BSVAE-versus-WGCNA harness with comparison methods `usage_network`, `ica`, `nmf`, `acorde` and `twn`, grey-aware ARI/NMI, best-match Jaccard, gene-level and edge metrics, and matched-coverage metrics (`ari_at_grey_*`, `coverage_metrics`). Options: `--rep-ids`, `--scenario-ids`, `--over-cluster-factor`, `--no-resume`, `--no-normalize-input`, `summarize --by`. R is needed for the WGCNA, acorde and TWN methods.
* **Simulation.** Transcript-level family `nb_isoform_modules` (variable isoforms per gene, switching and usage-driven regulation, null genes, second cohorts via `sample_seed`, tissue shifts, shared donors), median-of-ratios normalisation instead of CPM, GTEx-calibrated defaults, paired random streams, YAML configs (`pip install bsvae[yaml]`), and raw counts written to `expr/counts_features_x_samples.tsv.gz`.
* **Benchmark scripts** in `scripts/`: `benchmark_sims`, `benchmark_confounding`, `benchmark_preservation`, `benchmark_kme_preservation`, `benchmark_calibration`, `benchmark_pooling`, `benchmark_rare_isoforms`, `benchmark_defaults` (residual-scan defaults sweep) and `calibrate_nb_from_gtex`.
* **Training additions:** `--amp` (bfloat16 forward pass on CUDA), optional neighbour-contrastive latent loss (`--contrastive-strength`), optional diagonal component covariance (`--diag-covariance`), `--isoform-stratified` gene-grouped batching for the hierarchical loss, and vectorised network edge construction.

### Fixed

* The KL term is scaled per observed value (`kl_per_element`, default on) so `--beta 1` is a true ELBO weight; previously the effective beta grew with the number of samples and collapsed gamma. `--no-kl-per-element` restores the old behaviour.
* Phase 1 (warm-up) reconstructs the same z-scored target as Phase 2 when `--normalize-input` is set; `--kl-warmup-epochs` ramps inside the GMM phase and evaluation uses full beta.
* Dead-component revival splits the most-used component instead of assigning a near-zero mixing weight, never runs after the final epoch or during the transition ramp, and uses an absolute floor (`--collapse-min-usage`, default 0.002).
* GMM sigma floor is a softplus parameterisation; separation loss is averaged over pairs; encoder log-variance is clamped; `--masked-recon` keeps negative values.
* `tx2gene` loading auto-detects headers, strips Ensembl versions and GENCODE pipe fields, warns on low coverage, and no longer infers genes from transcript numbers.
* `bsvae-sweep-k` shares its parser and builders with `bsvae-train`, selects on held-out ELBO and splits by gene when `--tx2gene` is given.
* Latent export and analysis apply input normalisation; `latent-analysis --covariates` correlates covariates with module eigengenes; `--use-leiden` no longer densifies the adjacency; `.tsv.gz` separators are inferred correctly.
* `isoform_specific_calls(max_target_corr=...)` no longer fails when the eigengene matrix has a single module; single-module target exclusion is handled in the CLI.

### Changed

* Defaults: `--bal-type entropy`, KL per element, `--collapse-min-usage 0.002`, sweep `--free-bits 0.0`, post-processing on in `extract-modules` with `--merge-cut-height 0.4`, kME floor 0.3 for the isoform-specific caller (was 0.4).
* `bsvae-benchmark run --k-mode` accepts only `oracle`: the `sweep` choice was never wired to a K selection (the harness always used the simulated module count), so it is now rejected instead of silently ignored.
* Removed dead legacy modules (`main.py`, `utils/evaluate.py`, `networks/cli.py`, `utils/initialization.py`) and the legacy `hyperparam.ini`; the CLI takes explicit flags only.
* Documentation: new [Benchmarking](docs/benchmarking.md) page, worked examples built from the benchmark repository, installation notes for the `anndata` and `yaml` extras and R, and a release procedure in [Contributing](docs/contributing.md).

## 0.3.2 - 2026-03-20

* Hierarchical loss deduplicates by dataset feature index and uses O(B) lookups; `--normalize-input` support, defaults tuning and correctness fixes; first isoform-level tests.

## 0.3.1 - 2026-02-27

* `bsvae-sweep-k` for choosing the number of modules; fixes for clustering collapse, frozen priors and the rho/gamma mix-up; documentation refresh.

## 0.3.0 - 2026-02-20

* `GMMModuleVAE` replaces the earlier PPI-based pipeline end to end; blockwise coexpression loss with soft thresholding; new tutorial and CLI documentation.

## 0.2.x

* 0.2.1: two-phase Leiden resolution search, sparse edge-list support in module extraction.
* 0.2.0: streaming and sparse/Parquet storage for network extraction to cut memory use; Leiden fixes.

## 0.1.x

* Initial releases (2025-11-01 to 2025-12-09).
