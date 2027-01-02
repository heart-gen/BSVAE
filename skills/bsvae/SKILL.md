---
name: bsvae
description: Run, configure and interpret BSVAE (the `bsvae` Python package; commands `bsvae-train`, `bsvae-networks`, `bsvae-sweep-k`, `bsvae-simulate`, `bsvae-benchmark`, `bsvae-calibrate`). BSVAE finds co-expression modules in gene- or transcript-level expression with a Gaussian-mixture VAE, calls isoforms that diverge from their gene's module, tests candidate genes or GWAS loci against the modules, pools those tests across cohorts, and simulates or benchmarks module recovery. Use it when a user wants to run BSVAE, prepare data for it, read its outputs, or get WGCNA-style modules at transcript level.
license: GPL-3.0
---

# BSVAE

BSVAE trains a variational autoencoder on feature profiles (each gene or transcript's expression across samples) with a Gaussian-mixture prior. Each mixture component attracts co-expressed features; `bsvae-networks extract-modules` then turns the components into modules the way WGCNA post-processes a tree cut (grey class, minimum size, eigengene merging). At transcript level it reports two independent outputs: gene-coherent module assignments and an isoform-specific residual scan.

This skill describes BSVAE 0.5.0. Check the installed version first (`pip show bsvae`). Before 0.5.0, `bsvae-train` trained 20 components and did not standardise its input unless asked, and `bsvae-sweep-k` selected `K` by held-out ELBO. Every command has `--help`; the [CLI reference](https://bsvae.readthedocs.io/en/latest/cli.html) lists every flag and default and is the authority when this file and the installed version disagree.

## Install

```bash
pip install bsvae                      # Python >= 3.11, PyTorch >= 2.8
pip install "bsvae[anndata,yaml]"      # .h5ad input, YAML scenario configs
```

R with `WGCNA` (and `glasso` for TWN) is needed only for the comparison methods of `bsvae-benchmark`; `bsvae-benchmark check-env` reports what is missing. A GPU is optional (`--no-cuda` forces the CPU; `--amp` uses bfloat16 on CUDA).

## Input contract (most errors start here)

- **Orientation:** BSVAE trains on `features x samples` (rows are genes or transcripts, columns are samples). What to supply depends on the format:
  - `.csv` / `.tsv` (gzipped or not): rows are features and columns are sample IDs; the first column is the feature ID. Transpose a samples x features table before writing it.
  - `.h5` / `.hdf5`: the matrix (key `data`, `matrix` or `X`) is read as stored, so it must be features x samples, with optional `features` and `samples` ID datasets. Transpose a samples x features matrix before writing it.
  - `.h5ad` (needs `anndata`): keep AnnData's standard samples x features layout (`obs` = samples, `var` = features). The loader transposes `adata.X` itself and takes feature IDs from `var_names` and sample IDs from `obs_names`. Do not transpose the AnnData object first: BSVAE would then train on samples as features and can return plausible but meaningless modules.
- **Scale:** `log2(x + 1)` of normalised expression `x`, base 2 and a pseudocount of exactly 1. The transcript-level steps undo it with `2^v - 1` to sum isoforms into genes, so `log2(x)`, another base or another pseudocount gives wrong gene totals. The benchmark used counts divided by median-of-ratios size factors; CPM and TPM run but were not benchmarked.
- **Do not z-score the matrix.** `bsvae-train` and `bsvae-sweep-k` standardise each feature internally by default (`--no-normalize-input` turns that off). A z-scored input breaks the transcript-level steps without raising an error.
- **Technical covariates:** remove them with `bsvae-networks regress-covariates` (it keeps each feature's mean, so the matrix stays on the log scale), or keep the matrix and pass `--covariates` to `extract-modules` and `isoform-specific`.
- **Transcript level:** a `tx2gene.tsv` with transcript and gene IDs (header optional; Ensembl version suffixes are stripped unless `--keep-tx-version`). Its transcript IDs must match the matrix rows.

## Core workflow

```bash
# 1. Train. These four flags give the configuration the benchmark validated
#    (bsvae.benchmark.runners.BSVAE_DEFAULTS); the other defaults already match it.
bsvae-train study1 --dataset data/expression.csv \
  --epochs 150 --warmup-epochs 30 --hidden-dims "[256,128]" --beta 2.0
#    -> results/study1/{model.pt,specs.json,train_losses.csv}   (--outdir, default results)

# 2. Modules (pass --expr so merging, eigengenes and kME can run)
bsvae-networks extract-modules --model-path results/study1 \
  --dataset data/expression.csv --expr data/expression.csv \
  --soft-eigengenes --output-dir results/study1/modules

# 3. Optional
bsvae-networks extract-networks --model-path results/study1 --dataset data/expression.csv \
  --output-dir results/study1/networks --methods mu_cosine --top-k 50
bsvae-networks export-latents --model-path results/study1 --dataset data/expression.csv \
  --output results/study1/latents
```

Transcript level: add `--feature-level transcript` (or `--tx2gene`) to `bsvae-train`, and `--tx2gene data/tx2gene.tsv` to `extract-modules`.

## Number of components

- `--n-modules` is the number of mixture components trained, **not** the number of modules: `extract-modules` merges components whose eigengenes correlate, so the final module count comes out of the data.
- Leave it at its default: 24 for transcript-level input at any size; for gene-level input 32, growing with the number of genes (32 × (genes / 3,000)^0.5 on a log grid, at least 32: 32 below 4,500 genes, 64 at 10,000, 96 at 20,000). The level is `--feature-level gene|transcript`; without it, input given with `--tx2gene` counts as transcript level, so a gene-level matrix run with `--tx2gene` needs `--feature-level gene`. The benchmark's K-default study chose these on simulated data at 3,000 features and at the size of real data (about 133,000 transcripts or 20,000 genes), with long-tailed module sizes, clean, with batch effects and with postmortem-like RNA degradation. Gene counts between 3,000 and 20,000 were not simulated (the rule interpolates); say so when it matters.
- Do not set `--n-modules` to the expected module count. If you set it yourself, train more components than the modules you expect, because small modules only get a component of their own when there are spare ones.
- `bsvae-sweep-k` chooses `K` from the data and is optional: in the same study it did no better than the defaults and trains a model per `K` and replicate. It selects by seed stability (`--stability-reps 3`; `1` selects by held-out ELBO) and trains the final model with 3 x `K` components (at least 20) under `results/<name>/final_k<components>/`. The selected `K` is the base of that over-clustering, not a module count.
- `--n-modules 20` reproduces the pre-0.5.0 default.

## Outputs of `extract-modules`

- `modules.csv` (`feature_id, module, module_label`; grey, i.e. unassigned, is `-1`), `eigengenes.csv`, `kME.csv`, `merge_log.json`, `gamma.npz` (soft assignments; `np.load(path, allow_pickle=True)`), `soft_eigengenes.csv` with `--soft-eigengenes`.
- With `--tx2gene`:
  - `modules.csv` carries the gene-coherence policy: an isoform placed away from its gene's majority module is returned to it unless its residual kME supports the other module at BH FDR 0.05. `modules_raw.csv` keeps the labels before the policy; `gene_coherence.csv` lists every isoform tested.
  - `isoform_specific.csv` is the residual scan over every multi-isoform transcript, the evidence for isoform-specific divergence (columns include `label_discordant`, `best_other_module`, `kme_residual`, `q_value`, `called`).
- Use `modules.csv` and `eigengenes.csv` for module biology (eigengene-trait models, enrichment, preservation with `module-quality`) and `isoform_specific.csv` for divergence. A transcript's module label never decides whether it is tested.

## Isoform-specific calls: how to get calibrated ones

1. Pass technical covariates (`--covariates samples.tsv`: first column sample ID, then for example log library size, RIN and batch dummies) and `--max-target-corr 0.4`, which keeps split components of the gene's own module from counting as divergence targets.
2. Modules learned on the same samples bias the test. Cross-fit: make a TSV of `sample_id, fold`, train one model per fold with `--exclude-samples fold_<f>.txt` on `bsvae-train` and `extract-modules`, then score every fold against the model that did not see it:

```bash
bsvae-networks isoform-specific --dataset data/transcripts.tsv.gz --tx2gene data/tx2gene.tsv \
  --modules fold0/modules/modules_raw.csv fold1/modules/modules_raw.csv --folds folds.tsv \
  --covariates data/samples.tsv --max-target-corr 0.4 --output results/isoform_specific_crossfit.tsv
```

3. Read `called` as an FDR-controlled ranking, not a proof. Calls with `label_discordant` false are the calibrated stratum. For `label_discordant` true (the transcript's own raw label is the module it is tested against), clustering on the same data inflates the p-value; confirm those on held-out samples or another cohort or region.

## Candidate genes, GWAS loci and several cohorts

```bash
bsvae-networks target-genes --dataset data/residualized.tsv.gz --tx2gene data/tx2gene.tsv \
  --modules results/run/modules/modules.csv --genes candidates.txt --max-target-corr 0.4 \
  --output-dir results/run/targets   # or --bed loci.bed --annotation genes.gtf.gz --rule window --window 500000
bsvae-networks target-genes-combine \
  --inputs A=resA/targets/target_isoforms.tsv B=resB/targets/target_isoforms.tsv \
  --n-samples A=160 B=150 --output results/targets_combined.tsv
```

`target-genes` does not adjust for technical covariates (its `--covariates` table only supplies the `--condition` column for the case/control test), so give it a matrix already adjusted with `regress-covariates`. `target-genes-combine` pools with Stouffer's method and corrects for donors shared between cohorts or regions.

## Stability across seeds

`bsvae-train --seed` (default 13) changes the solution. For reported modules, train several seeds and take the majority vote with `bsvae-networks consensus-modules --modules s0/modules.csv s1/modules.csv s2/modules.csv --output-dir consensus`, which also writes a per-feature agreement score.

## Simulation, calibration and benchmarking

- `bsvae-simulate init-config --output sim.json [--isoform]`, then `bsvae-simulate generate-grid --config sim.json --outdir sim --reps 10 --base-seed 13`. Each replicate has `expr/features_x_samples.tsv.gz` (the matrix methods read), raw counts, `covariates.tsv.gz` and the truth (`truth/modules_hard.csv`, plus `truth/tx2gene.tsv` and `truth/switch_table.tsv.gz` for transcripts).
- `bsvae-calibrate fit --counts raw_counts.tsv.gz [--tx2gene tx2gene.tsv] --outdir cal/x` fits the simulator to a real raw-count matrix and writes a report of the recovery to expect at that dataset's size, signal and depth, plus `calibrated_config.json` for `generate-grid`. The simulator's built-in defaults simulate shallow sequencing depth (a known issue in the CHANGELOG), so calibrate before drawing conclusions about a specific dataset.
- `bsvae-benchmark run --config sim.json --outdir bench --methods bsvae,wgcna --seeds 0,1,2`, then `bsvae-benchmark summarize --results bench/results.tsv --by scenario_id,method`. Compare methods at matched coverage: a method that leaves many features grey can score a high `ari_assigned` by being selective.
- Simulation results describe the simulator; present them as such, not as guarantees on real data.

## Pitfalls

- The Python API keeps its own defaults (`GMMModuleVAE(n_modules=..., normalize_input=False)`); prefer the CLI, which applies the defaults above.
- `--covariates` means "regress out" on `extract-modules` and `isoform-specific`, but only "supply the condition column" on `target-genes`.
- Merging, kME and `--soft-eigengenes` need `--expr`; without it, no eigengene files are written.
- The hierarchical gene-to-isoform loss (`--hier-strength 0.05 --isoform-stratified`) is optional and off by default; it has not been benchmarked together with gene coherence. The harness method `bsvae_hier` is deprecated.
- Out of memory: lower `--batch-size` or use `--no-cuda`. `gamma_knn` networks need `faiss-cpu`.
- Pass the same `--samples` / `--exclude-samples` to `bsvae-train` and `extract-modules` when training on a subset.

## References

- Documentation: https://bsvae.readthedocs.io/ (Quick Start, Tutorial with a real-data transcript project, CLI reference, Hyperparameters including "Choosing K", Benchmarking, HPC).
- Release notes: `CHANGELOG.md` in https://github.com/heart-gen/BSVAE.
