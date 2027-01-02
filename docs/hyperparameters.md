# Hyperparameters

The active training workflow is configured through explicit CLI flags, primarily on `bsvae-train` and `bsvae-sweep-k`.

`hyperparam.ini` is not part of the active CLI path; the legacy ini files have been removed.

## Model And Architecture

- `--n-modules` default `None`: GMM components to train; when not given, 24 for transcript-level input and, for gene-level input, 32 growing with the number of genes (96 at 20,000; see [Choosing K](#choosing-k))
- `--feature-level` default `None`: `gene` or `transcript`, which sets the default `--n-modules`; when not given, transcript if `--tx2gene` is given, otherwise gene
- `--latent-dim` default `32`
- `--hidden-dims` default `[512, 256, 128]`
- `--dropout` default `0.1`
- `--sigma-min` default `0.3`
- `--use-batch-norm` / `--no-batch-norm`
- `--normalize-input` / `--no-normalize-input` (default on)
- `--diag-covariance`

## Optimization And Schedule

- `--epochs` default `100`
- `--batch-size` default `128`
- `--lr` default `5e-4`
- `--checkpoint-every` default `10`
- `--warmup-epochs` default `20`
- `--transition-epochs` default `10`
- `--freeze-gmm-epochs` default `0`
- `--collapse-min-usage` default `0.002` (absolute; replaces the relative `--collapse-threshold`, now ignored)
- `--collapse-noise-scale` default `0.5`

## Loss Terms

- `--beta` default `1.0`; the KL is scaled per observed value (`--no-kl-per-element` restores the legacy sum over latent dimensions, whose effective β grows with the number of samples)
- `--free-bits` default `0.0` (both `bsvae-train` and `bsvae-sweep-k`)
- `--kl-warmup-epochs` default `0` (counted from the start of the GMM phase)
- `--kl-anneal-mode` `linear` or `cyclical`
- `--kl-cycle-length` default `50`
- `--sep-strength` default `0.1`
- `--sep-alpha` default `2.0`
- `--bal-strength` default `0.1`
- `--bal-type` default `entropy` (discourages dead components without forcing equal module sizes)
- `--bal-ema-blend` default `0.5`
- `--pi-entropy-strength` default `0.0`
- `--hier-strength` default `0.0`
- `--hier-margin` default `1.0`, `--no-hier-corr-weight`
- `--contrastive-strength` default `0.0`: size-invariant neighbour-contrastive alignment of the latent; on the reference scenarios values of 0.5–1 raised assigned-feature ARI by 0.03–0.04 but left more features unassigned, so it is off by default
- `--corr-strength` default `0.0`
- `--latent-corr-strength` default `0.0`
- `--masked-recon`

## Hierarchical And Isoform Options

- `--tx2gene` supplies transcript-to-gene mappings (header optional; version suffixes stripped unless `--keep-tx-version`)
- `--isoform-stratified` builds batches gene by gene so all isoforms of a gene co-occur
- `--p-multi` controls the probability that a batch is filled from complete gene groups
- the hierarchical loss is a hinge (`--hier-margin`) weighted by the positive expression correlation of each isoform pair, so isoforms that switch modules are not forced together

## Post-processing (extract-modules)

- `--min-gamma` default `0.5`: features below this top responsibility are unassigned (grey)
- `--min-module-size` default `10`
- `--merge-cut-height` default `0.4`: merge modules whose eigengene correlation exceeds `0.6` (GMM components that split one module have noisier eigengenes than a WGCNA tree cut, so the cut is looser than WGCNA's 0.25)
- `--kme-reassign` with `--min-kme` `0.3` and `--kme-margin` `0.1`

## Gene Coherence And The Isoform-Specific Scan (transcript level)

- gene coherence is on by default when `--expr` and `--tx2gene` are given (`--no-gene-coherence`); a divergent isoform keeps its module only if its sibling-residual kME reaches `--min-kme` (`0.3`) at BH FDR `0.05` (the FDR test binds on the reference simulations; the floor does not)
- the residual scan runs on the raw labels over every multi-isoform transcript (`--no-isoform-calls` to skip) with the same `--min-kme` and `--alpha 0.05`
- `--loo-eigengene approx` (default) removes the tested gene's transcripts from the module eigengene by a first-order downdate; `exact` recomputes the PCA per gene (slower); `off` disables it. On abundance-only null simulations the type-I error for transcripts whose raw label is the tested module falls from 0.50 to 0.29 (`exact`: 0.26); for all other transcripts it is 0.06 at α 0.05 without any correction
- `--covariates` (none by default; pass log library size and other technical covariates on real data) and `--max-target-corr` (none; `0.4` recommended when the raw solution is over-clustered) both lower the null type-I error of the scan; cross-fitting (`--folds`) removes selection bias at a ~0.05 recall cost
- `target-genes`: `--min-kme 0.2`, `--null permutation` with `--n-perm 1000`, `--alpha 0.05` within the target set
- `target-genes-combine`: `--min-kme 0.25`, `--min-cohorts 2`, `--correlation empirical` (Strube correction; the between-cohort z correlation is estimated on isoforms with max |z| < 1.64)

## Choosing K

`--n-modules` is the number of GMM components, not the final module count: `extract-modules` merges components whose eigengenes correlate. On the reference simulations, training more components than there were modules recovered small modules that a K equal to the true count absorbed into large ones, and raised ARI by 0.1–0.2.

Leave `--n-modules` at its default. On transcript-level input it is 24 components at any size. On gene-level input it grows with the number of genes: 32 × (genes / 3,000)^0.5, snapped to the nearest of 16, 24, 32, 48, 64, 96, 128, 192 and 256 on the log scale and never below 32, so 32 below 4,500 genes, 48 to 9,000, 64 to 18,000, 96 to 36,000 and 128 to 72,000. The level is `--feature-level`, or transcript when `--tx2gene` is given. The benchmark's K-default study chose these on simulated data with long-tailed module sizes, clean, with batch effects, and under postmortem-like RNA degradation with and without covariate and quality-surrogate adjustment. At 3,000 features with 12 or 24 planted modules (150 samples), 32 components (genes) and 24 (transcripts) scored on held-out replicates on average 0.008 and 0.005 ARI below the best fixed count for each dataset, and better than training three times the planted module count, which scored 0.023 and 0.090 below it. At the size of real data (about 133,000 transcripts or 20,000 genes, 48 or 160 planted modules, 150 or 350 samples), 24 was still the best fixed count for transcripts, and larger counts did worse (ARI 0.406 at 24, 0.349 at 48, 0.315 at 192); the best transcript count depended more on the number of samples (16 to 24 at 150 samples, 24 to 48 at 350) than on the number of transcripts. For genes the best count grew: 96 to 128 components were best, and 32 scored 0.065 ARI below the rule's 96. With the same 48 planted modules the best gene count was 48 at 3,000 genes and 96 at 20,000, so the number of genes drives it, not only the number of modules. Gene counts between 3,000 and 20,000 were not simulated; the rule interpolates between them.

`bsvae-sweep-k` chooses `K` from the data instead, and is optional: in the same study it did no better than the defaults (0.018 ARI lower at gene level, 0.003 lower at transcript level) and trains a model per `K` and replicate. It chooses `K` by seed stability (the default, `--stability-reps 3`): the `K` whose held-out assignments agree best across replicates. That `K` is the base of the over-clustering, not an estimate of the module count. On the transcript-level reference simulations, which plant 12 modules, it was 4–8, and the final fit trains 3 × `K` components (at least 20; `--over-cluster-factor`, `--min-components`), as the benchmark's `bsvae_stability_k` row does. That row scored close to or above BSVAE given the planted count (see [Benchmarking](benchmarking.md)). Training the selected `K` as is (`--over-cluster-factor 1 --min-components 0`) is not recommended. Selecting by held-out ELBO (`--stability-reps 1`) left more features unassigned and scored lower in the benchmark.

## Practical Starting Points

Small pilot:

```bash
bsvae-train pilot \
  --dataset data/expression.csv \
  --n-modules 8 \
  --latent-dim 12 \
  --epochs 30
```

Typical baseline, with the settings the benchmark study validated (`bsvae.benchmark.runners.BSVAE_DEFAULTS`):

```bash
bsvae-train study1 \
  --dataset data/expression.csv \
  --epochs 150 --warmup-epochs 30 --hidden-dims "[256,128]" \
  --beta 2.0
```

(Without `--n-modules`, gene-level input trains 32 components, more for larger gene sets (96 at 20,000 genes); post-processing merges the rest.) The rest of the benchmarked configuration is the defaults: input normalisation, latent dimension 32, batch size 128, learning rate 5e-4, the entropy balance loss at strength 0.1 and separation strength 0.1.

Transcript-level data: train with the same settings, then pass the transcript-to-gene map to `extract-modules`, which applies gene coherence and runs the isoform-specific scan:

```bash
bsvae-train iso1 \
  --dataset data/transcripts.csv \
  --feature-level transcript \
  --epochs 150 --warmup-epochs 30 --hidden-dims "[256,128]" \
  --beta 2.0

bsvae-networks extract-modules \
  --model-path results/iso1 \
  --dataset data/transcripts.csv --expr data/transcripts.csv \
  --tx2gene data/tx2gene.tsv \
  --covariates data/covariates.tsv --max-target-corr 0.4 \
  --output-dir results/iso1/modules
```

`bsvae-train` reads `--tx2gene` only for the hierarchical loss, `--isoform-stratified` and the default component count, so the training command leaves it out and names the level with `--feature-level transcript` (24 components). `--covariates` (log library size and other technical covariates, samples in the first column) and `--max-target-corr 0.4` lower the null type-I error of the scan.

On the reference simulations (`scripts/benchmark_sims.py`), `--beta` between 1 and 2 with input normalisation and no latent-correlation loss recovered modules best; `--latent-corr-strength 0.5`, which earlier runs used to counteract the over-weighted KL, lowers ARI now that the KL is scaled per element. The hierarchical loss (`--hier-strength` with `--isoform-stratified` and `--tx2gene`) is optional and off in the benchmarked configuration. Its benchmark row (`bsvae_hier`, `--hier-strength 0.05`) was scored without the gene-coherence step that `bsvae` applies: against BSVAE also scored without coherence (`bsvae_raw`), the hierarchical loss raised transcript-level ARI from 0.70 to 0.73, and the coherence step alone raised it to 0.78; the two together have not been benchmarked. The loss trades isoform-split detection for within-gene agreement: `--hier-strength 0.05` keeps most switched isoforms separable, while `--no-hier-corr-weight` forces isoforms together and halves split detection.

Optional model-selection workflow (on the K-default simulations it did no better than the defaults):

```bash
bsvae-sweep-k sweep1 \
  --dataset data/expression.csv \
  --k-grid 8,12,16,24,32 \
  --sweep-epochs 60 \
  --stability-reps 5 \
  --val-frac 0.1 \
  --final-epochs 150 --warmup-epochs 30 --hidden-dims "[256,128]" \
  --beta 2.0
```

The final model trains 3 × the selected `K` components (at least 20). `--final-epochs` defaults to `--sweep-epochs`, so set it to train the final model for the full 150 epochs. With transcript-level data, add `--tx2gene` so the held-out split keeps each gene's isoforms together.
