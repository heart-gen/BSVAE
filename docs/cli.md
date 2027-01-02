# Command-Line Interface

This reference documents the installed CLI entry points defined in `pyproject.toml`.

## `bsvae-train`

Train a `GMMModuleVAE` on a `features x samples` matrix.

```bash
bsvae-train NAME --dataset PATH [options]
```

Required:

- `NAME`: experiment name
- `--dataset`: expression matrix path
- `--samples` / `--exclude-samples`: id files (one sample per line) restricting training to a sample subset; used for cross-fitting (train one model per fold on the other folds' samples) and pass the same subset to `extract-modules`

Common options:

- `--outdir` default `results`
- `--seed` default `13`
- `--epochs` default `100`
- `--batch-size` default `128`
- `--lr` default `5e-4`
- `--checkpoint-every` default `10`
- `--warmup-epochs` default `20`
- `--transition-epochs` default `10`
- `--freeze-gmm-epochs` default `0`
- `--n-modules` default `None`: GMM components to train; when not given, 24 for transcript-level input and, for gene-level input, 32 growing with the number of genes (32 × (genes / 3,000)^0.5 on a log grid, at least 32: 64 at 10,000 genes, 96 at 20,000; see [Choosing K](hyperparameters.md#choosing-k))
- `--feature-level` default `None`: `gene` or `transcript`, which sets the default `--n-modules`; when not given, transcript if `--tx2gene` is given, otherwise gene
- `--latent-dim` default `32`
- `--hidden-dims` default `[512, 256, 128]`
- `--dropout` default `0.1`
- `--use-batch-norm` / `--no-batch-norm`
- `--sigma-min` default `0.3`
- `--normalize-input` / `--no-normalize-input` (default on: z-score each feature across samples before encoding)
- `--diag-covariance` (one variance per latent dimension per component instead of isotropic)
- `--beta` default `1.0` (a true per-element ELBO weight; see `--no-kl-per-element`)
- `--no-kl-per-element` legacy KL scaling (sum over latent dims), whose effective β grows with the number of samples
- `--free-bits` default `0.0`
- `--kl-warmup-epochs` default `0` (ramp counted from the start of the GMM phase)
- `--kl-anneal-mode` `linear` or `cyclical`
- `--kl-cycle-length` default `50`
- `--sep-strength` default `0.1`
- `--sep-alpha` default `2.0`
- `--bal-strength` default `0.1`
- `--bal-type` default `entropy` (`uniform` pushes equal module sizes, `none` disables)
- `--bal-scale-gmm`
- `--bal-ema-blend` default `0.5`
- `--pi-entropy-strength` default `0.0`
- `--hier-strength` default `0.0`
- `--hier-margin` default `1.0` (isoform pairs closer than this in latent space are left alone)
- `--no-hier-corr-weight` disable weighting isoform pairs by their positive expression correlation
- `--corr-strength` default `0.0`
- `--latent-corr-strength` default `0.0`
- `--contrastive-strength` default `0.0` (size-invariant neighbour-contrastive latent alignment)
- `--contrastive-k` default `5`, `--contrastive-tau` default `0.1`, `--contrastive-min-corr` default `0.3`
- `--masked-recon`
- `--tx2gene` (header optional; Ensembl version suffixes are stripped on both sides)
- `--keep-tx-version`
- `--isoform-stratified` (gene-grouped batches so all isoforms of a gene co-occur)
- `--p-multi` default `0.5`
- `--collapse-min-usage` default `0.002` (absolute usage floor for dead-component revival)
- `--collapse-threshold` deprecated and ignored
- `--collapse-noise-scale` default `0.5`
- `--num-workers` default `0`
- `--amp` mixed-precision (bfloat16) forward pass on CUDA
- `--no-eval`
- `--eval-batch-size`
- `--no-cuda`
- `--log-level`
- `--no-progress-bar`

Outputs:

- `model.pt`
- `specs.json`
- `train_losses.csv`
- `model-<epoch>.pt` when checkpointing is enabled

## `bsvae-sweep-k`

Run a held-out validation sweep over candidate `K` values and, by default, retrain on the full dataset with the selected `K` over-clustered.

```bash
bsvae-sweep-k NAME --dataset PATH [options]
```

Key options:

- `--k-grid` comma list or `start:end:step`
- `--sweep-epochs` default `60`
- `--stability-reps` default `3`
- `--stability-seed` default `13`
- `--stability-resample` default `seed`: what varies between stability replicates; `bootstrap` also trains each replicate on a bootstrap resample of the samples (columns, with replacement) and assigns its held-out features through the same resample
- `--val-frac` default `0.1`
- `--val-seed` default `13`
- `--train-final` enabled by default
- `--no-train-final`
- `--final-epochs`
- `--over-cluster-factor` default `3.0`: the final model trains this many times the selected `K` components
- `--min-components` default `20`: the fewest components the final model trains

All model, loss and schedule flags are shared with `bsvae-train` (same parser groups, same defaults), so the selected `K` is selected with the model you will train.

Selection behavior:

- `--stability-reps > 1` (the default, 3): select the best `K` by mean pairwise ARI of the held-out-feature assignments across replicates; ties are broken by held-out ELBO. With `--stability-resample bootstrap` the replicates differ in their sample resample as well as their seed, so the agreement also reflects sampling variation; it needs `--stability-reps` of 2 or more
- `--stability-reps 1`: select the best `K` by held-out ELBO (reconstruction + β·KL, without the regularisers, which are not comparable across `K`)
- with `--tx2gene`, the held-out split is made by gene so sibling isoforms never straddle the split

Final fit: the selected `K` is the base of the over-clustering, not the module count. The final model trains `max(--min-components, --over-cluster-factor × K)` components, capped at one component per 25 features (3 × `K`, at least 20, by default; the rule the benchmark harness uses), and `bsvae-networks extract-modules` merges components whose eigengenes correlate. `--over-cluster-factor 1 --min-components 0` trains the selected `K` as is. `sweep_summary.json` records `selected_k` and `final_n_components`, also with `--no-train-final`, so a separate `bsvae-train --n-modules` run can use the same count.

Outputs:

- `results/<name>/sweep_k/sweep_results.csv`
- `results/<name>/sweep_k/sweep_summary.json`
- `results/<name>/sweep_k/k<K>/rep_<rep>/...`
- `results/<name>/final_k<components>/...` when final retraining is enabled (`<components>` is `final_n_components`)

## `bsvae-networks`

Post-training utilities for trained models.

Subcommands:

- `extract-networks`
- `extract-modules`
- `export-latents`
- `latent-analysis`

### `extract-networks`

Build sparse feature-feature graphs from latent outputs.

```bash
bsvae-networks extract-networks \
  --model-path results/run \
  --dataset data/expression.csv \
  --output-dir results/run/networks \
  --methods mu_cosine gamma_knn \
  --top-k 50
```

Options:

- `--methods` choices: `mu_cosine`, `gamma_knn`
- `--top-k` default `50`
- `--batch-size` default `128`
- `--no-cuda`

Outputs:

- `<method>_adjacency.npz`

### `extract-modules`

Extract GMM assignments and optional eigengenes or comparison clusters.

```bash
bsvae-networks extract-modules \
  --model-path results/run \
  --dataset data/expression.csv \
  --output-dir results/run/modules \
  --expr data/expression.csv \
  --soft-eigengenes
```

By default the GMM assignments are post-processed the way WGCNA post-processes a tree cut: modules smaller than `--min-module-size` are dissolved, modules whose eigengenes correlate above `1 - --merge-cut-height` are merged, and features whose summed responsibility for their merged module is below `--min-gamma` become unassigned ("grey", label `-1`). The cutoff is applied after merging so that a member whose responsibility is spread over several components of one over-clustered module is judged by their total (merging and kME need `--expr`).

Because merging consolidates split modules, train with more components than the modules you expect: K-means initialisation gives centroids to the largest modules first, so small modules only get a component of their own when K is larger than the module count. The `bsvae-train` defaults (24 components for transcript-level input; for gene-level input 32, growing with the number of genes to 96 at 20,000) do this without a module count; the benchmark harness, given the planted count, trains three times it (`--over-cluster-factor`, default 3).

Options:

- `--expr` expression matrix for eigengenes, merging and kME
- `--min-gamma` default `0.5`
- `--min-module-size` default `10`
- `--merge-cut-height` default `0.4`
- `--no-merge`
- `--kme-reassign`
- Gene coherence is the default annotation policy when `--expr` and `--tx2gene` are given (`--no-gene-coherence` disables it; raw labels are always written to `modules_raw.csv`): an isoform assigned to a module other than its gene's majority module is moved back to the gene's module unless its sibling-residual kME to that other module reaches `--min-kme` at BH FDR 0.05. In the same run the isoform-specific residual scan over every multi-isoform transcript is written to `isoform_specific.csv` from the raw labels (`--no-isoform-calls` to skip), so module membership and isoform-specific divergence are two independent outputs: the residual test is the primary evidence for divergence and raw-label discordance is an annotation (`label_discordant`). This removes divergence driven by abundance noise alone. On the abundance-confounding simulations (`scripts/benchmark_confounding.py`, 600 genes × 150 samples) raw BSVAE spreads the isoforms of 28–46 % of unswitched genes over two or more modules (WGCNA 22–34 %), most often for rare isoforms; with `--gene-coherence` that false-split rate falls to 11–19 % and transcript-level ARI rises by about 0.1 (for example 0.73 to 0.87 with no switching), while detection of true switches falls from 0.89 to 0.63 for abundance switches (WGCNA 0.73) and from 0.72 to 0.40 for compensated usage shifts at unit strength (WGCNA 0.48). The decision is made by the FDR test; the kME floor is not binding below 0.3. Use it when false divergence matters more than recall of switches; the hierarchical loss (`--hier-strength 0.05 --isoform-stratified`) sits between the two (false splits 25–35 %, switch detection 0.81). Writes `gene_coherence.csv`.
- `--min-kme` default `0.3`
- `--loo-eigengene` default `approx` (leave-one-gene-out eigengene in the residual scan; `exact` or `off`; see `isoform-specific`)
- `--covariates`, `--max-target-corr`: passed to the residual scan (see `isoform-specific`)
- `--samples` / `--exclude-samples`: the sample subset the model was trained on (a model encodes profiles over its training samples, so a fold model needs the same subset here)
- `--kme-margin` default `0.1`
- `--no-postprocess` write raw `argmax(γ)` only
- `--soft-eigengenes`
- `--use-leiden` (sparse graph; safe at transcript scale)
- `--leiden-resolution` default `1.0`
- `--tx2gene`
- `--aggregate-to-gene`
- `--batch-size` default `128`
- `--no-cuda`

Outputs:

- `gamma.npz`, `hard_assignments.npz` (raw)
- `modules.csv` (`feature_id, module, module_label`; grey is `-1` / `grey`)
- `eigengenes.csv`, `kME.csv`, `merge_log.json`, `gamma_merged.npz`
- `soft_eigengenes.csv` when requested
- `leiden_modules.csv` when requested
- `gamma_gene.npz`, `hard_assignments_gene.npz` and `gene_divergent.csv` when gene aggregation is requested
- with `--expr` and `--tx2gene`: `modules_raw.csv` (labels before gene coherence), `gene_coherence.csv` (every divergent isoform tested: residual kME, q-value, `kept`) and `isoform_specific.csv` (the residual scan; columns as for `isoform-specific`)

### `consensus-modules`

Majority-vote consensus over several `extract-modules` runs (for example different seeds). Runs are aligned by module overlap, each feature takes the label most runs agree on, and the agreement fraction is reported as a stability score.

```bash
bsvae-networks consensus-modules \
  --modules results/seed0/modules.csv results/seed1/modules.csv results/seed2/modules.csv \
  --output-dir results/consensus
```

Options:

- `--min-agreement` default `0.5` (features below this agreement are unassigned)
- `--min-module-size` default `10`

Outputs: `consensus_modules.csv` (`feature_id, module, module_label, agreement`) and `consensus_summary.json` (per-run ARI to the consensus).

### `isoform-specific`

Call isoforms whose expression belongs to a module other than their gene's. Each multi-isoform transcript's profile is regressed on the sum of its *sibling* isoforms (linear scale, leave-one-out, so an isoform carrying a large share of its gene does not regress out its own signal); the residual is correlated with every module eigengene from `extract-modules`, after each eigengene has been residualised on the gene's own module eigengene (module eigengenes are correlated, and without this step gene-programme signal that the regression did not remove leaks into neighbouring modules and doubles the false-call rate among unswitched isoforms). A transcript is called when its residual kME to a module other than its gene's majority module reaches `--min-kme` and the correlation passes a Benjamini–Hochberg test at `--alpha`.

```bash
bsvae-networks isoform-specific \
  --dataset data/transcripts.tsv.gz --tx2gene data/tx2gene.tsv \
  --modules results/run/modules/modules.csv --output results/run/isoform_specific.csv
```

Options:

- `--min-kme` default `0.3` (effect-size floor; with the residualised eigengenes this keeps precision at or above the previous `0.4` default while catching about 10 % more switched isoforms on the isoform simulations)
- `--alpha` default `0.05` (BH false-discovery rate for the residual correlation, Bonferroni-corrected over modules per transcript; `0` disables it). At 150 samples the kME floor dominates; with several hundred samples the test is what keeps weak-but-significant correlations from flooding the calls.
- `--loo-eigengene` default `approx`: recompute each module's eigengene without the tested gene's transcripts before scoring them (first-order downdate; `exact` recomputes the PCA per gene at higher cost; `off` disables). This removes the self-contribution of a transcript to the eigengene it is tested against; see the calibration note below
- `--covariates FILE`: samples × covariates table (first column sample id; log library size, RIN, batch dummies) regressed out of the residuals and the eigengenes before the test. Technical axes that the sibling regression does not remove otherwise produce *reproducible* false calls; on the simulations, log library size alone lowers the null type-I error from 0.10 to 0.07 and the false-positive rate from 3.5 % to 2.7 % at unchanged recall (0.71 → 0.70), raising PPV from 0.47 to 0.53
- `--max-target-corr R`: exclude as targets the modules whose eigengene correlates with the gene's own module above `R` (default none). Components into which the clustering split one programme are not divergence targets, and false calls concentrate on them (null type-I error 0.82 for targets correlated above 0.6 with the gene's module, 0.47 at 0.4–0.6, 0.20 below 0.2); `0.4` brings the overall null type-I error to nominal (0.05 under cross-fitting) at a recall cost of about 0.02
- `--folds FILE` with one `--modules` file per fold: cross-fitting (see below)
- `--no-module-agreement`: with `--folds`, do not require the target module to agree across folds
- `--no-residualize-eigengenes`, `--no-leave-one-out` restore the previous behaviour
- `--keep-tx-version`

Output columns: `gene_id, gene_module, isoform_module, label_discordant, best_other_module, kme_residual, p_value, q_value, r2_gene, n_isoforms, mean_expr, called`.

Cross-fitting: a transcript tested against modules learned on the same samples carries a selection bias that no eigengene correction removes. `--folds` (TSV `sample_id, fold`) with one `modules.csv` per fold scores every fold's samples against the labels of a model that did not see them (train each fold model with `bsvae-train --exclude-samples fold_f.txt` and extract its modules with the same `--exclude-samples`), turns the per-fold residual kME of every module into signed z-scores, combines them with Stouffer's method (weights √n), and only then picks the best module (combining per-fold maxima instead is anti-conservative). Output adds `z_combined`, `modules_agree` and `kme_fold<f>`. On the simulations two-fold cross-fitting costs 0.05 recall (0.71 → 0.66 at 4 % switch prevalence) and leaves the label-concordant stratum at the nominal type-I error (0.064), but it does **not** remove the inflation among label-discordant transcripts (0.25), which turned out to be reproducible structure rather than selection: split components of one programme (`--max-target-corr`) and library-size signal (`--covariates`). With both, the cross-fitted null type-I error is 0.05 overall.

```bash
bsvae-networks isoform-specific \
  --dataset data/transcripts.tsv.gz --tx2gene data/tx2gene.tsv \
  --modules fold0/modules/modules_raw.csv fold1/modules/modules_raw.csv --folds folds.tsv \
  --covariates data/sample_covariates.tsv --output results/isoform_specific_crossfit.tsv
```

Calibration: the residual p-values are close to nominal for transcripts whose raw module label is not the module they are tested against (type-I error 0.06 at 0.05 on abundance-only simulations). For transcripts whose raw label *is* the tested module, the module eigengene is recomputed without the gene's transcripts by default (leave-one-gene-out, approximate; `loo_eigengene="exact"` in the API recomputes the PCA), which lowers their type-I error from 0.50 to 0.29; the rest is selection by the clustering on the same data, so for those transcripts (`label_discordant`) treat the p-value as a ranking and confirm on held-out samples or an independent region (`target-genes-combine`).

Rare transcripts: a low-abundance isoform has an attenuated correlation with every eigengene, so its achievable kME is bounded by its sampling noise rather than by biology. On simulations where minor isoforms carry about a tenth of their gene, the lowest-expressed third of switched isoforms is called about a third of the time at 150 samples, so more samples (or deeper quantification, or pooling regions with `target-genes-combine`) is the lever, not a lower threshold. Removing zeros from the reconstruction loss (`--masked-recon`), filtering low-expression features before training and training on negative-binomial Pearson residuals (`bsvae.utils.preprocess.pearson_residuals`) were evaluated and do not improve rare-isoform recovery, so log-normalised input remains the default; details are in the CHANGELOG and `scripts/benchmark_rare_isoforms.py`. Simulated scenarios also write `expr/counts_features_x_samples.tsv.gz` for count-aware methods.

### `target-genes`

Targeted-gene mode: test the isoforms of candidate genes or GWAS loci for module membership against a transcriptome-wide module solution, without re-training. Only the target isoforms are tested, so multiplicity is controlled within the target set and rare isoforms whose correlations are too weak for a transcriptome-wide call become reportable. The modules, eigengenes and neighbours all come from the full run; a target gene is never clustered on its own.

```bash
# candidate genes (Ensembl IDs, or symbols with --annotation)
bsvae-networks target-genes --dataset data/transcripts.tsv.gz --tx2gene data/tx2gene.tsv \
  --modules results/run/modules/modules.csv --genes candidates.txt --output-dir results/run/targets

# GWAS loci: index SNPs or credible-set intervals in BED, genes within 500 kb
bsvae-networks target-genes --dataset data/transcripts.tsv.gz --tx2gene data/tx2gene.tsv \
  --modules results/run/modules/modules.csv --bed scz_loci.bed --annotation gencode.v44.annotation.gtf.gz \
  --rule window --window 500000 --counts data/transcript_counts.tsv.gz \
  --covariates data/samples.tsv --condition dx --output-dir results/run/scz_loci
```

Targets (combine freely):

- `--genes` one Ensembl gene ID or symbol per line (symbols need `--annotation`)
- `--transcripts` one transcript ID per line
- `--bed` loci (`chrom start end [name]`, 0-based) with `--annotation` (GTF/GFF `gene` records, or a BED-like `chrom start end gene_id [gene_name] [strand]` table); genes are chosen per locus by `--rule overlap` (gene body overlaps the locus), `window` (default; locus extended by `--window` bp on each side, so a one-base BED of index SNPs means "within 500 kb of the SNP") or `closest` (`--n-closest` genes by TSS distance). The mapping is written to `loci_genes.tsv` with distances.

Test, per target isoform:

1. the residual after regressing the isoform on its sibling isoforms (single-isoform genes use their own centred profile);
2. kME to every module eigengene, each residualised on the gene's own module eigengene;
3. the best module other than the gene's own (with `--max-target-corr R`, also excluding the modules whose eigengene correlates with the gene's module above `R`, the split components of one programme; the exclusion applies inside every null too, and `n_targets` reports the eligible modules), against a null: `--null permutation` (default; the residual is permuted over samples `--n-perm` times and the maximum |kME| over the other modules forms the null, which handles best-module selection and sparse, non-Gaussian profiles), `matched` (observed best-other |kME| of the `--n-matched` non-target isoforms that sit in their gene's own module, closest in mean expression and zero fraction, which also absorbs residual leakage) or `analytic` (t-test);
4. BH within the target set (`--alpha`, default 0.05) plus the effect-size floor `--min-kme` (default 0.2, lower than the transcriptome-wide caller's 0.3 because the calibrated test should decide once samples are plentiful: on simulations with rare switched isoforms and 500 samples, the floor at 0.2 raises recall of switched isoforms from 0.58 to 0.71 for hard switches and 0.33 to 0.57 for partial switches, with under 10 % false calls among unswitched isoforms; at 150 samples the test itself is the binding constraint and results match the transcriptome-wide caller);
5. with `--counts`, a reliability estimate from the negative-binomial sampling noise of each profile and a disattenuated kME (`kme_residual / sqrt(reliability)`), so rare isoforms are ranked by the correlation they would have without sampling noise;
6. with `--covariates` and a two-level `--condition`, the best-other kME per group and a Fisher-z interaction test (`p_interaction`): does membership differ between cases and controls.

Outputs in `--output-dir`:

- `target_isoforms.tsv`: `gene_id, n_isoforms, single_isoform, mean_expr, zero_fraction, gene_module, isoform_module, kme_gene_module, n_targets, best_other_module, kme_residual, p_value, q_value, r2_gene, called` plus `reliability, kme_disattenuated` and the condition columns when requested
- `target_genes.tsv`: per gene, the modules its isoforms occupy, `divergent` (isoforms in two or more modules, or any isoform called), best isoform and minimum q
- `target_neighbours.tsv`: for each called isoform, the `--n-neighbours` members of its target module most correlated with the residual, with their kME (hub status)
- `target_loci.tsv` (with `--bed`): per locus, genes and isoforms tested, isoforms called, modules hit and a binomial p-value for concentration in the most frequent module

What it cannot do: it needs a transcriptome-wide `extract-modules` run first, it cannot rescue transcripts that quantification dropped, and it does not move the noise ceiling of a rare isoform (see `isoform-specific`); it lowers the multiplicity burden and reports calibrated evidence for exactly the genes you care about.

### `target-genes-combine`

Combine `target-genes` results from several cohorts, tissues or brain regions into one evidence table per isoform. Each cohort's test asks whether the isoform's residual tracks a module other than its gene's against that cohort's own module solution, so the p-values combine with Stouffer's method (weights √n with `--n-samples`, otherwise equal) without aligning modules across cohorts; module identity is reported per cohort. A combined call needs BH FDR < `--alpha` (0.05), mean |kME| ≥ `--min-kme` (0.25) and at least `--min-cohorts` (2) cohorts. This is the lever for 150-sample regions. On simulations of six 150-sample regions of one truth with rare (8 % of gene) switched isoforms, a single region recovers 0.71 of hard switches and 0.47 of partial switches (0.52 and 0.30 of the lowest-abundance third); pooling six regions gives 0.83 and 0.63 (0.71 and 0.40 for the rare third) at a 5–6 % false-call rate among unswitched isoforms, and three regions already give 0.83 and 0.53. The 0.25 floor matters: at 0.2 recall reaches 0.92 but false calls grow with every region added (16 % at six).

```bash
bsvae-networks target-genes-combine \
  --inputs DLPFC=results/dlpfc/targets/target_isoforms.tsv HIPP=results/hipp/targets/target_isoforms.tsv \
  --n-samples DLPFC=160 HIPP=150 --output results/brain_targets_combined.tsv
```

Dependent cohorts: when the same donors contribute to several regions (BrainSEQ, GTEx), the per-region tests are not independent and a plain Stouffer sum overstates the evidence. `--correlation empirical` (default) applies Strube's correction: the correlation of per-isoform z-scores between cohorts is estimated on isoforms that are not nominally significant in any cohort and enters the denominator, so shared donor effects do not inflate the combined z. `--min-called N` additionally requires N single-cohort calls. Note that the false-call rates quoted above are false-positive rates among unswitched isoforms; the positive predictive value among calls depends on how rare true switches are (at 5 % prevalence a 5 % false-positive rate with 0.8 recall gives a PPV near 0.46), which `scripts/benchmark_calibration.py` and the heterogeneity simulation report explicitly.

Output columns: `gene_id, n_cohorts, n_called, mean_abs_kme, max_abs_kme, z_combined, p_combined, modules, q_combined, called`.

### `isoform-residuals`

Write the gene-programme-removed residual matrix itself (what `isoform-specific` correlates with the eigengenes), for custom downstream analysis. Clustering the residuals alone does **not** recover isoform-specific modules: switched isoforms are too few per module to form clusters of their own, so the membership test above is the recommended route.

```bash
bsvae-networks isoform-residuals \
  --dataset data/transcripts.tsv.gz --tx2gene data/tx2gene.tsv \
  --output results/residuals.tsv.gz --stats results/residual_stats.tsv
```

Options:

- `--min-isoforms` default `2`
- `--keep-tx-version`

### `module-quality`

Per-module quality (size, mean within-module correlation, eigengene variance explained, kME distribution), optional Fisher enrichment of GMT annotation sets with Benjamini–Hochberg q-values, and optional preservation of the modules in a second dataset (permutation Z-score of within-module density, `Z_density`, with WGCNA's conventions: > 2 weak, > 10 strong; plus `cor_kME`, the correlation of members' kME between datasets).

```bash
bsvae-networks module-quality \
  --modules results/run/modules/modules.csv --expr data/expression.csv \
  --test-expr data/replication.csv --annotations go.gmt --output-dir results/run/quality
```

Options:

- `--test-expr`, `--n-perm` default `200`
- `--annotations` (GMT), `--min-overlap` default `3`

Outputs: `module_quality.csv`, `module_preservation.csv`, `module_enrichment.csv`.

### `regress-covariates`

Remove known sample covariates (batch, sex, age, cell-type proportions, ...) from every feature profile by least squares before training, the way `limma::removeBatchEffect` does; numeric covariates are centred, categorical ones one-hot encoded.

```bash
bsvae-networks regress-covariates --dataset data/expression.csv --covariates data/samples.tsv --columns batch,sex --output data/expression_corrected.tsv.gz
```

### `export-latents`

Export latent arrays for all features.

```bash
bsvae-networks export-latents \
  --model-path results/run \
  --dataset data/expression.csv \
  --output results/run/latents
```

Options:

- `--batch-size` default `128`
- `--no-cuda`

Output:

- `latents.npz` or `<output>.npz` with arrays `mu`, `logvar`, `gamma`, and `feature_ids`

### `latent-analysis`

Run clustering, embeddings, and optional covariate correlations on latent outputs.

```bash
bsvae-networks latent-analysis \
  --model-path results/run \
  --dataset data/expression.csv \
  --output-dir results/run/latent_analysis \
  --kmeans-k 10 \
  --umap
```

Options:

- `--kmeans-k`
- `--gmm-k`
- `--umap`
- `--tsne`
- `--tsne-perplexity` default `30.0`
- `--covariates`
- `--batch-size` default `128`
- `--no-cuda`

Outputs may include:

- `latent_mu.csv`
- `latent_logvar.csv`
- `latent_clusters.csv`
- `latent_embeddings.csv`
- `latent_covariate_correlations.csv`

## `bsvae-simulate`

Simulation and benchmarking utilities.

Subcommands:

- `generate`
- `benchmark`
- `init-config`
- `generate-grid`
- `generate-scenario`
- `validate-grid`

### `generate`

```bash
bsvae-simulate generate \
  --output data/sim.csv \
  --save-ground-truth data/gt.csv
```

Important options:

- `--n-features` default `500`
- `--n-samples` default `200`
- `--n-modules` default `10`
- `--within-corr` default `0.8`
- `--between-corr` default `0.0`
- `--noise-std` default `0.2`
- `--seed` default `13`

### `benchmark`

```bash
bsvae-simulate benchmark \
  --dataset data/sim.csv \
  --ground-truth data/gt.csv \
  --model-path results/run \
  --output results/run/sim_metrics.json
```

Assignments are post-processed first (same flags as `extract-modules`; `--no-postprocess` scores raw `argmax(γ)`). The JSON holds the grey-aware metrics: `ari_all`/`nmi_all` (grey as its own label), `ari_assigned`/`nmi_assigned` (grey dropped on either side), grey precision/recall, best-match Jaccard/F1, module counts and `n_features`.

### Scenario-grid commands

```bash
bsvae-simulate init-config --output sim.yaml            # gene-level nb_latent_modules
bsvae-simulate init-config --output iso.yaml --isoform  # transcript-level nb_isoform_modules
bsvae-simulate generate-grid --config sim.yaml --outdir results/sim_pub_v1 --reps 30 --base-seed 13
bsvae-simulate generate-scenario --config sim.yaml --scenario-id S001__... --rep 0 --outdir results/sim_pub_v1
bsvae-simulate validate-grid --grid-dir results/sim_pub_v1
```

Per-replicate outputs are written under:

`<outdir>/scenarios/<scenario_id>/rep_<rep>/`

Common files:

- `expr/features_x_samples.tsv.gz`
- `expr/samples_x_features.tsv.gz` (when `outputs.emit_wgcna_matrix` is true)
- `truth/modules_hard.csv` (`module` is `-1` for null features), `truth/modules_overlap.csv`
- `truth/tx2gene.tsv`, `truth/modules_gene.csv`, `truth/switch_table.tsv.gz` for the isoform family (the switch table's `mechanism` column is `switch` for an uncompensated abundance switch, `usage` for a compensated usage shift that leaves the gene total unchanged — generator keys `usage_rate`, `usage_strength`, `usage_from`; `sample_seed` draws a second cohort of the same truth with new samples, and `tissue_shift` changes the second cohort: with `tissue_shift_mode: modules` (default in the preservation benchmark) that fraction of modules dissolves and their genes scatter over the other modules, with `genes` that fraction of signal genes moves at random; moved genes are flagged in `modules_gene.csv` as `tissue_shifted` and dissolved modules are listed in the metadata)
- `method_inputs.json`
- with `postmortem` on: `truth/postmortem_latents.tsv.gz` (the hidden degradation axes per sample), a `degradation_sensitivity` column in `truth/gene_metadata.tsv.gz`, and `rin`, `age`, `sex` and `pmi` in `covariates.tsv.gz`; with `adjust` other than `none`: `expr/features_x_samples_raw.tsv.gz` (the matrix before adjustment)

Postmortem stress (generator keys, both families; `bsvae.simulation.postmortem` documents every key): `postmortem` (`none`, `moderate` or `severe`) adds RNA degradation along two partly related axes, with a heavy-tailed per-feature sensitivity that isoforms of a gene share in proportion `pm_isoform_share` (direction and log sensitivity alike, so 1 gives a gene-level response), linked to the condition label (`pm_condition_corr`) and to batch (`pm_batch_shift`); a measured RIN that is a noisy proxy of it (`pm_rin_corr`); and age and sex effects. Any `pm_*` key overrides the preset. The presets are placeholders until calibrated against a real cohort. `adjust` (`none`, `measured` or `measured_qsv`) applies the user's adjustment before training: `measured` regresses log library size, batch (as categories), RIN, age and sex out of every feature, keeping its mean; `measured_qsv` also regresses qSVA-style quality surrogate variables estimated from the most degradation-sensitive 5 % of features. Arms that differ only in `adjust` share their counts.

Configs are JSON by default; YAML is accepted when PyYAML is installed (`pip install bsvae[yaml]`).

Counts are library-size normalised with DESeq-style median-of-ratios size factors (`generator.normalization: "median_ratio"`, the default) before the log2 transform. Plain CPM (`"cpm"`) is available but makes every feature without module signal co-vary against the large modules, so "null" features are no longer null and no method can leave them unassigned.

## `bsvae-benchmark`

Head-to-head benchmark of BSVAE and WGCNA on a scenario grid. WGCNA runs through `Rscript` with the packaged `wgcna.R` (R with the `WGCNA` package must be installed; otherwise its rows are recorded as skipped).

```bash
bsvae-benchmark check-env
bsvae-benchmark run --config iso.yaml --outdir results/bench --methods bsvae,wgcna --seeds 0,1,2 --reps 3
bsvae-benchmark run --config iso.yaml --outdir results/bench_rep7 --methods bsvae --rep-ids 7   # one replicate (e.g. per SLURM task)
bsvae-benchmark summarize --results results/bench/results.tsv
```

`run` selection and resume options:

- `--rep-ids` default `None`: comma list of replicate indices to run; overrides `--reps`
- `--scenario-ids` default `None`: comma list of scenario ids to restrict the grid
- `--k-mode` default `oracle`: how the BSVAE methods set their component count. `oracle` trains with the true module count times `--over-cluster-factor`; `elbo` and `stability` run one `bsvae-sweep-k` per dataset (cached under `<outdir>/methods/_ksweep` and shared by concurrent rows; `bootstrap` runs a second one with `--stability-resample bootstrap`, cached beside it, and applies the stability rule to it) over `--k-grid` (default `4,6,8,12,16,24,32`) with `--sweep-epochs` (default `60`) and `--stability-reps` (default `3`), and take the held-out-ELBO or the stability-selected K; the methods `bsvae_elbo_k` and `bsvae_stability_k` force a mode. The selected K and both candidates are written to `metrics.json` and the results table. On real data choose the component count as in [Choosing K](hyperparameters.md#choosing-k)
- `--method-timeout` default `7200`: seconds allowed to an external method process (`acorde`, `twn`) before the row fails
- `--no-resume`: ignore an existing `results.tsv` and re-run every row (by default finished rows are skipped)
- `--no-normalize-input`: do not z-score each feature across samples before encoding (on by default for BSVAE methods, as on `bsvae-train`, which takes the same flag)

`summarize` groups the rows with `--by` (default `scenario_id,method`, any comma list of columns) and writes to `--output` or stdout. See [Benchmarking](benchmarking.md) for the SLURM layout, output schemas and results.

BSVAE is trained with `--over-cluster-factor` (default 3) times the true module count and merged back by post-processing; pass `--over-cluster-factor 1` to train with the true K. Methods: `bsvae`, `bsvae_consensus` (majority vote over `--consensus-runs` seeds, default 3), `bsvae_isoform` (isoform-specific membership calls, scored by switched-isoform recall/precision/ARI), `bsvae_regressed` / `wgcna_regressed` (batch regressed out of the simulated matrix first), `wgcna` (signed network, the WGCNA authors' recommendation), `wgcna_unsigned`, `wgcna_signed`, `wgcna_k<N>` (WGCNA's network cut into N clusters by spectral clustering of the TOM, for a resolution-matched comparison), `bsvae_elbo_k` / `bsvae_stability_k` / `bsvae_bootstrap_k` (`bsvae` with K chosen from the data, see `--k-mode`), and the comparison methods below. A BSVAE method name with the suffix `_c<N>` (`bsvae_c24`) trains exactly N components, and `_fpc<M>` (`bsvae_fpc100`) one component per M features with at least 20, whatever the module count and `--k-mode`: data-free defaults for the component count. A BSVAE method name with the suffix `_oc<F>` (`bsvae_oc2`, `bsvae_stability_k_oc4`, `bsvae_oc2p5` for 2.5) trains exactly F times its module count, without the 20-component floor, under its own output directory, so several factors can run on one dataset and share its K sweep.

Comparison methods (`bsvae.benchmark.methods`):

- `usage_network`: transcript-usage network — logit isoform fractions within each gene (single-isoform genes grey) clustered with WGCNA, so modules follow co-varying usage rather than abundance.
- `ica` / `nmf`: FastICA and NMF on the transcript matrix with the same component count as BSVAE; a feature joins the component with its largest standardised loading (|z| ≥ 2) or the basis column carrying at least half of its reconstruction, otherwise grey; components below the minimum module size are dissolved.
- `acorde`: the acorde isoform co-expression pipeline (Arzalluz-Luque et al. 2022) re-implemented in R with `dynamicTreeCut`: hierarchical clustering on 1 − |cor|, dynamic tree cut (deepSplit 3, minimum cluster 20), metatranscript merging at height 0.2. Its within-cluster correlation filter and forced expansion were tuned for percentile correlations on single-cell data and empty every cluster on bulk Pearson correlations, so they are off by default (`run_acorde(lowcor_threshold=3, expand=True)` restores them). Needs `Rscript` with `dynamicTreeCut` (installed with WGCNA).
- `twn`: transcriptome-wide network (Saha et al. 2017) — a sparse Gaussian graphical model over gene total expression and isoform ratios with the paper's penalty structure (λ_tt 0.5, λ_ti 0.4, λ_ii 0.4, within-gene λ_s 0.05), solved with the R `glasso` package instead of the original MATLAB QUIC; within-gene edges are removed as in the original. It yields edges, not modules, so it is scored with edge metrics: `edge_tt_precision` (gene–gene edges within one true module), `edge_tt_recall` (against the simulator's top within-module pairs), `edge_ti_switched_precision/recall` (isoform-ratio edges of switched or usage-regulated isoforms to genes of their target module) and `edge_ti_unswitched_false_rate` (unswitched isoforms with a cross-module gene edge). Module methods get the same gene-level edge metrics from their labels (`edges_from_labels`: top-10 correlated gene pairs within each module) so TWN can be compared. Needs `Rscript` with `glasso`.

`run` writes one row per (scenario, replicate, method, seed) to `results.tsv` as soon as it finishes (resumable with the same command), per-run outputs under `scenarios/<id>/rep_<r>/methods/<method>/seed_<s>/`, and `summary.tsv` (mean ± sd per scenario and method). BSVAE options (`--epochs`, `--latent-dim`, `--hier-strength`, `--isoform-stratified`, ...), post-processing options (`--min-gamma`, `--min-module-size`, `--merge-cut-height`, `--no-postprocess`) and WGCNA options (`--wgcna-network-type`, `--wgcna-soft-power`, `--wgcna-min-module-size`, `--wgcna-merge-cut-height`, `--wgcna-threads`) can be overridden. `scripts/benchmark_sims.py` drives the same harness over seven laptop-sized reference scenarios; `scripts/benchmark_confounding.py` runs the abundance-confounding sets (abundance-only, usage-only, usage-to-gene-signal ratio, switch versus usage) and stratifies false divergence by isoform abundance; `scripts/benchmark_preservation.py` measures reproducibility across random initialisations, donor bootstraps, an independent cohort and a partially changed tissue (ARI, module preservation Z_density / cor_kME, and reproducibility of isoform-specific divergence for genes with and without a true switch). `scripts/benchmark_calibration.py` measures the type-I error and replication of the residual scan, `scripts/benchmark_pooling.py` the gain from pooling regions with `target-genes-combine`, `scripts/benchmark_rare_isoforms.py` recovery of low-abundance switched isoforms, and `scripts/benchmark_defaults.py` sweeps the residual-scan settings (`--loo`, `--covariates`, `--target-corrs`, `--designs`). Every label method is also scored after abstaining on its lowest-kME features (`ari_at_grey_*`, `coverage_metrics`), so methods that leave many features unassigned can be compared at matched coverage. See [Benchmarking](benchmarking.md).

## `bsvae-calibrate`

Fits the count simulator to a real raw-count matrix, so benchmarks run at that dataset's depth, dispersion, sample size and co-expression strength, and reports the recovery to expect at that setting **before any tuning**. Subcommands: `fit`, `report`, `draws`, `build-reference`.

```bash
# transcript-level (nb_isoform_modules) from raw transcript counts
bsvae-calibrate fit --counts tx_counts.tsv.gz --tx2gene tx2gene.tsv --outdir cal/brain_dlpfc
# gene-level (nb_latent_modules), one GTEx tissue, pre-tuning report only
awk -F'\t' 'NR==1 {for (i = 1; i <= NF; i++) if ($i == "SMTSD") c = i; next} $c == "Whole Blood" {print $1}' \
  GTEx_SampleAttributesDS.txt > blood.txt
bsvae-calibrate fit --counts GTEx_gene_reads.gct.gz --samples blood.txt --outdir cal/blood --report-only
bsvae-simulate generate-grid --config cal/brain_dlpfc/calibrated_config.json --outdir results/sim_dlpfc --reps 10
```

### `fit`

Reads raw counts (features × samples in CSV, TSV or GCT, gzipped or not, or HDF5; a `.h5ad` file keeps AnnData's samples × features layout and is transposed on load; only the selected sample columns are loaded), maps transcripts with `--tx2gene` (unmapped ones are dropped and counted), filters at the level the simulator generates (genes, or transcripts for the isoform family) and caps the gene count by subsampling whole genes. It then:

1. computes data summaries on the count scale (median-of-ratios size factors, so the simulator's `baseline_log_mean` is the log count of a typical library): mean and spread of gene log means, spread of log size factors, the trend of method-of-moments log dispersion on log mean (level, slope, residual SD), the median top-k (10) neighbour Pearson correlation of log expression with its sample-permuted null, and for transcripts the median top-isoform share and the spread of log(top/second) shares;
2. writes the **pre-tuning report** (`report.md`, `report.json`): the summaries, direct estimates, warnings that need only the data (few samples, library sizes spread more than tenfold, under-dispersed counts that look normalised, co-expression barely above its permuted null, transcript IDs without `--tx2gene`), and the **expected recovery** at the data's sample size, co-expression strength, depth (and isoforms per gene), looked up in a reference table of benchmark runs: the median and 10–90 % range of each method's assigned ARI, gene ARI and switch detection over the 10 nearest benchmarked draws, with a warning when the data lies outside the benchmarked range on any axis or farther from every draw than the reference's own spacing. `--report-only` stops here;
3. fits the simulator by matching the same summaries computed on simulated counts at the data's dimensions (common random numbers, Levenberg–Marquardt on the mismatch in Monte Carlo SDs, a weak prior around the starting values), and writes `calibrated_config.json` (a scenario config that `bsvae-simulate generate-grid` takes as it is), `summaries.tsv` (data, fitted simulation, mismatch), `fit_history.tsv`, optionally `bootstrap.tsv`, and the final report with standard errors, misfits (a summary more than 2 Monte Carlo SDs off), weakly identified parameters and parameters at a bound.

Fitted keys: `baseline_log_mean`, `baseline_log_sd`, `libsize_log_sd`, `dispersion_intercept`, `dispersion_slope`, `dispersion_sd`, `signal_scale`, and for transcripts `dominant_isoform_frac`, `iso_offset_sd` and `isoforms_per_gene` (truncated geometric fitted directly). Module count, module sizes, null fraction, factor correlation, overlap and switching cannot be identified from these summaries; they come from `--base-config` and the fitted signal is conditional on them (listed under "Fixed, not fitted"). Batch confounding and dropout are not taken from it: every calibration simulation runs with `confounding: none` and `dropout_mode: off`, and `calibrated_config.json` is written with those values, so counts generated from it and the `--recovery-reps` check use the observation model whose summaries and mismatch are reported. A base config that enables either gets a warning in the report; add them back as `grid` or `stress` entries of the calibrated config to benchmark with them.

- `--counts` (required) and `--outdir` (required)
- `--tx2gene` default `None`: with it the transcript-level `nb_isoform_modules` family is calibrated (or transcripts are summed to genes with `--family nb_latent_modules`)
- `--samples` / `--exclude-samples` default `None`: files with one sample id per line
- `--max-samples` default `None`: seeded random subset of at most this many samples
- `--family` default `auto`: `nb_isoform_modules` when `--tx2gene` is given, otherwise `nb_latent_modules`
- `--min-cpm` default `1.0`: mean CPM filter at the simulated level
- `--max-genes` default `5000`: cap on genes (whole genes, with all their transcripts)
- `--base-config` default `None`: config supplying the keys that are not fitted (default: the family's `init-config` starter)
- `--n-modules` default `None`: module count of the calibration simulations (default: the base config's)
- `--covariates` default `None`: sample covariates regressed from log expression of the data and every simulation before the co-expression summary, so batch is not fitted as module signal; `--covariate-columns` selects columns
- `--target-r` default `None`: match the simulated within-module correlation to this value instead of the data's top-k neighbour correlation
- `--sim-reps` default `2`: simulated replicates averaged per evaluation
- `--max-iter` default `20`
- `--tol` default `0.5`: stop when every fitted summary is within this many Monte Carlo SDs
- `--bootstrap` default `0`: sample bootstraps for parameter intervals (mapped through the final Jacobian, no further simulation)
- `--reference` default `None`: recovery reference table (default: the packaged one)
- `--recovery-reps` default `0`: also simulate this many replicates at the calibrated parameters (`--recovery-features`, default `2000`) and run `--recovery-methods` (default `bsvae`) on them, for recovery at exactly these parameters
- `--seed` default `13`

The packaged reference is a **starter** table (both families, 100–500 samples, 1,500 features, BSVAE and WGCNA at harness defaults, 31 draws per family with one replicate each, over a box from the legacy shallow depth to typical bulk depth); the report says so. Build a larger one with `draws` and `build-reference` and pass it with `--reference`.

### `report`

Re-grades an existing fit against another reference without refitting: `bsvae-calibrate report --fit-dir cal/blood --reference ref.tsv`.

### `draws`

Samples plausible parameter sets as a Latin hypercube over the box spanned by one or more fits (fitted values ± 2 SE and bootstrap intervals, widened by `--widen`), with ranges for the keys the data cannot identify from `--vary key=lo:hi` (repeatable; `key=v` fixes one), and writes a scenario config with one `stress` entry per draw plus a `_draws.tsv` table.

```bash
bsvae-calibrate draws --fits cal/dlpfc cal/caudate cal/hippocampus --n 200 --out study/draws.json
bsvae-benchmark run --config study/draws.json --outdir study/bench --methods bsvae,wgcna
bsvae-calibrate build-reference --bench-dir study/bench --out study/ref.tsv --label brain_v1
```

- `--n` default `200`
- `--n-samples` default `100,150,300,500`: assigned to draws in balanced rotation
- `--n-features` default `1500`: features per draw (for the isoform family, transcripts in expectation: each draw gets the matching gene count)
- `--widen` default `0.25`
- `--seed` default `13`

### `build-reference`

Joins `bsvae-benchmark run` outputs (`results.tsv`, mean over method seeds, failed rows dropped) with the summaries of each scenario's simulated counts into a reference table, and writes its provenance (label, BSVAE version, sources, summary settings) to a JSON file beside it. `--bench-dir` is repeatable; `--methods` (default `None`, all) keeps a subset; `--label` default `custom`. Scenario ids restart in every benchmark (`S001__draw_000` ...), so each row carries a `source` column (the directory name, with parent directories where names repeat) and a draw is identified by (`source`, `scenario_id`, `rep`); the same directory given twice is an error. A table without `source` is still read, with a warning when its scenario ids repeat.
