# Tutorial

This tutorial walks through the current CLI workflow from data loading to post-training analysis and simulation benchmarking.

## 1. Confirm The Data Layout

BSVAE trains on feature profiles, not sample profiles. The main matrix must be `features x samples`, except in `.h5ad` files, which keep AnnData's samples x features layout (see the supported formats below).

- rows are feature IDs
- columns are sample IDs
- CSV and TSV files use the first column as the row index
- values must be `log2(x + 1)` of normalised expression `x`: base 2 and a pseudocount of exactly 1

**The `log2(x + 1)` requirement.** The transcript-level steps (gene coherence, the isoform-specific scan, `target-genes`) undo the transform with `2^v - 1` to sum isoforms into their gene, and the CLI has no option to change the base or the pseudocount. `log2(x)` without the pseudocount gives `-inf` for unexpressed transcripts, and a different base or pseudocount distorts the gene totals. For `x`, the benchmark used counts divided by median-of-ratios size factors (the scale `bsvae-simulate` writes). CPM and TPM also add up across isoforms and run, but were not benchmarked; on the simulations, plain CPM made features without module signal co-vary with the large modules.

Do not standardise features before training. `bsvae-train` and `bsvae-sweep-k` z-score each feature profile inside the model by default (`--no-normalize-input` turns this off), and eigengenes and kME are computed on standardised profiles internally. A z-scored input matrix gives wrong gene totals and residuals at transcript level without raising an error. To remove technical covariates, use `regress-covariates`, which keeps each feature's mean so the matrix stays on the log scale.

Supported formats:

- `.csv` / `.csv.gz` and `.tsv` / `.tsv.gz`: features x samples, as above. Transpose a samples x features table before writing it.
- `.h5` / `.hdf5`: the matrix (key `data`, `matrix` or `X`) is read as stored, so it must be features x samples; optional `features` and `samples` datasets hold the IDs. Transpose a samples x features matrix before writing it.
- `.h5ad` with optional `anndata`: keep AnnData's standard samples x features layout (`obs` = samples, `var` = features). The loader transposes `adata.X` itself and takes feature IDs from `var_names` and sample IDs from `obs_names`. Do not transpose the AnnData object first: BSVAE would then train on samples as features and can return plausible but meaningless modules.

## 2. Run A Minimal Training Job

Use a short run first to confirm the install and data format.

```bash
bsvae-train tutorial_min \
  --dataset data/expression.csv \
  --epochs 5 \
  --batch-size 64 \
  --n-modules 8 \
  --latent-dim 12
```

Sanity checks:

- `results/tutorial_min/model.pt` exists
- `results/tutorial_min/specs.json` exists
- `results/tutorial_min/train_losses.csv` exists

## 3. The Number Of Components

`--n-modules` controls the number of Gaussian-mixture components in the prior, not the final module count: `extract-modules` merges components whose eigengenes correlate. Leave it at its default: 24 components for transcript-level input, and for gene-level input 32, growing with the number of genes (32 × (genes / 3,000)^0.5 on a log grid, at least 32: 64 at 10,000 genes, 96 at 20,000; `--feature-level`, or transcript when `--tx2gene` is given), the defaults the benchmark's K-default study chose (see [Choosing K](hyperparameters.md#choosing-k)). `bsvae-sweep-k` can choose `K` from the data instead, by seed stability, and trains a final model with 3 × `K` components (at least 20). On the K-default simulations it did no better than the defaults and trained many more models, so it is optional:

```bash
bsvae-sweep-k sweep_prod \
  --dataset data/expression.csv \
  --k-grid 8,12,16,24,32 \
  --sweep-epochs 60 \
  --stability-reps 5 \
  --val-frac 0.1 \
  --final-epochs 150 --warmup-epochs 30 --hidden-dims "[256,128]" \
  --beta 2.0
```

The last two lines are the training settings the benchmark study validated (see section 4). `--final-epochs` defaults to `--sweep-epochs`, so set it to train the final model for the full 150 epochs.

Key outputs:

- `results/sweep_prod/sweep_k/sweep_results.csv`
- `results/sweep_prod/sweep_k/sweep_summary.json`
- per-K replicate directories under `results/sweep_prod/sweep_k/k<K>/rep_<rep>/`
- final model under `results/sweep_prod/final_k<components>/`, where `<components>` is `final_n_components` in `sweep_summary.json`

Selection behavior:

- with `--stability-reps > 1` (the default, 3), the best `K` is chosen by mean pairwise ARI on held-out features across seed replicates
- with `--stability-reps 1`, the best `K` is chosen by held-out ELBO (reconstruction + β·KL)
- the final model trains `max(--min-components, --over-cluster-factor × K)` components (default 3 × `K`, at least 20); the selected `K` is the base of the over-clustering, not the module count

## 4. Train A Final Model

Train with `bsvae-train` and the default number of components. To set the count yourself, pass `--n-modules`; on the K-default simulations, three times the planted module count did worse than the defaults (see "Choosing K" in the hyperparameters page).

```bash
bsvae-train study1 \
  --dataset data/expression.csv \
  --epochs 150 --warmup-epochs 30 --hidden-dims "[256,128]" \
  --beta 2.0
```

These are the settings the benchmark study validated (`bsvae.benchmark.runners.BSVAE_DEFAULTS`). The four flags after `--dataset` change `bsvae-train` defaults that differ from them: `--epochs` 100, `--warmup-epochs` 20, `--hidden-dims` `[512,256,128]` and `--beta` 1.0. The rest of the benchmarked configuration is the defaults: per-feature input normalisation, latent dimension 32, batch size 128, learning rate 5e-4, the entropy balance loss at strength 0.1 and separation strength 0.1.

Useful flags to review for production runs:

- `--no-normalize-input` (turns off the per-feature z-scoring that is on by default and in the benchmarked configuration)
- `--beta` (1–2 works well now that the KL is scaled per observed value; the benchmark used 2.0)
- `--warmup-epochs`
- `--transition-epochs`
- `--bal-type` / `--bal-strength`
- `--sep-strength`
- `--collapse-min-usage`
- `--checkpoint-every`

## 5. Extract Feature Networks

`bsvae-networks extract-networks` builds sparse feature-feature graphs from trained latents.

```bash
bsvae-networks extract-networks \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output-dir results/study1/networks \
  --methods mu_cosine gamma_knn \
  --top-k 50
```

Methods:

- `mu_cosine`: top-k cosine neighbors in latent mean space
- `gamma_knn`: FAISS-based kNN graph in soft-assignment space

Outputs are sparse adjacency files such as:

- `mu_cosine_adjacency.npz`
- `gamma_knn_adjacency.npz`

## 6. Extract Modules

`extract-modules` saves soft and hard GMM assignments and, by default, post-processes them the way WGCNA post-processes a tree cut: low-confidence features become unassigned (grey), undersized modules are dissolved, and modules with highly correlated eigengenes are merged. Pass `--expr` so merging and kME can run (and `--soft-eigengenes` for γ-weighted eigengenes); `--no-postprocess` keeps raw `argmax(γ)`.

```bash
bsvae-networks extract-modules \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output-dir results/study1/modules \
  --expr data/expression.csv \
  --soft-eigengenes
```

Primary outputs:

- `modules.csv` (`feature_id, module, module_label`; grey is `-1`), `eigengenes.csv`, `kME.csv`, `merge_log.json`
- `gamma.npz`, `hard_assignments.npz` (raw), `gamma_merged.npz`
- `soft_eigengenes.csv` when requested

Optional comparison outputs:

- `leiden_modules.csv` with `--use-leiden`
- `gamma_gene.npz`, `hard_assignments_gene.npz` and `gene_divergent.csv` with `--aggregate-to-gene --tx2gene`

### Transcript-level data: two outputs

With transcript-level data, pass `--tx2gene` as well. `extract-modules` then produces two independent outputs: module assignments annotated by the gene-coherence policy (default; `--no-gene-coherence` to disable) and the isoform-specific residual scan (`--no-isoform-calls` to skip, `--loo-eigengene` to change the leave-one-gene-out eigengene correction). A transcript's module label never decides whether it is tested.

```bash
bsvae-networks extract-modules \
  --model-path results/iso1 \
  --dataset data/transcripts.tsv.gz \
  --output-dir results/iso1/modules \
  --expr data/transcripts.tsv.gz \
  --tx2gene data/tx2gene.tsv
```

Additional outputs:

- `modules.csv`: module assignments after the gene-coherence policy (an isoform placed apart from its gene's majority module is returned to it unless its sibling-residual kME supports the other membership at BH FDR 0.05)
- `modules_raw.csv`: the labels before the policy
- `gene_coherence.csv`: every divergent isoform tested, with its residual kME, q-value and whether it was kept
- `isoform_specific.csv`: the residual scan over every multi-isoform transcript on the raw labels (`called`, `best_other_module`, `kme_residual`, `q_value`, `label_discordant`), the primary evidence for isoform-specific divergence

Use `modules.csv` for module biology (enrichment, eigengene–trait correlation, preservation) and `isoform_specific.csv` for divergence. For candidate genes, GWAS loci or several cohorts, see `target-genes` and `target-genes-combine` in the [CLI reference](cli.md).

## 7. Export Latents

`export-latents` writes a compressed NumPy archive.

```bash
bsvae-networks export-latents \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output results/study1/latents
```

Saved arrays:

- `mu`
- `logvar`
- `gamma`
- `feature_ids`

## 8. Analyze The Latent Space

```bash
bsvae-networks latent-analysis \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output-dir results/study1/latent_analysis \
  --kmeans-k 16 \
  --umap
```

Typical outputs:

- `latent_mu.csv`
- `latent_logvar.csv`
- `latent_clusters.csv` when clustering is requested
- `latent_embeddings.csv` when `--umap` or `--tsne` is used
- `latent_covariate_correlations.csv` when `--covariates` is provided

## 9. Generate Synthetic Data And Benchmark Recovery

Generate one dataset:

```bash
bsvae-simulate generate \
  --output data/sim_expr.csv \
  --save-ground-truth data/sim_truth.csv
```

Benchmark a trained model against the ground truth:

```bash
bsvae-simulate benchmark \
  --dataset data/sim_expr.csv \
  --ground-truth data/sim_truth.csv \
  --model-path results/study1 \
  --output results/study1/sim_metrics.json
```

Generate a publication-style scenario grid:

```bash
bsvae-simulate init-config --output sim.yaml

bsvae-simulate generate-grid \
  --config sim.yaml \
  --outdir results/sim_pub_v1 \
  --reps 30 \
  --base-seed 13

bsvae-simulate validate-grid --grid-dir results/sim_pub_v1
```

Each replicate directory includes method-ready files such as:

- `expr/features_x_samples.tsv.gz`
- `expr/samples_x_features.tsv.gz`
- `truth/modules_hard.csv`
- `method_inputs.json`

## 10. A Real-Data Project: Transcript-Level Expression

This is the chain used for the transcript-level brain-expression projects behind the benchmark study, with generic file names. Everything runs from explicit CLI flags, so each step is one SLURM job script (see [HPC](hpc.md)).

**0. Inputs.** A transcripts x samples matrix of log-scale expression (`residualized_expression.tsv.gz`) and a `tx2gene.tsv` with `transcript_id` and `gene_id` columns (headers are auto-detected, Ensembl version suffixes are stripped). Remove known technical effects first, either before the matrix is written or with `regress-covariates`:

```bash
bsvae-networks regress-covariates --dataset data/expression.tsv.gz \
  --covariates data/samples.tsv --columns batch,sex,age --output data/residualized_expression.tsv.gz
```

If you want covariate-adjusted isoform calls instead of a residualised input, keep the original matrix and pass `--covariates` to `extract-modules` and `isoform-specific` (the two overlap, so you normally need only one). `target-genes` has no covariate adjustment, so it needs the residualised matrix either way.

**1. Train the final model.** The training flags are the benchmarked configuration (section 4); `--feature-level transcript` gives the transcript-level default of 24 components.

```bash
bsvae-train transcripts_v1 \
  --dataset data/residualized_expression.tsv.gz --feature-level transcript --epochs 150 \
  --warmup-epochs 30 --latent-dim 32 --hidden-dims "[256,128]" --batch-size 128 --lr 5e-4 \
  --beta 2.0 \
  --checkpoint-every 25 --no-progress-bar
```

The model is saved under `results/transcripts_v1/`. To choose `K` from the data instead (optional; section 3), run `bsvae-sweep-k` with the same flags plus a grid (`--k-grid 8,12,16,24,32,48,64 --sweep-epochs 100 --val-frac 0.1 --final-epochs 150`, with `--tx2gene` so the held-out split keeps each gene's isoforms together); its final model trains 3 × the selected `K` components (at least 20) under `results/transcripts_v1/final_k<components>/`, and the grid starts low because the stability `K` is the base of the over-clustering, not the module count. The hierarchical gene-to-isoform loss (`--hier-strength` with `--isoform-stratified`) is optional and is not used here. Its benchmark row (`bsvae_hier`, `--hier-strength 0.05`) was scored without the gene-coherence step that `bsvae` applies, so the two rows differ in more than the loss. Against BSVAE also scored without coherence (`bsvae_raw`), the hierarchical loss raised transcript-level ARI from 0.70 to 0.73; the coherence step alone raised it to 0.78. The two together have not been benchmarked. If you use it, keep the strength near 0.05 ([Hyperparameters](hyperparameters.md)).

**2. Modules, networks and latents from the final model.**

```bash
M=results/transcripts_v1
D=data/residualized_expression.tsv.gz

bsvae-networks extract-modules --model-path $M --dataset $D --expr $D \
  --tx2gene data/tx2gene.tsv --soft-eigengenes --output-dir $M/modules

bsvae-networks extract-networks --model-path $M --dataset $D \
  --output-dir $M/networks --top-k 50 --methods mu_cosine

bsvae-networks export-latents --model-path $M --dataset $D --output $M/latent_exports/latents
```

Use `modules.csv` and `eigengenes.csv` for module biology (eigengene-trait models, enrichment, preservation with `module-quality`) and `isoform_specific.csv` for divergence.

**3. Calibrated divergence calls.** Fit one model per sample fold (`--exclude-samples fold_<f>.txt` on `bsvae-train` and `extract-modules`), then cross-fit with covariates and target-module exclusion:

```bash
bsvae-networks isoform-specific --dataset $D --tx2gene data/tx2gene.tsv \
  --modules fold0/modules/modules_raw.csv fold1/modules/modules_raw.csv --folds folds.tsv \
  --covariates data/samples.tsv --max-target-corr 0.4 --output results/isoform_specific_crossfit.tsv
```

The simulations show type-I error close to the nominal 0.05 with these settings, but for transcripts whose raw label is the tested module the p-value is still best read as a ranking; confirm calls on held-out samples or another region.

**4. Candidate genes and several regions.** Run `target-genes` per region against its own modules, then pool with `target-genes-combine` (it corrects for donors shared between regions). `target-genes` does not adjust for technical covariates (its `--covariates` table only supplies the `--condition` column for the case/control test), so run it on the residualised matrix:

```bash
bsvae-networks target-genes --dataset $D --tx2gene data/tx2gene.tsv \
  --modules $M/modules/modules.csv --bed gwas_loci.bed --annotation gencode.annotation.gtf.gz \
  --rule window --window 500000 --max-target-corr 0.4 --output-dir results/region_a/targets

bsvae-networks target-genes-combine \
  --inputs A=results/region_a/targets/target_isoforms.tsv B=results/region_b/targets/target_isoforms.tsv \
  --n-samples A=160 B=150 --output results/targets_combined.tsv
```

## 11. Worked Example On Simulated Data

The same chain on simulated transcripts, with a known truth to score against. This is the pattern the [benchmark study](benchmarking.md) uses; every file has a ground truth.

```bash
bsvae-simulate init-config --output iso.json --isoform
bsvae-simulate generate-grid --config iso.json --outdir sim --reps 1 --base-seed 13
SCEN=$(ls -d sim/scenarios/*/rep_000 | head -1)
```

Then run steps 1 to 3 above with `--dataset $SCEN/expr/features_x_samples.tsv.gz`, `--tx2gene $SCEN/truth/tx2gene.tsv` and `--covariates $SCEN/covariates.tsv.gz`, and compare with `$SCEN/truth/modules_hard.csv` (`feature_id, module, is_null`; null features are `-1`) and `$SCEN/truth/switch_table.tsv.gz` (`is_switched`, `mechanism`, `is_usage`, ...). To compare methods over a whole grid, use `bsvae-benchmark run`; see [Benchmarking](benchmarking.md).

## 12. Common Problems

- Data orientation is wrong: transpose a samples x features CSV, TSV or HDF5 matrix before training. Leave `.h5ad` files in AnnData's samples x features layout; BSVAE transposes them itself.
- Features were z-scored before training: pass `log2(normalised counts + 1)` and let the model standardise each feature (the default). The transcript-level steps need the log scale and give wrong gene totals on a standardised matrix without raising an error.
- CUDA memory is tight: reduce `--batch-size` or use `--no-cuda`.
- `gamma_knn` fails: verify `faiss-cpu` is installed (required dependency, but may be missing in some custom envs).
- Hierarchical options fail: make sure `--tx2gene` matches the matrix row IDs.
- No eigengene file appears: `--soft-eigengenes` only writes output when `--expr` is supplied.

## 13. Legacy Configuration Note

The active CLI does not use `hyperparam.ini`; the legacy ini files have been removed.

For reproducible runs, prefer shell scripts or workflow files with explicit CLI flags.
