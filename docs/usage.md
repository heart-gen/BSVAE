# Usage Guide

This page describes the current end-to-end workflow for typical CLI users.

## Recommended Workflow

1. Prepare a `features x samples` matrix.
2. Train with `bsvae-train`, leaving `--n-modules` at its default: 24 Gaussian-mixture components for transcript-level input (`--feature-level`, or `--tx2gene`), and for gene-level input 32, growing with the number of genes (32 × (genes / 3,000)^0.5 on a log grid, at least 32: 64 at 10,000 genes, 96 at 20,000).
3. Optionally, run `bsvae-sweep-k` to choose `K` by seed stability; it trains a final model with 3 × `K` components (at least 20). On the benchmark's K-default simulations it did no better than the defaults.
4. Extract networks, module assignments, and latent outputs.
5. Use `bsvae-simulate` when you need synthetic benchmarking.

## Training

Direct training:

```bash
bsvae-train study1 \
  --dataset data/expression.csv \
  --epochs 120 \
  --latent-dim 32
```

Optional model-selection flow:

```bash
bsvae-sweep-k sweep1 \
  --dataset data/expression.csv \
  --k-grid 8,12,16,24,32 \
  --sweep-epochs 60 \
  --stability-reps 5 \
  --val-frac 0.1
```

This creates:

- sweep metrics in `results/sweep1/sweep_k/`
- the final model in `results/sweep1/final_k<components>/`, where `<components>` is `final_n_components` in `sweep_summary.json`

The examples below use the `study1` model; a sweep's final model works the same way.

## Post-Training Outputs

Training directories contain:

- `model.pt`
- `specs.json`
- `train_losses.csv`
- `model-<epoch>.pt` when checkpointing is enabled

Sweep directories additionally contain:

- `sweep_results.csv`
- `sweep_summary.json`
- per-K replicate subdirectories

## Network Extraction

```bash
bsvae-networks extract-networks \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output-dir results/study1/networks \
  --methods mu_cosine gamma_knn
```

Use `mu_cosine` when you want a graph based on latent-mean similarity. Use `gamma_knn` when you want a graph based on GMM soft assignments and have `faiss-cpu` available.

## Module Extraction

```bash
bsvae-networks extract-modules \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output-dir results/study1/modules \
  --expr data/expression.csv \
  --soft-eigengenes
```

Outputs:

- `gamma.npz`
- `hard_assignments.npz` (raw `argmax(γ)`)
- `modules.csv`, `eigengenes.csv`, `kME.csv`, `merge_log.json` (post-processed: grey class, minimum size, eigengene merging)
- `soft_eigengenes.csv` when requested

Optional extras:

- `--use-leiden` to write `leiden_modules.csv`
- `--aggregate-to-gene --tx2gene` to write gene-level assignment files

### Transcript-level data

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

## Latent Export And Analysis

Export:

```bash
bsvae-networks export-latents \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output results/study1/latents
```

Analyze:

```bash
bsvae-networks latent-analysis \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output-dir results/study1/latent_analysis \
  --kmeans-k 16 \
  --umap
```

## Simulation Workflow

Generate one synthetic dataset:

```bash
bsvae-simulate generate \
  --output data/sim_expr.csv \
  --save-ground-truth data/sim_truth.csv
```

Create a scenario grid:

```bash
bsvae-simulate init-config --output sim.yaml

bsvae-simulate generate-grid \
  --config sim.yaml \
  --outdir results/sim_pub_v1 \
  --reps 30 \
  --base-seed 13
```

Validate the grid:

```bash
bsvae-simulate validate-grid --grid-dir results/sim_pub_v1
```

Each replicate contains method-ready files for BSVAE and comparator pipelines.
