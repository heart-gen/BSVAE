# BSVAE Documentation

BSVAE is a CLI-first workflow for feature-level module discovery in omics data. It combines a Gaussian-mixture variational autoencoder with tools for model selection, network extraction, module assignment, latent analysis, and synthetic benchmarking. At transcript level it reports two independent outputs: gene-coherent module assignments and an isoform-specific residual scan, with targeted tests for candidate genes or GWAS loci and cross-cohort evidence combination.

## Main Commands

| Command | Purpose |
| --- | --- |
| `bsvae-train` | Train a `GMMModuleVAE` on a `features x samples` matrix (by default 24 Gaussian-mixture components for transcripts; for genes 32, growing with the number of genes to 96 at 20,000) |
| `bsvae-sweep-k` | Optional: select `K` by seed stability of held-out assignments (or held-out ELBO) and train the final model with 3 × `K` components |
| `bsvae-networks` | Extract networks, modules (with gene coherence and the isoform-specific scan at transcript level), latents, targeted-gene tests and cross-cohort combination from a trained model |
| `bsvae-calibrate` | Fit the count simulator to a real raw-count matrix and report the module recovery to expect at that dataset's sample size, signal and depth, before any tuning |
| `bsvae-simulate` | Generate synthetic datasets (gene- or transcript-level), build scenario grids, and score a trained model |
| `bsvae-benchmark` | Run BSVAE, WGCNA, acorde, usage networks, ICA/NMF and TWN on a scenario grid with grey-aware and edge metrics |

## Data Orientation

Most commands expect an expression matrix in `features x samples` orientation (`.h5ad` files are the exception; see the inputs below):

- rows are feature IDs
- columns are sample IDs
- CSV and TSV files use the first column as the feature index

Supported inputs:

- `.csv` / `.csv.gz` and `.tsv` / `.tsv.gz`: features x samples, as above. Transpose a samples x features table before writing it.
- `.h5` / `.hdf5`: the matrix (key `data`, `matrix` or `X`) is read as stored, so it must be features x samples; optional `features` and `samples` datasets hold the IDs. Transpose a samples x features matrix before writing it.
- `.h5ad` with optional `anndata`: keep AnnData's standard samples x features layout (`obs` = samples, `var` = features). The loader transposes `adata.X` itself and takes feature IDs from `var_names` and sample IDs from `obs_names`. Do not transpose the AnnData object first: BSVAE would then train on samples as features and can return plausible but meaningless modules.

## Start Here

- [Installation](installation.md)
- [Quick Start](quickstart.md)
- [Tutorial](tutorial.md)
- [CLI Reference](cli.md)
- [Network And Latent Workflows](networks.md)
- [Usage Guide](usage.md)
- [Hyperparameters](hyperparameters.md)
- [Benchmarking](benchmarking.md)
- [HPC](hpc.md)
- [FAQ](faq.md)
- [Contributing](contributing.md)
- [API: Models](api/models.md)
- [API: Utils](api/utils.md)

## AI Assistants

The repository ships an [Agent Skill](https://github.com/heart-gen/BSVAE/blob/main/skills/bsvae/SKILL.md) (`skills/bsvae/SKILL.md`) that tells AI coding assistants how to install BSVAE, prepare its input, run the workflow and read the outputs. Copy the `skills/bsvae` folder into the assistant's skills directory (for Claude Code, `~/.claude/skills/` or a project's `.claude/skills/`).

```{toctree}
:maxdepth: 2

installation
quickstart
tutorial
cli
networks
usage
hyperparameters
benchmarking
hpc
faq
contributing
api/models
api/utils
```
