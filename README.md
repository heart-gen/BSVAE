# BSVAE: Gaussian Mixture VAE for Module Discovery

[![PyPI](https://img.shields.io/pypi/v/bsvae.svg)](https://pypi.org/project/bsvae/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.8-orange)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.11-blue)](https://python.org/)
[![License](https://img.shields.io/badge/license-GPLv3-blue.svg)](LICENSE)
[![Documentation](https://readthedocs.org/projects/bsvae/badge/?version=latest)](https://bsvae.readthedocs.io/)

BSVAE is a PyTorch package for feature-level module discovery in omics data. The main model, `GMMModuleVAE`, learns latent structure across features such as genes or transcripts, then supports downstream network extraction, module assignment, latent analysis, and simulation-based benchmarking.

## What The Package Provides

- `bsvae-train` for training a two-phase GMM-VAE (by default 24 Gaussian-mixture components for transcripts; for genes 32, growing with the number of genes to 96 at 20,000)
- `bsvae-sweep-k` (optional) for selecting `K` by the stability of held-out assignments across seed replicates (or by held-out ELBO), then training the final model with 3 × `K` components
- `bsvae-networks` for post-training network extraction, module extraction (with gene coherence and an isoform-specific residual scan at transcript level), targeted-gene tests, latent export, and latent analysis
- `bsvae-simulate` for synthetic data generation, scenario-grid simulation, and module-recovery benchmarking
- `bsvae-benchmark` for head-to-head runs of BSVAE, WGCNA, acorde, usage networks, ICA/NMF and TWN on simulated scenario grids
- `bsvae-calibrate` for fitting the simulator to a real raw-count matrix (with `tx2gene` at transcript level) and reporting the module recovery to expect at that dataset's sample size, signal and depth before any tuning

## Installation

Install from PyPI:

```bash
pip install bsvae
```

Install from source:

```bash
git clone https://github.com/heart-gen/BSVAE.git
cd BSVAE
pip install -e .
```

Optional dependencies:

- `anndata` is only needed for `.h5ad` input or `.h5ad` latent export helpers
- `pyyaml` is only needed to read YAML scenario configs (JSON configs need nothing)
- R with `WGCNA` (plus `glasso` for TWN) is only needed for the WGCNA, acorde and TWN methods of `bsvae-benchmark`; check with `bsvae-benchmark check-env`

```bash
pip install "bsvae[anndata,yaml]"
```

For development, use Poetry: `poetry install --with dev --extras "anndata yaml"`.

## Input Data Contract

Training and most downstream commands expect an expression matrix in `features x samples` orientation (`.h5ad` files are the exception; see the loaders below):

- rows are features such as genes or transcripts
- columns are sample IDs
- the first column is the feature index when using CSV/TSV
- values must be `log2(x + 1)` of normalised expression `x`: base 2 and a pseudocount of exactly 1

**The `log2(x + 1)` requirement.** The transcript-level steps (gene coherence, the isoform-specific scan, `target-genes`) undo the transform with `2^v - 1` to sum isoforms into their gene, and the CLI has no option to change the base or the pseudocount. `log2(x)` without the pseudocount gives `-inf` for unexpressed transcripts, and a different base or pseudocount distorts the gene totals. For `x`, the benchmark used counts divided by median-of-ratios size factors (the scale `bsvae-simulate` writes). CPM and TPM also add up across isoforms and run, but were not benchmarked; on the simulations, plain CPM made features without module signal co-vary with the large modules.

Do not standardise features yourself. `bsvae-train` and `bsvae-sweep-k` z-score each feature profile inside the model by default (`--no-normalize-input` turns this off), and eigengenes and kME are computed on standardised profiles internally. A z-scored input matrix gives wrong gene totals and residuals at transcript level without raising an error. To remove technical covariates, use `regress-covariates`, which keeps each feature's mean so the matrix stays on the log scale.

Supported loaders:

- `.csv` / `.csv.gz` and `.tsv` / `.tsv.gz`: features x samples, as above. Transpose a samples x features table before writing it.
- `.h5` / `.hdf5`: the matrix (key `data`, `matrix` or `X`) is read as stored, so it must be features x samples; optional `features` and `samples` datasets hold the IDs. Transpose a samples x features matrix before writing it.
- `.h5ad` with optional `anndata`: keep AnnData's standard samples x features layout (`obs` = samples, `var` = features). The loader transposes `adata.X` itself and takes feature IDs from `var_names` and sample IDs from `obs_names`. Do not transpose the AnnData object first: BSVAE would then train on samples as features and can return plausible but meaningless modules.

## CLI Entry Points

- `bsvae-train`
- `bsvae-sweep-k`
- `bsvae-networks`
- `bsvae-simulate`
- `bsvae-benchmark` (BSVAE vs WGCNA, transcript-usage networks, ICA/NMF, acorde and TWN on simulated data; needs R with `WGCNA`, plus `glasso` for TWN)
- `bsvae-calibrate` (fit the simulator to raw counts; expected-recovery report and range warnings before tuning)

At transcript level, `extract-modules` returns two independent outputs: coherent module assignments (the gene-coherence policy is the default whenever `--expr` and `--tx2gene` are given) and the isoform-specific residual scan over every multi-isoform transcript, so module membership and isoform-specific divergence are reported and validated separately. Further transcript-level commands in `bsvae-networks`: `consensus-modules` (majority vote over seeds with a per-feature stability score), `isoform-specific` (isoforms whose expression tracks a module other than their gene's), `target-genes` (calibrated membership tests for candidate genes or GWAS loci from a gene list, transcript list or BED file, with a case/control interaction test), `target-genes-combine` (pool those tests across cohorts or brain regions), `module-quality` (kME, enrichment, preservation in a second dataset) and `regress-covariates` (remove batch and other known covariates before training).

### `bsvae-networks` subcommands

| Subcommand | Purpose |
| --- | --- |
| `extract-networks` | feature-feature networks (`mu_cosine`, `gamma_knn`) |
| `extract-modules` | post-processed modules, eigengenes, kME; at transcript level also gene coherence and the isoform-specific scan |
| `consensus-modules` | majority vote over seeds with a per-feature stability score |
| `isoform-specific` | isoforms whose expression tracks a module other than their gene's, optionally cross-fitted (`--folds`) |
| `isoform-residuals` | the gene-programme-removed residual matrix |
| `target-genes`, `target-genes-combine` | calibrated tests for candidate genes or GWAS loci, and pooling across cohorts |
| `module-quality` | kME, GMT enrichment, preservation in a second dataset |
| `regress-covariates` | remove batch and other known covariates before training |
| `export-latents`, `latent-analysis` | latent arrays, clustering and embeddings |

Flags worth knowing at transcript level: `--tx2gene`, `--covariates`, `--loo-eigengene {approx,exact,off}`, `--max-target-corr`, `--samples` / `--exclude-samples` (train fold models for cross-fitting), `--aggregate-to-gene`, and `--amp` on `bsvae-train` for mixed precision. `--covariates` means two different things: on `extract-modules` and `isoform-specific` it regresses technical covariates out of the residuals and eigengenes, while on `target-genes` it only supplies the `--condition` column for the case/control test, so give `target-genes` a matrix already adjusted with `regress-covariates`. See the [CLI reference](https://bsvae.readthedocs.io/en/latest/cli.html) for every flag and default.

## Quickstart

Train a model with the settings the benchmark study validated (`bsvae.benchmark.runners.BSVAE_DEFAULTS`, also used for its real-data analysis):

```bash
bsvae-train study1 \
  --dataset data/expression.csv \
  --epochs 150 --warmup-epochs 30 --hidden-dims "[256,128]" \
  --beta 2.0
```

The four flags after `--dataset` change `bsvae-train` defaults that differ from the benchmarked configuration: `--epochs` 100, `--warmup-epochs` 20, `--hidden-dims` `[512,256,128]` and `--beta` 1.0. The benchmark's other settings are the defaults: per-feature input normalisation, latent dimension 32, batch size 128, learning rate 5e-4, the entropy balance loss at strength 0.1 and separation strength 0.1. See [Hyperparameters](https://bsvae.readthedocs.io/en/latest/hyperparameters.html).

Recommended production flow: leave `--n-modules` at its default and let `extract-modules` merge components whose eigengenes correlate. `--n-modules` is the number of GMM components the model trains, not the final module count. Its default is 24 for transcript-level input at any size, and for gene-level input 32, growing with the number of genes (32 × (genes / 3,000)^0.5 on a log grid, at least 32: 64 at 10,000 genes, 96 at 20,000; transcript level when `--tx2gene` is given, or name it with `--feature-level`). The benchmark's K-default study chose these defaults on simulated data with long-tailed module sizes, clean, with batch effects and under postmortem-like RNA degradation, at 3,000 features and at the size of real data (about 133,000 transcripts or 20,000 genes) (see [Choosing K](https://bsvae.readthedocs.io/en/latest/hyperparameters.html#choosing-k)). On those simulations, choosing `K` from the data with `bsvae-sweep-k` did no better than the fixed defaults and trained many more models, so the sweep is optional. It chooses `K` by seed stability (the default, `--stability-reps 3`; `--stability-reps 1` selects by held-out ELBO) and trains the final model with 3 × `K` components (at least 20). The selected `K` is the base of the over-clustering, not the module count.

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

This writes sweep outputs under `results/sweep1/sweep_k/` and trains the final model under `results/sweep1/final_k<components>/`, where `<components>` is `final_n_components` in `sweep_summary.json` (48 for a selected `K` of 16). `--final-epochs` defaults to `--sweep-epochs`, so set it to train the final model for the full 150 epochs. The steps below use the `study1` model; a sweep's final model works the same way.

Extract module assignments from the final model (post-processing adds a grey class, a minimum module size and eigengene merging):

```bash
bsvae-networks extract-modules \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output-dir results/study1/modules \
  --expr data/expression.csv \
  --soft-eigengenes
```

With transcript-level data, pass `--tx2gene` as well. `extract-modules` then produces two independent outputs: module assignments annotated by the gene-coherence policy (default; `--no-gene-coherence` to disable) and the isoform-specific residual scan (`--no-isoform-calls` to skip, `--loo-eigengene` to change the leave-one-gene-out eigengene correction). A transcript's module label never decides whether it is tested. For calibrated calls, pass technical covariates (`--covariates`) and, where modules were learned on the same samples, cross-fit over sample folds (`isoform-specific --folds`).

```bash
bsvae-networks extract-modules \
  --model-path results/iso1 \
  --dataset data/transcripts.tsv.gz \
  --output-dir results/iso1/modules \
  --expr data/transcripts.tsv.gz \
  --tx2gene data/tx2gene.tsv
```

This adds `modules_raw.csv`, `gene_coherence.csv` and `isoform_specific.csv` next to `modules.csv`; see the [CLI reference](docs/cli.md) for the columns.

Export latents:

```bash
bsvae-networks export-latents \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output results/study1/latents
```

This command writes `results/study1/latents.npz` containing `mu`, `logvar`, `gamma`, and `feature_ids`.

Extract feature-feature networks:

```bash
bsvae-networks extract-networks \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output-dir results/study1/networks \
  --methods mu_cosine gamma_knn \
  --top-k 50
```

Run latent-space analysis:

```bash
bsvae-networks latent-analysis \
  --model-path results/study1 \
  --dataset data/expression.csv \
  --output-dir results/study1/latent_analysis \
  --kmeans-k 16 \
  --umap
```

## Worked Example: Transcript-Level Workflow On Simulated Data

This end-to-end example uses the same simulator as the [benchmark study](https://github.com/heart-gen/bsvae-benchmarking), so every file below has a known truth to compare against. It runs in minutes on a CPU. The real-data version of the same chain (residualise, `bsvae-train`, `extract-modules`, `extract-networks`, `export-latents`) is in the [tutorial](https://bsvae.readthedocs.io/en/latest/tutorial.html).

```bash
# 1. simulate one transcript-level scenario (500 genes, 6 modules, 150 samples)
bsvae-simulate init-config --output iso.json --isoform      # edit n_genes, n_modules, grid as needed
bsvae-simulate generate-grid --config iso.json --outdir sim --reps 1 --base-seed 13
SCEN=$(ls -d sim/scenarios/*/rep_000 | head -1)

# 2. train with the benchmarked settings; --feature-level transcript gives the
#    transcript-level default of 24 Gaussian-mixture components
bsvae-train iso1 --dataset $SCEN/expr/features_x_samples.tsv.gz --feature-level transcript \
  --epochs 150 --warmup-epochs 30 --hidden-dims "[256,128]" --beta 2.0

# 3. two outputs: gene-coherent modules and the isoform-specific residual scan
bsvae-networks extract-modules --model-path results/iso1 \
  --dataset $SCEN/expr/features_x_samples.tsv.gz --expr $SCEN/expr/features_x_samples.tsv.gz \
  --tx2gene $SCEN/truth/tx2gene.tsv --covariates $SCEN/covariates.tsv.gz \
  --loo-eigengene approx --max-target-corr 0.4 --soft-eigengenes \
  --output-dir results/iso1/modules
```

The hierarchical gene-to-isoform loss (`--hier-strength`, with `--isoform-stratified`) is optional and left off here. Its benchmark row (`bsvae_hier`, `--hier-strength 0.05`) was scored without the gene-coherence step that `bsvae` applies, so the two rows differ in more than the loss. Against BSVAE also scored without coherence (`bsvae_raw`), the hierarchical loss raised transcript-level ARI from 0.70 to 0.73; the coherence step alone raised it to 0.78. The two together have not been benchmarked. If you use it, keep the strength near 0.05 (see [Hyperparameters](https://bsvae.readthedocs.io/en/latest/hyperparameters.html)).

`results/iso1/modules/` now holds `modules.csv` (gene-coherent assignments, grey is `-1`), `modules_raw.csv`, `gene_coherence.csv`, `isoform_specific.csv`, `eigengenes.csv`, `kME.csv` and `gamma.npz`. Score the modules against the simulator's truth:

```python
import pandas as pd
from sklearn.metrics import adjusted_rand_score

scen = "sim/scenarios/<scenario_id>/rep_000"                     # $SCEN from step 1
pred = pd.read_csv("results/iso1/modules/modules.csv", index_col="feature_id")["module"]
truth = pd.read_csv(f"{scen}/truth/modules_hard.csv", index_col="feature_id")["module"]
print(adjusted_rand_score(truth.loc[pred.index], pred))          # grey (-1) counted as its own label

calls = pd.read_csv("results/iso1/modules/isoform_specific.csv")
sw = pd.read_csv(f"{scen}/truth/switch_table.tsv.gz", sep="\t", index_col=0)
print(calls["called"].sum(), "calls;", sw["is_switched"].sum(), "truly switched isoforms")
```

For calibrated calls when modules were learned on the same samples, train one fold model per sample split and cross-fit:

```bash
bsvae-networks isoform-specific --dataset $SCEN/expr/features_x_samples.tsv.gz \
  --tx2gene $SCEN/truth/tx2gene.tsv --covariates $SCEN/covariates.tsv.gz \
  --modules fold0/modules/modules_raw.csv fold1/modules/modules_raw.csv --folds folds.tsv \
  --max-target-corr 0.4 --output results/iso1/isoform_specific_crossfit.tsv
```

Then test candidate genes against the same modules, and pool several cohorts. `target-genes` does not adjust for technical covariates, so give it a matrix already adjusted with `regress-covariates`; `--max-target-corr 0.4` excludes target modules that are split components of the gene's own module, as in `isoform-specific`:

```bash
bsvae-networks target-genes --dataset data/transcripts.tsv.gz --tx2gene data/tx2gene.tsv \
  --modules results/iso1/modules/modules.csv --genes candidates.txt --max-target-corr 0.4 \
  --output-dir results/iso1/targets

bsvae-networks target-genes-combine \
  --inputs DLPFC=results/dlpfc/targets/target_isoforms.tsv HIPP=results/hipp/targets/target_isoforms.tsv \
  --n-samples DLPFC=160 HIPP=150 --output results/targets_combined.tsv
```

## Training Outputs

`bsvae-train` writes to `results/<experiment>/` by default:

- `model.pt`
- `specs.json`
- `train_losses.csv`
- `model-<epoch>.pt` checkpoints every `--checkpoint-every` epochs (default 10; `0` turns them off)

`bsvae-sweep-k` writes:

- `results/<name>/sweep_k/sweep_results.csv`
- `results/<name>/sweep_k/sweep_summary.json`
- `results/<name>/sweep_k/k<K>/rep_<rep>/...` per-sweep run outputs
- `results/<name>/final_k<components>/...` for the final model on all features, with `max(--min-components, --over-cluster-factor × K)` components (default 3 × `K`, at least 20), for `--final-epochs` epochs (on by default; `--no-train-final` skips it)

## Simulation and Benchmarking

Generate one synthetic dataset:

```bash
bsvae-simulate generate \
  --output data/sim_expr.csv \
  --save-ground-truth data/sim_truth.csv
```

Generate a scenario grid:

```bash
bsvae-simulate init-config --output sim.yaml

bsvae-simulate generate-grid \
  --config sim.yaml \
  --outdir results/sim_pub_v1 \
  --reps 30 \
  --base-seed 13
```

`bsvae-simulate generate-scenario` writes a single scenario replicate from the same config. Validate the generated grid:

```bash
bsvae-simulate validate-grid --grid-dir results/sim_pub_v1
```

Each scenario replicate writes method-ready files under `results/sim_pub_v1/scenarios/<scenario_id>/rep_<rep>/`, including:

- `expr/features_x_samples.tsv.gz` (`log2(counts / size factor + 1)`, the matrix the methods read)
- `expr/samples_x_features.tsv.gz`
- `expr/counts_features_x_samples.tsv.gz` (raw counts)
- `covariates.tsv.gz` (`sample_id`, `condition`, `batch`, `libsize`)
- `truth/modules_hard.csv` (null features are `-1`)
- `truth/tx2gene.tsv`, `truth/modules_gene.csv` and `truth/switch_table.tsv.gz` for the transcript-level family (`bsvae-simulate init-config --isoform`)
- `method_inputs.json`

Run BSVAE and WGCNA head-to-head on a grid and summarise grey-aware ARI/NMI, best-match Jaccard, and gene-level recovery:

```bash
bsvae-benchmark check-env                      # torch, Rscript, WGCNA
bsvae-benchmark run --config iso.json --outdir results/bench --methods bsvae,wgcna --seeds 0,1,2
bsvae-benchmark summarize --results results/bench/results.tsv --by scenario_id,method
```

`run` is resumable and can be split across a cluster with `--rep-ids` and `--scenario-ids`; `--method-timeout` (default 7,200 s) bounds the external acorde and TWN processes. By default the BSVAE methods train with `--over-cluster-factor` (default 3) times the planted module count (`--k-mode oracle`); `--k-mode elbo|stability` chooses K from the data instead, with one `bsvae-sweep-k` per dataset over `--k-grid`.

Methods: `bsvae`, `bsvae_raw`, `bsvae_coherent`, `bsvae_hier` (deprecated), `bsvae_consensus`, `bsvae_isoform`, `bsvae_regressed`, `bsvae_elbo_k`, `bsvae_stability_k`, `bsvae_bootstrap_k`, `wgcna`, `wgcna_raw`, `wgcna_coherent`, `wgcna_signed`, `wgcna_unsigned`, `wgcna_regressed`, `wgcna_k<N>` (WGCNA's network cut into N clusters, for a resolution-matched comparison), `acorde`, `twn`, `usage_network`, `ica` and `nmf`; see [Benchmarking](https://bsvae.readthedocs.io/en/latest/benchmarking.html) for what each one is.

In the companion study (24 transcript-level scenarios with 12 planted modules, 10 replicates, 150 samples), mean all-feature ARI was:

| Method | ARI (all features) | Unassigned |
| --- | --- | --- |
| `bsvae_stability_k` (K chosen by assignment stability) | 0.82 | 3% |
| `bsvae` (planted K × 3, gene coherence) | 0.78 | 10% |
| `wgcna_k12` (network cut into the planted 12 modules) | 0.77 | 0.3% |
| `bsvae_raw` | 0.70 | 10% |
| `bsvae_elbo_k` (K chosen by held-out ELBO) | 0.65 | 22% |
| `wgcna` (dynamic tree cut, gene coherence) | 0.65 | 0.3% |
| `wgcna_raw` | 0.54 | 0.3% |
| `acorde` | 0.44 | 35% |

`bsvae` and `wgcna_k12` are given the planted module count; `bsvae_stability_k`, `bsvae_elbo_k`, `wgcna` and `acorde` set their resolution from the data. BSVAE's lead over WGCNA is 0.13 ARI against the dynamic tree cut and 0.01 against WGCNA cut at the planted resolution. These are simulation results; see [Benchmarking](https://bsvae.readthedocs.io/en/latest/benchmarking.html) for the pipeline, output files, matched-coverage metrics and caveats, including that the residual-scan defaults were not validated in every simulated cell.

## Documentation

Full documentation is at [bsvae.readthedocs.io](https://bsvae.readthedocs.io/):

- [Installation](https://bsvae.readthedocs.io/en/latest/installation.html) and [Quick Start](https://bsvae.readthedocs.io/en/latest/quickstart.html)
- [Tutorial](https://bsvae.readthedocs.io/en/latest/tutorial.html) (real-data workflow and the simulated example)
- [CLI reference](https://bsvae.readthedocs.io/en/latest/cli.html), [network workflows](https://bsvae.readthedocs.io/en/latest/networks.html) and [hyperparameters](https://bsvae.readthedocs.io/en/latest/hyperparameters.html)
- [Benchmarking](https://bsvae.readthedocs.io/en/latest/benchmarking.html) and [HPC](https://bsvae.readthedocs.io/en/latest/hpc.html)

The same pages are in `docs/` in this repository. Release notes are in [CHANGELOG.md](CHANGELOG.md).

## Using BSVAE With AI Assistants

[`skills/bsvae/SKILL.md`](skills/bsvae/SKILL.md) is an [Agent Skill](https://agentskills.io): it tells an AI coding assistant how to install BSVAE, prepare its input, run the workflow and read the outputs, including the mistakes that fail silently (a z-scored matrix, a missing pseudocount, reading `--n-modules` as the module count). Copy the `skills/bsvae` folder into the assistant's skills directory (for Claude Code, `~/.claude/skills/` or a project's `.claude/skills/`), or point the assistant to the file.

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).
