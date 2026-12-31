"""
Reading raw count matrices and preparing them for calibration.

Counts are features × samples (genes or transcripts in rows).  CSV, TSV and
GCT files, gzipped or not, are read column-selectively: the header is read
first and only the requested sample columns are parsed, so a calibration on a
few hundred samples of a full GTEx matrix fits in memory.  HDF5 and h5ad go
through :func:`bsvae.utils.datasets._load_matrix`.
"""

from __future__ import annotations

import gzip
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GENE_FAMILY = "nb_latent_modules"
ISOFORM_FAMILY = "nb_isoform_modules"


def _suffixes(path: str | Path) -> List[str]:
    return [s.lower() for s in Path(path).suffixes]


def count_format(path: str | Path) -> str:
    sfx = _suffixes(path)
    if ".h5ad" in sfx:
        return "h5ad"
    if ".h5" in sfx or ".hdf5" in sfx:
        return "hdf5"
    if ".gct" in sfx:
        return "gct"
    if ".csv" in sfx:
        return "csv"
    return "tsv"


def _open_text(path: str | Path):
    return gzip.open(path, "rt") if str(path).lower().endswith(".gz") else open(path, "rt")


def read_header(path: str | Path) -> List[str]:
    """Sample columns of a count file (everything after the feature-id column; GCT: after Description)."""
    fmt = count_format(path)
    if fmt in ("h5ad", "hdf5"):
        from bsvae.utils.datasets import _load_matrix
        _, _, samples = _load_matrix(str(path))
        return [str(s) for s in samples]
    sep = "," if fmt == "csv" else "\t"
    with _open_text(path) as fh:
        if fmt == "gct":
            fh.readline(); fh.readline()
        header = fh.readline().rstrip("\n").rstrip("\r").split(sep)
    skip = 2 if fmt == "gct" else 1
    return [h.strip().strip('"') for h in header[skip:]]


def read_counts(path: str | Path, samples: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """
    Raw counts (features × samples) as float64, restricted to ``samples`` when given
    (in that order).  Non-numeric columns other than the feature id (for example a
    ``gene_id`` column of an RSEM transcript table) are dropped.
    """
    fmt = count_format(path)
    if fmt in ("h5ad", "hdf5"):
        from bsvae.utils.datasets import _load_matrix
        data, fids, sids = _load_matrix(str(path))
        df = pd.DataFrame(np.asarray(data, dtype=np.float64), index=[str(f) for f in fids],
                          columns=[str(s) for s in sids])
        if samples is not None:
            df = df.loc[:, [str(s) for s in samples]]
        return _check_counts(df, path)

    sep = "," if fmt == "csv" else "\t"
    skiprows = 2 if fmt == "gct" else 0
    with _open_text(path) as fh:
        for _ in range(skiprows):
            fh.readline()
        header = [h.strip().strip('"') for h in fh.readline().rstrip("\n").rstrip("\r").split(sep)]
    first_sample = 2 if fmt == "gct" else 1
    if samples is None:
        usecols = None
    else:
        wanted = set(str(s) for s in samples)
        usecols = [0] + [i for i, h in enumerate(header) if i >= first_sample and h in wanted]
        if len(usecols) == 1:
            raise ValueError(f"None of the {len(wanted)} requested samples is a column of {path}")
    df = pd.read_csv(path, sep=sep, skiprows=skiprows, usecols=usecols, index_col=0,
                     compression="infer", low_memory=False)
    df.index = df.index.astype(str)
    df.columns = [str(c) for c in df.columns]
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        logger.info("Dropping %d non-numeric column(s): %s", len(non_numeric), non_numeric[:5])
        df = df.drop(columns=non_numeric)
    if samples is not None:
        order = [str(s) for s in samples if str(s) in set(df.columns)]
        missing = len(set(str(s) for s in samples)) - len(order)
        if missing:
            logger.warning("%d requested samples are not columns of %s", missing, path)
        df = df.loc[:, order]
    return _check_counts(df.astype(np.float64), path)


def _check_counts(df: pd.DataFrame, path) -> pd.DataFrame:
    if df.shape[1] < 3:
        raise ValueError(f"{path}: {df.shape[1]} sample columns; calibration needs at least 3")
    vals = df.values
    if np.isnan(vals).any():
        n = int(np.isnan(vals).any(axis=1).sum())
        logger.warning("%d features with missing values set to 0", n)
        df = df.fillna(0.0)
        vals = df.values
    if (vals < 0).any():
        raise ValueError(f"{path} has negative values: bsvae-calibrate needs raw counts, not log or "
                         "normalised expression")
    if vals.max() < 30:
        raise ValueError(f"{path}: the largest value is {vals.max():.3g}, which looks like log-scale or "
                         "normalised expression; bsvae-calibrate needs raw counts")
    return df


def select_samples(columns: Sequence[str], keep: Optional[set] = None, drop: Optional[set] = None,
                   max_samples: Optional[int] = None, seed: int = 13) -> List[str]:
    """Sample ids from a header after keep/drop lists and an optional seeded random cap."""
    cols = [str(c) for c in columns]
    if keep is not None:
        cols = [c for c in cols if c in keep]
    if drop is not None:
        cols = [c for c in cols if c not in drop]
    if max_samples is not None and len(cols) > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(cols), size=int(max_samples), replace=False))
        cols = [cols[i] for i in idx]
    if len(cols) < 3:
        raise ValueError(f"The sample selection leaves {len(cols)} samples")
    return cols


@dataclass
class CalibrationData:
    """Filtered raw counts at the level the simulator generates, plus gene membership."""

    counts: pd.DataFrame                          # features × samples (raw counts)
    family: str
    gene_of_feature: Optional[np.ndarray] = None  # int gene index per feature (isoform family)
    gene_ids: Optional[List[str]] = None
    info: Dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.counts.shape[1])

    @property
    def n_features(self) -> int:
        return int(self.counts.shape[0])

    @property
    def n_genes(self) -> int:
        return int(len(self.gene_ids)) if self.gene_ids is not None else self.n_features

    def isoforms_per_gene(self) -> Optional[np.ndarray]:
        if self.gene_of_feature is None:
            return None
        return np.bincount(self.gene_of_feature, minlength=self.n_genes)


def prepare(
    counts: pd.DataFrame,
    tx2gene: Optional[pd.Series] = None,
    family: str = "auto",
    min_cpm: float = 1.0,
    max_genes: Optional[int] = 5000,
    seed: int = 13,
    keep_version: bool = False,
) -> CalibrationData:
    """
    Filter and shape raw counts for calibration.

    * With ``tx2gene``, transcripts are mapped to genes (unmapped ones dropped).
      The gene family sums them into gene counts; the isoform family keeps them.
    * Features are filtered at the level the simulator generates (genes, or
      transcripts for the isoform family) by mean CPM >= ``min_cpm``, with CPM
      computed on the library sizes of the unfiltered matrix.  For the isoform
      family a gene is kept when one of its transcripts passes, and gene totals
      are the sums of the kept transcripts, as in the simulator.
    * ``max_genes`` caps the gene count by a seeded random subset of whole genes.
    """
    if family == "auto":
        family = ISOFORM_FAMILY if tx2gene is not None else GENE_FAMILY
    if family not in (GENE_FAMILY, ISOFORM_FAMILY):
        raise ValueError(f"Unknown family: {family}")
    if family == ISOFORM_FAMILY and tx2gene is None:
        raise ValueError("The isoform family needs --tx2gene")

    info: Dict = {"n_input_features": int(counts.shape[0]), "n_samples": int(counts.shape[1]),
                  "min_cpm": float(min_cpm)}
    libsize = counts.sum(axis=0).values.astype(np.float64)
    if (libsize <= 0).any():
        raise ValueError(f"{int((libsize <= 0).sum())} samples have no counts")
    info["library_size_median"] = float(np.median(libsize))
    info["library_size_min"] = float(libsize.min())
    info["library_size_max"] = float(libsize.max())

    X = counts
    genes = None
    if tx2gene is not None:
        from bsvae.utils.isoform import map_transcripts_to_genes
        tx_gene = map_transcripts_to_genes(list(X.index), tx2gene, keep_version)
        mapped = tx_gene.notna().values
        info["n_unmapped_features"] = int((~mapped).sum())
        if mapped.sum() == 0:
            raise ValueError("No feature of the count matrix is in tx2gene (check IDs and version suffixes)")
        if (~mapped).any():
            logger.warning("%d of %d features are not in tx2gene and are dropped",
                           int((~mapped).sum()), len(mapped))
        X = X.loc[mapped]
        genes = tx_gene.values[mapped].astype(str)
        if family == GENE_FAMILY:
            X = X.groupby(genes).sum()
            genes = None

    cpm = X.values / libsize[None, :] * 1e6
    keep = cpm.mean(axis=1) >= float(min_cpm)
    keep &= X.values.sum(axis=1) > 0
    X = X.loc[keep]
    if genes is not None:
        genes = genes[keep]
    info["n_features_passing_filter"] = int(keep.sum())

    if genes is None:
        gene_list = list(X.index)
        if max_genes is not None and len(gene_list) > max_genes:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(len(gene_list), size=int(max_genes), replace=False))
            X = X.iloc[idx]
            info["subsampled_genes"] = int(max_genes)
        if X.shape[0] < 50:
            raise ValueError(f"Only {X.shape[0]} features pass the filter; lower --min-cpm")
        info["n_features"] = int(X.shape[0])
        info["n_genes"] = int(X.shape[0])
        return CalibrationData(counts=X, family=family, info=info)

    uniq = pd.unique(genes)
    if max_genes is not None and len(uniq) > max_genes:
        rng = np.random.default_rng(seed)
        chosen = set(uniq[np.sort(rng.choice(len(uniq), size=int(max_genes), replace=False))])
        sel = np.array([g in chosen for g in genes])
        X, genes = X.loc[sel], genes[sel]
        info["subsampled_genes"] = int(max_genes)
    order = np.argsort(genes, kind="stable")          # isoforms of a gene contiguous
    X, genes = X.iloc[order], genes[order]
    gene_ids, gene_idx = np.unique(genes, return_inverse=True)
    if X.shape[0] < 50:
        raise ValueError(f"Only {X.shape[0]} transcripts pass the filter; lower --min-cpm")
    info["n_features"] = int(X.shape[0])
    info["n_genes"] = int(len(gene_ids))
    return CalibrationData(counts=X, family=family, gene_of_feature=gene_idx.astype(int),
                           gene_ids=[str(g) for g in gene_ids], info=info)


__all__ = ["CalibrationData", "GENE_FAMILY", "ISOFORM_FAMILY", "count_format", "prepare",
           "read_counts", "read_header", "select_samples"]
