"""
Calibration of the count simulator to real data (``bsvae-calibrate``).

* :mod:`~bsvae.calibration.io` reads raw count matrices (CSV/TSV/GCT, column-selective)
  and prepares them, with ``tx2gene`` for transcript-level data.
* :mod:`~bsvae.calibration.summaries` computes the summaries matched between data and
  simulations.
* :mod:`~bsvae.calibration.fit` fits the simulator by matching those summaries.
* :mod:`~bsvae.calibration.reference` looks up expected recovery in a benchmark reference.
* :mod:`~bsvae.calibration.report` writes the report (before and after tuning).
* :mod:`~bsvae.calibration.draws` samples plausible parameter draws for benchmark studies.
"""

from bsvae.calibration.draws import box_from_fits, make_draws
from bsvae.calibration.fit import FitResult, calibrate, direct_estimates, fit_isoforms_per_gene
from bsvae.calibration.io import CalibrationData, prepare, read_counts, read_header
from bsvae.calibration.reference import build_reference, expected_recovery, load_reference
from bsvae.calibration.summaries import summarize

__all__ = [
    "CalibrationData", "FitResult", "box_from_fits", "build_reference", "calibrate", "direct_estimates",
    "expected_recovery", "fit_isoforms_per_gene", "load_reference", "make_draws", "prepare", "read_counts",
    "read_header", "summarize",
]
