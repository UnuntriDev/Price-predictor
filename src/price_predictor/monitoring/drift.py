"""KS + PSI drift check (ADR 0012).

KS and the share of missing values on numeric columns, PSI on categorical,
reference vs current. Evidently renders the HTML version.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import ks_2samp

from price_predictor.domain import MonitoringError

_PSI_EPS = 1e-6


def _psi(reference: pl.Series, current: pl.Series) -> float:
    """Population Stability Index over the union of observed categories."""
    ref_share = reference.value_counts(normalize=True)
    cur_share = current.value_counts(normalize=True)
    col = reference.name
    ref_map = dict(zip(ref_share[col], ref_share["proportion"], strict=True))
    cur_map = dict(zip(cur_share[col], cur_share["proportion"], strict=True))
    psi = 0.0
    for category in set(ref_map) | set(cur_map):
        r = ref_map.get(category, 0.0) + _PSI_EPS
        c = cur_map.get(category, 0.0) + _PSI_EPS
        psi += (c - r) * np.log(c / r)
    return float(psi)


class StatisticalDriftDetector:
    """Per-column drift check.

    A numeric column drifts when the difference is both significant and
    large enough to matter. In a large sample almost any difference is
    significant, so the p-value alone would flag nearly every column.
    It also drifts when its share of missing values moves: KS sees only
    the values that are there. PSI counts a missing category as a value.
    """

    def __init__(
        self,
        p_value_threshold: float,
        ks_threshold: float = 0.1,
        psi_threshold: float = 0.2,
        null_share_threshold: float = 0.1,
    ) -> None:
        self._p = p_value_threshold
        self._ks_threshold = ks_threshold
        self._psi_threshold = psi_threshold
        self._null_share_threshold = null_share_threshold

    def detect(self, reference: pl.DataFrame, current: pl.DataFrame) -> tuple[str, ...]:
        """Return the columns of ``current`` that drifted from ``reference``."""
        shared = [c for c in reference.columns if c in current.columns]
        if not shared or reference.height == 0 or current.height == 0:
            msg = "drift detection needs non-empty frames with shared columns"
            raise MonitoringError(msg)

        drifted: list[str] = []
        for col in shared:
            if reference[col].dtype.is_numeric():
                ref, cur = reference[col].drop_nulls(), current[col].drop_nulls()
                missing = (current.height - cur.len()) / current.height - (
                    reference.height - ref.len()
                ) / reference.height
                if abs(missing) >= self._null_share_threshold:
                    drifted.append(col)
                elif ref.len() and cur.len():
                    stat = ks_2samp(ref.to_numpy(), cur.to_numpy())
                    if stat.pvalue < self._p and stat.statistic >= self._ks_threshold:
                        drifted.append(col)
            elif _psi(reference[col], current[col]) > self._psi_threshold:
                drifted.append(col)

        return tuple(drifted)
