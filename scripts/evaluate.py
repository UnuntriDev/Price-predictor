"""``make evaluate`` entrypoint: how the model does on months it has not seen.

Fits on the snapshots up to a cut-off and scores the last two months, on
buildings outside the training and calibration folds. The same rows are
then scored by a model fitted on every month, to show what the missing
months cost. Registers nothing. Hydra selects the estimator, as in
``scripts/train.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from price_predictor.config import configure_logging, get_settings
from price_predictor.config.hydra import compose_config
from price_predictor.data import PanderaListingValidator, load_listings
from price_predictor.domain import PricePredictorError, TrainingError
from price_predictor.pipeline import fit_model, score_model, split_listings

# Months left out between training and test, so the test is a real look ahead.
_GAP_MONTHS = 2
_TEST_MONTHS = 2


def main() -> int:
    """Print the forward test."""
    settings = get_settings()
    configure_logging(settings.logging)
    raw_dir = Path(settings.data_dir) / "raw"

    try:
        cfg = compose_config(sys.argv[1:])
        frame = PanderaListingValidator().validate(load_listings(raw_dir))
        months = sorted(frame["snapshot_month"].unique())
        if len(months) <= _GAP_MONTHS + _TEST_MONTHS:
            sys.stdout.write(
                f"[evaluate] need more than {_GAP_MONTHS + _TEST_MONTHS} monthly snapshots "
                f"under {raw_dir}\n"
            )
            return 2
        last_train = months[-_GAP_MONTHS - _TEST_MONTHS - 1]
        first_test = months[-_TEST_MONTHS]

        train, calibration, test = split_listings(frame)
        test = test.filter(pl.col("snapshot_month") >= first_test)
        past = pl.col("snapshot_month") <= last_train
        past_train, past_calibration = train.filter(past), calibration.filter(past)
        if any(fold.is_empty() for fold in (past_train, past_calibration, test)):
            msg = f"too few listings up to {last_train} or from {first_test}"
            raise TrainingError(msg)
        name, params = str(cfg.model.name), dict(cfg.model.params)
        stale = score_model(fit_model(past_train, past_calibration, name, params), test)
        fresh = score_model(fit_model(train, calibration, name, params), test)
    except PricePredictorError as exc:
        sys.stdout.write(f"[evaluate] failed: {exc}\n")
        return 2

    sys.stdout.write(
        f"[evaluate] {test.height} listings from {first_test} to {months[-1]}, "
        "in buildings no model below was fitted on\n"
    )
    for label, metrics in (
        (f"fitted on {months[0]} to {last_train}", stale),
        (f"fitted on {months[0]} to {months[-1]}", fresh),
    ):
        sys.stdout.write(
            f"[evaluate] {label}: MAE={metrics['mae']:.0f} MAPE={metrics['mape']:.1%} "
            f"mean error={metrics['bias']:+.0f} | "
            f"interval covers {metrics['interval_coverage']:.1%}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
