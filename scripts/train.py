"""``make train`` entrypoint.

End-to-end run: load the Kaggle sale snapshots (ADR 0014), run the
orchestrated training pipeline (validate -> features -> fit -> conformal
-> evaluate -> log+register), and print the promotion recommendation.
Hydra selects the estimator, e.g. ``python scripts/train.py model=lightgbm``;
settings supply paths + MLflow.
"""

from __future__ import annotations

import sys
from pathlib import Path

from price_predictor.config import configure_logging, get_settings
from price_predictor.config.hydra import compose_config
from price_predictor.data import load_listings
from price_predictor.domain import PricePredictorError
from price_predictor.pipeline import run_training
from price_predictor.registry import MLflowModelRegistry


def main() -> int:
    """Run the end-to-end training pipeline."""
    settings = get_settings()
    configure_logging(settings.logging)

    raw_dir = Path(settings.data_dir) / "raw"
    registry = MLflowModelRegistry(settings.mlflow)

    try:
        cfg = compose_config(sys.argv[1:])
        frame = load_listings(raw_dir)
        result = run_training(
            frame,
            registry,
            model_name=settings.api.model_name,
            stage=settings.api.model_stage,
            estimator_name=str(cfg.model.name),
            estimator_params=dict(cfg.model.params),
        )
    except PricePredictorError as exc:
        sys.stdout.write(f"[train] failed: {exc}\n")
        return 2

    metrics = result.metrics
    advice = (
        "promote. To serve it"
        if result.recommendation.should_promote
        else "hold. If you decide to serve it anyway"
    )
    sys.stdout.write(
        f"[train] {result.model_version.name} v{result.model_version.version} | "
        f"MAE={metrics['mae']:.0f} (baseline {metrics['baseline_mae']:.0f}) "
        f"MAPE={metrics['mape']:.1%} R2={metrics['r2']:.3f} | "
        f"interval +-{metrics['interval_ratio']:.1%} covers {metrics['interval_coverage']:.1%} "
        f"({metrics['interval_coverage_top_decile']:.1%} of the dearest tenth)\n"
        f"[train] with only what the form asks for: MAE={metrics['form_mae']:.0f}, "
        f"interval +-{metrics['form_interval_ratio']:.1%} "
        f"covers {metrics['form_interval_coverage']:.1%}\n"
        f"[train] {result.recommendation.reason}\n"
        f"[train] advice: {advice}: make promote VERSION={result.model_version.version}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
