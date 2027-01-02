"""``make promote VERSION=3`` entrypoint.

Moves a registered model version to the stage the API serves and archives
the previous one. Promoting an older version is how you roll back.
"""

from __future__ import annotations

import sys

from price_predictor.config import configure_logging, get_settings
from price_predictor.domain import PricePredictorError
from price_predictor.registry import MLflowModelRegistry


def main() -> int:
    """Promote the version given on the command line."""
    if len(sys.argv) != 2 or not sys.argv[1].isdecimal():
        sys.stdout.write("usage: make promote VERSION=<number>\n")
        return 2
    settings = get_settings()
    configure_logging(settings.logging)
    registry = MLflowModelRegistry(settings.mlflow)
    try:
        # int: the registry knows version 3, not "03".
        promoted = registry.transition_stage(
            settings.api.model_name, str(int(sys.argv[1])), settings.api.model_stage
        )
    except PricePredictorError as exc:
        sys.stdout.write(f"[promote] failed: {exc}\n")
        return 2
    sys.stdout.write(
        f"[promote] {promoted.name} v{promoted.version} is now in {promoted.stage}. "
        "Restart the API if it already serves another version.\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
