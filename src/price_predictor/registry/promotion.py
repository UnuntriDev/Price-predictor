"""Automated promotion advice (ADR 0010). The transition itself is manual."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class PromotionRecommendation(BaseModel):
    """Promote/hold + the MAE figures behind the decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    should_promote: bool
    reason: str
    candidate: float
    incumbent: float | None
    relative_improvement: float | None


def recommend_promotion(
    candidate_mae: float,
    incumbent_mae: float | None,
    *,
    min_relative_improvement: float = 0.0,
) -> PromotionRecommendation:
    """Compare the MAE of candidate and incumbent (``None``: no incumbent) and recommend."""
    if incumbent_mae is None:
        return PromotionRecommendation(
            should_promote=True,
            reason="no served model to compare with -> promote",
            candidate=candidate_mae,
            incumbent=None,
            relative_improvement=None,
        )

    denom = incumbent_mae if incumbent_mae != 0 else 1.0
    rel = (incumbent_mae - candidate_mae) / denom
    promote = rel > min_relative_improvement
    reason = (
        f"mae {candidate_mae:.6g} vs served {incumbent_mae:.6g} "
        f"({rel:+.2%}; lower is better; "
        f"threshold {min_relative_improvement:+.2%}) -> "
        f"{'promote' if promote else 'hold'}"
    )
    return PromotionRecommendation(
        should_promote=promote,
        reason=reason,
        candidate=candidate_mae,
        incumbent=incumbent_mae,
        relative_improvement=rel,
    )
