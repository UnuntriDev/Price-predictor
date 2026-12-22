"""Validation shared by the domain models."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from pydantic import StringConstraints

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, max_length=120, strip_whitespace=True)]


def validate_build_year_not_future(build_year: int | None) -> None:
    """Reject construction years after the current UTC year."""
    if build_year is None:
        return
    ceiling = datetime.now(UTC).year
    if build_year > ceiling:
        msg = f"build_year {build_year} exceeds current year {ceiling}"
        raise ValueError(msg)
