"""
serving/levels.py

The three levels a person sees, from the calibrated probability and two lines:

    probability >= red line              RED    "Likely phishing"
    amber line <= probability < red      AMBER  "Suspicious, be careful"
    probability < amber line             NONE   "No warning signs found"

The amber line is the bundle's operating threshold (the model's own decision
line). The red line is higher and stricter; the bundle declares it in
`serving.json`. "None" never means "safe": a model that reads only the link
cannot know that a site is safe.

A link the serving allow-list decides (a reviewed, closed corporate domain) is
NONE; a link that could not be scored (invalid or error) has no level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Level(str, Enum):
    """The level shown for a scored link."""

    RED = "red"
    AMBER = "amber"
    NONE = "none"


#: What each level says, in plain words.
LEVEL_VERDICTS = {
    Level.RED: "Likely phishing",
    Level.AMBER: "Suspicious, be careful",
    Level.NONE: "No warning signs found",
}


@dataclass(frozen=True)
class SiteLevels:
    """The two lines: `amber` (the operating threshold) and `red` (at or above it)."""

    amber: float
    red: float

    def __post_init__(self) -> None:
        for name in ("amber", "red"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f"the {name} line must be a probability, got {value!r}.")
        if self.amber > self.red:
            raise ValueError(f"the amber line ({self.amber}) must not be above the red line ({self.red}).")

    def level(self, probability: float) -> Level:
        """The level of a calibrated probability."""
        if probability >= self.red:
            return Level.RED
        if probability >= self.amber:
            return Level.AMBER
        return Level.NONE
