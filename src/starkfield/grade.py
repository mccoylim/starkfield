# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""How far a calculated rate can be trusted, kept with the number and printed with it.

>>> print(Graded(322.0, "1/s", 10, "point charges for the strain coupling"))
30 to 3000 1/s (order of magnitude: point charges for the strain coupling)
>>> print(Graded(0.0311, "s", 1.2, "concentration to 20 %"))
0.031 s (within a factor 1.2: concentration to 20 %)
>>> print(Graded(2.5, "", 1, "the levels given"))
2.5 (exact for the levels given)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Graded"]

#: From this factor on a number is printed as a range only.
ORDER = 3.0


@dataclass(frozen=True)
class Graded:
    """A number with the factor within which it is expected to hold.

    value : a number. unit : its unit, "" for none.
    factor : the truth is expected between value/factor and value*factor. 1 says that the number
        is exact for the input named in ``because``; it says nothing of that input.
    because : the input or approximation that sets the factor.

    There is no conversion to a float on purpose: who takes ``value`` alone leaves the grade
    behind knowingly.
    """

    value: float
    unit: str
    factor: float
    because: str

    def __post_init__(self):
        if not (np.isfinite(self.factor) and self.factor >= 1):
            raise ValueError(f"the factor of a grade is 1 or more, not {self.factor}")
        if not self.because:
            raise ValueError("say what the grade rests on")

    @property
    def range(self) -> tuple[float, float]:
        """(lowest, highest) value expected."""
        ends = self.value / self.factor, self.value * self.factor
        return min(ends), max(ends)

    def __str__(self) -> str:
        unit = f" {self.unit}" if self.unit else ""
        if self.factor == 1:
            return f"{self.value:.4g}{unit} (exact for {self.because})"
        if self.factor < ORDER:
            return f"{self.value:.2g}{unit} (within a factor {self.factor:.2g}: {self.because})"
        low, high = (f"{float(f'{x:.0e}'):g}" for x in self.range)
        return f"{low} to {high}{unit} (order of magnitude: {self.because})"
