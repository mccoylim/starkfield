# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""A number keeps its grade, and prints no more digits than the grade allows."""
import numpy as np
import pytest

from starkfield.grade import ORDER, Graded


def test_three_ways_to_print():
    assert str(Graded(2.5, "", 1, "the levels given")) == "2.5 (exact for the levels given)"
    assert str(Graded(0.0311, "s", 1.2, "why")) == "0.031 s (within a factor 1.2: why)"
    assert str(Graded(322.0, "1/s", 10, "why")) == "30 to 3000 1/s (order of magnitude: why)"


def test_from_a_factor_of_three_on_the_value_is_not_printed():
    assert str(Graded(322.0, "Hz", 2.99, "x")).startswith("3.2e+02 Hz (within")
    assert str(Graded(322.0, "Hz", ORDER, "x")).startswith("100 to 1000 Hz")


def test_range_of_a_negative_value_and_of_an_endless_time():
    assert Graded(-2.0, "GHz", 2, "x").range == (-4.0, -1.0)
    assert Graded(np.inf, "s", 5, "x").range == (np.inf, np.inf)


@pytest.mark.parametrize("factor", [0.5, 0, -1, np.nan, np.inf])
def test_a_factor_that_is_none_is_refused(factor):
    with pytest.raises(ValueError, match="1 or more"):
        Graded(1.0, "s", factor, "x")


def test_a_grade_says_what_it_rests_on_and_is_no_float():
    with pytest.raises(ValueError, match="rests on"):
        Graded(1.0, "s", 2, "")
    with pytest.raises(TypeError):
        float(Graded(1.0, "s", 2, "x"))
