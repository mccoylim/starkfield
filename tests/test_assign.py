"""Optimal assignment against brute force over all assignments."""
import itertools

import numpy as np
import pytest

from starkfield.fit.assign import assign_levels, ordered_assignment


def brute(a, lam, w, free, allowed=None, ordered=False):
    """Smallest cost over all injective maps; with ``free`` the best shift is taken for each map."""
    best = np.inf
    order = np.argsort(a)
    for s in itertools.permutations(range(len(lam)), len(a)):
        s = np.array(s)
        if allowed is not None and not all(allowed[j][k] for j, k in enumerate(s)):
            continue
        if ordered and np.any(np.diff(lam[s][order]) < 0):
            continue
        r = lam[s] - a
        c = w @ r / w.sum() if free else 0.0
        best = min(best, w @ (r - c) ** 2)
    return best


@pytest.mark.parametrize("equal", [True, False])
@pytest.mark.parametrize("ordered", [None, True])
@pytest.mark.parametrize("offset", [None, "common"])
def test_matches_brute_force(equal, ordered, offset):
    rng = np.random.default_rng(1)
    for _ in range(60):
        n = rng.integers(2, 7)
        m = rng.integers(1, n + 1)
        a, lam = rng.uniform(0, 100, m), rng.uniform(-40, 160, n)
        w = np.ones(m) * 0.3 if equal else 10 ** rng.uniform(-2, 2, m)
        fit = assign_levels(a, lam, w, offset=offset, ordered=ordered)
        expected = brute(a, lam, w, offset is not None, ordered=ordered is True)
        assert fit.cost == pytest.approx(expected, rel=1e-9, abs=1e-9)
        assert len(set(fit.index)) == m
        np.testing.assert_allclose(fit.cost, w @ (lam[fit.index] - fit.offset - a) ** 2)


def test_unequal_weights_can_break_the_order():
    """The exchange argument needs equal weights: here the crossed assignment is better."""
    a, lam, w = np.array([0.0, 1.0]), np.array([0.9, 5.0]), np.array([1.0, 100.0])
    assert list(assign_levels(a, lam, w).index) == [1, 0]
    assert list(assign_levels(a, lam, w, ordered=True).index) == [0, 1]


@pytest.mark.parametrize("complete", [True, False])
def test_labels(complete):
    rng = np.random.default_rng(2)
    for _ in range(60):
        lam, lab = rng.uniform(0, 100, 6), np.array(["6", "7", "6", "7", "6", "7"])
        a, own = rng.uniform(0, 100, 3), ["6", "7", "6"]
        if not complete:
            own[rng.integers(3)] = None
        allowed = [[o is None or o == k for k in lab] for o in own]
        for offset in (None, "common"):
            fit = assign_levels(a, lam, labels=own, calculated_labels=lab, offset=offset)
            assert all(ok[k] for ok, k in zip(allowed, fit.index))
            expected = brute(a, lam, np.ones(3), offset is not None, allowed)
            assert fit.cost == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_offset_per_multiplet_and_missing_levels():
    lam = np.array([0.0, 30.0, 90.0, 6500.0, 6530.0, 6600.0])
    names = ["I15/2"] * 3 + ["I13/2"] * 3
    observed = np.array([10.0, np.nan, 100.0, 6430.0, 6500.0])
    fit = assign_levels(observed, lam, multiplets=["I15/2"] * 3 + ["I13/2"] * 2,
                        calculated_multiplets=names, offset="multiplet")
    assert fit.index.tolist() == [0, -1, 2, 4, 5]
    np.testing.assert_allclose(fit.offset, [-10, 0, -10, 100, 100])
    assert fit.cost == pytest.approx(0, abs=1e-18)


def test_alternating_minimisation_is_only_local():
    """Assign, shift, repeat stops at a worse solution than the exact joint minimum."""
    lam, a = np.array([0.0, 10.0, 11.0, 30.0, 41.0]), np.array([0.0, 11.0])
    c = -8.0
    for _ in range(50):
        s = assign_levels(a + c, lam).index
        c = np.mean(lam[s] - a)
    local = np.sum((lam[s] - a - c) ** 2)
    exact = assign_levels(a, lam, offset="common")
    assert exact.cost == pytest.approx(0, abs=1e-20)
    assert local > 0.1


def test_batched_dynamic_programming():
    rng = np.random.default_rng(3)
    cost = rng.random((50, 4, 9))
    index, total = ordered_assignment(cost)
    for c, i, t in zip(cost, index, total):
        assert t == pytest.approx(min(sum(c[j, k] for j, k in enumerate(s))
                                      for s in itertools.combinations(range(9), 4)))
        assert t == pytest.approx(c[np.arange(4), i].sum())
        assert np.all(np.diff(i) > 0)


def test_bad_input():
    with pytest.raises(ValueError):
        assign_levels([0.0, 1.0], [0.0])
    with pytest.raises(ValueError):
        assign_levels([0.0], [0.0], labels=["a"], calculated_labels=["b"])
    with pytest.raises(ValueError):
        assign_levels([0.0], [0.0], offset="multiplet")
