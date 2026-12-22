"""Convex intensity fits: independent solvers and the validity of the duality gap."""
import numpy as np
import pytest
from scipy.optimize import least_squares, minimize

from starkfield.fit.intensity import linear_fit, psd_fit


def hermitian(rng, m, n, real, positive=False):
    x = rng.normal(size=(m, n, n)) + (0 if real else 1j * rng.normal(size=(m, n, n)))
    return (x @ x.conj().transpose(0, 2, 1)) if positive else (x + x.conj().transpose(0, 2, 1)) / 2


def factorised(operators, b, rng, real, starts=4):
    """Reference: W_b = L_b L_b^+ with full L_b, smooth unconstrained least squares."""
    sizes = [o.shape[1] for o in operators]

    def predict(v):
        y, i = -b, 0
        for o, n in zip(operators, sizes):
            f = v[i:i + n * n].reshape(n, n)
            i += n * n
            if not real:
                f = f + 1j * v[i:i + n * n].reshape(n, n)
                i += n * n
            y = y + np.einsum("iab,bc,ac->i", o, f, f.conj()).real
        return y
    count = sum(n * n for n in sizes) * (1 if real else 2)
    return min(least_squares(predict, rng.normal(size=count), xtol=1e-15, ftol=1e-15, gtol=1e-12).cost
               for _ in range(starts))


@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("sizes", [(2,), (3,), (2, 3)])
@pytest.mark.parametrize("positive", [True, False])
def test_psd_fit_is_the_global_minimum(real, sizes, positive):
    rng = np.random.default_rng(5)
    for _ in range(3):
        m = 25
        ops = [hermitian(rng, m, n, real, positive) for n in sizes]
        b = rng.normal(size=m) * 3 + 1
        fit = psd_fit(ops, b, tol=1e-8)
        assert fit.converged and fit.conditional is None
        assert fit.gap <= 1e-8 * (b @ b) / 2
        for w in fit.matrices:
            assert np.linalg.eigvalsh(w)[0] >= -1e-12 * max(np.linalg.norm(w), 1)
        model = sum(np.einsum("iab,ba->i", o, w).real for o, w in zip(ops, fit.matrices))
        np.testing.assert_allclose(model, fit.predicted, atol=1e-9)
        assert fit.cost == pytest.approx(np.sum((model - b) ** 2) / 2)
        reference = factorised(ops, b, rng, real)
        assert fit.cost - fit.gap <= reference * (1 + 1e-12)
        assert fit.cost == pytest.approx(reference, rel=1e-6)


def test_psd_fit_recovers_planted_matrix():
    """Rank-one W = d d^+, exact data, more data than unknowns."""
    rng = np.random.default_rng(6)
    d = rng.normal(size=3) + 1j * rng.normal(size=3)
    ops = hermitian(rng, 30, 3, False)
    truth = np.outer(d, d.conj())
    b = np.einsum("iab,ba->i", ops, truth).real
    fit = psd_fit([ops], b, tol=1e-12)
    np.testing.assert_allclose(fit.matrices[0], truth, atol=1e-4)


def test_gap_is_valid_when_stopped_early():
    rng = np.random.default_rng(7)
    for k in range(40):
        ops = [hermitian(rng, 12, 3, False, k % 2 == 0)]
        b = rng.normal(size=12)
        best = psd_fit(ops, b, tol=1e-9)
        early = psd_fit(ops, b, tol=0.0, max_iterations=2)
        if np.isfinite(best.gap):
            assert best.converged
            assert early.cost - early.gap <= best.cost + 1e-12


def test_gap_needs_a_trace_bound_without_a_positive_signal():
    """Only the difference of the populations is measured: W is unbounded along the identity."""
    ops = np.array([np.diag([1.0, -1.0]), 2 * np.diag([1.0, -1.0])])
    free = psd_fit([ops], [1.0, 1.0], max_iterations=500)
    assert free.gap == np.inf and not free.converged and free.conditional is None
    bounded = psd_fit([ops], [1.0, 1.0], trace_bound=10.0)
    assert bounded.converged and bounded.conditional == 10.0
    assert bounded.cost == pytest.approx(0.1)               # least squares slope 3/5


def test_sigma_and_units():
    rng = np.random.default_rng(8)
    ops, b = hermitian(rng, 20, 2, False, True), rng.normal(size=20)
    one = psd_fit([ops], b, 0.1)
    two = psd_fit([1e4 * ops], b, 0.1)
    assert one.cost == pytest.approx(psd_fit([ops], b).cost * 100, rel=1e-6)
    np.testing.assert_allclose(one.matrices[0], 1e4 * two.matrices[0], atol=1e-4)


def test_linear_fit_covariance_matches_scatter():
    rng = np.random.default_rng(9)
    a, x, sigma = rng.normal(size=(30, 3)), np.array([1.0, -2.0, 0.5]), np.linspace(0.1, 0.4, 30)
    fits = [linear_fit(a, a @ x + sigma * rng.normal(size=30), sigma) for _ in range(4000)]
    scatter = np.cov(np.array([f.x for f in fits]).T)
    np.testing.assert_allclose(scatter, fits[0].covariance, atol=0.08 * fits[0].covariance.max())
    assert np.mean([f.chi2 for f in fits]) == pytest.approx(27, rel=0.03)
    assert fits[0].gap < 1e-20 and fits[0].dof == 27


def test_nonnegative_fit():
    rng = np.random.default_rng(10)
    seen = 0
    for _ in range(30):
        a, b = rng.normal(size=(12, 4)), rng.normal(size=12)
        fit = linear_fit(a, b, nonnegative=True)
        assert np.all(fit.x >= 0) and fit.gap <= 1e-10
        other = minimize(lambda x: np.sum((a @ x - b) ** 2), np.ones(4), bounds=[(0, None)] * 4,
                         jac=lambda x: 2 * a.T @ (a @ x - b), options={"ftol": 1e-15, "gtol": 1e-10})
        assert fit.chi2 == pytest.approx(other.fun, rel=1e-7)
        free = ~fit.active
        seen += fit.active.any()
        np.testing.assert_allclose(fit.covariance[np.ix_(free, free)],
                                   np.linalg.inv(a[:, free].T @ a[:, free]))
    assert seen > 5


def test_undetermined_combination_is_reported():
    a = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    fit = linear_fit(a, [1.0, 2.0, 3.0])
    assert np.isinf(fit.errors[:2]).all() and fit.errors[2] == pytest.approx(1)
    np.testing.assert_allclose(np.abs(fit.undetermined), [[np.sqrt(0.5), np.sqrt(0.5), 0]], atol=1e-12)


def test_trace_bound_constrains_the_fit():
    """W_11 = 0 and W_12 = 1 is only approached for W_22 -> infinity: tr W <= tau makes it a problem
    with a solution. With W = [[p, q], [q, tau - p]], q^2 = p (tau - p), a scan over p gives it."""
    a = np.array([[[1.0, 0], [0, 0]], [[0, 0.5], [0.5, 0]]])
    free = psd_fit([a], [0.0, 1.0], max_iterations=300)
    assert free.gap == np.inf and not free.converged
    for tau in (0.5, 10.0):
        fit = psd_fit([a], [0.0, 1.0], trace_bound=tau)
        p = np.linspace(0, tau, 2_000_001)
        q = np.minimum(np.sqrt(p * (tau - p)), 1.0)
        assert fit.converged and fit.gap >= 0 and fit.conditional == tau
        assert np.trace(fit.matrices[0]) <= tau * (1 + 1e-12)
        assert fit.cost == pytest.approx(np.min(p**2 + (q - 1) ** 2) / 2, abs=2e-8)
    with pytest.raises(ValueError, match="trace_bound"):
        psd_fit([a], [0.0, 1.0], trace_bound=0.0)


@pytest.mark.parametrize("scales", [(1.0, 1.0), (1.0, 30.0), (30.0, 1.0)])
def test_trace_bound_with_unequal_blocks(scales):
    """The bound is on tr W_1 + tr W_2 in the units of W, whatever the size of the operators."""
    rng = np.random.default_rng(12)
    for _ in range(3):
        ops = [s * hermitian(rng, 4, 2, True) for s in scales]
        ops = [o - np.trace(o, axis1=1, axis2=2)[:, None, None] * np.eye(2) / 2 for o in ops]
        b, tau = 20 * rng.normal(size=4), 0.7               # traceless: no positive combination
        fit = psd_fit(ops, b, trace_bound=tau, tol=1e-9)

        # W_b = F_b F_b^T with sum |F_b|^2 = tau: adding a multiple of 1 changes no signal, so the
        # best W can be given the full trace
        def residual(v):
            f = (v * np.sqrt(tau) / np.linalg.norm(v)).reshape(2, 2, 2)
            return sum(np.einsum("iab,bc,ac->i", o, m, m) for o, m in zip(ops, f)) - b
        reference = min(least_squares(residual, rng.normal(size=8), xtol=1e-15, ftol=1e-15,
                                      gtol=1e-12).cost for _ in range(6))
        assert fit.converged and sum(np.trace(w) for w in fit.matrices) <= tau * (1 + 1e-12)
        assert 0 <= fit.gap and fit.cost - fit.gap <= reference * (1 + 1e-9)
        assert fit.cost == pytest.approx(reference, rel=1e-6)


def test_integer_operators_do_not_overflow():
    fit = psd_fit([np.array([[[100]]], np.int8)], [100.0])
    assert fit.converged and fit.matrices[0][0, 0] == pytest.approx(1)
    assert linear_fit(np.array([[100], [100]], np.int8), [100, 100]).x[0] == pytest.approx(1)


def test_gap_of_a_nearly_singular_design():
    """A = [[1, 1], [0, 1e-16]] reaches b = (0, 1) exactly, but only with x = 1e16 (-1, 1)."""
    fit = linear_fit([[1.0, 1.0], [0.0, 1e-16]], [0.0, 1.0])
    assert fit.chi2 - fit.gap <= 1e-12
    wide = linear_fit(np.ones((1, 3)), [2.0])
    assert wide.chi2 < 1e-20 and len(wide.undetermined) == 2 and np.isinf(wide.errors).all()
