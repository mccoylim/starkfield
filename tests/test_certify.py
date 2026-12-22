"""Certified level fits: validity of the bound, planted minima, independent grid and local searches."""
import tracemalloc
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy import ndimage
from scipy.optimize import least_squares, minimize

from starkfield import Hamiltonian, Ion, free_ion
from starkfield.fit import certify as module
from starkfield.fit.certify import Block, LevelProblem, certify

D2D = ["B20", "B40", "B44", "B60", "B64"]


def random_block(rng, n, d, real=True, zero=False):
    x = rng.normal(size=(d + 1, n, n)) + (0 if real else 1j * rng.normal(size=(d + 1, n, n)))
    x = (x + x.conj().transpose(0, 2, 1)) / 2
    return (0 * x[0] if zero else 3 * x[0]), x[1:]


def direct_levels(blocks, x):
    """Levels of each block, one eigvalsh per block; independent of the module's code."""
    out = []
    for b in blocks:
        b = module._as_block(b)
        out.append(np.linalg.eigvalsh(b.h0 + np.tensordot(x, b.h, 1))[::b.repeat])
    return out


def direct_chi2(problem, x):
    per_block = direct_levels(problem.blocks, x)
    merged = np.sort(np.concatenate(per_block))
    lam = np.array([(merged if b is None else per_block[b])[k]
                    for b, k in zip(problem.irreps, problem.positions)])
    r, w = lam - problem.energies, problem.weights
    c = {"free": w @ r / w.sum(), "fixed": 0.0, "ground": merged[0]}[problem.offset]
    return w @ (r - c) ** 2


def make_problems(kind, rng):
    d = int(rng.integers(1, 5))
    e = lambda n: np.sort(rng.normal(size=n)) * 4                                    # noqa: E731
    w = lambda n: 10 ** rng.uniform(-1, 1, n)                                        # noqa: E731
    if kind == "real":
        return [LevelProblem([random_block(rng, 4, d, zero=True), random_block(rng, 3, d, zero=True)],
                             e(7))]
    if kind == "complex":
        return [LevelProblem([random_block(rng, 5, d, False)], e(5), w(5))]
    if kind == "degenerate":                                # equal blocks: every level is double
        b = random_block(rng, 3, d, zero=True)
        return [LevelProblem([b, (b[0].copy(), b[1].copy())], e(6))]
    if kind == "missing":
        return [LevelProblem([random_block(rng, 6, d), random_block(rng, 4, d)], e(4), w(4),
                             positions=[0, 2, 3, 7])]
    if kind == "irreps":
        return [LevelProblem([random_block(rng, 4, d), random_block(rng, 4, d)], e(5), w(5),
                             positions=[0, 2, 1, 3, 1], irreps=[0, 0, 1, 1, None])]
    if kind == "fixed":
        return [LevelProblem([random_block(rng, 5, d)], e(4), offset="fixed")]
    if kind == "ground":
        return [LevelProblem([random_block(rng, 3, d), random_block(rng, 3, d)], np.abs(e(3)),
                             positions=[1, 0, 2], irreps=[0, 1, 1], offset="ground")]
    if kind == "pairs":                                     # quaternionic block: Kramers pairs inside
        blocks = []
        for m in (3, 2):
            a = rng.normal(size=(d + 1, m, m)) + 1j * rng.normal(size=(d + 1, m, m))
            c = rng.normal(size=(d + 1, m, m)) + 1j * rng.normal(size=(d + 1, m, m))
            a, c = a + a.conj().transpose(0, 2, 1), c - c.transpose(0, 2, 1)
            h = np.block([[a, c], [-c.conj(), a.conj()]])
            blocks.append((h[0], h[1:], 2, 2))
        return [LevelProblem(blocks, e(5))]
    return [LevelProblem([random_block(rng, 4, d)], e(4)),  # two multiplets with their own shifts
            LevelProblem([random_block(rng, 5, d, False)], e(3), w(3), positions=[1, 2, 4])]


KINDS = ["real", "complex", "degenerate", "missing", "irreps", "fixed", "ground", "pairs", "two"]


@pytest.mark.parametrize("kind", KINDS)
def test_model_cost_is_chi2(kind):
    rng = np.random.default_rng(1)
    problems = make_problems(kind, rng)
    model = module._Model(problems)
    x = rng.normal(size=(20, model.d))
    expected = [sum(direct_chi2(p, xi) for p in problems) for xi in x]
    s, g = model.sums(x)
    np.testing.assert_allclose(model.cost(s), expected, rtol=1e-9)
    step = 1e-6
    for i in range(model.d):
        shift = step * np.eye(model.d)[i]
        numeric = (model.sums(x + shift)[0] - model.sums(x - shift)[0]) / (2 * step)
        np.testing.assert_allclose(g[:, :, i], numeric, atol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
def test_bound_never_exceeds_the_minimum(kind):
    """600 random simplices per kind, sampled and then locally refined inside the simplex."""
    rng = np.random.default_rng(2)
    informative, tight = 0, []
    for _ in range(6):
        problems = make_problems(kind, rng)
        model = module._Model(problems)
        d, k = model.d, 100
        size = 10 ** rng.uniform(-2.5, 0.7, (k, 1, 1))
        vx = rng.normal(size=(k, 1, d)) * rng.uniform(0, 3, (k, 1, 1)) + size * rng.normal(size=(k, d + 1, d))
        vx[:5, 0] = 0.0                                     # H0 = 0: all levels meet at x = 0
        model.set_margin(np.abs(vx).max((0, 1)))
        lower = model.sums(vx.reshape(-1, d))[0].reshape(k, d + 1, -1)
        t = rng.dirichlet(np.ones(d + 1), k)
        z = np.einsum("kp,kpi->ki", t, vx)
        s, g = model.sums(z)
        upper = s[:, None] + np.einsum("kpi,kmi->kpm", vx - z[:, None], g)
        bound = module._lower_bound(model, lower, upper, np.inf, 8)

        def cost(t):
            return model.cost(model.sums(np.einsum("ksp,kpi->ksi", t, vx).reshape(-1, d), False)[0]
                              ).reshape(t.shape[:2])
        t = np.concatenate([rng.dirichlet(np.full(d + 1, 0.5), (k, 300)), np.tile(np.eye(d + 1), (k, 1, 1))], 1)
        r = np.arange(k)
        for shrink in 0.5 ** np.arange(14):
            c = cost(t)
            best, least = t[r, c.argmin(1)], c.min(1)
            t = best[:, None] + shrink * (rng.dirichlet(np.full(d + 1, 0.5), (k, 40)) - best[:, None])
            t = np.concatenate([best[:, None], t], 1)
        assert np.all(bound <= least * (1 + 1e-12) + 1e-12)
        informative += np.sum(bound > 0)
        ok = (least > 1e-3) & (size[:, 0, 0] < 0.05)
        tight += list(bound[ok] / least[ok])
    assert informative > 200
    assert np.median(tight) > 0.8                           # not trivially valid


def small_problem(rng, d):
    """Random problem with weights over ten decades, any offset, missing levels, degenerate blocks."""
    n = int(rng.integers(2, 5))
    blocks = [random_block(rng, n, d, rng.random() < 0.5, rng.random() < 0.3)]
    kind = rng.integers(3)
    if kind == 0:                                           # the same block twice: double levels
        blocks.append((blocks[0][0].copy(), blocks[0][1].copy()))
    elif kind == 1:
        blocks.append(random_block(rng, 2, d))
    total = sum(len(b[0]) for b in blocks)
    m = int(rng.integers(1, min(total, 5) + 1))
    positions = np.sort(rng.choice(total, m, replace=False))
    offset = ["free", "fixed", "ground"][rng.integers(3)]
    x = rng.uniform(-1, 1, d)
    e = np.sort(np.concatenate(direct_levels(blocks, x)))
    e = (e - e[0] if offset == "ground" else e)[positions]
    if rng.random() < 0.7:                                  # otherwise an exact fit exists
        e = e + rng.normal(size=m) * 10 ** rng.uniform(-3, 0)
    if offset == "free":
        e = e + 10 ** rng.uniform(0, 5)
    return LevelProblem(blocks, e, 10 ** rng.uniform(-5, 5, m), positions, offset=offset)


def grid_chi2(problem, grid):
    """chi2 of a merged spectrum on many points; numpy only, shift by the weighted mean."""
    lam = np.concatenate([np.linalg.eigvalsh(b.h0 + np.tensordot(grid, b.h, 1))
                          for b in problem.blocks], 1)
    lam.sort(axis=1)
    e = problem.energies - (problem.energies.mean() if problem.offset == "free" else 0)
    r, w = lam[:, problem.positions] - e, problem.weights
    if problem.offset == "free":
        r = r - (r @ w / w.sum())[:, None]
        r = r - (r @ w / w.sum())[:, None]
    if problem.offset == "ground":
        r = r - lam[:, :1]
    return r**2 @ w


@pytest.mark.parametrize("seed", range(4))
def test_certificate_and_regions_against_a_grid(seed):
    rng = np.random.default_rng(100 + seed)
    count = np.zeros(3, int)
    for k in range(20):
        d = 1 + k % 2
        problem = small_problem(rng, d)
        half = rng.uniform(1, 2, d)
        cert = certify(problem, box=(-half, half), near=float(rng.choice([0.0, 0.1, 1.0])), starts=2,
                       max_cells=3000, resolution=0.1)
        axes = [np.linspace(-h, h, 4001 if d == 1 else 101) for h in half]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)
        chi2 = grid_chi2(problem, grid)
        rounding = 1e-9 * np.max(problem.weights * (problem.energies - (
            problem.energies.mean() if problem.offset == "free" else 0)) ** 2)
        assert cert.lower_bound <= chi2.min() + rounding
        assert np.all((cert.lo <= cert.x) & (cert.x <= cert.hi))
        count += cert.finished, cert.lower_bound > 0, cert.regions is not None
        if cert.regions is None:
            continue
        good = grid[chi2 < cert.threshold - rounding]
        inside = np.zeros(len(good), bool)
        for s in (np.ones(d), *cert.symmetries):
            for r in cert.regions:
                inside |= np.all((r.lo <= good * s) & (good * s <= r.hi), axis=1)
        assert inside.all()
    assert count[0] >= 15 and count[1] >= 4 and count[2] >= 15


def er_problem(names, noise, seed):
    """Er3+ 4I15/2 in D2d (or D4h...) with random parameters and noise in cm^-1; blocks from the package."""
    rng = np.random.default_rng(seed)
    blocks = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2d").blocks(names)
    size = np.array([np.linalg.norm(np.concatenate([b.derivatives[i].ravel() for b in blocks]))
                     for i in range(len(names))])
    x = rng.normal(size=len(names))
    x *= 400 / np.linalg.norm(x) / size
    e = np.sort(np.concatenate(direct_levels(blocks, x))) + rng.normal(size=8) * noise
    return LevelProblem(blocks, e), x


def local_minima(problem, lo, hi, starts, seed):
    rng = np.random.default_rng(seed)

    def residual(x):
        lam = np.sort(np.concatenate(direct_levels(problem.blocks, x))) - problem.energies
        return lam - lam.mean()
    fits = [least_squares(residual, rng.uniform(lo, hi), x_scale=hi - lo) for _ in range(starts)]
    return [2 * f.cost for f in fits], [f.x for f in fits]


@pytest.mark.parametrize("names,seed", [(["B20", "B40"], 0), (["B20", "B40", "B60"], 1),
                                        (["B20", "B40", "B44", "B60"], 2)])
def test_minimum_equals_best_of_many_local_fits(names, seed):
    problem, x = er_problem(names, 3.0, seed)
    cert = certify(problem, names=names)
    assert cert.finished and cert.covers_all
    assert np.all((cert.lo <= x) & (x <= cert.hi))
    assert cert.gap <= 1.001e-3 * cert.chi2
    chi2, xs = local_minima(problem, cert.lo, cert.hi, 60, seed)
    assert min(chi2) >= cert.lower_bound
    assert cert.chi2 == pytest.approx(min(chi2), rel=1.1e-3)
    assert direct_chi2(problem, cert.x) == pytest.approx(cert.chi2, rel=1e-8)
    assert "for all parameter values" in cert.summary()

    worst = xs[int(np.argmax(chi2))]                        # start from the worst local minimum
    again = certify(problem, x0=np.clip(worst, cert.lo, cert.hi), starts=0, names=names)
    assert again.finished and again.chi2 == pytest.approx(cert.chi2, rel=1.1e-3)


def test_finds_the_minimum_that_a_short_multistart_misses():
    problem, _ = er_problem(["B20", "B40", "B44", "B60"], 3.0, 5)
    cert = certify(problem)
    missed = 0
    for seed in range(5):
        chi2, xs = local_minima(problem, cert.lo, cert.hi, 3, seed)
        k = int(np.argmin(chi2))
        if chi2[k] > 1.5 * cert.chi2:
            missed += 1
            again = certify(problem, x0=np.clip(xs[k], cert.lo, cert.hi), starts=0)
            assert again.finished and again.chi2 == pytest.approx(cert.chi2, rel=1.1e-3)
    assert cert.finished and missed >= 1


def test_cubic_two_parameters_against_grid():
    """J = 15/2 in O_h (Lea-Leask-Wolf problem): 2 G6/G7 doublets and 3 quartets, fine 2D grid."""
    rng = np.random.default_rng(3)
    blocks = Hamiltonian(Ion("Er3+", basis="multiplet"), "Oh").blocks(["B40", "B60"])
    assert sorted(b.degeneracy * len(b.constant) for b in blocks) == [2, 2, 12]
    e = np.sort(np.concatenate(direct_levels(blocks, np.array([600.0, 150.0])))) + rng.normal(size=5) * 4
    problem = LevelProblem(blocks, e)
    cert = certify(problem, near=0.5)
    assert cert.finished and cert.covers_all
    h = [module._as_block(b).h for b in blocks]
    # the grid extends 20 % beyond the certified region
    axes = [np.linspace(1.2 * a, 1.2 * b, 1201) for a, b in zip(cert.lo, cert.hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
    lam = np.sort(np.concatenate([np.linalg.eigvalsh(np.tensordot(grid, m, 1)) for m in h], 1), 1) - e
    chi2 = np.sum((lam - lam.mean(1, keepdims=True)) ** 2, 1)
    assert chi2.min() >= cert.lower_bound
    fine = minimize(lambda x: direct_chi2(problem, x), grid[chi2.argmin()], method="Nelder-Mead",
                    options={"xatol": 1e-9, "fatol": 1e-12})
    assert cert.chi2 == pytest.approx(fine.fun, rel=1.1e-3)
    # every grid point below the threshold lies in a reported region
    good = grid[chi2 <= 1.5 * cert.chi2]
    inside = [np.any([np.all((r.lo <= x) & (x <= r.hi)) for r in cert.regions]) for x in good]
    assert len(good) and all(inside)


def test_degeneracies_in_the_region():
    """J = 1, H = diag(1, -2, 1): |H| = 2.449, more than sqrt(1) or a rule with a single degeneracy."""
    o = np.diag([1.0, -2.0, 1.0])
    singlet, doublet = (np.zeros((1, 1)), o[1:2, 1:2][None], 1), (np.zeros((1, 1)), o[:1, :1][None], 2)
    labelled = LevelProblem([singlet, doublet], [-2.0, 1.0], irreps=[0, 1])
    merged = LevelProblem([singlet, doublet], [-2.0, 1.0])
    for problem in (labelled, merged):
        model = module._Model([problem])
        lo, hi = module._all_parameter_box(model, [problem], 0.0)
        assert lo[0] <= 1.0 <= hi[0]
        cert = certify(problem)
        assert cert.finished and cert.covers_all and cert.x[0] == pytest.approx(1.0)
    lo, hi = module._all_parameter_box(module._Model([labelled]), [labelled], 0.0)
    assert hi[0] == pytest.approx(1.0, abs=1e-5)            # sharp when the labels are known


@pytest.mark.parametrize("ion,group", [("Tm3+", "D2d"), ("Pr3+", "D2d"), ("Er3+", "D2d"), ("Er3+", "Oh")])
@pytest.mark.parametrize("labels", [True, False])
def test_region_contains_every_fit_as_good(ion, group, labels):
    """For random x and random data, x lies in the region computed from chi(x)."""
    rng = np.random.default_rng(4)
    names = D2D if group == "D2d" else ["B40", "B60"]
    blocks = Hamiltonian(Ion(ion, basis="multiplet"), group).blocks(names)
    if ion in ("Tm3+", "Pr3+"):
        assert {b.degeneracy for b in blocks} == {1, 2}     # singlets and doublets
    sizes = [len(b.constant) // b.repeat for b in blocks]
    model, close = None, 0.0
    for _ in range(300):
        x = rng.normal(size=len(names)) * 10 ** rng.uniform(1, 3)
        per_block = direct_levels(blocks, x)
        scale = 10 ** rng.uniform(-3, 2)
        w = 10 ** rng.uniform(-1, 1, sum(sizes))
        if labels:
            e = np.concatenate(per_block) + rng.normal(size=sum(sizes)) * scale
            problem = LevelProblem(blocks, e, w, irreps=np.repeat(np.arange(len(sizes)), sizes))
        else:
            e = np.sort(np.concatenate(per_block)) + rng.normal(size=sum(sizes)) * scale
            keep = np.arange(sum(sizes)) if rng.random() < 0.5 else np.array([0, 2, sum(sizes) - 1])
            problem = LevelProblem(blocks, e[keep], w[keep], positions=keep)
        model = module._Model([problem])
        lo, hi = module._all_parameter_box(model, [problem], np.sqrt(direct_chi2(problem, x)))
        assert np.all((lo <= x) & (x <= hi))
        close = max(close, np.max(np.abs(x) / np.maximum(hi, -lo)))
    assert close > 0.3                                      # the region is not absurdly large


def test_non_kramers_fit_over_all_parameters():
    """Tm3+ 3H6 in D2d: 7 singlets and 3 doublets with irrep labels, three free parameters."""
    names = ["B20", "B40", "B44"]
    blocks = Hamiltonian(Ion("Tm3+", basis="multiplet"), "D2d").blocks(names)
    rng = np.random.default_rng(6)
    x = np.array([300.0, -500.0, 700.0])
    sizes = [len(b.constant) for b in blocks]
    e = np.concatenate(direct_levels(blocks, x)) + rng.normal(size=sum(sizes)) * 2
    cert = certify(LevelProblem(blocks, e, irreps=np.repeat(np.arange(len(sizes)), sizes)), names=names)
    assert cert.finished and cert.covers_all
    np.testing.assert_allclose(cert.x * [1, 1, np.sign(cert.x[2])], x, atol=30)


def test_no_claim_beyond_the_box():
    blocks = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2d").blocks(["B20", "B40"])
    e = np.sort(np.concatenate(direct_levels(blocks, np.array([200.0, 100.0]))))
    e[-1] = np.nan                                          # highest level missing: x is not bounded
    with pytest.raises(ValueError, match="box"):
        certify(LevelProblem(blocks, e))
    cert = certify(LevelProblem(blocks, e), box=([-400, -400], [400, 400]))
    assert cert.finished and not cert.covers_all
    assert "Nothing is claimed outside the box" in cert.summary()
    assert "all parameter values" not in cert.summary()
    shift = [(np.zeros((2, 2)), np.array([np.diag([1.0, -1.0]), np.eye(2)]))]
    with pytest.raises(ValueError, match="box"):            # a common shift is not bounded by the levels
        certify(LevelProblem(shift, [0.0, 1.0]))
    b6 = Hamiltonian(Ion("Pr3+", basis="multiplet", multiplet="3F2"), "D2d").blocks(["B20", "B60"])
    with pytest.raises(ValueError, match="box"):            # rank 6 does not act on J = 2
        certify(LevelProblem(b6, np.arange(sum(len(b.constant) for b in b6)) * 10.0))


def test_exact_data_and_limits():
    problem, x = er_problem(D2D, 0.0, 7)
    cert = certify(problem)                                 # chi2 = 0: needs the absolute tolerance
    assert cert.finished and cert.chi2 < 1e-6 and cert.lower_bound >= 0
    np.testing.assert_allclose(np.abs(cert.x), np.abs(x), rtol=1e-3)

    problem, _ = er_problem(D2D, 3.0, 8)
    full = certify(problem)
    early = certify(problem, max_cells=30000)
    assert full.finished and not early.finished
    assert 0 <= early.lower_bound <= full.chi2
    assert "stopped at its limit" in early.summary()
    timed = certify(problem, max_seconds=full.seconds / 10)
    assert not timed.finished and timed.seconds < 3


def upper_level_problem(square, target):
    """Upper eigenvalue sqrt(x^2 + square) of [[x, s], [s, -x]], compared with ``target``, no shift."""
    s = np.sqrt(square)
    block = (np.array([[0, s], [s, 0]]), np.array([[[1.0, 0], [0, -1.0]]]))
    return LevelProblem([block], [target], positions=[1], offset="fixed")


def test_discarded_simplices_count_in_the_bound(monkeypatch):
    """chi2 = 91 + x^2. With incumbent 100 and tolerance 10, cells around 0 are discarded near 91."""
    model = module._Model([upper_level_problem(91.0, 0.0)])
    model.set_margin(np.array([4.0]))
    # keep the incumbent at 100, as if no better point had been found
    monkeypatch.setattr(model, "cost", lambda s: np.full(len(s), np.inf))
    for max_cells in (1, 2, 3, 5, 8, 10**6):
        found = module._search(model, np.array([-3.0]), np.array([4.0]), np.eye(1), np.array([3.0]), 100.0,
                               rel=0.0, atol=10.0, min_size=0.0, max_cells=max_cells, deadline=np.inf,
                               memory=1e8)
        assert found.chi2 == 100 and found.lower <= 91
    assert found.finished and found.lower >= 90


def test_rounding_margin_is_taken_before_squaring():
    """Residual near 1000 on tiny simplices, against 40-digit arithmetic."""
    problem = upper_level_problem(2.0, -1000.0)
    model = module._Model([problem])
    model.set_margin(np.array([3.0]))
    margin = float(model.margin.max())
    rng = np.random.default_rng(12)
    centre = rng.uniform(-2, 2, 2000)
    vx = centre[:, None, None] + 1e-12 * np.array([[-1.0], [1.0]])
    lower = model.sums(vx.reshape(-1, 1))[0].reshape(2000, 2, -1)
    s, g = model.sums(centre[:, None])
    upper = s[:, None] + np.einsum("kpi,kmi->kpm", vx - centre[:, None, None], g)
    bound = module._lower_bound(model, lower, upper, np.inf, 4)
    s = Decimal(float(np.sqrt(2.0)))
    with localcontext() as context:
        context.prec = 40
        for b, points in zip(bound, vx[:, :, 0]):
            exact = min((Decimal(float(x)) ** 2 + s * s).sqrt() + 1000 for x in points)
            # the whole margin of the residual is there; taken from chi2 it would be 2000 times too small
            assert Decimal(float(b)).sqrt() <= exact - Decimal(margin) / 2
            assert float(exact) - np.sqrt(b) < 1e-9


def test_jacobian_has_the_shift_removed():
    """With a fitted shift the weighted mean of the residual derivatives is zero."""
    rng = np.random.default_rng(13)
    w = 10 ** rng.uniform(-1, 1, 5)
    problem = LevelProblem([random_block(rng, 5, 3)], np.arange(5.0), w)
    model = module._Model([problem])
    x = rng.normal(size=3)
    jacobian = model.a @ model.sums(x[None])[1][0]
    np.testing.assert_allclose(np.sqrt(w) @ jacobian, 0, atol=1e-12)
    step = 1e-5 * np.eye(3)
    lam = np.array([direct_levels(problem.blocks, x + h)[0] - direct_levels(problem.blocks, x - h)[0]
                    for h in step]).T / 2e-5
    full = np.column_stack([lam, -np.ones(5)])              # shift as an explicit parameter
    covariance = np.linalg.inv(full.T @ (w[:, None] * full))[:3, :3]
    np.testing.assert_allclose(np.linalg.inv(jacobian.T @ jacobian), covariance, rtol=1e-6)


def test_short_reprs():
    problem, _ = er_problem(D2D[:2], 3.0, 0)
    cert = certify(problem, near=0.5, names=D2D[:2])
    for text in (repr(cert), repr(cert.regions[0])):
        assert len(text.splitlines()) < 10 and len(text) < 500
    assert "B20=" in repr(cert) and "all parameter values" in repr(cert)


def test_memory_limit():
    problem, _ = er_problem(D2D, 3.0, 8)
    tracemalloc.start()
    try:
        cert = certify(problem, max_memory=3e7, max_seconds=30)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert cert.finished and peak < 6e7


def test_symmetry_copies():
    names = ["B40", "B44", "B60", "B64"]
    problem, _ = er_problem(names, 3.0, 9)
    auto = certify(problem, names=names)
    assert [s.tolist() for s in auto.symmetries] == [[1, -1, 1, -1]]
    none = certify(problem, names=names, symmetries=None)
    stated = certify(problem, names=names, symmetries=[[1, -1, 1, -1]])
    assert none.chi2 == pytest.approx(auto.chi2, rel=1.1e-3) == pytest.approx(stated.chi2, rel=1.1e-3)
    assert auto.cells < 0.7 * none.cells
    with pytest.raises(ValueError, match="not a symmetry"):
        certify(problem, symmetries=[[-1, 1, 1, 1]])


def test_near_optimal_regions_against_grid():
    """Er3+ with B20 and B44: the sign of B44 is free, so the regions come in pairs."""
    problem, _ = er_problem(["B20", "B44"], 5.0, 1)
    alone = certify(problem, near=1.0, symmetries=None)
    folded = certify(problem, near=1.0)
    assert len(alone.regions) == 2 and len(folded.regions) == 1
    axes = [np.linspace(a, b, 301) for a, b in zip(alone.lo, alone.hi)]
    chi2 = np.array([[direct_chi2(problem, np.array([p, q])) for q in axes[1]] for p in axes[0]])
    labels, count = ndimage.label(chi2 <= 2 * alone.chi2)
    assert count == 2
    for c in range(1, count + 1):                           # each basin lies in one reported region
        i, j = np.nonzero(labels == c)
        points = np.stack([axes[0][i], axes[1][j]], 1)
        assert any(np.all((r.lo <= points) & (points <= r.hi)) for r in alone.regions)
    for r in alone.regions:
        assert r.chi2 == pytest.approx(alone.chi2, rel=1e-6)
    assert "2 separate regions" in alone.summary()


def test_family_of_equivalent_fits_is_one_region():
    """[[a, 0, b], [0, -a, b], [b, b, 0]] has eigenvalues 0, +-sqrt(a^2 + 2 b^2): an ellipse of fits."""
    h1 = np.diag([1.0, -1.0, 0.0])
    h2 = np.array([[0, 0, 1.0], [0, 0, 1.0], [1.0, 1.0, 0]])
    cert = certify(LevelProblem([(np.zeros((3, 3)), np.array([h1, h2]))], [-20.0, 3.0, 17.0]), near=0.5,
                   symmetries=None)
    assert cert.chi2 == pytest.approx(13.5)                 # levels -s, 0, s: s = 18.5
    assert len(cert.regions) == 1
    np.testing.assert_allclose(cert.regions[0].hi, [18.5, 18.5 / np.sqrt(2)], rtol=0.2)


def test_two_multiplets_together():
    """4I15/2 and 4I13/2 of Er3+ share the parameters; each has its own shift."""
    names, x = ["B20", "B40", "B44"], np.array([250.0, -400.0, 600.0])
    rng = np.random.default_rng(11)
    problems = []
    for label, shift in (("4I15/2", 0.0), ("4I13/2", 6500.0)):
        blocks = Hamiltonian(Ion("Er3+", basis="multiplet", multiplet=label), "D2d").blocks(names)
        e = np.sort(np.concatenate(direct_levels(blocks, x))) + shift
        problems.append(LevelProblem(blocks, e + rng.normal(size=len(e))))
    cert = certify(problems, names=names)
    assert cert.finished and cert.covers_all
    np.testing.assert_allclose(cert.x, x, atol=25)
    assert sum(direct_chi2(p, cert.x) for p in problems) == pytest.approx(cert.chi2)


def test_j_mixed_yb():
    """All 14 states of Yb3+ in D2d with fixed zeta; H0 is not zero and one level is missing."""
    x = np.array([-200.0, 350.0, 800.0, -650.0, 120.0])
    blocks = Hamiltonian(Ion("Yb3+"), "D2d").blocks(D2D, {"zeta": 2900.0})
    lam = np.sort(np.concatenate(direct_levels(blocks, x)))
    e = lam - lam[0] + np.random.default_rng(0).normal(size=7) * 2
    e[5] = np.nan
    cert = certify(LevelProblem(blocks, e), box=(x - 1500, x + 1500), names=D2D, max_seconds=100)
    assert cert.finished
    assert cert.lower_bound <= direct_chi2(LevelProblem(blocks, e), x)


@pytest.mark.parametrize("width", [30.0, pytest.param(150.0, marks=pytest.mark.slow)])
def test_j_mixed_er(width):
    """All 364 states of Er3+ in D2d (two 91 x 91 blocks), 15 observed levels, five free parameters."""
    x = np.array([-200.0, 350.0, 800.0, -650.0, 120.0])
    blocks = Hamiltonian(Ion("Er3+"), "D2d").blocks(D2D, free_ion("Er3+"))
    assert [b.constant.shape for b in blocks] == [(91, 91)] * 2
    lam = np.sort(np.concatenate(direct_levels(blocks, x)))[:15]
    problem = LevelProblem(blocks, lam - lam[0] + np.random.default_rng(0).normal(size=15) * 2)
    cert = certify(problem, box=(x - width, x + width), names=D2D, max_seconds=100)
    assert cert.finished and cert.chi2 <= direct_chi2(problem, x)
    np.testing.assert_allclose(cert.x, x, atol=25)


def test_bad_input():
    b = Block(np.zeros((2, 2)), np.array([[[0.0, 1.0], [1.0, 0.0]]]))
    for kwargs in (dict(energies=[0.0, 1.0, 2.0]), dict(energies=[np.nan]),
                   dict(energies=[0.0, 1.0], weights=[1.0, 0.0]),
                   dict(energies=[0.0, 1.0], positions=[1, 1]), dict(energies=[0.0], offset="none")):
        with pytest.raises(ValueError):
            LevelProblem([b], **kwargs)
    with pytest.raises(ValueError):
        Block(np.zeros((2, 2)), np.array([[[0.0, 1.0], [2.0, 0.0]]]))
    with pytest.raises(ValueError):
        certify(LevelProblem([b], [0.0, 1.0]), box=([1.0], [0.0]))


# ---------------------------------------------------------------- cases that once gave a wrong result


SX = np.array([[0.0, 1.0], [1.0, 0.0]])


@pytest.mark.parametrize("ratio", [1e4, 1e7, 1e8])
def test_small_weights_are_not_dropped(ratio):
    """diag(-1, 0, 1e6) x fits exactly at x = 1, whatever the weights."""
    block = (np.zeros((3, 3)), np.diag([-1.0, 0, 1e6])[None])
    cert = certify(LevelProblem([block], [-1.0, 0, 1e6], [ratio**2, ratio**2, 1.0]), ([0.0], [2.0]))
    assert cert.lower_bound == 0 and cert.chi2 < 1e-6
    fixed = certify(LevelProblem([(np.zeros((2, 2)), np.diag([0.0, 1.0])[None])], [0.0, 1.0],
                                 [ratio**4, 1.0], offset="fixed"), ([0.0], [2.0]))
    assert fixed.lower_bound == 0 and fixed.chi2 < 1e-6


def test_single_level_with_a_free_shift():
    """One level and a free shift: chi2 = 0 everywhere, and no sum of eigenvalues is needed."""
    cert = certify(LevelProblem([(0 * SX, SX[None])], [5.0]), ([-1.0], [1.0]), near=0.1)
    assert cert.finished and cert.chi2 == 0 and len(cert.regions) == 1


def test_margins_absorb_errors_of_their_size():
    """Errors of the sums S_m as large as ``margin``, and of u.r as large as ``margin_e``."""
    rng = np.random.default_rng(14)
    problem = LevelProblem([random_block(rng, 4, 2)], [30.0, 32.0, 35.0, 41.0], offset="fixed")
    model = module._Model([problem])
    model.set_margin(np.array([1.0, 1.0]))
    b = problem.blocks[0]
    norm = max(np.linalg.norm(b.h0 + p * b.h[0] + q * b.h[1], 2) for p in (-1, 1) for q in (-1, 1))
    assert np.all(model.margin >= np.arange(1, 5) * 4 * np.finfo(float).eps * norm)
    x = rng.uniform(-1, 1, (200, 1, 2))
    exact = np.array([direct_chi2(problem, p) for p in x[:, 0]])
    s = model.sums(x[:, 0], False)[0][:, None].repeat(3, 1)
    model.margin, model.margin_e = 0.01 * np.arange(1, 5), 0.0
    wrong = s + rng.choice([-1, 1], (200, 1, 4)) * model.margin
    assert np.all(module._lower_bound(model, wrong, wrong, np.inf, 4) <= exact)
    model.margin, model.margin_e = 0 * model.margin, 0.5
    bound = module._lower_bound(model, s, s, np.inf, 4)
    np.testing.assert_allclose(np.sqrt(bound), np.sqrt(exact) - 0.5, rtol=1e-9)


def test_threshold_of_the_regions_is_fixed():
    """Two basins of similar depth; the better one is found only by the search for regions."""
    blocks = [(np.zeros((1, 1)), np.array([[[0.01]]])), (SX, np.diag([1.0, -1.0])[None])]
    problem = LevelProblem(blocks, [1.0, 2.0], positions=[0, 1], irreps=[0, 1], offset="fixed")
    cert = certify(problem, ([-3.0], [3.0]), x0=[[-1.732]], starts=0, rel_tol=0.1, near=0.05)
    x = np.linspace(-3, 3, 8001)
    chi2 = (0.01 * x - 1) ** 2 + (np.sqrt(1 + x * x) - 2) ** 2
    assert cert.x[0] > 0 and cert.chi2 == pytest.approx(chi2.min(), abs=1e-6)
    assert cert.threshold > 1.05 * cert.chi2 and f"{cert.threshold:.6g}" in cert.summary()
    good = x[chi2 <= cert.threshold]
    assert good.min() < 0 < good.max()
    assert all(any(r.lo[0] <= p <= r.hi[0] for r in cert.regions) for p in good)


def test_regions_are_not_limited_by_the_region_of_the_best_fit():
    """diag(-1, x, 1) against three levels at 0: chi2 = 2 + x^2 up to |x| = 1."""
    problem = LevelProblem([(np.diag([-1.0, 0, 1]), np.diag([0, 1.0, 0])[None])], [0.0, 0, 0],
                           offset="fixed")
    for box in (None, ([-2.0], [2.0])):
        cert = certify(problem, box, near=0.5)
        assert cert.covers_all and cert.chi2 == pytest.approx(2)
        (region,) = cert.regions
        assert region.lo[0] <= -1 + 1e-9 and region.hi[0] >= 1 - 1e-9


def test_regions_reach_the_edge_of_the_box():
    """lo + (hi - lo) can round to a number below hi; the edge belongs to the region all the same."""
    problem = LevelProblem([(0 * SX, SX[None])], [5.0])     # free shift: every x fits
    rng = np.random.default_rng(15)
    boxes = [b for b in rng.uniform([-2, 0.5], [-1, 2], (100, 2)) if b[0] + (b[1] - b[0]) < b[1]]
    assert len(boxes) > 5
    for lo, hi in boxes:
        (region,) = certify(problem, ([lo], [hi]), near=0.1, starts=1, symmetries=None).regions
        assert region.lo[0] <= lo and region.hi[0] >= hi


def test_near_zero_is_a_number():
    problem = LevelProblem([(SX, np.diag([1.0, -1.0])[None])], [-2.0, 2.0], offset="fixed")
    for near in (0, 0.0):                                   # +-sqrt(x^2 + 1) = +-2 at x = +-sqrt(3)
        for abs_tol in (1e-6, 0.0):
            cert = certify(problem, ([-3.0], [3.0]), near=near, abs_tol=abs_tol, symmetries=None,
                           max_cells=20000)
            assert not cert.finished or len(cert.regions) == 2
        exact = LevelProblem([(np.zeros((1, 1)), np.ones((1, 1, 1)))], [0.0], offset="fixed")
        assert len(certify(exact, ([-3.0], [3.0]), near=near, abs_tol=0.0, starts=1).regions) == 1


def test_nearly_symmetric_is_not_symmetric():
    """H = 1e4 + (x - 9e-9) sigma_x: the element 9e-9 is small beside 1e4, but not beside 1/sigma."""
    e = 9999.899969991
    problem = LevelProblem([(1e4 * np.eye(2) - 9e-9 * SX, SX[None])], [e], [1e8], [0], offset="fixed")
    cert = certify(problem, ([-0.1], [0.1]), x0=[[0.1]], starts=0)
    assert cert.finished and cert.symmetries == []
    assert cert.lower_bound <= 1e8 * (1e4 - 0.1 - 9e-9 - e) ** 2 <= cert.chi2 * (1 + 1e-6)
    # rounding noise is neglected, and |H(x) - D H(-x) D| = 2 |R| is in the margin
    noisy = LevelProblem([(1e4 * np.eye(2) + 1e-12 * SX, SX[None])], [e], [1e8], [0], offset="fixed")
    model = module._Model([noisy])
    signs, dropped = module._sign_symmetries(model)
    assert [s.tolist() for s in signs] == [[-1]]
    module._domain(model, [noisy], ([-0.1], [0.1]), 1.0, np.zeros(1), signs, dropped)
    folded = model.margin.copy()
    module._domain(model, [noisy], ([-0.1], [0.1]), 1.0, np.zeros(1), [], dropped)
    move = np.linalg.norm(2e-12 * SX, 2)                    # H(x) - D H(-x) D with D = diag(1, -1)
    assert folded[0] - model.margin[0] >= move * (1 - 1e-3)


def test_result_is_inside_the_box():
    problem = LevelProblem([(0 * SX, SX[None])], [1.0], [1e14], [1], offset="fixed")
    cert = certify(problem, ([-1.0], [0.9999995]), x0=[[0.9]], starts=0)
    assert -1 <= cert.x[0] <= 0.9999995 and cert.symmetries == []


def test_same_copy_is_reported_with_noisy_matrices():
    """Rounding noise in the matrices must not choose between equivalent parameter sets."""
    names = ["B40", "B44", "B60", "B64"]
    problem, _ = er_problem(names, 3.0, 9)
    best = certify(problem).x
    signs = set()
    for seed in range(6):
        rng = np.random.default_rng(seed)
        blocks = []
        for b in problem.blocks:
            noise = 1e-15 * rng.normal(size=b.h.shape) * np.abs(b.h).max((1, 2), keepdims=True)
            blocks.append((b.h0, b.h + noise + noise.transpose(0, 2, 1), b.degeneracy, b.repeat))
        for x0 in (best, best * [1, -1, 1, -1]):
            cert = certify(LevelProblem(blocks, problem.energies), x0=x0, near=0.1, starts=0)
            assert len(cert.symmetries) == 1 and cert.x[1] >= 0
            assert all(r.x[1] >= 0 for r in cert.regions)
            signs.add(tuple(np.sign(cert.x)))
    assert len(signs) == 1


def test_products_of_stated_symmetries():
    """Levels +-sqrt(x^2 + y^2 + 1): the signs of x and of y are free, one by one and together."""
    h = np.zeros((2, 4, 4))
    h[0, :2, 2:] = h[0, 2:, :2] = np.diag([1.0, -1.0])
    h[1, :2, 2:] = h[1, 2:, :2] = SX
    problem = LevelProblem([(np.diag([1.0, 1, -1, -1]), h, 1, 2)], [-3.0, 3.0], offset="fixed")
    cert = certify(problem, ([-4.0, -4.0], [4.0, 4.0]), x0=[[-2.0, -2.0]], starts=0,
                   symmetries=[[-1, 1], [1, -1]])
    assert len(cert.symmetries) == 3 and np.all(cert.x >= 0)
    assert np.hypot(*cert.x) == pytest.approx(np.sqrt(8), abs=1e-3)
    assert "conditional" in cert.summary()


def test_integer_matrices_do_not_overflow():
    block = (np.zeros((1, 1), np.int8), np.array([[[100]]], np.int8))
    cert = certify(LevelProblem([block], [100.0], offset="fixed"), ([0.0], [2.0]))
    assert cert.x[0] == pytest.approx(1) and cert.chi2 < 1e-6


def test_multiple_of_the_unit_matrix_is_not_determined():
    """0.1 x 1 only shifts the levels: the free offset absorbs it and every x fits."""
    problem = LevelProblem([(np.diag([-1.0, 0, 1]), 0.1 * np.eye(3)[None])], [-1.0, 0, 1])
    with pytest.raises(ValueError, match="box"):
        certify(problem)
    assert not certify(problem, ([-1.0], [1.0])).covers_all


def test_limits_are_kept():
    problem, _ = er_problem(D2D, 3.0, 8)
    assert certify(problem, max_cells=1).cells == 1
    tracemalloc.start()
    try:
        cert = certify(problem, max_memory=2e6, rel_tol=1e-16, abs_tol=1e-16, max_seconds=2)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert not cert.finished and cert.lower_bound <= 4.3420829 and peak < 3e6


@pytest.mark.parametrize("bad", [dict(rel_tol=-0.1), dict(rel_tol=1.0), dict(rel_tol=np.nan),
                                 dict(abs_tol=-1.0), dict(near=-0.1), dict(near=np.nan),
                                 dict(resolution=0.0)])
def test_tolerances_are_checked(bad):
    with pytest.raises(ValueError, match="needs"):
        certify(LevelProblem([(0 * SX, SX[None])], [-1.0, 1.0]), **bad)


def test_region_of_nearly_dependent_parameters():
    """H = x1 f A + x2 g (A + eps B): the data q B need x ~ q/eps, with a Gram matrix ~ eps^2."""
    rng, q = np.random.default_rng(0), 1000.0
    a, b = np.array([-1.0, 3, -3, 1]) / np.sqrt(20), np.array([-3.0, -1, 1, 3]) / np.sqrt(20)
    checked = 0
    for _ in range(600):
        eps, (f, g) = 10 ** rng.uniform(-4.8, -3.0), 10 ** rng.uniform(-1, 1, 2)
        h = np.array([np.diag(a) * f, np.diag(a + eps * b) * g])
        problem = LevelProblem([(np.zeros((4, 4)), h)], q * b)
        region = module._all_parameter_box(module._Model([problem]), [problem], 0.0)
        if region is None:
            continue
        x = np.array([-q / eps / f, q / eps / g])
        assert np.all((region[0] <= x) & (x <= region[1]))
        assert np.all(region[1] - region[0] < 3 * np.abs(x))
        checked += 1
    assert checked > 300


def test_copies_on_the_folding_plane_are_one_region():
    """Only (x1, x2) -> -(x1, x2) is a symmetry; (0, 4) and (0, -4) are the same fit."""
    h0 = np.array([[-5.0, 0, 2], [0, 0, 0], [2, 0, 7]])
    h = np.zeros((2, 3, 3))
    h[0, 0, 1] = h[0, 1, 0] = h[1, 1, 2] = h[1, 2, 1] = 1
    truth = np.array([0.0, 4.0])
    problem = LevelProblem([(h0, h)], np.linalg.eigvalsh(h0 + np.tensordot(truth, h, 1)),
                           weights=[100] * 3)
    options = dict(near=0.0, abs_tol=1.0, resolution=0.01)
    cert = certify(problem, **options)
    assert [s.tolist() for s in cert.symmetries] == [[-1, -1]]
    alone = certify(problem, symmetries=None, **options)
    assert len(alone.regions) == 4 and len(cert.regions) == 2
    for r in cert.regions:                                  # no wider than one copy
        assert np.all(r.hi - r.lo < 1.5) and np.all((r.lo <= r.x) & (r.x <= r.hi))
        assert any(np.all((q.lo <= s * r.x) & (s * r.x <= q.hi)) for q in alone.regions
                   for s in (1, -1))


# ------------------------------------------------------------------ problems built by hand

def turned(problem, seed, change=0.0):
    """The same levels from matrices in a random basis; ``change`` alters one parameter matrix."""
    rng = np.random.default_rng(seed)
    blocks = []
    for b in problem.blocks:
        n = len(b.h0)
        u = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
        h = b.h.astype(complex)
        h[1] += change * np.linalg.norm(h[1]) * np.diag(np.arange(n) - (n - 1) / 2)
        h = u @ h @ u.conj().T
        blocks.append((u @ b.h0 @ u.conj().T, (h + h.conj().transpose(0, 2, 1)) / 2, b.degeneracy))
    return LevelProblem(blocks, problem.energies)


@pytest.mark.parametrize("seed", range(3))
def test_sign_symmetry_is_found_in_any_basis(seed):
    """Er3+ with B20 and B44: B44 -> -B44 is a rotation by 45 degrees about z, in every basis."""
    problem = turned(er_problem(["B20", "B44"], 5.0, 1)[0], seed)
    signs, dropped = module._sign_symmetries(module._Model([problem]))
    assert [s.tolist() for s in signs] == [[1, -1]]
    size = max(np.linalg.norm(b.h) for b in problem.blocks)
    assert 0 < dropped.max() < 1e-11 * size                 # rounding, and it is in the margin
    cert = certify(problem, near=1.0)
    alone = certify(problem, near=1.0, symmetries=None)
    assert len(cert.regions) == 1 and len(alone.regions) == 2
    assert cert.chi2 == pytest.approx(alone.chi2, rel=1e-6)


@pytest.mark.parametrize("change", [1e-4, 1e-8, 1e-10])
def test_minima_that_are_only_close_are_not_merged(change):
    """A diagonal element in the B44 matrix breaks the symmetry; chi2 of both minima is close."""
    problem = turned(er_problem(["B20", "B44"], 5.0, 1)[0], 0, change)
    cert = certify(problem, near=1.0)
    assert cert.symmetries == [] and len(cert.regions) == 2
    assert cert.regions[0].chi2 == pytest.approx(cert.regions[1].chi2, rel=0.05)


def test_symmetry_with_blocks_of_one_level():
    """A parameter that vanishes in a 1 x 1 block leaves noise there, beside 1 in another block."""
    noise = np.array([[[0.5]], [[3e-16]]])
    h = np.array([np.diag([1.0, -1.0]), [[0, 1j], [-1j, 0]]])
    problem = LevelProblem([(np.zeros((1, 1)), noise), (np.zeros((2, 2)), h)], [-2.0, 0.5, 2.0])
    signs, _ = module._sign_symmetries(module._Model([problem]))
    assert [s.tolist() for s in signs] == [[1, -1]]


# ------------------------------------------------------------------ grouping of the regions

def test_groups_against_all_pairs():
    """Clouds from isolated simplices to one connected heap, against the full distance matrix."""
    rng = np.random.default_rng(0)
    counts = set()
    for spread in (1, 3, 10, 20, 40, 80, 200):
        for d in (1, 2, 3):
            s = rng.uniform(0, spread, (400, 1, d)) + rng.normal(size=(400, d + 1, d)) / 2
            s[:200] = np.round(s[:200])                     # common vertices
            centre, radius = module._spheres(s, rng.normal(size=(d, d)))
            distance = np.linalg.norm(centre[:, None] - centre, axis=2)
            touch = distance <= (radius[:, None] + radius) * (1 + 1e-9)
            count, label = module.connected_components(touch, directed=False)
            found = module._groups(s, centre, radius, 4e5)
            assert len(set(zip(label, found))) == count == found.max() + 1
            counts.add(count)
    assert 1 in counts and max(counts) > 100


def test_grouping_keeps_the_memory_limit():
    """Two filled squares of 2 x 7200 triangles, all near each other: 1e8 pairs, 1.6 GB listed."""
    x, y = np.meshgrid(np.arange(60.0), np.arange(60.0), indexing="ij")
    corner = np.stack([x, y], -1).reshape(-1, 1, 2)
    lower, upper = np.array([[0, 0], [1, 0], [1, 1]]), np.array([[0, 0], [0, 1], [1, 1]])
    square = np.concatenate([corner + lower, corner + upper])
    cells = np.concatenate([square, square + [62.0, 0.0]])
    big = np.array([[[-100.0, 0], [-100, 100], [-130, 50]]])   # makes the largest radius large
    cells = np.concatenate([cells, big])
    centre, radius = module._spheres(cells, np.eye(2))
    tracemalloc.start()
    try:
        label = module._groups(cells, centre, radius, 1e7)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert label.max() == 2 and peak < 3e7
    assert len(set(label[:7200])) == len(set(label[7200:14400])) == 1


def test_no_memory_for_the_regions_keeps_the_bound(monkeypatch):
    def fail(*args):
        raise MemoryError
    problem, _ = er_problem(["B20", "B44"], 5.0, 1)
    bound = certify(problem).lower_bound
    monkeypatch.setattr(module, "_groups", fail)
    cert = certify(problem, near=1.0)
    assert cert.finished and cert.regions is None and cert.lower_bound == bound > 0
    assert "not enough memory" in cert.summary()


def test_chi2_belongs_to_the_copy_that_is_reported():
    """A symmetry that holds only to rounding: chi2 is that of x after folding, not before."""
    u = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    h1 = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 0]])
    h0 = np.diag([0.0, 0, 1e4]) - 1e-9 * h1                 # levels -|x - 1e-9|, |x - 1e-9|
    problem = LevelProblem([(u @ h0 @ u.T, (u @ h1 @ u.T)[None])], [-4.001, 4.001], offset="fixed")
    cert = certify(problem, ([-4.0], [4.0]), x0=[[-4.0]], starts=0)
    assert len(cert.symmetries) == 1 and cert.x[0] > 0       # found at -4, reported at +4
    model = module._Model([problem])
    there = float(model.cost(model.sums(cert.x[None], False)[0])[0])
    assert cert.chi2 == pytest.approx(there, rel=1e-9)
    assert cert.lower_bound <= cert.chi2


def test_domain_belongs_to_the_copy_that_is_reported():
    """Folding raises chi2 a little here; the region searched must hold every fit up to that."""
    u = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    h1 = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 0]])
    h0 = np.diag([0.0, 0, 1e4]) - 1e-9 * h1
    problem = LevelProblem([(u @ h0 @ u.T, (u @ h1 @ u.T)[None])], [-4.001, 4.001, 1e4 + 1],
                           [1e6, 1e6, 1.0], offset="fixed")
    cert = certify(problem, x0=[[-4.0]], starts=0, abs_tol=0.0)
    model = module._Model([problem])
    chi2, other = model.cost(model.sums(np.array([cert.x, -cert.x]), False)[0])
    assert cert.covers_all and cert.symmetries and cert.x[0] > 0 and chi2 > other
    assert cert.chi2 == chi2
    region = module._all_parameter_box(model, [problem], np.sqrt(chi2))
    assert cert.lo[0] <= region[0][0] and cert.hi[0] >= region[1][0]
