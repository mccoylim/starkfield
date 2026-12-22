"""Plots: the right numbers at the right places, no overlapping text, nothing saved or shown."""
import itertools

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402

from starkfield import Hamiltonian, Ion, free_ion                      # noqa: E402
from starkfield.freeion import crystal_field                           # noqa: E402
from starkfield.hyperfine import SpinSystem                            # noqa: E402
from starkfield.magnetism import zeeman_levels                         # noqa: E402
from starkfield.plot import (_spread, plot_correlations, plot_levels, plot_map,  # noqa: E402
                             plot_matrix, plot_residuals, plot_spectrum, plot_zeeman,
                             wavelength_color)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def erbium():
    params = {**free_ion("Er3+", "LiYF4"), **crystal_field("Er3+", "LiYF4")}
    h = Hamiltonian(Ion("Er3+", basis="term"), "D2d")
    return h, params, h.solve(params)


def assert_no_overlap(ax):
    """No two texts of the figure overlap, all lie inside it, and all are 9 pt."""
    figure = ax.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    texts = [t for t in figure.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip()]
    ticks = [t for a in figure.axes for axis in (a.xaxis, a.yaxis)
             for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks())
             for t in (tick.label1, tick.label2)]
    shown = [t for a in figure.axes for axis, low, high in ((a.xaxis, *sorted(a.get_xlim())),
                                                         (a.yaxis, *sorted(a.get_ylim())))
             for at, tick in zip(axis.get_majorticklocs(), axis.get_major_ticks())
             if low <= at <= high for t in (tick.label1,)]
    texts = [t for t in texts if t not in ticks or t in shown]
    boxes = [(t.get_text(), matplotlib.text.Text.get_window_extent(t, renderer)) for t in texts]
    assert len(boxes) > 2 and {t.get_fontsize() for t in texts} == {9}
    for (a, box_a), (b, box_b) in itertools.combinations(boxes, 2):
        width = min(box_a.x1, box_b.x1) - max(box_a.x0, box_b.x0)
        height = min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0)
        assert width <= 0.5 or height <= 1.0, (a, b)
    for text, box in boxes:
        assert box.x0 >= -1 and box.y0 >= -1, text
        assert box.x1 <= figure.bbox.x1 + 1 and box.y1 <= figure.bbox.y1 + 1, text


def test_spread():
    """Least-squares positions with a minimum distance, against scipy's constrained minimiser."""
    from scipy.optimize import minimize
    y = np.array([0.0, 0.1, 5.0, 0.2, 5.3, 9.0])
    out = _spread(y, 1.0)
    order = np.argsort(y)
    assert np.all(np.diff(out[order]) >= 1 - 1e-12)
    best = minimize(lambda z: ((z - y[order]) ** 2).sum(), np.arange(6) * 2.0, constraints={
        "type": "ineq", "fun": lambda z: np.diff(z) - 1})
    assert out[order] == pytest.approx(best.x, abs=1e-4)


def test_level_diagram(erbium):
    *_, scheme = erbium
    observed = {m: list(scheme.multiplet(m).energies - scheme.energies[0] + 1.5)
                for m in ("4I13/2", "4I15/2")}
    observed["4I13/2"][3] = None
    observed["4I15/2"][0] = {"energy": 0.0, "sigma": 1.0}
    ax = plot_levels(scheme, observed)
    assert_no_overlap(ax)
    texts = [t.get_text() for t in ax.texts]
    for e, irrep in zip(scheme.relative[:15], scheme.irreps):
        assert f"{e:.1f}  {irrep}" in texts
    assert {"4I13/2", "4I15/2", "observed", "calculated"} <= set(texts)
    heights = [c.get_segments() for c in ax.collections]
    # one energy scale: line distances are proportional to energies within and across the bands
    drawn = np.array([seg[0][1] for seg in heights[0]]), np.array([seg[0][1] for seg in heights[2]])
    for y, label in zip(drawn, ("4I15/2", "4I13/2")):
        ratio = np.diff(y).sum() / np.diff(scheme.multiplet(label).energies).sum()
        assert ratio == pytest.approx(np.ptp(drawn[0]) / scheme.multiplet("4I15/2").splitting)
    assert_no_overlap(plot_levels(scheme, unit="meV"))


def test_level_diagram_in_given_axes(erbium):
    figure, (ax, other) = plt.subplots(1, 2, figsize=(8, 7), layout="constrained")
    assert plot_levels(erbium[2], multiplets=["4I15/2"], ax=ax) is ax
    assert not other.lines and len(plt.get_fignums()) == 1


def test_zeeman_diagram(erbium):
    h, params, _ = erbium
    fields = np.outer(np.linspace(0, 4, 9), [0, 0, 1])
    path = zeeman_levels(h, params, fields, n_states=8)
    ax = plot_zeeman(path, unit="GHz")
    assert_no_overlap(ax)
    assert ax.lines[1].get_xdata() == pytest.approx(fields[:, 2])
    assert ax.lines[1].get_ydata() == pytest.approx(
        (path.energies[:, 1] - path.energies[0, 0]) * 29.9792458, abs=1e-8)      # rounding of 0
    relative = plot_zeeman(path, relative=True)
    assert min(line.get_ydata().min() for line in relative.lines) == 0
    turning = zeeman_levels(h, params, [[1, 0, 0], [0, 0, 1]], n_states=2)
    with pytest.raises(ValueError, match="direction"):
        plot_zeeman(turning)
    assert plot_zeeman(turning, x=[0, 90], xlabel="Angle (deg)").get_xlabel() == "Angle (deg)"


def test_breit_rabi_diagram():
    """I = 1/2, isotropic A: the stretched states are linear in B, E = A/4 +- (g mu_B B)/2."""
    system = SpinSystem.from_tensors(g=2 * np.eye(3), A=3.0 * np.eye(3), I=0.5)
    b = np.linspace(0, 1, 11)
    ax = plot_zeeman(system, np.outer(b, [1, 0, 0]))
    assert_no_overlap(ax)
    assert ax.lines[3].get_ydata() == pytest.approx(0.75 + 13.99624493 * b)
    with pytest.raises(ValueError, match="fields"):
        plot_zeeman(system)


def test_residuals_and_correlations():
    class Result:
        free = ["B20", "B40", "B44"]
        correlations = np.array([[1, 0.95, np.nan], [0.95, 1, -0.3], [np.nan, -0.3, np.nan]])

        def table(self):
            rows = [{"label": f"4I15/2 {17.3 * i:.4g}", "difference": (-1) ** i * i,
                     "irrep": "E1/2"}
                    for i in range(20)]
            return rows + [{"label": "g_x", "difference": 9e9, "irrep": None}]

    ax = plot_residuals(Result())
    assert_no_overlap(ax)
    assert ax.lines[1].get_xdata() == pytest.approx([(-1) ** i * i for i in range(20)])
    ax = plot_correlations(Result())
    assert_no_overlap(ax)
    assert [t.get_text() for t in ax.texts][:3] == ["1.00", "0.95", "-"]
    with pytest.raises(ValueError, match="one name per row"):
        plot_correlations(np.eye(3), names=["a"])


def test_spectrum_and_map():
    x = np.linspace(0, 10, 101)
    y = np.exp(-(x - 4) ** 2)
    data = np.array([x[::10], y[::10], 0.1 + 0 * x[::10]])
    ax = plot_spectrum(x, {"5 K": y, "50 K": y / 2}, data=data, sticks=([4, 20], [1, 5]))
    assert_no_overlap(ax)
    curves = [line for line in ax.lines if len(line.get_xdata()) == 101]
    assert [line.get_linestyle() for line in curves] == ["-", "--"]
    assert curves[1].get_ydata() == pytest.approx(y / 2)
    assert plot_spectrum(x, y).get_legend() is None
    q = np.linspace(1, 3, 5)
    z = np.outer(y, q)
    z[3, 2] = np.nan
    ax = plot_map(q, x, z)
    assert_no_overlap(ax)
    shown = ax.collections[0].get_array()
    assert np.ma.filled(shown, np.nan).reshape(z.shape) == pytest.approx(z, nan_ok=True)
    with pytest.raises(ValueError, match="shape"):
        plot_map(x, q, z)


def test_matrix():
    h = Hamiltonian(Ion("Yb3+"))
    params = {"zeta": 2900.0, "B20": 300.0, "B43": 200.0}
    ax = plot_matrix(h, params)
    assert_no_overlap(ax)
    shown = ax.images[0].get_array()
    size = np.abs(h.matrix(params))
    assert np.ma.allequal(shown.filled(0), np.where(size > 1e-6, size, 0))
    assert [t.get_text() for t in ax.get_yticklabels()] == [v.label for v in h.ion.levels]
    border = 2 * h.ion.levels[0].J + 0.5                     # last state of the first level + 1/2
    assert border in [line[0][1] for line in ax.collections[0].get_segments()]


def test_colour_of_a_wavelength():
    r, g, b = wavelength_color([450.0, 532.0, 640.0]).T
    assert b[0] > max(r[0], g[0]) and g[1] > max(r[1], b[1]) and r[2] > max(g[2], b[2])
    assert wavelength_color(1540.0).tolist() == [0.5, 0.5, 0.5]
    x = np.linspace(400, 700, 50)
    lines = np.array([450.0, 532.0, 900.0])
    ax = plot_spectrum(x, 0 * x + 1, sticks=(lines, [1, 2, 3], wavelength_color(lines)))
    assert ax.collections[-1].get_colors()[:, :3] == pytest.approx(wavelength_color(lines[:2]))
