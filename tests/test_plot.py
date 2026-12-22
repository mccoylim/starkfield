"""Plots: the right numbers at the right places, no overlapping text, nothing saved or shown."""
import itertools

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402

from starkfield import Hamiltonian, Ion, free_ion                      # noqa: E402
from starkfield.fit.levels import Level                                # noqa: E402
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
    assert np.array_equal(shown.filled(0), size)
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


def test_matrix_without_elements_and_with_small_ones():
    """H = 0 is drawn white; a real element of 1e-6 cm^-1 next to 1e4 cm^-1 is not a zero."""
    h = Hamiltonian(Ion("Yb3+"))
    empty = plot_matrix(h, {})
    assert empty.images[0].get_array().count() == 0 and len(empty.figure.axes) == 1
    empty.figure.canvas.draw()
    params = {"zeta": 2900.0, "E0": 1e4, "B43": 1e-5}
    size = np.abs(h.matrix(params))
    shown = plot_matrix(h, params).images[0].get_array()
    assert size[size > 0].min() < 1e-5 and np.array_equal(shown.filled(0), size)


@pytest.mark.parametrize("name", ["Cr3+", "Pr3+"])
def test_names_of_narrow_blocks(name):
    """19 and 13 levels, some of one or two states: all names are there, apart from each other."""
    h = Hamiltonian(Ion(name))
    ax = plot_matrix(h, {"F2": 6e4, "zeta": 700.0, "B20": 300.0})
    assert_no_overlap(ax)
    texts = [t.get_text() for t in ax.texts]
    assert texts == 2 * [v.label for v in h.ion.levels]
    # each thin line starts at the middle of its own block
    ends = np.append(np.flatnonzero(np.diff(h.ion.level_index, prepend=-1)), h.ion.dim)
    assert [t.xy[1] for t in ax.texts[:len(h.ion.levels)]] == pytest.approx(
        (ends[1:] + ends[:-1] - 1) / 2)


def test_flat_list_of_levels(erbium):
    """``Problem.levels`` without multiplets: each level goes to the nearest multiplet."""
    *_, scheme = erbium
    flat = [0.0, 17.0, {"energy": 6535.0, "sigma": 0.5}, None,
            {"energy": 6700.0, "multiplet": "4I13/2"}]
    ax = plot_levels(scheme, flat)
    assert_no_overlap(ax)
    texts = [t.get_text() for t in ax.texts]
    assert {"4I15/2", "4I13/2", "0.0", "17.0", "6535.0", "6700.0"} <= set(texts)
    assert "4I11/2" not in texts
    grouped = {"4I15/2": [0.0, 17.0], "4I13/2": [6535.0, 6700.0]}
    assert [t.get_text() for t in plot_levels(scheme, grouped).texts] == texts


@pytest.mark.parametrize("shared", ["sharex", "sharey"])
def test_level_diagram_leaves_shared_axes_alone(erbium, shared):
    _, (ax, other) = plt.subplots(1, 2, **{shared: True})
    other.plot([0, 1], [0, 1])
    before = other.get_xlim(), other.get_ylim(), list(other.get_xticks()), list(other.get_yticks())
    with pytest.raises(ValueError, match="share"):
        plot_levels(erbium[2], multiplets=["4I15/2"], ax=ax)
    assert before == (other.get_xlim(), other.get_ylim(), list(other.get_xticks()),
                      list(other.get_yticks()))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_zeeman_energies_must_be_finite(bad):
    class Path:
        fields = np.array([[0, 0, 0], [0, 0, 1.0]])
        energies = np.array([[0.0, 1.0], [0.0, bad]])

    with pytest.raises(ValueError, match="nan or inf"):
        plot_zeeman(Path())


@pytest.mark.parametrize("unit, per_wavenumber", [("meV", 0.1239841984), ("GHz", 29.9792458)])
def test_residuals_in_another_unit(unit, per_wavenumber):
    rows = [{"label": f"level {i}", "difference": i - 1.5} for i in range(4)]
    ax = plot_residuals(rows, unit=unit)
    assert ax.lines[1].get_xdata() == pytest.approx((np.arange(4) - 1.5) * per_wavenumber)
    assert unit in ax.get_xlabel()


LONG = "a long name with its unit, the sample, the temperature and the source (cm$^{-1}$)"


def test_long_texts_stay_inside_the_figure():
    rows = [{"label": f"4I15/2 level {i} of the ground multiplet, sample B, 4 K",
             "difference": i - 2.0} for i in range(5)]
    assert_no_overlap(plot_residuals(rows))
    names = [f"a long parameter name number {i} (cm^-1)" for i in range(4)]
    ax = plot_correlations(np.eye(4), names)
    assert_no_overlap(ax)
    assert ax.get_window_extent().width > 1.5 * ax.figure.dpi        # the matrix is still there
    x = np.linspace(0, 10, 101)
    assert_no_overlap(plot_spectrum(x, {LONG: x}, xlabel=LONG, ylabel=LONG))
    assert_no_overlap(plot_map([1, 2], [1, 2], np.eye(2), xlabel=LONG, ylabel=LONG, zlabel=LONG))


@pytest.mark.parametrize("given", [False, True])
def test_legend_leaves_the_curves_free(given):
    """Five curves and data with a peak under the legend."""
    x = np.linspace(0, 10, 201)
    curves = {f"{t} K": np.exp(-(x - 8.5) ** 2) * (1 + 0.02 * t) for t in (2, 5, 10, 20, 50)}
    data = (x[::10], np.exp(-(x[::10] - 8.5) ** 2))
    ax = plot_spectrum(x, curves, data=data,
                       ax=plt.figure(figsize=(3.6, 2.8)).add_subplot() if given else None)
    ax.figure.canvas.draw()
    box = ax.get_legend().get_window_extent()
    for curve in curves.values():
        points = ax.transData.transform(np.column_stack([x, curve]))
        assert not np.any((points[:, 0] > box.x0) & (points[:, 1] > box.y0))


def test_map_with_one_row_or_column():
    """A single centre gets a pixel 1 wide."""
    for x, y in (([2], [5]), ([2], [5, 6, 8]), ([1, 2, 4], [5])):
        z = np.arange(len(x) * len(y)).reshape(len(y), len(x))
        mesh = plot_map(x, y, z).collections[0]
        corners = mesh.get_coordinates()
        assert np.ptp(corners[..., 0]) >= 1 and np.ptp(corners[..., 1]) >= 1
        assert (corners[0, 0, 0], corners[0, 0, 1]) == (x[0] - 0.5, y[0] - 0.5)
        assert np.array_equal(mesh.get_array().reshape(z.shape), z)
    corners = plot_map([1, 2, 4], [0, 1], np.zeros((2, 3))).collections[0].get_coordinates()
    assert corners[0, :, 0].tolist() == [0.5, 1.5, 3.0, 5.0]


def test_levels_as_array_or_level_objects(erbium):
    *_, scheme = erbium
    texts = [t.get_text() for t in plot_levels(scheme, [0.0, 17.0, 6535.0]).texts]
    assert [t.get_text() for t in plot_levels(scheme, np.array([0.0, 17.0, 6535.0])).texts] == texts
    objects = [Level(0.0), Level(17.0, multiplet="4I15/2"), Level(None), Level(6535.0)]
    assert [t.get_text() for t in plot_levels(scheme, objects).texts] == texts
    grouped = {"4I15/2": np.array([0.0, 17.0]), "4I13/2": [Level(6535.0)]}
    assert [t.get_text() for t in plot_levels(scheme, grouped).texts] == texts
    # the label of a level counts, not only its energy
    labelled = plot_levels(scheme, [Level(6700.0, multiplet="4I15/2")])
    assert "4I13/2" not in [t.get_text() for t in labelled.texts]
