# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""A point 0 +- 0 is either measured with nothing counted or not measured, and the numbers do
not say which: it is asked, unless no scattering or no detector reaches it. Means are checked
against sums made with numpy from the raw arrays."""
import json

import numpy as np
import pytest

from starkfield.io import load_problem, parse_problem, save_problem
from starkfield.readers import Table, read
from starkfield.recipe import Recipe, steps

H5 = pytest.importorskip("h5py")
EI, K = 25.0, 2.0721
EDGES, ANGLES = np.linspace(-5.0, 20.0, 101), np.linspace(5.0, 130.0, 120)
E = 0.5 * (EDGES[1:] + EDGES[:-1])
WEIGHT = 0.7                                                       # of one count
CUT = {"Q_min": 0.2, "Q_max": 8.0, "E_step": 1.0, "T": 5.0}


def momentum(energy=E, angles=ANGLES):
    ki, kf = np.sqrt(EI / K), np.sqrt((EI - energy) / K)
    return np.sqrt(ki**2 + kf**2 - 2 * ki * kf * np.cos(np.radians(angles))[:, None])


def poisson(level, seed=1):
    """(expected counts, counts): detectors that differ by a factor 10, a sharp elastic line."""
    rng = np.random.default_rng(seed)
    strength = 10 ** rng.uniform(-0.5, 0.5, len(ANGLES))
    true = level * (strength / strength.mean())[:, None] * (
        1 + 100 * np.exp(-0.5 * (E / 0.3) ** 2) + 2 * np.exp(-0.5 * ((E - 8) / 0.7) ** 2))
    return true, rng.poisson(true).astype(float)


def nxspe(path, counts, scaled=1):
    with H5.File(path, "w") as file:
        entry = file.create_group("ws")
        entry["definition"] = [b"NXSPE"]
        entry["NXSPE_info/fixed_energy"] = [EI]
        entry["NXSPE_info/ki_over_kf_scaling"] = [scaled]
        entry["instrument/fermi/energy"] = [EI]
        entry["data/polar"], entry["data/energy"] = ANGLES, EDGES
        entry["data/data"] = WEIGHT * counts
        entry["data/error"] = np.where(np.isfinite(counts), WEIGHT * np.sqrt(counts), 0.0)
    return path


def spe(folder, counts):
    def block(values):
        return "".join("".join(f"{v:10.3E}" for v in values[i:i + 8]) + "\n"
                       for i in range(0, len(values), 8))
    text = f"{len(ANGLES):8d}{len(E):8d}\n### Phi Grid\n" + block(np.arange(len(ANGLES) + 1.0))
    text += "### Energy Grid\n" + block(EDGES)
    for row in counts:
        text += "### S(Phi,w)\n" + block(WEIGHT * row) + "### Errors\n" + block(
            WEIGHT * np.sqrt(row))
    (folder / "a.spe").write_text(text)
    (folder / "a.phx").write_text(f"{len(ANGLES)}\n" + "".join(
        f"4 0 {a:.6f} 0 1 1 {i}\n" for i, a in enumerate(ANGLES)))
    return folder / "a.spe"


def expected(data, counts, measured):
    """numpy: the mean over the measured pixels of each bin of the cut, at the energies of data."""
    q = momentum()
    inside = (q >= CUT["Q_min"]) & (q <= CUT["Q_max"])
    pixel = np.broadcast_to(E, q.shape)
    at = np.floor((pixel[inside] - pixel[inside].min()) / CUT["E_step"] + 1e-6).astype(int)
    number = np.bincount(at)
    centre = np.bincount(at, pixel[inside]) / number
    of = measured[inside]
    mean = np.bincount(at[of], WEIGHT * counts[inside][of], len(number)) / np.maximum(
        np.bincount(at[of], minlength=len(number)), 1)
    return np.array([mean[np.argmin(abs(centre - x))] for x in data.x])


def cut(path, **more):
    return Recipe.load("nxspe_cut").filled(**CUT, **more).apply(path)


def table(y, s, **columns):
    columns = {"x": np.arange(float(len(y))), "y": np.asarray(y, float),
               "s": np.asarray(s, float), **columns}
    return Table(columns, {n: "" for n in columns}, {"_errors": {"y": "s"}})


def measured_of(counts, masked, answer):
    """numpy: which pixels the answer leaves in."""
    zero = counts == 0
    dead = np.all(zero | ~np.isfinite(counts), axis=1)[:, None]
    gone = {"counted": False, "missing": zero, "detectors": zero & dead}[answer]
    return np.isfinite(counts) & ~(gone & np.ones(counts.shape, bool))


# ---------------------------------------------------------------- the question and the answers

@pytest.mark.parametrize("write", ["nxspe", "spe"])
@pytest.mark.parametrize("level", [0.03, 3, 50])
def test_every_file_with_zeros_is_asked_and_each_answer_is_a_sum(tmp_path, write, level):
    """A mask of half of the detectors above 7.5 meV, three spectra without a detector."""
    _, counts = poisson(level)
    counts[::2, E > 7.5] = 0
    counts[:3] = 0
    more = {}
    if write == "spe":
        path, more = spe(tmp_path, counts), {"detectors": "file:a.phx", "Ei": EI,
                                             "ki_over_kf": "yes"}
    else:
        path = nxspe(tmp_path / "a.nxspe", counts)
    dead = np.all(counts == 0, axis=1).sum()
    part = (counts == 0).any(1).sum()
    with pytest.raises(ValueError) as refused:
        cut(path, **more)
    said = str(refused.value)
    assert f"{(counts == 0).sum()} of {counts.size} points of 'I' are 0 +- 0" in said
    assert f"in {part} of {len(ANGLES)} detectors, {dead} of which are 0 +- 0" in said
    assert "MaskBins" in said and "as a rule" not in said
    for words in ("zeros=counted", "zeros=missing", "zeros=detectors", "--set zeros=", "options"):
        assert words in said
    assert "hardly" not in said and len(said) < 1100
    for answer in ("counted", "missing", "detectors"):
        data = cut(path, zeros=answer, **more)
        truth = expected(data, counts, measured_of(counts, None, answer))
        assert data.y == pytest.approx(truth, rel=2e-3 if write == "spe" else 1e-6)
        assert "as stated" in " ".join(data.notes) or answer == "detectors"


def test_a_file_without_zeros_is_not_asked(tmp_path):
    counts = poisson(3)[1] + 1
    data = cut(nxspe(tmp_path / "a.nxspe", counts))
    assert data.y == pytest.approx(expected(data, counts, np.ones(counts.shape, bool)))
    assert "already multiplied by k_i/k_f" in " ".join(data.notes)
    assert data.Ei is None                  # the model then has no factor kf/ki


def test_the_factor_stays_when_the_file_is_not_scaled(tmp_path):
    data = cut(nxspe(tmp_path / "a.nxspe", poisson(3)[1] + 1, scaled=0))
    assert data.Ei == EI and not any("factor k_f/k_i" in n for n in data.notes)


def test_detectors_are_judged_over_the_whole_file(tmp_path):
    """A detector with counts at the elastic line only is alive after a crop away from it."""
    counts = poisson(3)[1] + 1
    counts[5, np.abs(E) > 1] = 0
    path = nxspe(tmp_path / "a.nxspe", counts)
    got = steps()["crop"](read(path), "E", low=5.0)
    got.meta["_errors"] = {"I": "dI"}
    out = steps()["rebin"](got, x="E", width=100.0, zeros="detectors")
    assert out["I"][0] == pytest.approx(WEIGHT * counts[:, E >= 5].mean())


def map_of(tmp_path, kind, counts, q, energy):
    if kind == "nxs":
        with H5.File(tmp_path / "m.nxs", "w") as file:
            group = file.create_group("mantid_workspace_1/workspace")
            group["values"], group["errors"] = counts, np.sqrt(counts)
            group["axis1"] = np.append(energy - 0.25, energy[-1] + 0.25)
            group["axis1"].attrs["units"] = "DeltaE"
            group["axis2"] = q
            group["axis2"].attrs["units"] = "MomentumTransfer"
        return tmp_path / "m.nxs"
    (tmp_path / "m.csv").write_text("Q (1/angstrom),E (meV),I,dI\n" + "".join(
        f"{a:.3f},{b:.3f},{n:g},{np.sqrt(n):.6f}\n"
        for a, row in zip(q, counts) for b, n in zip(energy, row)))
    return tmp_path / "m.csv"


@pytest.mark.parametrize("kind", ["nxs", "text"])
def test_a_q_e_map_with_cells_that_were_not_measured(tmp_path, kind):
    energy, q = np.arange(-4.75, 22, 0.5), np.arange(0.15, 7, 0.1)
    low, high = momentum(energy, np.array([5.0, 135.0]))          # what the detectors cover
    seen = (q[:, None] > low) & (q[:, None] < high)
    counts = np.where(seen, np.random.default_rng(0).poisson(50, seen.shape), 0).astype(float)
    path = map_of(tmp_path, kind, counts, q, energy)
    recipe = Recipe.load("neutron_cut").filled(Q_min=1.0, Q_max=5.0, E_step=0.5, T=5.0, Ei=EI)
    with pytest.raises(ValueError, match="zeros=counted"):
        recipe.apply(path)
    data = recipe.filled(zeros="missing").apply(path)
    inside = (q >= 1) & (q <= 5)
    truth = [counts[inside & seen[:, j], j].mean() for j in
             (np.argmin(abs(energy - x)) for x in data.x)]
    assert data.y == pytest.approx(truth)


def test_a_reader_that_knows_no_detectors_refuses_the_answer_detectors(tmp_path):
    energy, q = np.arange(-4.75, 22, 0.5), np.arange(0.15, 7, 0.1)
    counts = np.random.default_rng(0).poisson(0.3, (len(q), len(energy))).astype(float)
    recipe = Recipe.load("neutron_cut").filled(Q_min=1.0, Q_max=5.0, E_step=0.5, T=5.0, Ei=EI)
    path = map_of(tmp_path, "text", counts, q, energy)
    with pytest.raises(ValueError) as refused:
        recipe.apply(path)
    assert "zeros=detectors" not in str(refused.value)
    with pytest.raises(ValueError, match="does not say which rows belong to one detector"):
        recipe.filled(zeros="detectors").apply(path)


def test_cells_beyond_the_kinematic_range_are_no_question(tmp_path):
    energy, q = np.arange(-4.75, 22, 0.5), np.arange(0.15, 7, 0.1)
    low, high = momentum(energy, np.array([0.0, 180.0]))          # what scattering can reach
    seen = (q[:, None] >= low) & (q[:, None] <= high)
    counts = np.where(seen, 50.0, 0.0)
    path = map_of(tmp_path, "text", counts, q, energy)
    data = Recipe.load("neutron_cut").filled(Q_min=0.1, Q_max=7.0, E_step=0.5, T=5.0,
                                             Ei=EI).apply(path)
    assert data.y == pytest.approx(50.0) and "no scattering" in " ".join(data.notes)


def test_a_mantid_file_keeps_empty_spectra_and_asks(tmp_path):
    """0.02 counts per bin: working spectra are often empty; bins no detector covers are nan."""
    counts = np.random.default_rng(2).poisson(0.02, (60, 50)).astype(float)
    area = np.ones(counts.shape)
    counts[-1], area[-1] = 0, 0
    with H5.File(tmp_path / "w.nxs", "w") as file:
        group = file.create_group("mantid_workspace_1/workspace")
        group["values"], group["errors"] = counts, np.sqrt(counts)
        group["frac_area"] = area
        group["frac_area"].attrs["finalized"] = "1"
        group["axis1"] = np.arange(51.0)
        group["axis1"].attrs["units"] = "DeltaE"
        group["axis2"] = np.arange(60.0)
        group["axis2"].attrs["units"] = "spectraNumber"
    got = read(tmp_path / "w.nxs", "mantid-nxs")
    assert np.isnan(got["I"]).sum() == 50 and np.isfinite(got["I"][:-50]).all()
    got.meta["_errors"] = {"I": "dI"}
    got = steps()["drop_missing"](got, ["I"])
    x = got["E"] if "E" in got.columns else got["x"]
    name = "E" if "E" in got.columns else "x"
    assert len(x) == 59 * 50
    with pytest.raises(ValueError, match="masked detectors and masked bins as 0 0"):
        steps()["rebin"](got, x=name, width=100.0)
    for answer in ("counted", "detectors"):
        out = steps()["rebin"](got, x=name, width=100.0, zeros=answer)
        rows = counts[:-1]
        rows = rows if answer == "counted" else rows[rows.any(1)]
        assert out["I"][0] == pytest.approx(rows.mean())


# ---------------------------------------------------------------- the other steps

def background(tmp_path, rows, sigma=True, name="dy"):
    (tmp_path / "bg.csv").write_text(f"x,y,{name}\n" + "".join(f"{a},{b},{c}\n"
                                                              for a, b, c in rows))
    columns = {"x": "x", "y": "y"} | ({"sigma": name} if sigma else {})
    return dict(file=str(tmp_path / "bg.csv"), x="x", y="y", columns=columns)


@pytest.mark.parametrize("sigma, name", [(True, "dy"), (False, "dy"), (False, "Error"),
                                         (False, "y_err"), (False, "StdDev"), (False, "Errorbar"),
                                         (False, "Standard deviation")])
def test_subtract_asks_for_missing_points_of_the_background(tmp_path, sigma, name):
    options = background(tmp_path, [(x, 0, 0) if x in (2, 3) else (x, 100, 10)
                                    for x in range(6)], sigma, name)
    for errors in (np.full(6, 10.0), None):
        data = table(np.full(6, 110.0), np.full(6, 10.0))
        if errors is None:
            data.meta["_errors"] = {}
        with pytest.raises(ValueError, match="(?s)background bg.csv.*background_zeros=counted: "
                                             "measured, nothing counted; if wrong, the result "
                                             "comes out too high"):
            steps()["subtract"](data, **options)
        out = steps()["subtract"](data, **options, background_zeros="missing")
        assert list(out["y"]) == [10.0] * 6 and "left out" in " ".join(out.meta["_tell"])
        out = steps()["subtract"](data, **options, background_zeros="counted")
        assert list(out["y"]) == [10, 10, 110, 110, 10, 10]


def test_subtract_asks_for_both_at_once_and_takes_no_answer_over(tmp_path):
    options = background(tmp_path, [(x, 0, 0) if x == 2 else (x, 100, 10) for x in range(6)])
    y = np.array([110, 110, 0, 110, 0, 110.0])
    data = table(y, np.where(y, 10.0, 0))
    with pytest.raises(ValueError, match="(?s)^subtract: 2 of 6 points.*subtract, background "
                                         "bg.csv: 1 of 6 points.*background_zeros="):
        steps()["subtract"](data, **options)
    with pytest.raises(ValueError, match="^subtract, background bg.csv"):
        steps()["subtract"](data, **options, zeros="counted")
    out = steps()["subtract"](data, **options, zeros="missing", background_zeros="missing")
    assert list(out["x"]) == [0, 1, 3, 5] and list(out["y"]) == [10.0] * 4


def test_the_answer_is_for_the_columns_that_were_asked():
    a, b = [0.0, 5, 5, 5], [5.0, 5, 0, 5]
    data = table(a, [0.0, 1, 1, 1], b=np.array(b), sb=np.array([1.0, 1, 0, 1]))
    data.meta["_errors"] = {"y": "s", "b": "sb"}
    with pytest.raises(ValueError, match="2 of 4 points of 'y' and 'b'"):
        steps()["rebin"](data, x="x", width=10.0)
    out = steps()["rebin"](data, x="x", width=10.0, zeros="missing")
    assert list(out["y"]) == [5.0] and list(out["b"]) == [5.0]
    first = steps()["baseline"](data, x="x", y="y", degree=0, ranges=[[0, 3]], zeros="counted")
    with pytest.raises(ValueError, match="points of 'b'"):
        steps()["baseline"](first, x="x", y="b", degree=0, ranges=[[0, 3]])


def test_baseline_asks_and_leaves_missing_points_out():
    x = np.arange(20.0)
    data = table(np.where(x == 3, 0.0, 10.0), np.where(x == 3, 0.0, 1.0))
    options = dict(x="x", y="y", degree=1, ranges=[[0, 6], [14, 19]])
    with pytest.raises(ValueError, match="zeros=missing"):
        steps()["baseline"](data, **options)
    out = steps()["baseline"](data, **options, zeros="missing")
    assert len(out["y"]) == 19 and out["y"] == pytest.approx(0, abs=1e-9)
    out = steps()["baseline"](data, **options, zeros="counted")
    assert out["y"][3] < -5 and "without weights" in " ".join(out.meta["_tell"])


@pytest.mark.parametrize("name, options", [("rebin", {"width": 10.0}),
                                           ("average_repeats", {"tolerance": 10.0})])
def test_the_answers_and_a_negative_error(name, options):
    data = table([0.0, 1.0, 9.0], [0.0, 1.0, -1.0])
    with pytest.raises(ValueError, match="zeros=counted"):
        steps()[name](data, x="x", **options)
    out = steps()[name](data, x="x", zeros="counted", **options)
    assert list(out["y"]) == [0.5] and list(out["s"]) == [0.5]
    assert "1 points with an error below 0" in " ".join(out.meta["_tell"])
    assert list(steps()[name](data, x="x", zeros="missing", **options)["y"]) == [1.0]
    with pytest.raises(ValueError, match="one of counted, missing, detectors"):
        steps()[name](data, x="x", zeros="no", **options)


def test_the_answer_holds_and_empty_bins_are_told():
    data = table([-2.0, 4.0, 0.0], [0.0, 2.0, 0.0], x=np.array([0.0, 1.0, 5.0]))
    out = steps()["rebin"](data, x="x", width=2.0, zeros="counted")
    assert list(out["y"]) == [1.0, 0.0] and list(out["s"]) == [1.0, 0.0]
    said = " ".join(out.meta["_tell"])
    assert "1 points have an error of 0" in said and "1 of 2 means" in said
    assert len(steps()["rebin"](out, x="x", width=10.0)) == 1        # not asked again


def chi(tmp_path, steps_, **options):
    (tmp_path / "a.csv").write_text("T (K),m (emu/mol),dm (emu/mol)\n2,0,0\n2,2,1\n3,1,1\n")
    return Recipe(kind="susceptibility", columns={"T": "T", "chi": "m", "sigma": "dm"},
                  units={"m": "emu/mol"}, steps=steps_, options=options)


def test_zeros_is_an_option_of_the_recipe(tmp_path):
    average = {"step": "average_repeats", "x": "@T", "tolerance": 0.1}
    recipe = chi(tmp_path, [average])
    with pytest.raises(ValueError, match="zeros=counted"):
        recipe.apply(tmp_path / "a.csv")
    assert list(recipe.filled(zeros="counted").apply(tmp_path / "a.csv").y) == [1.0, 1.0]
    with pytest.raises(ValueError, match="this recipe has none"):
        chi(tmp_path, [], zeros="counted").apply(tmp_path / "a.csv")


def test_the_answer_reaches_a_step_without_a_placeholder(tmp_path):
    """A placeholder in the second step only; the first asks too."""
    first = {"step": "baseline", "x": "@T", "y": "@chi", "degree": 0, "ranges": [[2, 3]]}
    second = {"step": "average_repeats", "x": "@T", "tolerance": 0.1, "zeros": "ask?:zeros"}
    recipe = chi(tmp_path, [first, second])
    with pytest.raises(ValueError, match="^baseline"):
        recipe.apply(tmp_path / "a.csv")
    assert len(recipe.filled(zeros="missing").apply(tmp_path / "a.csv").y) == 2


def test_a_project_takes_the_answer(tmp_path):
    """On the line of a text project, and under "options" of a saved one (as from 1.6.0)."""
    (tmp_path / "map.csv").write_text("Q (1/angstrom),E (meV),I,dI\n" + "".join(
        f"{q},{e},{0 if e == 20 and q == 2 else 1},{0 if e == 20 and q == 2 else 1}\n"
        for q in (2, 3) for e in range(10, 60)))
    text = ("ion Yb3+\ngroup D2d\nunit meV\n[parameters]\nzeta 360\nB20 50 free\n[data]\n"
            "cut map.csv neutron_cut Q_min=1.5 Q_max=3.5 E_step=1 T=5 Ei=80")
    with pytest.raises(ValueError, match="(?s)data line of a text project.*recipe inside"):
        parse_problem(text, tmp_path).data_fit()
    parse_problem(text + " zeros=counted", tmp_path).data_fit()
    save_problem(parse_problem(text + " zeros=counted", tmp_path), tmp_path / "p.json")
    saved = json.loads((tmp_path / "p.json").read_text())
    assert saved["data"][0]["recipe"]["options"].pop("zeros", None) in (None, "counted")
    saved["data"][0]["recipe"]["steps"][-1].pop("zeros", None)
    saved["data"][0]["recipe"]["options"]["zeros"] = "counted"
    (tmp_path / "p.json").write_text(json.dumps(saved))
    load_problem(tmp_path / "p.json").data_fit()


def test_counts_without_counts_left_out_of_a_fit_are_told(tmp_path):
    (tmp_path / "a.csv").write_text("E (meV),Intensity,Error\n-1,3,1\n1,0,0\n3,4,2\n5,4,2\n",
                                    encoding="utf-8")
    recipe = Recipe.from_dict({"recipe": 1, "kind": "neutron-spectrum",
                               "columns": {"energy": "E", "intensity": "Intensity",
                                           "sigma": "Error"},
                               "options": {"T": 5.0, "elastic_window": 0.1}})
    data = recipe.apply(tmp_path / "a.csv")
    assert len(data) == 3 and "the intensity of 1 of them is 0" in " ".join(data.notes)


def test_bins_no_detector_covers_are_no_zeros(tmp_path):
    with H5.File(tmp_path / "w.nxs", "w") as file:
        group = file.create_group("mantid_workspace_1/workspace")
        group["values"], group["errors"] = [[0.0, 0.0, 2.0]], [[0.0, 0.0, 1.0]]
        group["frac_area"] = [[0.0, 1.0, 1.0]]
        group["frac_area"].attrs["finalized"] = "1"
        group["axis1"] = [0.0, 1.0, 2.0, 3.0]
        group["axis1"].attrs["units"] = "DeltaE"
    got = read(tmp_path / "w.nxs", "mantid-nxs")
    assert np.isnan(got["I"][0]) and list(got["I"][1:]) == [0.0, 2.0]


def test_a_negative_tolerance_is_refused():
    t = table(x=np.arange(3.0), y=np.ones(3), s=np.ones(3))
    with pytest.raises(ValueError, match="tolerance must not be negative"):
        steps()["average_repeats"](t, x="x", tolerance=-1.0)


@pytest.mark.parametrize("first", ["shift", "diamagnetic"])
def test_a_step_that_adds_asks_before_the_zeros_are_hidden(first):
    options = {"shift": {"offset": -5.0}, "diamagnetic": {"chi0": 5.0, "chi0_unit": "emu/mol"}}
    data = table([50.0, 0.0, 50.0, 0.0], [7.0, 0.0, 7.0, 0.0])
    data.units.update(y="emu/mol", s="emu/mol")
    with pytest.raises(ValueError, match=f"^{first}: 2 of 4 points"):
        steps()[first](data, column="y", **options[first])
    for answer, mean in (("missing", 45.0), ("counted", 20.0)):
        out = steps()[first](data, column="y", **options[first], zeros=answer)
        assert list(steps()["rebin"](out, x="x", width=10.0)["y"]) == [pytest.approx(mean)]
    assert len(steps()["shift"](data, column="x", offset=1.0)) == 4      # an axis: no question
    data = table([0.0, 1.0], [0.0, 1.0], H=np.array([0.0, 1.0]))          # M = 0 at H = 0
    data.units.update(y="mu_B", s="mu_B", H="T")
    assert steps()["diamagnetic"](data, column="y", chi0=-1e-4, chi0_unit="emu/mol",
                                  field="H")["y"][0] == 0


def test_only_a_column_called_q_is_the_length_of_q(tmp_path):
    """Qx is smaller than |Q|: its true zeros are inside the range that scattering reaches."""
    rng = np.random.default_rng(3)
    q, energy = rng.uniform(1.6, 5.0, 4000), rng.uniform(1.0, 15.0, 4000)
    n = rng.poisson(0.3, 4000)
    rows = "".join(f"{0.1 * a:.4f},{a:.4f},{e:.4f},{k},{np.sqrt(k):.6f}\n"
                   for a, e, k in zip(q, energy, n))
    (tmp_path / "a.csv").write_text("Qx (1/angstrom),Q (1/angstrom),E (meV),I,dI\n" + rows)
    got = read(tmp_path / "a.csv")
    got.meta |= {"_errors": {"I": "dI"}, "Ei": EI}
    out = steps()["rebin"](got, x="E", width=100.0, zeros="counted")
    assert out["I"][0] == pytest.approx(n[reachable(q, energy) | (n > 0)].mean())
    got.columns["Qz"], got.units["Qz"] = got.columns.pop("Q"), got.units.pop("Q")
    out = steps()["rebin"](got, x="E", width=100.0, zeros="counted")
    assert out["I"][0] == pytest.approx(n.mean())


def reachable(q, energy):
    ki, kf = np.sqrt(EI / K), np.sqrt((EI - energy) / K)
    return (q > ki - kf) & (q < ki + kf)


def test_mantid_bins_listed_as_masked_are_asked_and_maps_have_no_detectors(tmp_path):
    counts = np.random.default_rng(4).poisson(0.3, (40, 30)).astype(float)
    for axis, names in (("spectraNumber", True), ("MomentumTransfer", False)):
        with H5.File(tmp_path / f"{axis}.nxs", "w") as file:
            group = file.create_group("mantid_workspace_1/workspace")
            group["values"], group["errors"] = counts, np.sqrt(counts)
            group["axis1"] = np.arange(31.0)
            group["axis1"].attrs["units"] = "DeltaE"
            group["axis2"] = np.arange(1.0, 41.0)
            group["axis2"].attrs["units"] = axis
            group["masked_spectra"] = np.array([[0, 0]], "i4")
            group["masked_bins"] = np.arange(10, 16)
            group["mask_weights"] = np.ones(6)
        got = read(tmp_path / f"{axis}.nxs")
        got.meta["_errors"] = {"I": "dI"}
        with pytest.raises(ValueError, match="lists 6 of 30 bins as masked") as refused:
            steps()["rebin"](got, x="E", width=100.0)
        assert ("zeros=detectors" in str(refused.value)) == names
        assert ("detectors," in str(refused.value).split(". ")[0]) == names
        out = steps()["rebin"](got, x="E", width=100.0, zeros="counted")
        assert out["I"][0] == pytest.approx(counts.mean())


def test_an_answer_against_that_of_the_step_is_refused(tmp_path):
    average = {"step": "average_repeats", "x": "@T", "tolerance": 0.1, "zeros": "counted"}
    recipe = chi(tmp_path, [average])
    assert len(recipe.filled(zeros="counted").apply(tmp_path / "a.csv").y) == 2
    with pytest.raises(ValueError, match="step 1 .average_repeats. of the recipe has zeros=counted"):
        recipe.filled(zeros="missing").apply(tmp_path / "a.csv")


@pytest.mark.parametrize("kind", ["shift", "along Q"])
def test_the_kinematic_range_holds_for_every_step(tmp_path, kind):
    energy, q = np.arange(-4.75, 22, 0.5), np.arange(0.15, 7, 0.1)
    low, high = momentum(energy, np.array([0.0, 180.0]))
    seen = (q[:, None] >= low) & (q[:, None] <= high)
    counts = np.where(seen, 50.0, 0.0)
    counts[20, 10] = 0                            # one cell for the question
    got = read(map_of(tmp_path, "text", counts, q, energy))
    got.meta |= {"_errors": {"I": "dI"}, "Ei": EI}
    if kind == "shift":
        got = steps()["shift"](got, column="I", offset=-5.0, zeros="counted")
        assert len(got) == seen.sum() and got["I"].mean() == pytest.approx(
            counts[seen].mean() - 5)
    else:
        out = steps()["rebin"](got, x="Q", width=0.5, zeros="counted")
        assert np.sort(out["I"])[1:] == pytest.approx(50.0) and out["I"].min() > 40


def test_the_recipe_says_which_columns_are_q_and_e(tmp_path):
    """Other names than Q and E: the roles of the recipe count, also for a cut along Q."""
    got = read(map_of(tmp_path, "text", np.ones((3, 2)), np.array([0.1, 3.0, 4.0]),
                      np.array([10.0, 12.0])))
    for new, old in (("k", "Q"), ("hw", "E")):
        got.columns[new], got.units[new] = got.columns.pop(old), got.units.pop(old)
    got.columns["I"][:2], got.columns["dI"][:2] = 0, 0            # Q = 0.1: out of reach
    got.meta |= {"_errors": {"I": "dI"}, "Ei": EI}
    with pytest.raises(ValueError, match=r"2 of 6 points.*No column is known as \|Q\|"):
        steps()["rebin"](got, x="hw", width=50.0)
    got.meta["_axes"] = {"Q": "k", "E": "hw"}
    assert len(steps()["rebin"](got, x="k", width=50.0)) == 1


def test_errors_that_no_recipe_names_are_known_by_their_name(tmp_path):
    counts = poisson(50)[1]
    counts[::2, E > 7.5] = 0
    got = read(nxspe(tmp_path / "a.nxspe", counts))
    for name, options in (("rebin", {"x": "E", "width": 100.0}),
                          ("average_repeats", {"x": "E", "tolerance": 100.0}),
                          ("shift", {"column": "I", "offset": -5.0}),
                          ("baseline", {"x": "E", "y": "I", "degree": 0, "ranges": [[-5, 20]]})):
        with pytest.raises(ValueError, match=f"^{name}: .* points of 'I' are 0"):
            steps()[name](got, **options)


@pytest.mark.parametrize("name, values", [("field", [0, 1, 2, 3]), ("flag", [0, 0, 0, 0])])
def test_other_columns_of_zeros_are_no_errors(tmp_path, name, values):
    (tmp_path / "bg.csv").write_text(f"x,y,{name}\n" + "".join(
        f"{i},{i},{v}\n" for i, v in enumerate(values)))
    data = table([5.0] * 4, [1.0] * 4)
    out = steps()["subtract"](data, file=str(tmp_path / "bg.csv"), x="x", y="y",
                              columns={"x": "x", "y": "y"})
    assert list(out["y"]) == [5, 4, 3, 2]


@pytest.mark.parametrize("unit, per_mev", [("meV", 1.0), ("cm^-1", 8.0655439), ("GHz", 241.79893)])
def test_the_kinematic_range_in_other_units_of_energy(unit, per_mev):
    energy, q = np.arange(-4.75, 22, 0.5), np.arange(0.15, 7, 0.1)
    low, high = momentum(energy, np.array([0.0, 180.0]))
    seen = (q[:, None] >= low) & (q[:, None] <= high)
    n = np.where(seen, 50.0, 0.0).ravel()
    got = Table({"Q": np.repeat(q, len(energy)), "E": np.tile(energy, len(q)) * per_mev, "I": n,
                 "dI": np.sqrt(n)}, {"Q": "1/angstrom", "E": unit, "I": "", "dI": ""}, {"Ei": EI})
    out = steps()["rebin"](got, x="Q", width=0.5)
    assert out["I"] == pytest.approx(50.0) and len(out)


def test_errors_of_several_channels(tmp_path):
    """No errors are named: a point is asked about if any column of errors is 0 there."""
    rows = [(0, 0, 0, 0, 0), (1, 100, 10, 0, 0), *((x, 100, 10, 100, 10) for x in range(2, 6))]
    (tmp_path / "bg.csv").write_text("x,I_a,err_a,I_b,err_b\n" + "".join(
        ",".join(map(str, r)) + "\n" for r in rows))
    data = table([110.0] * 6, [10.0] * 6)
    options = dict(file=str(tmp_path / "bg.csv"), x="x", y="y", columns={"x": "x", "y": "I_b"})
    with pytest.raises(ValueError, match="2 of 6 points of 'I_b'"):
        steps()["subtract"](data, **options)
    out = steps()["rebin"](read(tmp_path / "bg.csv"), x="x", width=10.0, zeros="missing")
    assert out["I_b"][0] == 100


def test_an_axis_is_never_asked_about():
    """M(B) and I(E) with a point at 0, whose errors a recipe names or a script does not."""
    for axis in ("B", "E", "Field"):
        data = Table({axis: np.arange(3.0), "M": np.array([0.0, 1, 2]), "err": np.array([0.0, 1, 1])},
                     {axis: "", "M": "", "err": ""})
        for named in ({}, {"_errors": {"M": "err"}}):
            data.meta = dict(named)
            assert steps()["shift"](data, column=axis, offset=1.0)[axis][0] == 1
    data = Table({"Q": np.arange(3.0), "E": np.array([0.0, 1, 2]), "I": np.full(3, 5.0),
                  "err": np.array([0.0, 1, 1])}, {"Q": "", "E": "", "I": "", "err": ""})
    assert steps()["rebin"](data, x="Q", width=10.0)["I"][0] == 5


@pytest.mark.parametrize("header", ["X , Y , E", "Q,Intensity,dI"])
def test_errors_of_a_background_in_usual_headers(tmp_path, header):
    x, y = (s.strip() for s in header.split(",")[:2])
    (tmp_path / "bg.csv").write_text(header + "\n" + "".join(
        f"{i},{0 if i == 2 else 100},{0 if i == 2 else 10}\n" for i in range(6)))
    options = dict(file=str(tmp_path / "bg.csv"), x="x", y="y", columns={"x": x, "y": y})
    data = table([110.0] * 6, [10.0] * 6)
    with pytest.raises(ValueError, match="background_zeros=missing"):
        steps()["subtract"](data, **options)
    out = steps()["subtract"](data, **options, background_zeros="missing")
    assert list(out["y"]) == [10.0] * 6


@pytest.mark.parametrize("name", ["mpms3.dat", "mpms_rso.dat"])
def test_status_columns_of_a_magnetometer_are_no_zeros(name):
    """Columns such as "Using ABS" are 0 beside an error of 0 and are not asked about."""
    from pathlib import Path
    got = read(Path(__file__).parent / "data" / "magnetic" / name)
    x = next(n for n in got.columns if n.startswith("Temperature"))
    assert len(steps()["average_repeats"](got, x=x, tolerance=0.01))


def test_a_recipe_without_errors_asks_about_the_fitted_column_only(tmp_path):
    for m, asked in ((1, False), (0, True)):
        (tmp_path / "a.csv").write_text("T (K),m (emu/mol),flag,err\n"
                                        f"2,{m},0,0\n2,2,1,1\n3,1,1,1\n")
        recipe = Recipe(kind="susceptibility", columns={"T": "T", "chi": "m"},
                        units={"m": "emu/mol"}, options={"ignore": "flag, err"},
                        steps=[{"step": "average_repeats", "x": "@T", "tolerance": 0.1}])
        if asked:
            with pytest.raises(ValueError, match="1 of 3 points of 'm' are"):
                recipe.apply(tmp_path / "a.csv")
        else:
            assert len(recipe.apply(tmp_path / "a.csv")) == 2


@pytest.mark.parametrize("y, error", [("I", "dI"), ("I", "I_err"), ("Intensity", "dI"), ("Y", "E")])
def test_a_window_of_nothing_but_zeros_is_asked_about(y, error):
    """After a crop every point is 0 +- 0, so the errors are a column of zeros: their name says
    that they are errors all the same. "Error" alone does not: a magnetometer writes 0 there."""
    def window(name):
        columns = {"X": np.arange(6.0), y: np.array([3.0, 4, 0, 0, 0, 0]),
                   name: np.array([1.0, 1, 0, 0, 0, 0])}
        return steps()["crop"](Table(columns, dict.fromkeys(columns, "")), column="X", low=2.0)

    with pytest.raises(ValueError, match="4 of 4 points .* are 0 \\+- 0"):
        steps()["rebin"](window(error), x="X", width=10.0)
    assert steps()["rebin"](window("Error"), x="X", width=10.0)[y] == [0.0]


def test_errors_of_zeros_in_the_whole_file_are_told_as_before(tmp_path):
    """No window cut the rows: a dI of nothing but zeros holds no errors, and the file is not
    asked what its zeros mean."""
    (tmp_path / "o.csv").write_text("E (meV),I,dI\n1,0,0\n2,5,0\n3,6,0\n")
    recipe = Recipe(kind="neutron-spectrum", columns={"energy": "E", "intensity": "I"},
                    options={"T": 5}, steps=[{"step": "rebin", "x": "E", "width": 1.0}])
    with pytest.raises(ValueError, match="looks like the errors"):
        recipe.apply(tmp_path / "o.csv")


@pytest.mark.parametrize("error", ["Std. Dev.", "Error bar", "Standard deviation"])
def test_errors_by_their_full_names_are_seen_beside_the_values(error):
    columns = {"X": np.arange(4.0), "I": np.array([0.0, 5, 6, 7]), error: np.array([0.0, 2, 2, 3])}
    data = Table(dict(columns), dict.fromkeys(columns, ""))
    with pytest.raises(ValueError, match="1 of 4 points of 'I' are 0 \\+- 0"):
        steps()["rebin"](data, x="X", width=10.0)


def test_the_question_about_zeros_stands_on_lines():
    columns = {"X": np.arange(4.0), "I": np.array([0.0, 5, 6, 7]), "dI": np.array([0.0, 2, 2, 3])}
    data = Table(dict(columns), dict.fromkeys(columns, ""))
    with pytest.raises(ValueError) as refused:
        steps()["rebin"](data, x="X", width=10.0)
    lines = str(refused.value).split("\n")
    assert lines[0].endswith("1 of 4 points of 'I' are 0 +- 0.") and max(map(len, lines)) < 200
    assert [x.split(":")[0].strip() for x in lines[1:4]] == [
        "Say what they are", "zeros=counted", "zeros=missing"]
    assert "Where to give it:" in lines and any("--set zeros=" in x for x in lines)
