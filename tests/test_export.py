"""Export of the Hamiltonian: files are read back without starkfield, formulas are evaluated."""
import json
import re
import sys
import tempfile
from fractions import Fraction
from math import sqrt

import numpy as np
import pytest
from scipy import sparse

from starkfield import CrystalField, Hamiltonian, Ion, export
from starkfield.export import exact_root

CASES = [("Pr3+", "C2", {}), ("Ce3+", "Oh", {}), ("Cr3+", None, {}), ("Er3+", "D2d", {}),
         ("Er3+", "C3v", {"basis": "multiplet"})]


def read(path):
    """(info, basis, {name: matrix}) with numpy and json only."""
    if path.suffix == ".json":
        info = json.loads(path.read_text())
        basis, parts = info["basis"], info["matrices"]
        parts = {n: (m["row"], m["col"], np.array(m["re"]) + 1j * np.array(m.get("im", 0)))
                 for n, m in parts.items()}
    elif path.suffix == ".h5":
        with pytest.importorskip("h5py").File(path) as data:
            info = json.loads(data["info"].asstr()[()])
            basis = {k[6:]: (data[k].asstr() if k == "basis.level" else data[k])[:].tolist()
                     for k in data if k.startswith("basis.")}
            parts = {n: tuple(data[f"{n}.{x}"][:] for x in ("row", "col", "value"))
                     for n in info["names"] + info["angular_momentum"]}
    else:
        with np.load(path) as data:                          # allow_pickle is off by default
            info = json.loads(str(data["info"]))
            basis = {k[6:]: data[k].tolist() for k in data.files if k.startswith("basis.")}
            parts = {n: tuple(data[f"{n}.{x}"] for x in ("row", "col", "value"))
                     for n in info["names"] + info["angular_momentum"]}
    shape = (info["dim"],) * 2
    return info, basis, {n: sparse.csr_matrix((v, (r, c)), shape=shape)
                         for n, (r, c, v) in parts.items()}


def random_parameters(h, seed=0):
    rng = np.random.default_rng(seed)
    names = h.ion.configuration.scalar_names + tuple(n for n in h._allowed if n not in h._ties)
    return {n: float(x) for n, x in zip(names, rng.uniform(-500, 500, len(names)))}


@pytest.mark.parametrize("suffix", [".npz", ".json", ".h5"])
@pytest.mark.parametrize("name, group, options", CASES)
def test_round_trip(tmp_path, name, group, options, suffix):
    h = Hamiltonian(Ion(name, **options), group)
    if suffix == ".h5":
        pytest.importorskip("h5py")
    path = tmp_path / f"h{suffix}"
    h.export(path)
    info, basis, matrices = read(path)
    params, B, k = random_parameters(h), np.array([0.3, -1.2, 4.0]), 0.9
    rebuilt = sum(value * matrices[n] for n, value in params.items())
    np.testing.assert_allclose(rebuilt.toarray(), h.matrix(params), atol=1e-9)
    for i, axis in enumerate("xyz"):
        rebuilt = rebuilt + info["mu_B"] * B[i] * (k * matrices["L" + axis]
                                                   + info["g_s"] * matrices["S" + axis])
    np.testing.assert_allclose(rebuilt.toarray(), h.matrix(params, B, k=k), atol=1e-9)
    assert info["angular_momentum"] == [v + x for v in "LS" for x in "xyz"]
    assert set(info["names"]) == set(params) == set(matrices) - set(info["angular_momentum"])
    assert basis["level"] == h.ion.labels and len(basis["S"]) == info["dim"] == h.ion.dim
    np.testing.assert_array_equal(basis["M"], h.ion.M)
    jz = (matrices["Lz"] + matrices["Sz"]).toarray()
    np.testing.assert_allclose(jz, np.diag(basis["M"]), atol=1e-12)


def test_export_of_one_parameter_set(tmp_path):
    h = Hamiltonian(Ion("Ce3+"), "Oh")
    params = ({"zeta": 640.0, "F2": 0.0}, CrystalField({"B40": 2000.0}, group="Oh"))
    h.export(tmp_path / "h.json", params)
    info, _, matrices = read(tmp_path / "h.json")
    assert info["values"] == {"zeta": 640.0, "B40": 2000.0}
    assert set(info["values"]) == set(matrices) - {v + x for v in "LS" for x in "xyz"}
    assert info["ties"]["B44"]["B40"] == pytest.approx(sqrt(5 / 14))
    np.testing.assert_allclose(sum(v * matrices[n] for n, v in info["values"].items()).toarray(),
                               h.matrix(params), atol=1e-10)


def test_truncation_is_stated_and_the_matrices_are_complete(tmp_path):
    h = Hamiltonian(Ion("Pr3+"), "D2d", truncate=8000.0)
    params = {"F2": 68878.0, "F4": 50347.0, "F6": 32901.0, "zeta": 751.7, "B20": -200.0}
    h.export(tmp_path / "h.json", params)
    info, _, matrices = read(tmp_path / "h.json")
    assert info["truncate"] == 8000.0 and "not applied" in info["conventions"]["truncate"]
    assert info["dim"] == 91 > len(h.eigenstates(params)[0])
    np.testing.assert_allclose(sum(v * matrices[n] for n, v in params.items()).toarray(),
                               h.matrix(params), atol=1e-9)


@pytest.mark.parametrize("name", ["Nd3+", "Er3+"])
def test_stated_relations_between_operators(tmp_path, name):
    """The file says how the variants of an operator are related, and which sign f^11 carries."""
    h = Hamiltonian(Ion(name))
    h.export(tmp_path / "h.npz")
    info, basis, m = read(tmp_path / "h.npz")
    text, n = info["conventions"]["alternatives"], info["n"]
    assert "M0 = M0_soo + M0_ss" in text and "T2 = " in text
    for k in "024":
        assert abs(m[f"M{k}"] - m[f"M{k}_soo"] - m[f"M{k}_ss"]).max() < 1e-12
    # T2 = T2p + c e3, e3 made of the F^k matrices: T2 - T2p lies in their span (up to a constant)
    span = np.array([m[x].toarray().ravel() for x in ("F2", "F4", "F6", "E0")]).T
    rest = (m["T2"] - m["T2p"]).toarray().ravel()
    assert np.linalg.norm(rest) > 0.1
    assert np.linalg.norm(rest - span @ np.linalg.lstsq(span, rest, rcond=None)[0]) < 1e-9
    # Hund: spin-orbit lowers J = L - S for n = 3 and J = L + S for n = 11, with positive zeta
    ground = [i for i, x in enumerate(basis["level"]) if x == {3: "4I9/2", 11: "4I15/2"}[n]]
    assert m["zeta"].diagonal()[ground].max() < 0
    assert info["terms"]["2H2"] == {"seniority": 3, "W": [2, 1, 0], "U": [2, 1]}


@pytest.mark.parametrize("suffix", [".npz", ".json"])
def test_the_exported_basis_states(tmp_path, suffix):
    """Every quantum number of the file, against its own matrices of L and S."""
    Hamiltonian(Ion("Pr3+")).export(tmp_path / f"h{suffix}")
    _, basis, m = read(tmp_path / f"h{suffix}")
    for key, parts in (("S", "S"), ("L", "L"), ("J", "LS")):
        vector = [sum(m[part + x] for part in parts) for x in "xyz"]
        j = np.array(basis[key])
        np.testing.assert_allclose(sum(v @ v for v in vector).toarray(), np.diag(j * (j + 1)),
                                   atol=1e-9)
    np.testing.assert_allclose(sum(m[part + "z"] for part in "LS").toarray(), np.diag(basis["M"]),
                               atol=1e-12)
    for label, S, L, J in zip(basis["level"], basis["S"], basis["L"], basis["J"]):
        assert label.startswith(f"{int(2 * S + 1)}{'SPDFGHIKL'[int(L)]}")
        assert label.endswith(str(Fraction(int(2 * J), 2)))


@pytest.mark.parametrize("name", ["Lx", "Ly", "Lz", "Sx", "Sy", "Sz", "Jx", "Jy", "Jz"])
def test_extra_operators_cannot_be_named_as_angular_momenta(name):
    with pytest.raises(ValueError, match="name is taken"):
        Hamiltonian(Ion("Yb3+", basis="multiplet"), extra={name: np.eye(8)})


@pytest.mark.parametrize("suffix", [".npz", ".json", ".h5"])
def test_an_existing_file_is_replaced_only_on_request(tmp_path, suffix):
    if suffix == ".h5":
        pytest.importorskip("h5py")
    path = tmp_path / f"h{suffix}"
    path.write_bytes(b"precious")
    h = Hamiltonian(Ion("Ce3+"), "Oh")
    with pytest.raises(FileExistsError):
        h.export(path)
    assert path.read_bytes() == b"precious"
    h.export(path, overwrite=True)
    assert read(path)[0]["ion"] == "Ce3+"
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("suffix", [".npz", ".json", ".h5"])
def test_a_failed_export_keeps_what_was_there(tmp_path, monkeypatch, suffix, overwrite):
    def disk_full(part, *content):
        part.write_bytes(b"half")
        raise OSError(28, "No space left on device")

    monkeypatch.setitem(export._WRITERS, suffix, disk_full)
    path = tmp_path / f"h{suffix}"
    if overwrite:
        path.write_bytes(b"precious")
    with pytest.raises(OSError, match="No space") as error:
        Hamiltonian(Ion("Ce3+"), "Oh").export(path, overwrite=overwrite)
    assert error.value.filename == str(path)
    assert [p.name for p in tmp_path.iterdir()] == ([path.name] if overwrite else [])
    assert not overwrite or path.read_bytes() == b"precious"


def test_numpy_integers_are_written(tmp_path):
    h = Hamiltonian(Ion.shell(np.int64(1), np.int64(2)), truncate=np.int64(100000))
    h.export(tmp_path / "h.json")
    info = read(tmp_path / "h.json")[0]
    assert (info["l"], info["n"], info["truncate"]) == (1, 2, 100000)


def test_unknown_suffix(tmp_path):
    with pytest.raises(ValueError, match=r"\.npz, \.h5 or \.json"):
        Hamiltonian(Ion("Ce3+")).export(tmp_path / "h.mat")
    assert not list(tmp_path.iterdir())


def test_cubic_field_of_j_five_halves():
    """Operator equivalents (M. T. Hutchings, Solid State Phys. 16, 227 (1964)) for J = 5/2.

    H = beta_J B40 / 8 (O_4^0 + 5 O_4^4) with beta_J = 2/315, <5/2|O_4^0|5/2> = 60 and
    <5/2|O_4^4|-3/2> = 12 sqrt5, so <5/2|H|5/2> = B40 / 21 and <5/2|H|-3/2> = sqrt5 B40 / 21.
    """
    h = Hamiltonian(Ion("Ce3+"), "Oh")
    states = {(x, m): i for i, (x, m) in enumerate(zip(h.ion.labels, h.ion.M))}
    top, low = states["2F5/2", 2.5], states["2F5/2", -1.5]
    diagonal, mixing = h.symbolic(top, top), h.symbolic(top, low)
    assert diagonal.text == "E0 - 2*zeta + 12*alpha + 1/2*beta + 3/5*gamma + 1/21*B40"
    assert diagonal.latex.startswith(r"E_{0} - 2\,\zeta") and diagonal.latex.endswith(
        r" + \frac{1}{21}\,B^{4}_{0}")
    assert mixing == ("1/21*sqrt(5)*B40", r"\frac{1}{21}\sqrt{5}\,B^{4}_{0}")
    assert h.symbolic(top, states["2F5/2", 0.5]) == ("0", "0")


@pytest.mark.parametrize("name, group, options", CASES)
def test_formulas_evaluate_to_the_matrix(name, group, options):
    h = Hamiltonian(Ion(name, **options), group)
    params = {n: v for n, v in random_parameters(h, 1).items() if "_" not in n and n != "T2p"}
    full, rng = h.matrix(params), np.random.default_rng(2)
    rows, cols = np.nonzero(np.abs(full) > 1e-9)
    for i, j in rng.permutation(np.transpose([rows, cols]))[:40]:
        text, latex = h.symbolic(i, j)
        scope = params | {"sqrt": sqrt, "i": 1j}
        assert eval(text, {"__builtins__": {}}, scope) == pytest.approx(full[i, j], rel=1e-9)
        plain = re.sub(r"\\frac\{(\d+)\}\{(\d+)\}", r"(\1/\2)", latex)
        plain = re.sub(r"\\sqrt\{([^{}]*)\}", r"*sqrt(\1)", plain)
        plain = re.sub(r"\\times 10\^\{(-?\d+)\}", r"*1e\1", plain)
        plain = re.sub(r"\\mathrm\{(Re|Im)\}\\,B\^\{(\d)\}_\{(\d)\}",
                       lambda m: f"B{m[2]}{m[3]}{'i' if m[1] == 'Im' else ''}", plain)
        plain = re.sub(r"B\^\{(\d)\}_\{0\}", r"B\g<1>0", plain).replace("E_{0}", "E0")
        plain = re.sub(r"([FTMP])\^\{(\d+)\}", r"\1\2", plain)
        plain = re.sub(r"\\(zeta|alpha|beta|gamma)", r"\1", plain).replace(r"\,", "*")
        plain = re.sub(r"(?<=[-+ ])\*|^\*", "", plain).replace("i(", "i*(")
        plain = re.sub(r"\bi(?=[\d.])", "i*", plain)
        value = eval(plain, {"__builtins__": {}}, scope)
        assert value == pytest.approx(full[i, j], rel=1e-9), latex


@pytest.mark.parametrize("x, a, r", [(2, "2", "1"), (-1 / 3, "1/3", "1"),
                                     (sqrt(5 / 14), "1", "5/14"),
                                     (12 * sqrt(5) / 7, "12/7", "5"), (sqrt(8 / 27), "2/3", "2/3")])
def test_exact_roots(x, a, r):
    assert tuple(map(str, exact_root(x))) == (a, r)


def test_exact_roots_are_not_found_by_chance():
    """Random numbers get no fraction: at most 1 in 1000 is expected."""
    x = np.random.default_rng(3).uniform(0, 3, 3000)
    assert sum(exact_root(v) is not None for v in x) <= 9


@pytest.mark.parametrize("suffix", [".npz", ".json"])
def test_extra_operators_are_exported(tmp_path, suffix):
    ion = Ion("Yb3+", basis="multiplet")
    h = Hamiltonian(ion, "D2d", extra={"Jz_2": np.diag(ion.M ** 2)})
    params = {"B20": 120.0, "Jz_2": -3.5}
    h.export(tmp_path / f"h{suffix}", params)
    info, _, matrices = read(tmp_path / f"h{suffix}")
    assert info["values"] == params
    rebuilt = sum(value * matrices[n] for n, value in params.items())
    np.testing.assert_allclose(rebuilt.toarray(), h.matrix(params), atol=1e-10)
    text, latex = h.symbolic(0, 0)
    assert text.endswith("49/4*Jz_2") and latex.endswith(r"\,\mathrm{Jz\_2}")


def test_hdf5_without_h5py(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match="needs the package h5py"):
        Hamiltonian(Ion("Ce3+"), "Oh").export(tmp_path / "h.h5")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_failed_clean_up_keeps_the_finished_file(tmp_path, monkeypatch, overwrite):
    """E.g. a virus scanner that still holds the temporary folder, or Ctrl-C at that moment."""
    class Busy(tempfile.TemporaryDirectory):
        def __exit__(self, *error):
            super().__exit__(*error)
            raise PermissionError(13, "busy")

    monkeypatch.setattr(export.tempfile, "TemporaryDirectory", Busy)
    path = tmp_path / "x.txt"
    with pytest.raises(PermissionError), export.replacing(path, overwrite) as part:
        part.write_text("data")
    assert path.read_text() == "data"


def test_a_folder_that_stays_behind_is_logged(tmp_path, monkeypatch, caplog):
    class Stuck(tempfile.TemporaryDirectory):
        def __exit__(self, *error):
            self._finalizer.detach()

    monkeypatch.setattr(export.tempfile, "TemporaryDirectory", Stuck)
    with export.replacing(tmp_path / "x.txt") as part:
        part.write_text("data")
    assert (tmp_path / "x.txt").read_text() == "data"
    assert "could not remove the temporary folder" in caplog.text
