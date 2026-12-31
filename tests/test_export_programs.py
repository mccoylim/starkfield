"""Spin systems handed to QuTiP and to EasySpin: the other program must see the same physics.

The QuTiP tests are skipped where QuTiP is not installed. EasySpin needs MATLAB, so here the
Hamiltonian is rebuilt from the numbers in the written file by the formulas of the EasySpin
documentation (https://easyspin.org/easyspin/documentation/: hamiltonian.html, spinsystem.html,
stevensoperators.html), written without the code under test.
"""
import logging
import re
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from starkfield import Hamiltonian, Ion, free_ion, library
from starkfield.constants import MU_B_SI, MU_N, GHZ, H_SI
from starkfield.export import to_qutip, write_easyspin
from starkfield.hyperfine import (SpinHamiltonian, SpinSystem, hyperfine_levels, spin_hamiltonian,
                                  _rank_operators)

RECORDS = ["er167-y2sio5-1-z1-chen2018", "er167-cawo4-z1-mair2026", "eu151-y2sio5-1-7f0-ma2017",
           "pr141-y2sio5-2-3h4-xiao2020", "yb171-y2sio5-1-z1-tiranov2018"]
MU_B_MHZ_MT = MU_B_SI / H_SI / 1e9                      # MHz/mT = GHz/T
MU_N_MHZ_MT = MU_N / GHZ


def record(name):
    return library.load(name).spin_hamiltonian()


def spin(j, ascending=False):
    """(J_x, J_y, J_z), m descending as in EasySpin and QuTiP, or ascending as here."""
    m = j - np.arange(round(2 * j) + 1)
    plus = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
    out = [(plus + plus.T) / 2, (plus - plus.T) / 2j, np.diag(m)]
    return [x[::-1, ::-1] for x in out] if ascending else out


def fields(seed, count=3):
    """Random fields in tesla."""
    return np.random.default_rng(seed).uniform(-0.4, 0.4, (count, 3))


def pair():
    """A made-up non-Kramers pair with tensors without any symmetry."""
    rng = np.random.default_rng(7)
    g, A, g_n, Q = (rng.normal(size=(3, 3)) * s for s in (3.0, 1.0, 0.5, 0.02))
    h = SpinHamiltonian.from_tensors(2.5, g=g, A=A, Q=Q + Q.T, g_n=g_n)
    return replace(h, splitting=np.array([0.7, -1.1, 0.4]))


# ---------------------------------------------------------------- QuTiP

@pytest.mark.parametrize("name", RECORDS)
def test_qutip_levels(name):
    qutip = pytest.importorskip("qutip")
    h = record(name)
    H0, H1, H2 = to_qutip(h)
    factors = [round(2 * h.I) + 1] if h.g is None else [2, round(2 * h.I) + 1]
    assert H0.dims == [factors] * 2
    system = h.system()
    for B in fields(1):
        H = H0 + sum(b * x for b, x in zip(B, H1))
        if H2 is not None:
            H = H + sum(B[a] * B[b] * H2[a][b] for a in range(3) for b in range(3))
        assert isinstance(H, qutip.Qobj)
        ours = system.levels(B)
        assert H.eigenenergies() / (2e9 * np.pi) == pytest.approx(ours, abs=1e-11 * np.ptp(ours))


@pytest.mark.parametrize("name", ["er167-y2sio5-1-z1-chen2018", "pr141-y2sio5-2-3h4-xiao2020"])
def test_qutip_expect(name):
    """A spin operator of QuTiP on a state of QuTiP gives what ours gives on ours."""
    qutip = pytest.importorskip("qutip")
    h = record(name)
    n = round(2 * h.I) + 1
    H0, H1, _ = to_qutip(h)
    B = [0.05, -0.11, 0.2]
    states = (H0 + sum(b * x for b, x in zip(B, H1))).eigenstates()[1]
    ours = np.linalg.eigh(h.system().hamiltonian(B))[1]
    one_s = np.eye(1 if h.g is None else 2)
    for axis, i_ours in zip("xyz", spin(h.I, ascending=True)):
        theirs = qutip.jmat(h.I, axis)
        if h.g is not None:
            theirs = qutip.tensor(qutip.qeye(2), theirs)
        expected = np.kron(one_s, i_ours)
        for k in (0, n - 1):
            assert qutip.expect(theirs, states[k]) == pytest.approx(
                (ours[:, k].conj() @ expected @ ours[:, k]).real, abs=1e-8)
        if h.g is not None:
            s_theirs = qutip.tensor(qutip.jmat(0.5, axis), qutip.qeye(n))
            s_ours = np.kron(spin(0.5, ascending=True)["xyz".index(axis)], np.eye(n))
            assert qutip.expect(s_theirs, states[0]) == pytest.approx(
                (ours[:, 0].conj() @ s_ours @ ours[:, 0]).real, abs=1e-8)


def test_qutip_drive():
    """A resonant drive: sesolve against an integration of our matrices (GHz, time in ns)."""
    qutip = pytest.importorskip("qutip")
    system = record("yb171-y2sio5-1-z1-tiranov2018").system()
    static = system.hamiltonian([0.0, 0.0, 0.01])
    energies, vectors = np.linalg.eigh(static)
    drive, f, b1 = system.H1[0], energies[2] - energies[0], 2e-3
    times = np.linspace(0, 20, 5)

    def rhs(t, y):
        return -2j * np.pi * ((static + b1 * np.cos(2 * np.pi * f * t) * drive) @ y)

    ours = solve_ivp(rhs, (0, times[-1]), vectors[:, 0].astype(complex), t_eval=times,
                     method="DOP853", rtol=1e-12, atol=1e-12).y
    H0, H1, _ = to_qutip(system, dims=[2, 2])
    H = [H0 + 0.01 * H1[2], [H1[0], lambda t: b1 * np.cos(2e9 * np.pi * f * t)]]
    start = qutip.Qobj(vectors[::-1, 0], dims=[[2, 2], [1, 1]])
    result = qutip.sesolve(H, start, 1e-9 * times,
                           options={"rtol": 1e-11, "atol": 1e-11, "nsteps": 10**7})
    theirs = np.array([state.full()[::-1, 0] for state in result.states]).T
    assert np.abs(theirs - ours).max() < 1e-6
    assert 1 - abs(vectors[:, 0] @ ours[:, -1].conj()) ** 2 > 0.05      # the drive did something


def test_without_qutip(monkeypatch):
    monkeypatch.setitem(sys.modules, "qutip", None)
    with pytest.raises(ImportError, match="pip install qutip"):
        to_qutip(record(RECORDS[0]))


# ---------------------------------------------------------------- EasySpin

def read_script(path):
    """The fields of Sys and gn from a written .m file, and its comment lines."""
    text = path.read_text(encoding="ascii")
    out = {}
    for name, value in re.findall(r"^(?:Sys\.)?(\w+) = \[([^\]]*)\];", text, re.M):
        out[name] = np.array([[float(x) for x in row.split()] for row in value.split(";")])
    nucleus = re.search(r"^Sys\.Nucs = '(\w+)';.*I = ([\d.]+)", text, re.M)
    if nucleus:
        out["I"] = float(nucleus[2])
        assert f"nucdata('{nucleus[1]}')" in text and "Sys.sigma = gn / gn0;" in text
    return out, text


def easyspin_levels(sys_, B):
    """Levels (MHz) at B (tesla) by the formulas of EasySpin: H = mu_B B.g.S + S.A.I + I.Q.I
    - mu_N B.gn.I + B_1^q O_1^q, q = 1, 0, -1 for S_x, S_z, S_y; states with m descending."""
    mT = 1e3 * np.asarray(B)
    s = spin(0.5)
    n = round(2 * sys_.get("I", 0)) + 1
    one = np.eye(n)
    H = sum(MU_B_MHZ_MT * mT[i] * sys_["g"][i, j] * np.kron(s[j], one)
            for i in range(3) for j in range(3))
    if "B1" in sys_:
        sx, sy, sz = s
        H = H + sum(c * np.kron(o, one) for c, o in zip(sys_["B1"][0], (sx, sz, sy)))
    if "I" in sys_:
        nuc = spin(sys_["I"])
        for i in range(3):
            for j in range(3):
                H = H + sys_["A"][i, j] * np.kron(s[i], nuc[j])
                H = H + sys_["Q"][i, j] * np.kron(np.eye(2), nuc[i] @ nuc[j])
                H = H - MU_N_MHZ_MT * mT[i] * sys_["gn"][i, j] * np.kron(np.eye(2), nuc[j])
    return np.linalg.eigvalsh(H)


def held(h):
    """h without the terms that EasySpin cannot hold."""
    return replace(h, quadratic=np.zeros((3, 3)), octupole=None, hexadecapole=None,
                   quadratic_spin=None if h.g is None else np.zeros((3, 3, 3)))


def expected(h, B):
    levels = 1e3 * held(h).system().levels(B)
    return np.repeat(levels, 2) if h.g is None else levels


@pytest.mark.parametrize("h", [*RECORDS, "rotated", "pair", "no nucleus"])
def test_easyspin_file(h, tmp_path):
    if h == "pair":
        h = pair()
    elif h == "rotated":                                  # tensors that are not diagonal
        c, s = np.cos(0.7), np.sin(0.7)
        h = record(RECORDS[0]).rotated([[c, -s, 0], [0.6 * s, 0.6 * c, -0.8],
                                        [0.8 * s, 0.8 * c, 0.6]])
    elif h == "no nucleus":
        h = SpinHamiltonian.from_tensors(0, g=np.diag([1.0, 2.0, 3.0]))
    else:
        h = record(h)
    write_easyspin(h, tmp_path / "sys.m")
    sys_, _ = read_script(tmp_path / "sys.m")
    for B in [np.zeros(3), *fields(2)]:
        ours = expected(h, B)
        assert easyspin_levels(sys_, B) == pytest.approx(ours, abs=1e-9 * max(np.ptp(ours), 1))


def test_left_out_terms(tmp_path, caplog):
    """Named in the file and in a warning, and the stated limits hold."""
    rng = np.random.default_rng(3)
    X = np.diag([2e-3, -1e-3, 5e-4])
    Y = rng.normal(size=(3, 3, 3)) * 1e-3
    octupole, hexadecapole = rng.normal(size=(3, 7)) * 1e-3, rng.normal(size=9) * 1e-4
    h = replace(pair(), quadratic=X, quadratic_spin=(Y + Y.transpose(1, 0, 2)) / 2,
                octupole=octupole, hexadecapole=hexadecapole)
    with caplog.at_level(logging.WARNING, "starkfield.export"):
        write_easyspin(h, tmp_path / "sys.m")
    sys_, text = read_script(tmp_path / "sys.m")
    for name in ("shift B.X.B", "splitting B.Y.B.S", "octupole", "hexadecapole"):
        assert name in text and name in caplog.text
    limits = re.findall(r"at most (\S+) MHz at (?:0.1 T, (\S+) MHz at 1 T|any field)", text)
    assert len(limits) == 4
    for tesla, column in ((0.1, 0), (1.0, 1)):
        total = sum(float(x[column] or x[0]) for x in limits)
        for n in np.vstack([np.eye(3), rng.normal(size=(5, 3))]):
            B = tesla * n / np.linalg.norm(n)
            error = np.abs(1e3 * h.system().levels(B) - easyspin_levels(sys_, B)).max()
            assert 0 < error <= total


def test_no_warning_without_left_out_terms(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, "starkfield.export"):
        write_easyspin(pair(), tmp_path / "sys.m")
    assert not caplog.records
    assert "How far" not in (tmp_path / "sys.m").read_text()


def test_easyspin_refusals(tmp_path):
    h = pair()
    with pytest.raises(ValueError, match="end in .m"):
        write_easyspin(h, tmp_path / "sys.txt")
    with pytest.raises(ValueError, match="SpinHamiltonian"):
        write_easyspin(SpinSystem.from_tensors(g=np.eye(3)), tmp_path / "sys.m")
    write_easyspin(h, tmp_path / "sys.m")
    with pytest.raises(FileExistsError):
        write_easyspin(h, tmp_path / "sys.m")
    write_easyspin(h, tmp_path / "sys.m", overwrite=True)


# ---------------------------------------------------------------- what the other program is told

# D2d field of Yb3+ in YVO4, cm^-1 (tests/test_hyperfine_lines.py); used for Er3+ too
FIELD = {"B20": -377.0, "B40": 1231.0, "B44": -1114.0, "B60": -314.0, "B64": 22.0}


def crystal(ion, basis):
    return Hamiltonian(Ion(ion, basis), "-42m").solve({**free_ion(ion), **FIELD})


def test_qutip_records_are_hermitian():
    """Every record: isherm, so that QuTiP gives orthogonal states in degenerate doublets."""
    pytest.importorskip("qutip")
    for name in library.search(kind="spin_hamiltonian"):
        h = record(name)
        H0, H1, H2 = to_qutip(h)
        for q in [H0, *H1, *(m for row in H2 or [] for m in row)]:
            assert q.isherm, name
        energies, states = H0.eigenstates()
        assert not np.iscomplexobj(energies), name
        v = np.hstack([state.full() for state in states])
        assert np.abs(v.conj().T @ v - np.eye(len(v))).max() < 1e-9, name
        ours = h.system().levels()
        assert energies / (2e9 * np.pi) == pytest.approx(ours, abs=1e-11 * max(np.ptp(ours), 1))


def one_period(static, drive, f, steps):
    """Propagator of one period of H = static + drive cos(2 pi f t) (GHz, ns): fourth-order
    Magnus steps."""
    dt = 1 / (f * steps)
    out = np.eye(len(static))
    for k in range(steps):
        h1, h2 = (static + np.cos(2 * np.pi * f * (k + c) * dt) * drive
                  for c in (0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6))
        out = expm(-1j * np.pi * dt * (h1 + h2)
                   - np.sqrt(3) / 12 * (2 * np.pi * dt) ** 2 * (h2 @ h1 - h1 @ h2)) @ out
    return out


@pytest.mark.slow
@pytest.mark.parametrize("name, upper", [("yb171-y2sio5-1-z1-tiranov2018", 2),
                                         ("er167-y2sio5-1-z1-chen2018", None)])
def test_qutip_docstring_drive(name, upper):
    """With the options of the docstring, the population that a drive of 10 us moves is that of
    an exact propagation."""
    qutip = pytest.importorskip("qutip")
    options = eval(re.search(r"options=(\{[^}]*\})", to_qutip.__doc__ or "")[1])
    system = record(name).system()
    static, drive = system.hamiltonian([0, 0, 0.01]), 1e-4 * system.H1[0]        # GHz
    energies, vectors = np.linalg.eigh(static)
    start = vectors[:, 0]
    if upper is None:                                 # the level that the drive reaches best
        upper = 1 + np.argmax(np.abs(vectors[:, 1:].conj().T @ drive @ start))
    f = energies[upper] - energies[0]
    periods = round(f * 1e4)                                                     # about 10 us

    def moved(psi, psi0):
        return 1 - abs(np.vdot(psi0, psi)) ** 2

    coarse, exact = (moved(np.linalg.matrix_power(one_period(static, drive, f, n), periods) @ start,
                           start) for n in (128, 256))
    assert abs(coarse - exact) < 1e-6                             # the reference has converged
    H0, H1, _ = to_qutip(record(name))
    H = [H0 + 0.01 * H1[2], [H1[0], lambda t: 1e-4 * np.cos(2e9 * np.pi * f * t)]]
    psi0 = qutip.Qobj(start[::-1], dims=[H0.dims[0], [1, 1]])
    out = qutip.sesolve(H, psi0, np.linspace(0, periods / (f * 1e9), 101), options=options)
    ours = moved(out.states[-1].full()[::-1, 0], start)
    assert exact > 1e-3                                           # the drive did something
    assert ours == pytest.approx(exact, abs=1e-4)                 # 100 times the reference's bound


def test_qutip_says_what_is_left_out(caplog):
    pytest.importorskip("qutip")
    tensors = record(RECORDS[0])
    caplog.clear()
    with caplog.at_level(logging.WARNING, "starkfield.export"):
        to_qutip(tensors)
    assert not caplog.records
    h = spin_hamiltonian(crystal("Yb3+", "full"), 0, "171Yb")
    caplog.clear()
    with caplog.at_level(logging.WARNING, "starkfield.export"):
        to_qutip(h)
    assert len(caplog.records) == 1 and re.search(r"up to \S+ T", caplog.text)
    with pytest.raises(ValueError, match="leave dims out"):
        to_qutip(h, dims=[2, 2])


@pytest.mark.parametrize("ion, basis, nucleus, B", [
    ("Yb3+", "full", "173Yb", [0, 0, 1.0]),
    ("Er3+", "full", "167Er", [0, 0, 0.1]),
    ("Er3+", "full", "167Er", [1.0, 0, 0]),
])
def test_file_covers_the_crystal_field_ion(ion, basis, nucleus, B, tmp_path, caplog):
    """The file against all states of the ion: its limits cover the error, or it says that second
    order does not hold at this field."""
    scheme = crystal(ion, basis)
    h = spin_hamiltonian(scheme, 0, nucleus)
    with caplog.at_level(logging.WARNING, "starkfield.export"):
        write_easyspin(h, tmp_path / "sys.m")
    sys_, text = read_script(tmp_path / "sys.m")
    tesla = np.linalg.norm(B)
    column = {0.1: 0, 1.0: 1}[tesla]
    limits = re.findall(r"at most (\S+) MHz at (?:0.1 T, (\S+) MHz at 1 T|any field)", text)
    total = sum(float(x[column] or x[0]) for x in limits)
    safe = float(re.search(r"below 10 MHz up to (\S+) T", text)[1])
    assert "residual" in text and "residual" in caplog.text and "up to" in caplog.text
    assert "Q has the open shell only" in text                  # no gamma_inf, no lattice
    full = hyperfine_levels(scheme, nucleus, B=B, method="full").energies
    error = full - easyspin_levels(sys_, B) / 1e3               # GHz
    error = 1e3 * np.abs(error - error.mean()).max()
    covered = tesla <= safe and error <= total + 10
    assert covered or tesla > safe, (error, total, safe)
    if tesla > safe:
        assert "no number here covers" in text


@pytest.mark.parametrize("kind", ["doublet", "singlet", "no nuclear spin"])
def test_qutip_operators_fit_each_kind(kind):
    """The operators that the docstring names add to H0, and give the levels of ours."""
    qutip = pytest.importorskip("qutip")
    h = {"doublet": lambda: record("yb171-y2sio5-1-z1-tiranov2018"),
         "singlet": lambda: record("eu151-y2sio5-1-7f0-ma2017"),
         "no nuclear spin": lambda: SpinHamiltonian.from_tensors(g=np.diag([1.0, 2, 3]), I=0)}[kind]()
    H0 = to_qutip(h)[0]
    n = round(2 * h.I) + 1
    nuclear = spin(h.I, ascending=True)[0]
    electron = spin(0.5, ascending=True)[0]
    if kind == "doublet":
        added = [(qutip.tensor(qutip.qeye(2), qutip.jmat(h.I, "x")), np.kron(np.eye(2), nuclear)),
                 (qutip.tensor(qutip.jmat(0.5, "x"), qutip.qeye(n)), np.kron(electron, np.eye(n)))]
    elif kind == "singlet":
        added = [(qutip.jmat(h.I, "x"), nuclear)]
    else:
        added = [(qutip.jmat(0.5, "x"), electron)]
    ours = h.system().hamiltonian()
    for theirs, mine in added:
        levels = (H0 + 2e9 * np.pi * 0.3 * theirs).eigenenergies() / (2e9 * np.pi)
        expected = np.linalg.eigvalsh(ours + 0.3 * mine)
        assert levels == pytest.approx(expected, abs=1e-11 * max(np.ptp(expected), 1))


@pytest.mark.parametrize("safe, adds", [(0.5, True), (-1.0, False)])
def test_no_10_mhz_is_added_where_second_order_has_no_bound(safe, adds, tmp_path):
    write_easyspin(replace(pair(), hexadecapole=np.eye(9)[0] * 1e-3,
                           near=SimpleNamespace(safe=safe)), tmp_path / "sys.m")
    text = " ".join((tmp_path / "sys.m").read_text().replace("%", " ").split())
    assert ("add up, plus the 10 MHz estimated for second order" in text) == adds
    assert ("second order, not bounded here, comes on top" in text) != adds
    assert ("not below 10 MHz even at 0 T" in text) != adds


def test_limits_are_rounded_up(tmp_path):
    hexadecapole = np.zeros(9)
    hexadecapole[0] = 1.0
    h = replace(pair(), hexadecapole=hexadecapole)
    size = np.linalg.norm(np.tensordot(hexadecapole, _rank_operators(h.I, 4), 1), 2)
    write_easyspin(replace(h, hexadecapole=hexadecapole * 1.2341e-3 / size), tmp_path / "sys.m")
    assert "at most 1.24 MHz at any field" in (tmp_path / "sys.m").read_text()


@pytest.mark.parametrize("name, instead", [("yb171-z1.m", "yb171_z1.m"), ("2 sites.m",
                         "sys_2_sites.m"), ("for.m", "sys_for.m")])
def test_names_that_matlab_cannot_run(name, instead, tmp_path):
    with pytest.raises(ValueError, match=instead):
        write_easyspin(pair(), tmp_path / name)
    assert not (tmp_path / name).exists()
