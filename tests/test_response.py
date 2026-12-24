"""Strain, stress and electric-field response: closed forms, symmetry, finite differences."""
import numpy as np
import pytest
from env_helpers import octahedron, random_env
from scipy import constants as sc
from scipy.spatial.transform import Rotation

from starkfield import Hamiltonian, Ion
from starkfield.cif import read_cif
from starkfield.environment import Environment, reference_shape
from starkfield.field import rotate
from starkfield.hyperfine import hyperfine_levels
from starkfield.ligand_field import point_charge_field
from starkfield.optical import intensity_basis
from starkfield.response import (COMPONENTS, electric_operator, g_response, level_response,
                                 perturbed, strain_coupling, strain_field, strain_from_stress,
                                 transition_response)

#: e^2 / (4 pi eps0) in cm^-1 angstrom, from the SI constants
COULOMB = sc.e**2 / (4 * np.pi * sc.epsilon_0 * sc.h * sc.c * 100) / 1e-10
UNIT = dict(rk={k: 1.0 for k in range(1, 8)}, shielding=False)
AYB = {"B20": 300.0, "B40": -400.0, "B44": -700.0, "B60": -50.0, "B64": 20.0}
ODD = {"A232": 2e-11, "A432i": 1e-11, "A452": -1.5e-11}


def all_close(a, b, atol):
    names = set(a) | set(b)
    assert max(abs(a.get(n, 0) - b.get(n, 0)) for n in names) < atol


# ---------------------------------------------------------------- strain

def test_hydrostatic_strain_scales_by_rank():
    cube = Environment(2.4 * reference_shape("cube") / np.sqrt(3), -1.0, ion="Er3+")
    coupling = strain_coupling(cube)
    field = point_charge_field(cube)
    total = strain_field(coupling, np.eye(3))
    all_close(total, {n: -(int(n[1]) + 1) * v for n, v in field.items()},
              1e-6 * max(abs(v) for v in field.values()))


def test_octahedron_tetragonal_coupling():
    """B20 of six charges q at R: e_zz moves P2 = 1 ligands, e_xx two with P2 = -1/2."""
    q, R = -2.0, 2.3
    coupling = strain_coupling(octahedron(q, R), k=(2,), **UNIT)
    unit = COULOMB * q / R**3
    assert coupling["zz"]["B20"] == pytest.approx(6 * unit, rel=1e-6)
    assert coupling["xx"]["B20"] == pytest.approx(-3 * unit, rel=1e-6)
    assert coupling["zz"]["B20"] - coupling["xx"]["B20"] == pytest.approx(9 * unit, rel=1e-6)
    assert coupling["yy"]["B20"] == pytest.approx(coupling["xx"]["B20"], rel=1e-9)


def test_strain_coupling_transforms_with_the_environment():
    """Rotating ligands and strain together rotates the change of the field."""
    env = random_env()
    R = Rotation.from_euler("zyz", [0.4, 1.1, -0.7]).as_matrix()
    e = np.random.default_rng(1).normal(size=(3, 3))
    e = e + e.T
    before = strain_field(strain_coupling(env), e)
    after = strain_field(strain_coupling(env.rotated(R)), R @ e @ R.T)
    expected = rotate(before, R)
    all_close(after, expected, 1e-6 * max(abs(v) for v in expected.values()))


def test_strain_field_uses_tensor_shears():
    """A pure shear e_xy equals the principal strains +-e_xy at 45 degrees."""
    env = random_env(5)
    R = Rotation.from_euler("z", np.pi / 4).as_matrix()
    shear = np.array([[0, 1e-3, 0], [1e-3, 0, 0], [0, 0, 0]])
    direct = strain_field(strain_coupling(env), shear)
    turned = env.rotated(R.T)                       # principal axes of the shear become x, y
    principal = strain_field(strain_coupling(turned), np.diag([1e-3, -1e-3, 0]))
    all_close(direct, rotate(principal, R), 1e-6)


def test_internal_displacements_add():
    env = random_env(2)
    move = np.random.default_rng(0).normal(size=env.vectors.shape)
    plain = strain_coupling(env)
    moved = strain_coupling(env, internal={"xy": move})
    all_close(plain["xx"], moved["xx"], 1e-9)
    u = env.vectors[:, [1, 0, 2]] * [1, 1, 0]
    step = 1e-5
    numeric = {n: (v - point_charge_field(Environment(env.vectors - step * (u + move),
                                                      env.charges, ion=env.ion))[n])
               / (2 * step)
               for n, v in point_charge_field(Environment(env.vectors + step * (u + move),
                                                          env.charges, ion=env.ion)).items()}
    all_close(moved["xy"], numeric, 1e-4 * max(abs(v) for v in numeric.values()))
    with pytest.raises(ValueError, match="unknown strain"):
        strain_coupling(env, internal={"zx": move})


def test_inverted_site_has_the_same_strain_response():
    env = random_env(4)
    a, b = strain_coupling(env), strain_coupling(env.rotated(-np.eye(3)))
    for c in COMPONENTS:
        all_close(a[c], b[c], 1e-6 * max(abs(v) for v in a[c].values()))


# ---------------------------------------------------------------- stress

def isotropic_compliance(young, poisson):
    s = np.zeros((6, 6))
    s[:3, :3] = -poisson / young
    s[np.arange(3), np.arange(3)] = 1 / young
    s[3:, 3:] = np.eye(3) * 2 * (1 + poisson) / young
    return s


def test_rotated_isotropic_solid():
    """An isotropic compliance commutes with rotations only with the right Voigt factors."""
    s = isotropic_compliance(120.0, 0.3)
    stress = np.array([[1.0, 0.4, -0.2], [0.4, -0.5, 0.7], [-0.2, 0.7, 0.3]])
    R = Rotation.from_euler("zyz", [0.3, 0.9, 1.7]).as_matrix()
    e = strain_from_stress(stress, s)
    assert np.allclose(strain_from_stress(R @ stress @ R.T, s), R @ e @ R.T, rtol=0, atol=1e-14)
    expected = (1.3 * stress - 0.3 * np.trace(stress) * np.eye(3)) / 120.0       # Hooke
    assert np.allclose(e, expected, rtol=0, atol=1e-14)


def test_cubic_closed_forms():
    c11, c12, c44 = 333.0, 111.0, 115.0                        # any cubic stiffnesses, GPa
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = c12
    stiffness[np.arange(3), np.arange(3)] = c11
    stiffness[3:, 3:] = c44 * np.eye(3)
    s = np.linalg.inv(stiffness)
    bulk = (c11 + 2 * c12) / 3
    assert np.allclose(strain_from_stress(-2.0 * np.eye(3), s), 2.0 / (-3 * bulk) * np.eye(3),
                       rtol=0, atol=1e-15)                    # strains are about 0.01
    shear = strain_from_stress([0, 0, 0, 0, 0, 1.5], s)
    assert shear[0, 1] == shear[1, 0] == pytest.approx(1.5 / (2 * c44))
    assert np.abs(shear).sum() == pytest.approx(2 * shear[0, 1])
    with pytest.raises(ValueError, match="symmetric"):
        strain_from_stress([[0, 1, 0], [0, 0, 0], [0, 0, 0]], s)


# ---------------------------------------------------------------- electric field

def test_electric_operator_units_and_sign():
    """H = +e E.D: D in cm and E in V/m, with e V / (h c) = 8065.54 cm^-1."""
    ion = Ion("Yb3+", basis="multiplet")
    from starkfield.optical import dipole_operator
    E = np.array([3.0, -1.0, 2.0])
    h = electric_operator(ion, ODD, E, local_field=2.0)
    ev = sc.e / (sc.h * sc.c * 100)
    assert ev == pytest.approx(8065.544, abs=1e-3)
    expected = 2.0 * ev * 0.01 * np.tensordot(E, dipole_operator(ion, ODD), 1)     # D in m
    assert np.allclose(h, expected, rtol=1e-12, atol=0)
    assert np.allclose(h, h.conj().T, rtol=0, atol=1e-12 * np.abs(h).max())


def test_no_linear_stark_shift_without_odd_parameters():
    scheme = Hamiltonian(Ion("Pr3+", basis="multiplet"), "D2d").solve({"B20": 300.0})
    first, second = level_response(scheme, electric_operator(scheme.ion, {}, [0, 0, 1e6]))
    assert all(np.abs(a).max() == 0 for a in first + second)


def test_centrosymmetric_site_allows_no_dipole():
    assert intensity_basis("Oh") == {}
    with pytest.raises(ValueError, match="site symmetry"):
        electric_operator(Ion("Yb3+", basis="multiplet"), {"A232": 1e-11}, [0, 0, 1], group="Oh")
    odd = point_charge_field(octahedron(), k=(1, 3, 5, 7), **UNIT)          # the odd field
    assert max((abs(v) for v in odd.values()), default=0) < 1e-6


def test_inversion_partners_have_opposite_stark_shifts():
    env = random_env(6)
    here = point_charge_field(env, k=(1, 3, 5, 7), **UNIT)
    there = point_charge_field(env.rotated(-np.eye(3)), k=(1, 3, 5, 7), **UNIT)
    all_close(there, {n: -v for n, v in here.items()}, 1e-9 * max(map(abs, here.values())))
    ion = Ion("Pr3+", basis="multiplet")
    scheme = Hamiltonian(ion).solve(point_charge_field(env, ion="Pr3+"))
    E = [1e6, 2e6, -5e5]
    plus = level_response(scheme, electric_operator(ion, ODD, E))[0]
    minus = level_response(scheme, electric_operator(ion, {n: -v for n, v in ODD.items()}, E))[0]
    assert max(np.abs(a).max() for a in plus) > 1e-4
    assert np.allclose(np.concatenate(plus), -np.concatenate(minus), rtol=0, atol=1e-12)


# ---------------------------------------------------------------- levels

def test_kramers_doublets_shift_but_do_not_split():
    env = random_env()
    ion = Ion("Er3+", basis="multiplet")
    scheme = Hamiltonian(ion).solve(point_charge_field(env))
    for V in (strain_coupling(env)["xz"], electric_operator(ion, ODD, [1e6, 1e6, 1e6])):
        first, second = level_response(scheme, V)
        scale = max(np.abs(a).max() for a in first)
        assert scale > 1e-5
        assert all(np.ptp(a) < 1e-9 * scale for a in first)
        assert all(np.ptp(b) < 1e-7 * np.abs(b).max() for b in second)


@pytest.mark.parametrize("ion", ["Pr3+", "Yb3+"])
def test_first_and_second_order_against_differences(ion):
    ham = Hamiltonian(Ion(ion, basis="multiplet"), "D2d")
    params = {"B20": 300.0, "B40": -400.0, "B44": -700.0}
    V = {"B20": 40.0, "B22": 25.0, "B43": 30.0, "B66i": 10.0, "B21": 15.0}
    scheme = ham.solve(params)
    first, second = level_response(scheme, V)
    h = 1e-3
    zero = perturbed(ham, params, {}).states
    plus = perturbed(ham, params, {n: h * v for n, v in V.items()}).states
    minus = perturbed(ham, params, {n: -h * v for n, v in V.items()}).states
    a, b = np.concatenate(first), np.concatenate(second)
    start = 0
    for d in scheme.degeneracy:                        # states of one level, in either order
        i = slice(start, start + d)
        start += d
        for sign, exact in ((1, plus), (-1, minus)):
            model = np.sort(zero[i] + sign * h * a[i] + h**2 * b[i])
            # third order (h^3 V^3 / gap^2) is below 1e-8 cm^-1, second order about 1e-5
            assert np.allclose(exact[i], model, rtol=0, atol=1e-7)


def test_perturbed_takes_a_matrix_and_tied_parameters():
    ham = Hamiltonian(Ion("Yb3+", basis="multiplet"), "Oh")
    params = {"B40": 200.0, "B60": 30.0}
    levels = perturbed(ham, params, {}).states
    assert np.allclose(levels, ham.solve(params).states, rtol=0, atol=1e-9)
    V = electric_operator(ham.ion, ODD, [1e7, 0, 0])
    direct = np.linalg.eigvalsh(ham.matrix(params) + V)
    assert np.allclose(perturbed(ham, params, V).states, direct, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="time-even"):
        perturbed(ham, params, ham.ion.operator("Jz").toarray())


def test_second_order_where_first_order_vanishes():
    """Odd q does not split an S4 non-Kramers doublet in first order, but its two states are
    coupled through the other levels: the second-order matrix has to be diagonalised."""
    ham = Hamiltonian(Ion("Ho3+", basis="multiplet"), "S4")
    params = {"B20": 410.0, "B40": -615.0, "B44": 787.0, "B60": -27.0, "B64": 640.0}
    scheme = ham.solve(params)
    V = {"B21": 30.0, "B21i": 17.0, "B43": 40.0, "B43i": -23.0}
    first, second = level_response(scheme, V)
    i = int(np.flatnonzero(scheme.degeneracy == 2)[0])
    assert np.abs(first[i]).max() < 1e-9 and np.ptp(second[i]) > 1.0
    h = 1e-3
    exact = perturbed(ham, params, {n: h * v for n, v in V.items()})
    start = int(scheme.degeneracy[:i].sum())
    shift = (exact.states[start:start + 2] - scheme.states[start:start + 2]) / h**2
    assert np.allclose(shift, np.sort(second[i]), rtol=0, atol=2e-3 * np.abs(second[i]).max())


# ---------------------------------------------------------------- g values

def g_numeric(ham, params, V, levels, h=1e-4):
    out = []
    for sign in (1, -1):
        scheme = perturbed(ham, params, {n: sign * h * v for n, v in V.items()})
        out.append(scheme.g_tensor(*levels).G)
    return (out[0] - out[1]) / (2 * h)


def test_g_response_of_a_kramers_doublet():
    ham = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
    V = {"B20": 40.0, "B22": 25.0, "B21": 15.0, "B43i": 30.0, "B44i": 20.0}
    scheme = ham.solve(AYB)
    for i in (0, 2):
        analytic = g_response(scheme, V, i)
        assert np.abs(analytic).max() > 1e-2
        assert np.allclose(analytic, g_numeric(ham, AYB, V, (i,)), rtol=0, atol=1e-6)


def test_g_response_of_a_non_kramers_doublet():
    """V splits the doublet; the pair is then two singlets with the same g g^T to first order."""
    ham = Hamiltonian(Ion("Ho3+", basis="multiplet"), "S4")
    params = {"B20": 410.0, "B40": -615.0, "B44": 787.0, "B60": -27.0, "B64": 640.0}
    scheme = ham.solve(params)
    i = int(np.flatnonzero(scheme.degeneracy == 2)[0])
    V = {"B22": 25.0, "B20": 40.0}
    analytic = g_response(scheme, V, i)
    split = perturbed(ham, params, {n: 1e-4 * v for n, v in V.items()})
    pair = [j for j in range(len(split))
            if np.sum(np.abs(scheme.states_of(i).conj().T @ split.states_of(j)) ** 2) > 0.5]
    assert len(pair) == 2 and np.abs(analytic).max() > 1e-2
    assert np.allclose(analytic, g_numeric(ham, params, V, pair), rtol=0, atol=1e-5)


# ---------------------------------------------------------------- spin transitions

def test_clock_transition_against_direct_diagonalisation():
    """171Yb in an axial field at B = 0: the transition between the two singlets, against the
    derivative of the diagonalisation of all electron x nucleus states."""
    ham = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
    V = {"B20": 40.0, "B44": 25.0}
    scheme = ham.solve(AYB)
    energies = hyperfine_levels(scheme, "171Yb", [0]).energies
    singlets = [n for n in range(4) if np.sum(np.abs(energies - energies[n]) < 1e-6) == 1]
    assert len(singlets) == 2
    lower, upper = singlets

    def exact(lam):
        moved = perturbed(ham, AYB, {n: lam * v for n, v in V.items()})
        e = hyperfine_levels(moved, "171Yb", [0], method="full").energies
        return e[upper] - e[lower]

    h = 1e-3
    direct = (exact(h) - exact(-h)) / (2 * h)
    value = transition_response(ham, AYB, V, "171Yb", [0], lower, upper)
    assert abs(value) > 1e-3                                               # GHz per unit
    # second-order folding against full diagonalisation: third order in A / splitting
    assert value == pytest.approx(direct, rel=1e-4)


def test_transition_response_guards():
    ham = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
    energies = hyperfine_levels(ham.solve(AYB), "171Yb", [0]).energies
    pair = [n for n in range(4) if np.sum(np.abs(energies - energies[n]) < 1e-6) == 2]
    with pytest.raises(ValueError, match="degenerate"):
        transition_response(ham, AYB, {"B20": 1.0}, "171Yb", [0], pair[0], pair[1])
    assert transition_response(ham, AYB, {}, "171Yb", [0], 0, 3, B=[0, 0, 0.1]) == 0.0


@pytest.mark.parametrize("V, B, pair, step, message", [
    # at 1e-7 T the pair is split by less than V mixes it
    ({"B22": 1.0, "B20": 0.3}, 1e-7, (0, 1), 1e-2, "cannot be followed"),
    # steps of 10 cm^-1 against splittings of 100 cm^-1: not linear enough
    ({"B20": 40.0, "B44": 25.0}, 0.0, (0, 3), 10.0, "two steps disagree"),
    # steps far above the splittings: the doublet is spread over all others
    ({"B21": 1.0}, 0.0, (0, 3), 1e3, "mixes strongly")])
def test_transition_response_refuses(V, B, pair, step, message):
    ham = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
    with pytest.raises(ValueError, match=message):
        transition_response(ham, AYB, V, "171Yb", [0], *pair, B=[0, 0, B], step=step)


# ---------------------------------------------------------------- literature

PRCL3 = """data_PrCl3
_cell_length_a 7.417
_cell_length_b 7.417
_cell_length_c 4.272
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_symmetry_space_group_name_Hall '-P 6c'
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
-y,x-y,z
-x+y,-x,z
-x,-y,z+1/2
y,-x+y,z+1/2
x-y,x,z+1/2
-x,-y,-z
y,-x+y,-z
x-y,x,-z
x,y,-z+1/2
-y,x-y,-z+1/2
-x+y,-x,-z+1/2
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Pr1 Pr 0.3333333 0.6666667 0.25
Cl1 Cl 0.3883 0.3037 0.25
"""


def test_point_charges_against_pr_in_lacl3(tmp_path):
    """Point charges against the fitted field of Pr3+:LaCl3: signs, and rank 6 within 10x.

    Structure: not LaCl3 itself. It is the UCl3-type framework of Pr1.29Cl3 ("PrCl2.3"), G. Meyer,
    T. Schleid, K. Kraemer, J. Less-Common Met. 149, 67 (1989), COD 1530415, without the partly
    occupied site on the channel axis. The LaCl3 cell, a = 7.4779 and c = 4.3745 angstrom (B.
    Morosin, J. Chem. Phys. 49, 3007 (1968), as quoted by Wikipedia), with the same x, y would
    give B20 +3 %, B40 -16 %, B60 -5 %, |B66| -7 %: no sign or conclusion changes.
    Fit: T. Troester and W. B. Holzapfel, Phys. Rev. B 66, 075114 (2002), Table II, 4f2 only.

    Pressure is not tested. In that fit (Fig. 3, triangles, read from the figure) |B20| and |B40|
    fall between 0 and 8 GPa, while point charges with isotropic compression make every |B^k|
    grow.
    """
    path = tmp_path / "PrCl3.cif"
    path.write_text(PRCL3)
    env = read_cif(path).environment("Pr1", rmax=3.2, charges={"Cl": -1.0})
    assert len(env.vectors) == 9
    field = point_charge_field(env, ion="Pr3+")
    measured = {"B20": 106.5, "B40": -328.1, "B60": -659.2, "B66": 452.2}
    for name in ("B20", "B40", "B60"):
        assert np.sign(field[name]) == np.sign(measured[name])
    # the sign of B66 depends on the choice of x; the order of magnitude is what point
    # charges give
    six = [abs(complex(field.get("B66", 0), field.get("B66i", 0))), abs(field["B60"])]
    assert all(0.1 < x / abs(measured[n]) < 10 for x, n in zip(six, ("B66", "B60")))
