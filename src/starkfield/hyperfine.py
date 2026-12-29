"""Electro-nuclear (hyperfine) levels, spin Hamiltonians and ZEFOZ points.

Hamiltonian of one nucleus (spin I, moment mu in mu_N, quadrupole moment Q) in an open l^n shell:

    H = H_CF + mu_B B.(k L + g_s S) - g_n mu_N B.I                       g_n = mu/I
      + a_l (N - kappa S).I                                              magnetic hyperfine
      - e^2 Q <r^-3> (1 - R_Q) / (4 pi eps0 I(2I-1)) sum_q (-1)^q C^2_-q [I]_q    open shell
      - Q (1 - gamma_inf) / (I(2I-1) <r^2> (1 - sigma_2)) sum_q B^2_q [I]_q       lattice

with a_l = (mu_0/4 pi) 2 mu_B mu_N g_n <r^-3> and N = sum_i l_i - s_i + 3 r_i (r_i.s_i)
= L - sqrt(10) sum_i (s C^2)^(1)_i. [I]_q is the rank-2 tensor of I, [I]_0 = (3 I_z^2 - I(I+1))/2.
kappa > 0 is the core polarisation (a contact field opposite to that of a bare s electron). See
A. Abragam and B. Bleaney, *Electron Paramagnetic Resonance of Transition Ions* (1970). The
diamagnetic term is left out.

The default has no lattice term (no gamma_inf, no lattice). Its Q then comes from the open shell
and the second-order terms alone and can have the wrong sign: for 167Er3+ in CaWO4 the measured
Q_zz is -3.36 MHz (arXiv:2601.16362, p. 4), while the default with a published crystal field gives
a positive value several times as large. A warning says so.

The orbital reduction factor k acts on the moment alone: the Zeeman term, g values, magnetisation,
neutron and magnetic-dipole light intensities and EPR. N takes no k: the orbital hyperfine term has
its own radial factor <r^-3>, which ``r3`` scales, and the k of the Zeeman term is not the same
number.

The lattice term follows from H_CF: B^2_q is the energy of an electron (charge -e) in the potential
of the surroundings, so a nucleus of positive charge sees the opposite sign. It assumes that B^2_q
is purely electrostatic, which measured parameters are only roughly.

Units: energies in GHz (E/h), fields in tesla. So first field derivatives are in GHz/T = MHz/mT,
second derivatives in GHz/T^2 = kHz/mT^2. ``constants.GHZ`` converts to cm^-1.
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from importlib.resources import files
from math import pi, sqrt

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import least_squares

from .constants import A0_ANGSTROM, C_SI, E_SI, GHZ, H_SI, MU_0, MU_B, MU_B_SI, MU_N
from .levels import finite_vector, rounding
from .magnetism import zeeman_operators
from .radial import radial_integrals
from .shell import reduced_c

__all__ = ["isotope", "hyperfine_levels", "spin_hamiltonian", "SpinSystem", "find_zefoz"]

log = logging.getLogger(__name__)

_BOHR3 = (A0_ANGSTROM * 1e-10) ** 3                                          # m^3
#: a_l / (g_n <r^-3>) in GHz, <r^-3> in a0^-3.
_MAGNETIC = MU_0 / (4 * pi) * 2 * MU_B_SI * (MU_N / GHZ) / _BOHR3
#: e^2 / (4 pi eps0) x barn / a0^3 in GHz.
_ELECTRIC = E_SI**2 * MU_0 * C_SI**2 / (4 * pi) * 1e-28 / _BOHR3 / H_SI / 1e9
_BARN_ANGSTROM2 = 1e-8
_MU_B, _MU_N = MU_B / GHZ, MU_N / GHZ                                        # GHz/T

# <r^-3> of the trivalent lanthanides in a0^-3: B. R. Judd and I. Lindgren, report UCRL-9188 (1960),
# Table VI (https://escholarship.org/uc/item/3vt5s5p2); the report became Phys. Rev. 122, 1802
# (1961). Derived from spin-orbit constants. tests/test_hyperfine.py compares the resulting A_J with
# measured ones.
_R_MINUS_3 = {"Ce3+": 3.64, "Pr3+": 4.24, "Nd3+": 4.83, "Pm3+": 5.42, "Sm3+": 6.02, "Eu3+": 6.64,
              "Gd3+": 7.27, "Tb3+": 7.92, "Dy3+": 8.60, "Ho3+": 9.32, "Er3+": 10.10,
              "Tm3+": 10.95, "Yb3+": 11.89}


# ---------------------------------------------------------------- nuclei

@dataclass(frozen=True)
class Isotope:
    """Nuclear spin I, magnetic moment mu (mu_N), quadrupole moment Q (barn), natural abundance."""

    name: str
    I: float
    mu: float
    Q: float = 0.0
    abundance: float = 0.0

    def __post_init__(self):
        _check_spin(self.I)
        if not (np.isfinite(self.mu) and np.isfinite(self.Q)):
            raise ValueError("mu and Q must be finite")

    @property
    def g_n(self) -> float:
        """Nuclear g factor mu/I, zero for I = 0."""
        return self.mu / self.I if self.I else 0.0


@lru_cache(maxsize=None)
def _isotopes() -> dict[str, Isotope]:
    text = (files(__package__) / "data" / "isotopes.json").read_text(encoding="utf-8")
    return {e["isotope"]: Isotope(e["isotope"], e["I"], e["mu"], e["Q"], e["abundance"])
            for e in json.loads(text)["isotopes"]}


def isotope(name: str) -> Isotope:
    """Nuclear data of an isotope; sources are listed in ``data/isotopes.json``.

    >>> isotope("167Er").I, isotope("167Er").mu
    (3.5, -0.5623)
    """
    if name not in _isotopes():
        raise ValueError(f"unknown isotope {name!r}; available: {', '.join(_isotopes())}")
    return _isotopes()[name]


def _check_spin(j) -> None:
    if not (np.isfinite(j) and j >= 0 and float(2 * j).is_integer()):
        raise ValueError(f"a nuclear spin is 0, 1/2, 1, 3/2, ..., not {j}")


def _tensor(value, name: str, shape=(3, 3)) -> np.ndarray:
    """A real tensor of finite numbers, zero for None."""
    if value is None:
        return np.zeros(shape)
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    tensor = np.asarray(value, float)
    if tensor.shape != shape or not np.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite and of shape {shape}")
    return tensor


def _spin(j: float) -> np.ndarray:
    """(J_x, J_y, J_z) for spin j, m ascending."""
    m = np.arange(round(2 * j) + 1) - j
    plus = np.diag(np.sqrt(j * (j + 1) - m[:-1] * (m[:-1] + 1)), -1).astype(complex)
    return np.array([(plus + plus.T) / 2, (plus - plus.T) / 2j, np.diag(m)])


def _nuclear_tensor(spin: np.ndarray) -> list[np.ndarray]:
    """[I]_q for q = 0, 1, 2 (then [I]_-q = (-1)^q [I]_q^+)."""
    ix, iy, iz = spin
    plus, square = ix + 1j * iy, ix @ ix + iy @ iy + iz @ iz
    return [(3 * iz @ iz - square) / 2, -sqrt(3 / 8) * (iz @ plus + plus @ iz),
            sqrt(3 / 8) * plus @ plus]


def _hermitian_parts(m):
    """X, Y with m = X + iY, both Hermitian."""
    return (m + m.conj().T) / 2, (m - m.conj().T) / 2j


# ---------------------------------------------------------------- couplings

def _n_operator(ion) -> list:
    """[N_x, N_y, N_z], N = sum_i l - s + 3 r(r.s), sparse, in the basis of the ion."""
    c = reduced_c(ion.l, 2)
    minus, zero, plus = (c * ion.W(1, 2, 1, q) for q in (-1, 0, 1))      # sqrt(10) (s C^2)^(1)_q
    dipolar = [(minus - plus) / sqrt(2), 1j / sqrt(2) * (minus + plus), zero]
    return [ion.operator("L" + a) - d for a, d in zip("xyz", dipolar)]


@dataclass(frozen=True, eq=False)
class _Couplings:
    """H - H_CF = sum_t E_t K_t + K_0 + sum_a B_a (Z_a - g_n mu_N I_a), in GHz.

    ``terms`` are the pairs (E_t, K_t) of Hermitian electronic (ion basis) and nuclear matrices.
    """

    terms: list
    nuclear: np.ndarray
    zeeman: list
    nuclear_zeeman: np.ndarray


def _couplings(scheme, nucleus: Isotope, r3=None, kappa=0.0, R_Q=0.0, gamma_inf=None,
               lattice=None) -> _Couplings:
    ion, spin = scheme.ion, _spin(nucleus.I)
    if r3 is None:
        if ion.name not in _R_MINUS_3:
            raise ValueError(f"no tabulated <r^-3> for {ion.name}; give r3 in a0^-3")
        r3 = _R_MINUS_3[ion.name]
    a_l = _MAGNETIC * nucleus.g_n * r3
    terms = [(a_l * (n - kappa * ion.operator("S" + a)), i)
             for n, a, i in zip(_n_operator(ion), "xyz", spin) if a_l]
    static = np.zeros_like(spin[0])
    if nucleus.I >= 1:
        tensor = _nuclear_tensor(spin)
        unit = nucleus.Q / (nucleus.I * (2 * nucleus.I - 1))
        shell = -_ELECTRIC * r3 * (1 - R_Q) * unit
        terms.append((shell * ion.C(2, 0), tensor[0]))
        for q in (1, 2):         # (-1)^q (C_-q [I]_q + C_q [I]_-q) = 2 (Re C Re [I] + Im C Im [I])
            pairs = zip(_hermitian_parts(ion.C(2, q)), _hermitian_parts(tensor[q]))
            terms += [(2 * shell * electron, nuclear) for electron, nuclear in pairs]
        static = static + _lattice(scheme, unit, tensor, spin, gamma_inf, lattice)
    zeeman = [_MU_B * z for z in zeeman_operators(ion, scheme.k)]
    return _Couplings(terms, static, zeeman, -nucleus.g_n * _MU_N * spin)


def _lattice(scheme, unit, tensor, spin, gamma_inf, lattice):
    """Quadrupole coupling to the surroundings: from B^2_q, or I.P.I from a given tensor (GHz)."""
    if lattice is not None:
        if gamma_inf is not None:
            raise ValueError("give either gamma_inf or lattice, not both")
        p = np.asarray(lattice, float)
        if p.shape != (3, 3) or not np.allclose(p, p.T):
            raise ValueError("lattice must be a symmetric 3 x 3 tensor in GHz")
        return np.einsum("ab,aij,bjk->ik", p, spin, spin)
    if gamma_inf is None:
        return 0.0
    r2 = radial_integrals(scheme.ion.name, shielded=True)[2]             # <r^2>(1 - sigma_2)
    p = scheme.params
    out = p.get("B20", 0.0) * tensor[0]
    for q in (1, 2):
        part = complex(p.get(f"B2{q}", 0.0), p.get(f"B2{q}i", 0.0)) * tensor[q]
        out = out + part + part.conj().T
    return -unit * _BARN_ANGSTROM2 * (1 - gamma_inf) / r2 / GHZ * out


# ---------------------------------------------------------------- spin systems

@dataclass(frozen=True, eq=False)
class Transition:
    """Frequency (GHz), gradient (GHz/T = MHz/mT) and curvature d2f/dB_a dB_b (GHz/T^2) at B (T)."""

    lower: int
    upper: int
    B: np.ndarray
    frequency: float
    gradient: np.ndarray
    curvature: np.ndarray

    def __repr__(self) -> str:
        slope, bend = np.linalg.norm(self.gradient), np.linalg.eigvalsh(self.curvature)
        return (f"Transition({self.lower} -> {self.upper} at B = {np.round(self.B, 6)} T: "
                f"{self.frequency:.6f} GHz, |gradient| {slope:.3g} GHz/T, "
                f"curvatures {np.array2string(bend, precision=4)} GHz/T^2)")

    def sensitivity(self, dB: float) -> float:
        """Upper bound on the shift (GHz) for any field change of size dB (T), to second order.

        |gradient| dB + max|curvature eigenvalue| dB^2 / 2.
        """
        bend = np.abs(np.linalg.eigvalsh(self.curvature)).max()
        return float(np.linalg.norm(self.gradient) * abs(dB) + bend * dB**2 / 2)


class SpinSystem:
    """H(B) = H0 + sum_a B_a H1[a] + sum_ab B_a B_b H2[a][b], in GHz and tesla.

    H0 and the three H1 are Hermitian matrices, dense or sparse; H2 (optional) is a dense array of
    shape (3, 3, n, n), symmetric in a and b. Levels are numbered from 0 by ascending energy at the
    field in question. Build one from g, A and Q tensors with :meth:`from_tensors`.
    """

    def __init__(self, H0, H1, H2=None, near=None):
        self.H0, self.H1, self.H2 = H0, list(H1), H2
        self._near, self._told = near, 0.0            # levels left out, error already told (GHz)
        self.dim = H0.shape[0]
        if len(self.H1) != 3 or any(h.shape != (self.dim, self.dim) for h in (H0, *self.H1)):
            raise ValueError("need H0 and three H1 matrices of the same size")

    def __repr__(self) -> str:
        return f"SpinSystem({self.dim} states)"

    @classmethod
    def from_tensors(cls, g=None, A=None, I: float = 0.0, Q=None, g_n=0.0, splitting=None,
                     quadratic=None, quadratic_spin=None) -> SpinSystem:
        """H = mu_B B.g.S + D.S + I.A.S + I.Q.I - mu_N B.g_n.I + B.X.B + B.Y.B.S, S = 1/2.

        First index of g (field) and A (nuclear spin): laboratory axes; second: axes of S.
        A, Q (symmetric), splitting D (a vector) in GHz; g_n is a number or a tensor; ``quadratic`` X
        (3, 3) and ``quadratic_spin`` Y (3, 3, 3) in GHz/T^2, the term being
        sum_abc B_a B_b Y_abc S_c. ``g=None`` with A, D and Y also None is an electronic singlet.
        States are |m_S> x |m_I>, m ascending. Papers that write S.A.I use the transposed A.

        >>> yb = SpinSystem.from_tensors(g=2 * np.eye(3), A=3.0 * np.eye(3), I=0.5)
        >>> yb.levels().round(6).tolist()
        [-2.25, 0.75, 0.75, 0.75]
        """
        _check_spin(I)
        singlet = all(t is None for t in (g, A, splitting, quadratic_spin))
        s = np.zeros((3, 1, 1)) if singlet else _spin(0.5)
        nuclear = _spin(I)
        one_s, one_i = np.eye(s.shape[1]), np.eye(nuclear.shape[1])
        g, A, Q = _tensor(g, "g"), _tensor(A, "A"), _tensor(Q, "Q")
        if np.abs(Q - Q.T).max() > 1e-6 * np.abs(Q).max():
            raise ValueError("Q must be symmetric")
        g_n = _tensor(g_n * np.eye(3) if np.ndim(g_n) == 0 else g_n, "g_n")
        d = _tensor(splitting, "splitting", (3,))
        h0 = (np.kron(np.tensordot(d, s, 1), one_i)
              + sum(np.kron(np.tensordot(A[a], s, 1), nuclear[a]) for a in range(3))
              + np.kron(one_s, np.einsum("ab,aij,bjk->ik", Q, nuclear, nuclear)))
        h1 = [_MU_B * np.kron(np.tensordot(g[a], s, 1), one_i)
              - _MU_N * np.kron(one_s, np.tensordot(g_n[a], nuclear, 1)) for a in range(3)]
        h2 = None
        if quadratic is not None or quadratic_spin is not None:
            X = _tensor(quadratic, "quadratic")
            Y = _tensor(quadratic_spin, "quadratic_spin", (3, 3, 3))
            h2 = (np.multiply.outer(X, np.eye(len(h0)))
                  + np.array([[np.kron(np.tensordot(y, s, 1), one_i) for y in row] for row in Y]))
            h2 = (h2 + h2.transpose(1, 0, 2, 3)) / 2
        return cls(h0, h1, h2)

    def _check(self, fields, energies) -> None:
        """Say what the levels left out can do at the worst of these fields, with the energies there;
        again only where it is ten times as much, or where second order does not hold."""
        if self._near is None:
            return
        error, doubt = max((self._near.doubt(b, np.ptp(e)) for b, e in zip(fields, energies)),
                           key=lambda one: one[0], default=(0.0, ""))
        if doubt and error > 10 * self._told:
            self._told = error
            _tell(doubt)

    def hamiltonian(self, B=(0.0, 0.0, 0.0)) -> np.ndarray:
        """Dense H(B) in GHz."""
        B = _field(B)
        h = self.H0 + sum((b * h1 for b, h1 in zip(B, self.H1) if b), 0 * self.H1[0])
        h = h.toarray() if sparse.issparse(h) else np.asarray(h)
        return h if self.H2 is None else h + np.einsum("a,b,abij->ij", B, B, self.H2)

    def levels(self, B=(0.0, 0.0, 0.0)) -> np.ndarray:
        """Energies in GHz, ascending."""
        energies = self._energies(B)
        self._check([B], [energies])
        return energies

    def _energies(self, B) -> np.ndarray:
        return eigh(self.hamiltonian(B), eigvals_only=True, overwrite_a=True)

    def transition(self, lower: int, upper: int, B=(0.0, 0.0, 0.0)) -> Transition:
        """Frequency E_upper - E_lower with its first and second field derivatives.

        Hellmann-Feynman and second-order perturbation theory, exact at the field given:
        dE_n/dB_a = <n|D_a|n>, D_a = dH/dB_a, and d2E_n/dB_a dB_b = 2 <n|H2_ab|n>
        + 2 Re sum_m <n|D_a|m><m|D_b|n>/(E_n - E_m). ``ValueError`` if a level is degenerate at B,
        where these derivatives do not exist.
        """
        out, energies = self._transition(lower, upper, _field(B))
        self._check([out.B], [energies])
        return out

    def _transition(self, lower, upper, B) -> tuple[Transition, np.ndarray]:
        """(the transition, all energies at B), without a word about the levels left out."""
        lower, upper = (range(self.dim)[n] for n in (lower, upper))
        energies, vectors = eigh(self.hamiltonian(B), overwrite_a=True)
        (g0, c0), (g1, c1) = (self._derivatives(n, B, energies, vectors) for n in (lower, upper))
        frequency = float(energies[upper] - energies[lower])
        return Transition(lower, upper, B, frequency, g1 - g0, c1 - c0), energies

    def _derivatives(self, n, B, energies, vectors):
        gap = energies[n] - energies
        gap[n] = np.inf
        if np.abs(gap).min() <= rounding(energies):
            raise ValueError(f"level {n} is degenerate at B = {B} T; its derivatives are undefined")
        state = vectors[:, n]
        images = np.array([h @ state for h in self.H1])
        curvature = np.zeros((3, 3))
        if self.H2 is not None:
            h2 = np.einsum("abij,j->abi", self.H2, state)
            images = images + 2 * np.einsum("b,abi->ai", B, h2)
            curvature += 2 * np.einsum("i,abi->ab", state.conj(), h2).real
        elements = images @ vectors.conj()                                    # <m|D_a|n>
        curvature += 2 * np.real((elements.conj() / gap) @ elements.T)
        return elements[:, n].real, curvature


def _field(B) -> np.ndarray:
    return finite_vector(B, "B (tesla)")


# ---------------------------------------------------------------- levels of an ion

@dataclass(frozen=True, eq=False)
class HyperfineLevels:
    """Electro-nuclear levels that belong to a group of crystal-field levels.

    ``energies`` (GHz) are relative to the crystal-field energy of the lowest level of the group,
    ascending; shape (n,) or (n_fields, n). ``system`` is the underlying :class:`SpinSystem`, whose
    numbering also counts the other levels in the space. For method "truncated":

    ``growth`` : largest change of an energy (GHz) when the number of extra crystal-field levels is
        doubled, after removing the mean change of the group (an optical, not a hyperfine, shift).
    ``remainder`` : the same for all levels left out, estimated by second-order perturbation. This
        is the better error estimate; ``growth`` misses contributions from far levels.
    Both are 0 for "full" and None for "second-order". They compare with all levels of the scheme. If
    the scheme was itself truncated (``Hamiltonian(..., truncate=...)``), they do not contain the
    effect of the missing levels: both are then None for "full", and a warning is logged for every
    method.
    """

    isotope: Isotope
    levels: tuple
    method: str
    B: np.ndarray
    energies: np.ndarray
    system: SpinSystem
    growth: float | None
    remainder: float | None

    def __repr__(self) -> str:
        out = (f"HyperfineLevels({self.isotope.name}, crystal-field levels {self.levels}, "
               f"{self.method}, {self.energies.shape[-1]} levels in {self.system.dim} states")
        if self.method == "truncated":
            out += f"; growth {self.growth:.2g} GHz, remainder {self.remainder:.2g} GHz"
        return out + ")"


def hyperfine_levels(scheme, isotope, levels: Sequence[int] = (0,), B=(0.0, 0.0, 0.0),
                     method: str = "second-order", extra: int = 10, *, r3: float | None = None,
                     kappa: float = 0.0, R_Q: float = 0.0, gamma_inf: float | None = None,
                     lattice=None) -> HyperfineLevels | dict[str, HyperfineLevels]:
    """Electro-nuclear levels of a group of crystal-field levels.

    Parameters
    ----------
    scheme : zero-field :class:`~starkfield.levels.LevelScheme` with eigenvectors.
    isotope : name ("167Er"), :class:`Isotope`, or a list of these (returns a dict by name).
    levels : indices of the crystal-field levels of the group.
    B : field in tesla, (3,) or (n_fields, 3).
    method : "second-order" treats the group exactly and all other levels by quasi-degenerate
        second-order perturbation in the hyperfine and Zeeman terms (pseudo-quadrupole, enhanced
        nuclear Zeeman and quadratic Zeeman effects). "truncated" diagonalises the group and the
        ``extra`` levels nearest in energy, and reports the convergence. "full" keeps every
        level of the scheme (2912 states for 167Er with basis="full"); exact only if the scheme was
        not truncated.
    r3 : <r^-3> in a0^-3. Default: Judd and Lindgren's values for the trivalent lanthanides.
    kappa : core polarisation, H = a_l (N - kappa S).I.
    R_Q : Sternheimer factor of the open-shell quadrupole term.
    gamma_inf : antishielding factor (negative for antishielding); the lattice quadrupole term
        then follows from B20, B21, B22. Without it there is no lattice term, unless
    lattice : gives it as a tensor P (GHz), H = I.P.I.

    With neither ``gamma_inf`` nor ``lattice``, the quadrupole coupling of a nucleus with I >= 1
    holds the open shell (and the second-order part) only. The lattice part, for rare earths
    usually of opposite sign and as large or larger, is missing, so the default can have the wrong
    sign (167Er3+ in CaWO4: measured Q_zz = -3.36 MHz, arXiv:2601.16362). A warning is logged, once
    per call, unless B20, B21 and B22 are zero, as in a cubic field.

    Second order needs a coupling to the levels outside the group (hyperfine and, at the field, the
    Zeeman terms) that is small against the gap. The coupling counts both the direct one and the one
    through a third level. ``ValueError`` names the levels to add if
    coupling/gap exceeds 0.3. A warning gives the estimated error, once per call for the worst of the
    fields, if coupling/gap is above 0.1, or if the error is above 10 MHz or 5 % of the spread of the
    levels. In 7758 comparisons with method="full" (the three lowest levels of Pr, Nd, Tb, Ho, Er,
    Tm and Yb in random fields of five site groups, one multiplet, 0 to 1 T, coupling/gap below 0.3)
    the largest error without a warning was 9 MHz, and 1.5 % of the spread. Where the error was above
    2 MHz, the estimate was 0.8 times the error or more, typically four times. It is no upper bound:
    it takes the worst level outside, not their sum. It adds sizes, so where terms cancel it warns
    needlessly: 5 % of all cases, up to 30 % for singlets of Tm at 0.5 to 1 T. The error grows as
    the third power of a field: 167Er:Y2SiO5 passes 10 MHz between 0.3 and 0.5 T.

    The orbital reduction factor ``scheme.k`` multiplies L in the magnetic moment only. The
    orbital hyperfine term has its own radial factor <r^-3>, set with ``r3``; k is not applied
    to it.
    """
    options = dict(r3=r3, kappa=kappa, R_Q=R_Q, gamma_inf=gamma_inf, lattice=lattice)
    single = isinstance(isotope, (str, Isotope))
    results = [_levels_of(scheme, one, levels, B, method, extra, options)
               for one in ([isotope] if single else isotope)]
    _warn_open_shell(scheme, [result.isotope for result in results], options)
    return results[0] if single else {result.isotope.name: result for result in results}


def _levels_of(scheme, isotope, levels, B, method, extra, options) -> HyperfineLevels:
    """:func:`hyperfine_levels` of one isotope."""
    if method not in ("second-order", "truncated", "full"):
        raise ValueError("method must be 'second-order', 'truncated' or 'full'")
    nucleus, couplings = _prepare(scheme, isotope, options)
    group = _group(scheme, levels)
    fields = np.atleast_2d(np.asarray(B, float))
    growth = remainder = None
    if method == "second-order":
        system = _second_order_system(scheme, group, couplings)
        for b in fields:
            system._near.refuse(b)
        energies = np.array([system._energies(b) for b in fields])
        system._check(fields, energies)
    else:
        count = len(scheme) if method == "full" else len(group) + max(int(extra), 0)
        space = _nearest(scheme, group, count)
        system, energies, remainder = _in_space(scheme, group, space, couplings, fields)
        growth = 0.0
        if method == "full" and _missing_states(scheme):
            growth = remainder = None                          # not known, and not zero
        if len(space) < len(scheme):
            larger = _nearest(scheme, group, len(group) + 2 * max(int(extra), 1))
            growth = _spread(_in_space(scheme, group, larger, couplings, fields)[1] - energies)
    return HyperfineLevels(nucleus, tuple(group), method, np.asarray(B, float),
                           energies if np.ndim(B) == 2 else energies[0], system, growth, remainder)


def _open_shell_only(scheme, nucleus: Isotope, options) -> bool:
    """The nucleus has a quadrupole coupling and the lattice part that the field gives is left out."""
    if options["gamma_inf"] is not None or options["lattice"] is not None:
        return False
    if nucleus.I < 1 or not nucleus.Q:
        return False
    field = {name: abs(x) for name, x in scheme.params.items() if name.startswith("B")}
    rank2 = max(field.get(name, 0.0) for name in ("B20", "B21", "B21i", "B22", "B22i"))
    return rank2 > 1e-8 * max(field.values(), default=0.0)         # not rounding of a cubic field


#: Start of the warning about a quadrupole tensor without its lattice part; the remedy follows.
_NO_LATTICE = ("%s: the quadrupole tensor holds only the open shell and the second-order part. "
               "The lattice part is missing. For rare earths it usually has the opposite sign "
               "and is as large or larger, so even the sign can be wrong. Compare with a "
               "measured splitting, or ")
#: What was already warned about inside :func:`_say_once` (nuclei, close levels), None outside.
_said: ContextVar[set | None] = ContextVar("starkfield_said", default=None)


@contextmanager
def _say_once():
    """Inside, the warnings about the quadrupole tensor and about close levels are logged once for
    each nucleus or level (also as a decorator)."""
    token = _said.set(set()) if _said.get() is None else None
    try:
        yield
    finally:
        if token is not None:
            _said.reset(token)


def _tell(doubt: str) -> None:
    """Log a sentence about close levels; inside :func:`_say_once` once for the same levels."""
    said, key = _said.get(), doubt.partition(" (")[0]
    if doubt and key not in (said or ()):
        if said is not None:
            said.add(key)
        log.warning("%s", doubt)


def _warn_open_shell(scheme, nuclei, options) -> None:
    said = _said.get()
    names = [n.name for n in nuclei
             if _open_shell_only(scheme, n, options) and n.name not in (said or ())]
    if names:
        if said is not None:
            said.update(names)
        log.warning(_NO_LATTICE + "give gamma_inf (and R_Q).", ", ".join(names))


def _prepare(scheme, name, options) -> tuple[Isotope, _Couplings]:
    nucleus = isotope(name) if isinstance(name, str) else name
    if np.any(scheme.B):
        raise ValueError("solve the crystal field at B = 0; the field is applied here")
    if nucleus.name in _isotopes() and scheme.ion.name[0].isupper():
        if nucleus.name.lstrip("0123456789") != scheme.ion.name.rstrip("+0123456789"):
            raise ValueError(f"{nucleus.name} is not an isotope of {scheme.ion.name}")
    if _missing_states(scheme):
        log.warning("the level scheme was truncated: %d of %d states are missing, and their effect "
                    "on the hyperfine levels is neither included nor part of the reported errors",
                    _missing_states(scheme), scheme.ion.dim)
    return nucleus, _couplings(scheme, nucleus, **options)


def _missing_states(scheme) -> int:
    """States of the ion basis that the scheme does not hold, because it was truncated."""
    return scheme.ion.dim - int(np.sum(scheme.degeneracy))


def _group(scheme, levels) -> list[int]:
    group = sorted({range(len(scheme))[i] for i in np.atleast_1d(levels)})
    if not group:
        raise ValueError("choose at least one crystal-field level")
    return group


def _nearest(scheme, group, count) -> list[int]:
    """The group and the levels closest to it in energy, ``count`` in all, by energy."""
    distance = np.abs(scheme.energies[:, None] - scheme.energies[group]).min(axis=1)
    distance[group] = -1
    return sorted(np.argsort(distance, kind="stable")[:count].tolist())


def _states(scheme, levels) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvectors (columns) of these levels and their energies in GHz."""
    if not levels:
        return np.zeros((scheme.ion.dim, 0)), np.zeros(0)
    vectors = np.hstack([scheme.states_of(i) for i in levels])
    return vectors, np.repeat(scheme.energies[levels], scheme.degeneracy[levels]) / GHZ


def _elements(bra, operator, ket) -> np.ndarray:
    return bra.conj().T @ (operator @ ket)


def _bare_system(vectors, energies, couplings: _Couplings) -> SpinSystem:
    """H in the space of some crystal-field states x all nuclear states, sparse."""
    def product(electron, nuclear):
        electron = np.where(np.abs(electron) > 1e-13 * np.abs(electron).max(), electron, 0)
        return sparse.kron(sparse.csr_matrix(electron), sparse.csr_matrix(nuclear), format="csr")

    one_e, one_i = np.eye(len(energies)), np.eye(len(couplings.nuclear))
    h0 = product(np.diag(energies), one_i) + product(one_e, couplings.nuclear)
    for electron, nuclear in couplings.terms:
        h0 = h0 + product(_elements(vectors, electron, vectors), nuclear)
    h1 = [product(_elements(vectors, z, vectors), one_i) + product(one_e, n)
          for z, n in zip(couplings.zeeman, couplings.nuclear_zeeman)]
    return SpinSystem(h0, h1)


def _in_space(scheme, group, space, couplings, fields):
    """(system, energies of the group, second-order effect of what is left out) in a space."""
    zero = scheme.energies[group[0]] / GHZ
    vectors, e = _states(scheme, space)
    system = _bare_system(vectors, e - zero, couplings)
    n_i = len(couplings.nuclear)
    owner = np.repeat(np.repeat(space, scheme.degeneracy[space]), n_i)
    inside = np.isin(owner, group)
    left_out = set(range(len(scheme))) - set(space)
    outer, e_out = _states(scheme, sorted(left_out))
    energies, shifts = [], []
    for b in fields:
        found, states, chosen = _of_group(system.hamiltonian(b), inside)
        if chosen is None:
            raise ValueError(f"at B = {b} T the group mixes strongly with other crystal-field "
                             "levels; include them in the group")
        energies.append(found[chosen])
        shifts.append(_left_out(vectors, outer, e_out - zero, couplings, b, found[chosen],
                                states[:, chosen]))
    return system, np.array(energies), _spread(np.array(shifts))


def _of_group(h, inside):
    """(energies, vectors, chosen): the eigenstates with most weight in the ``inside`` rows.

    ``chosen`` is None if one of them has less than half of its weight there. The states at the
    positions of the group without a field are tried first. The weights of all eigenstates add up to
    the size of the group, which bounds the weight of any other state; if one of them could belong
    to the group, because levels have crossed, all states are computed.
    """
    size = int(inside.sum())
    span = [int(i) for i in np.flatnonzero(inside)[[0, -1]]]
    for subset in (span, None):
        energies, vectors = eigh(h, subset_by_index=subset)
        weight = np.sum(np.abs(vectors[inside]) ** 2, axis=0)
        chosen = np.sort(np.argsort(-weight, kind="stable")[:size])
        least = weight[chosen].min()
        if least > 0.5 and size - weight[chosen].sum() < least:
            return energies, vectors, chosen
    return energies, vectors, chosen if least > 0.5 else None


def _left_out(vectors, outer, e_out, couplings, B, energies, states) -> np.ndarray:
    """Second-order shift of each state by the crystal-field states outside the space."""
    psi = states.reshape(vectors.shape[1], -1, states.shape[1])           # electron, nucleus, n
    zeeman = sum(b * z for b, z in zip(B, couplings.zeeman))
    image = np.tensordot(_elements(outer, zeeman, vectors), psi, 1).astype(complex)
    for electron, nuclear in couplings.terms:
        image += np.einsum("ij,rjn->rin", nuclear,
                           np.tensordot(_elements(outer, electron, vectors), psi, 1))
    return np.sum(np.sum(np.abs(image) ** 2, axis=1) / (energies - e_out[:, None]), axis=0)


def _spread(change: np.ndarray) -> float:
    """Largest |change| after removing the common shift at each field."""
    return float(np.abs(change - change.mean(axis=-1, keepdims=True)).max())


#: Second order asks for a coupling much smaller than the gap. Largest coupling/gap that is accepted,
#: and the one from which a warning always gives the estimated error (see :class:`_Near`).
_TOO_CLOSE, _CLOSE = 0.3, 0.1
#: Below _CLOSE an estimated error is told from here on (GHz), and from this part of the spread of the
#: levels on. A spread below _ONE_LEVEL (GHz) is a degeneracy, which second order keeps.
_WRONG, _WRONG_PART, _ONE_LEVEL = 0.010, 0.05, 1e-6
_REMEDY = "add {} to the group, or use hyperfine_levels with method='truncated'"


@dataclass(frozen=True, eq=False)
class _Near:
    """The levels outside a group that come near it: does second order hold for them?

    v is the largest matrix element (spectral norm) of W, the hyperfine and electronic Zeeman terms,
    between the group and an outside level. w is how far W can close the gap: its norm in the group,
    in the outside level and between that and another one. With d = gap - w, second order needs
    v/d << 1. W also couples the group to an outside level r through a third one s, with
    third = sum_s W_0s W_sr / (E_s - E_0), s != r, over every level outside the group. So the coupling
    that counts is u = v + |third|, and second order is off by about u^2/d - v^2/gap + v^4/d^3.
    All in GHz (per tesla).
    """

    levels: np.ndarray              # indices of the outside levels, (n,)
    energy: np.ndarray              # their energies, (n,)
    gap: np.ndarray                 # to the nearest level of the group, (n,)
    v: np.ndarray                   # of the hyperfine terms, (n,)
    w: np.ndarray                   # and between the levels outside, (n, n)
    w_group: float
    across: np.ndarray              # Zeeman matrices, group x level, (3, n, p, r)
    outside: np.ndarray             # level x level, (3, n, n, r, r)
    group: np.ndarray               # (3, p, p)
    third0: np.ndarray              # third without a field, with the nuclear states, (n, pI, rI)
    third1: np.ndarray              # per tesla, (3, n, pI, rI)
    third2: np.ndarray              # per tesla squared, (3, 3, n, pI, rI)

    @classmethod
    def of(cls, inner, e, outer: dict, couplings, b_max=30.0) -> _Near:
        """``inner``, ``e`` : states (columns) and energies (GHz) of the group; ``outer`` : {level:
        (states, energy)}. Kept are the levels closer than 15 times the size of W on the group, up
        to ``b_max`` tesla."""
        images = [x @ inner for x, _ in couplings.terms]
        moments = [z @ inner for z in couplings.zeeman]
        size = sum(_norm(x) * _norm(k) for x, (_, k) in zip(images, couplings.terms))
        size += b_max * sqrt(sum(_norm(m) ** 2 for m in moments))
        gap = {i: np.abs(e - energy).min() for i, (_, energy) in outer.items()}
        levels = [i for i in outer if gap[i] < 15 * size]
        states = [outer[i][0] for i in levels]
        n, p, r = len(levels), inner.shape[1], max([s.shape[1] for s in states], default=0)

        def hyperfine(bra, image):
            return _norm(sum((np.kron(bra.conj().T @ x, k) for x, (_, k)
                              in zip(image, couplings.terms)), np.zeros((1, 1))))

        v, w = np.zeros(n), np.zeros((n, n))
        across = np.zeros((3, n, p, r), complex)
        outside = np.zeros((3, n, n, r, r), complex)
        for j, ket in enumerate(states):
            v[j] = hyperfine(ket, images)
            across[:, j, :, :ket.shape[1]] = [m.conj().T @ ket for m in moments]
            own = [x @ ket for x, _ in couplings.terms]
            turned = [z @ ket for z in couplings.zeeman]
            for i, bra in enumerate(states[:j + 1]):
                w[i, j] = w[j, i] = hyperfine(bra, own)
                block = np.array([bra.conj().T @ m for m in turned])
                outside[:, i, j, :bra.shape[1], :ket.shape[1]] = block
                outside[:, j, i, :ket.shape[1], :bra.shape[1]] = block.conj().swapaxes(1, 2)

        # through a third level: <group|W|s> / (E_s - E_0) on the left, <s|W|r> on the right
        nuclear = [k for _, k in couplings.terms]
        one = np.eye(len(couplings.nuclear))
        inner_i, third_i = p * len(one), r * len(one)
        third0 = np.zeros((n, inner_i, third_i), complex)
        third1 = np.zeros((3, n, inner_i, third_i), complex)
        third2 = np.zeros((3, 3, n, inner_i, third_i), complex)
        if n and len(outer) > 1:
            every = np.hstack([s for s, _ in outer.values()])
            owner = np.repeat(list(outer), [s.shape[1] for s, _ in outer.values()])
            energies = np.repeat([x for _, x in outer.values()], [s.shape[1] for s, _ in outer.values()])
            left = [x.conj().T @ every for x in images]
            direct = sum((np.kron(x, k) for x, k in zip(left, nuclear)), np.zeros((inner_i, 1)))
            strength = np.zeros(len(owner))
            for i in outer if len(nuclear) else ():
                columns = np.repeat(owner == i, len(one))
                strength[owner == i] = _norm(direct[:, columns])
            apart = energies - e[:, None]
            # a level s too close to the group is named itself; it must not blow up the others
            size_of = np.maximum(np.abs(apart), strength / _TOO_CLOSE)
            weight = np.divide(np.where(apart < 0, -1.0, 1.0), size_of, where=size_of > 1e-9,
                               out=np.zeros_like(apart))
            h = sum((np.kron(x * weight, k) for x, k in zip(left, nuclear)),
                    np.zeros((inner_i, len(owner) * len(one))))
            z = [(m.conj().T @ every) * weight for m in moments]
            zk = [np.kron(x, one) for x in z]
            for j, ket in enumerate(states):
                other = (owner != levels[j])[:, None]
                wide = ket.shape[1] * len(one)
                first = sum((np.kron(other * (every.conj().T @ (x @ ket)), k)
                             for (x, _), k in zip(couplings.terms, nuclear)),
                            np.zeros((len(owner) * len(one), wide)))
                turned = [other * (every.conj().T @ (m @ ket)) for m in couplings.zeeman]
                third0[j, :, :wide] = h @ first
                for a in range(3):
                    third1[a, j, :, :wide] = h @ np.kron(turned[a], one) + zk[a] @ first
                    for b in range(3):
                        third2[a, b, j, :, :wide] = np.kron(z[a] @ turned[b], one)
        return cls(np.array(levels, int), np.array([outer[i][1] for i in levels]),
                   np.array([gap[i] for i in levels]), v, w, float(hyperfine(inner, images)),
                   across, outside, np.array([inner.conj().T @ m for m in moments]), third0, third1,
                   third2)

    def judge(self, B=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, float]:
        """(coupling/gap of each of ``levels``, estimated error in GHz) at a field."""
        ratio, error = self._judge(B)
        return ratio, float(error.max(initial=0.0))

    def _judge(self, B) -> tuple[np.ndarray, np.ndarray]:
        """The same with the error for each level."""
        v, w, w_group, third = self.v, self.w, self.w_group, self.third0
        if np.any(B):
            v = v + _norm(np.tensordot(B, self.across, 1))
            w = w + _norm(np.tensordot(B, self.outside, 1))
            w_group = w_group + _norm(np.tensordot(B, self.group, 1))
            third = (third + np.tensordot(B, self.third1, 1)
                     + np.tensordot(np.outer(B, B), self.third2, 2))
        return self._judged(v, w, w_group, _norm(third))

    def _judged(self, v, w, w_group, third) -> tuple[np.ndarray, np.ndarray]:
        if not len(v):
            return np.zeros(0), np.zeros(0)
        apart = np.abs(self.energy[:, None] - self.energy)
        closing = w**2 / np.maximum(np.maximum(apart, w), 1e-30)      # a repulsion, at most w
        own = np.diag(closing).copy()
        np.fill_diagonal(closing, 0.0)
        d = np.maximum(self.gap - own - closing.max(axis=0) - w_group, 0.0)
        u = v + third                                       # direct and through a third level
        seen = u > 1e-9 * max(u.max(), 1e-3)                         # not forbidden by symmetry
        with np.errstate(all="ignore"):
            ratio = np.where(seen, u / d, 0.0)
            kept = np.where(self.gap > 0, v**2 / self.gap, 0.0)          # what second order holds
            error = np.where(seen, np.where(d > 0, u**2 / d - kept + v**4 / d**3, np.inf), 0.0)
        return ratio, error

    @cached_property
    def _worst(self) -> np.ndarray:
        """Rows (|B| in tesla, coupling/gap, error in GHz), bounds for every direction."""
        def per_tesla(m):                                # of (3 or 9, ..., p, r) stacked in a
            m = np.moveaxis(m, 0, -3)
            return _norm(m.reshape(*m.shape[:-3], m.shape[-3] * m.shape[-2], m.shape[-1]))

        v, w, w_group = (per_tesla(m) for m in (self.across, self.outside, self.group))
        third0, third1 = _norm(self.third0), per_tesla(self.third1)
        shape = self.third2.shape
        third2 = per_tesla(self.third2.reshape(9, *shape[2:]))
        rows = []
        for b in (0.0, *np.geomspace(1e-3, 100, 60)):
            found = self._judged(self.v + b * v, self.w + b * w, self.w_group + b * w_group,
                                 third0 + b * third1 + b**2 * third2)
            rows.append((b, *(x.max(initial=0.0) for x in found)))
        return np.array(rows)

    def within(self, error: float, ratio: float = _CLOSE) -> float:
        """|B| in tesla up to which, in every direction, the estimated error stays below ``error``
        (GHz) and coupling/gap below ``ratio``; -1 if they do not without a field."""
        b, ratios, errors = self._worst.T
        bad = np.flatnonzero((ratios >= ratio) | (errors >= error))
        return -1.0 if len(bad) and bad[0] == 0 else float(b[bad[0] - 1] if len(bad) else b[-1])

    @property
    def safe(self) -> float:
        """|B| in tesla up to which :meth:`doubt` says nothing, if the levels are not closer together
        than 20 times the error."""
        return self.within(_WRONG)

    def refuse(self, B=(0.0, 0.0, 0.0), remedy=_REMEDY) -> None:
        """``ValueError`` if second order does not hold at this field."""
        if np.any(B) and np.linalg.norm(B) <= self.within(np.inf, _TOO_CLOSE):
            return
        ratio, _ = self.judge(B)
        if len(ratio) and ratio.max() > _TOO_CLOSE:
            bad = ratio > _TOO_CLOSE
            raise ValueError(f"{self._named(bad)} degenerate with the group or too close to it"
                             f"{_at(B)} for second order (coupling/gap {ratio.max():.2g}, limit "
                             f"{_TOO_CLOSE:g}); {remedy.format(_plural(self.levels[bad]))}")

    def doubt(self, B, spread: float, remedy=_REMEDY) -> tuple[float, str]:
        """(error in GHz, sentence about it) if second order can be wrong by an amount that matters
        for levels that span ``spread`` GHz, else (0.0, "")."""
        limit = min(_WRONG, _WRONG_PART * spread) if spread > _ONE_LEVEL else _WRONG
        if np.any(B) and np.linalg.norm(B) <= self.within(limit):
            return 0.0, ""
        ratio, errors = self._judge(B)
        worst, error = (float(x.max(initial=0.0)) for x in (ratio, errors))
        if worst < _CLOSE and (error < limit or spread <= _ONE_LEVEL):
            return 0.0, ""
        named = ratio >= _CLOSE if worst >= _CLOSE else errors >= error / 2
        text = (f"{self._named(named)} {'close' if worst >= _CLOSE else 'coupled'} to the group"
                f"{_at(B)} (coupling/gap {worst:.2g}): second order ")
        if worst > _TOO_CLOSE:
            error, text = np.inf, text + "does not hold there, and the levels are wrong"
        else:
            text += f"can be wrong by about {1e3 * error:.2g} MHz"
            if error > _WRONG_PART * spread > _WRONG_PART * _ONE_LEVEL:
                text += f", and the levels span {1e3 * spread:.2g} MHz"
        return error, f"{text}; {remedy.format(_plural(self.levels[named]))}"

    def _named(self, which) -> str:
        gaps = ", ".join(f"{x * GHZ:.2g}" for x in self.gap[which])
        return (f"crystal-field {_plural(self.levels[which])} ({gaps} cm^-1 away) "
                f"{'is' if np.sum(which) == 1 else 'are'}")


def _plural(levels) -> str:
    first = ", ".join(str(int(n)) for n in levels[:-1])
    return f"levels {first} and {levels[-1]}" if first else f"level {levels[-1]}"


def _at(B) -> str:
    return f" at B = {np.round(np.asarray(B, float), 6).tolist()} T" if np.any(B) else ""


def _norm(m) -> np.ndarray:
    """Spectral norm of a matrix or of a stack of them."""
    return np.linalg.svd(m, compute_uv=False).max(axis=-1, initial=0.0)


def _second_order_system(scheme, group, couplings: _Couplings) -> SpinSystem:
    """Group exactly, all other levels folded in: H_eff = PHP + sum_r PW|r><r|WP x
    (1/2) [1/(E_p - E_r) + 1/(E_p' - E_r)], W = hyperfine and electronic Zeeman terms."""
    zero = scheme.energies[group[0]] / GHZ
    inner, e = _states(scheme, group)
    outer, e_out = _states(scheme, [i for i in range(len(scheme)) if i not in group])
    bare = _bare_system(inner, e - zero, couplings)
    h0, h1 = bare.H0.toarray().astype(complex), [h.toarray() for h in bare.H1]
    one = np.eye(len(couplings.nuclear))
    near = _Near.of(inner, e, {i: (scheme.states_of(i), scheme.energies[i] / GHZ)
                               for i in range(len(scheme)) if i not in group}, couplings)
    near.refuse()
    gap = e[:, None] - e_out
    level = np.repeat([i for i in range(len(scheme)) if i not in group],
                      [scheme.degeneracy[i] for i in range(len(scheme)) if i not in group])
    electronic = [t[0] for t in couplings.terms] + list(couplings.zeeman)
    nuclear, n = [t[1] for t in couplings.terms], len(couplings.terms)
    x = [_elements(inner, op, outer) for op in electronic]
    # a level at the energy of the group drops out if nothing couples to it (0/0 otherwise)
    same = np.abs(gap) <= 1e-9
    if same.any():
        small = 1e-9 * max(np.abs(x).max(initial=0.0), 1e-3)
        bad = sorted({int(i) for t in x for i in level[((np.abs(t) > small) & same).any(axis=0)]})
        if bad:
            raise ValueError(f"crystal-field {_plural(bad)} degenerate with the group for second "
                             f"order; {_REMEDY.format(_plural(bad))}")
        gap = np.where(same, np.inf, gap)

    def fold(t, u):
        return ((x[t] / gap) @ x[u].conj().T + x[t] @ (x[u] / gap).conj().T) / 2

    h2 = np.empty((3, 3, *h0.shape), complex)
    for t in range(n):
        for u in range(n):
            h0 += np.kron(fold(t, u), nuclear[t] @ nuclear[u])
        for a in range(3):
            h1[a] = h1[a] + np.kron(fold(t, n + a) + fold(n + a, t), nuclear[t])
    for a in range(3):
        for b in range(3):
            h2[a, b] = np.kron(fold(n + a, n + b) + fold(n + b, n + a), one) / 2
    return SpinSystem(h0, h1, h2, near)


# ---------------------------------------------------------------- spin Hamiltonian

@dataclass(frozen=True, eq=False)
class SpinHamiltonian:
    """H = mu_B B.g.S + D.S + I.A.S + I.Q.I - mu_N B.g_n.I + B.X.B + B.Y.B.S + constant, S = 1/2.

    A, Q (symmetric, traceless) and D (``splitting``) in GHz, X (``quadratic``) in GHz/T^2.
    B.Y.B.S = sum_abc B_a B_b Y_abc S_c with Y (``quadratic_spin``) in GHz/T^2 is the quadratic
    Zeeman splitting. Time reversal forbids it for a Kramers doublet, but it is the leading effect
    of a field normal to the axis of g of a non-Kramers doublet or pair.
    First index of g and A: laboratory (crystal-field) axes; last index of g, A and Y: axes of the
    effective spin. For a singlet g, A, D and Y are None.

    ``residual`` : what this form leaves out of the second-order effective Hamiltonian, as the
    largest eigenvalue at B = 0 (GHz), per tesla (GHz/T) and per tesla squared (GHz/T^2), the last
    two for the worst field components. For an even number of electrons the first two include terms
    like S_x I_a I_b and B_a I_b S_x, which have no place in the tensors above.

    ``open_shell_only`` : Q lacks the lattice part (neither ``gamma_inf`` nor ``lattice`` was
    given) and can have the wrong sign, see :func:`hyperfine_levels`.

    ``near`` : the crystal-field levels left out, kept to warn if the field makes them count. None
    for tensors from a paper.
    """

    I: float
    g: np.ndarray | None
    A: np.ndarray | None
    Q: np.ndarray
    g_n: np.ndarray
    splitting: np.ndarray | None
    quadratic: np.ndarray
    quadratic_spin: np.ndarray | None
    residual: tuple[float, float, float]
    open_shell_only: bool = False
    near: _Near | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        def text(tensor, scale=1.0):
            rows = (" ".join(f"{scale * x:.5g}" for x in row) for row in tensor)
            return "[" + "; ".join(rows) + "]"

        lines = [f"SpinHamiltonian(I = {self.I:g}"]
        if self.g is not None:
            lines += [f"  g = {text(self.g)}", f"  A = {text(self.A, 1e3)} MHz",
                      f"  D = {text([self.splitting], 1e3)} MHz"]
        note = " (open shell only)" if self.open_shell_only else ""
        lines += [f"  Q = {text(self.Q, 1e3)} MHz{note}", f"  g_n = {text(self.g_n)}",
                  f"  X = {text(self.quadratic, 1e3)} MHz/T^2"]
        if self.g is not None and np.abs(self.quadratic_spin).max() > 1e-9:
            lines += ["  Y = " + ", ".join(f"S{c} {text(self.quadratic_spin[:, :, i], 1e3)}"
                                           for i, c in enumerate("xyz")) + " MHz/T^2"]
        lines += ["  residual {:.2g} MHz, {:.2g} MHz/T, {:.2g} MHz/T^2)".format(
            *(1e3 * x for x in self.residual))]
        return "\n".join(lines)

    def system(self) -> SpinSystem:
        """The :class:`SpinSystem` of these tensors: levels, transitions, ZEFOZ search."""
        system = SpinSystem.from_tensors(self.g, self.A, self.I, self.Q, self.g_n, self.splitting,
                                         self.quadratic, self.quadratic_spin)
        system._near = self.near
        return system


def spin_hamiltonian(scheme, level: int | tuple[int, int], isotope, *, r3: float | None = None,
                     kappa: float = 0.0, R_Q: float = 0.0, gamma_inf: float | None = None,
                     lattice=None) -> SpinHamiltonian:
    """Effective g, A, Q and nuclear Zeeman tensors of a doublet, a pair of singlets, or a singlet.

    ``level`` is a level index, or two indices of close singlets. The other arguments are those of
    :func:`hyperfine_levels`. All other crystal-field levels enter to second order: Q includes the
    pseudo-quadrupole term and g_n the enhancement by the second-order hyperfine-Zeeman term.
    X and Y are the quadratic Zeeman shift and splitting.

    Without ``gamma_inf`` or ``lattice``, Q of a nucleus with I >= 1 has no lattice part and can
    have the wrong sign: a warning is logged and the result says ``open_shell_only``.

    Conventions. H as in :class:`SpinHamiltonian`; D is zero except for two singlets. The
    axes of S are not observable: only g g^T, A g^T, A A^T and, for Kramers doublets, det g are.
    They are fixed as follows.

    - Kramers doublet: g is symmetric. If det g > 0 its principal values are positive; if
      det g < 0 the one that differs most from the other two is negative (all three if equal). If a
      principal value is 0, so is det g, no sign is observable and none is negative.
    - Even number of electrons: g has one non-zero column; S_z is along it, and D along S_x.
    """
    options = dict(r3=r3, kappa=kappa, R_Q=R_Q, gamma_inf=gamma_inf, lattice=lattice)
    nucleus, couplings = _prepare(scheme, isotope, options)
    group = _group(scheme, level)
    size = int(scheme.degeneracy[group].sum())
    if size > 2:
        raise ValueError(f"need one doublet or at most two singlets, got {size} states")
    system = _second_order_system(scheme, group, couplings)
    fitted = replace(_project(system, size, nucleus.I), near=system._near)
    system._check([np.zeros(3)], [system._energies(np.zeros(3))])
    if size == 2:
        frame = _spin_frame(fitted.g, fitted.splitting, scheme.ion.n % 2 == 1)
        fitted = replace(fitted, g=fitted.g @ frame, A=fitted.A @ frame,
                         splitting=frame.T @ fitted.splitting,
                         quadratic_spin=fitted.quadratic_spin @ frame)
    _warn_open_shell(scheme, [nucleus], options)
    return replace(fitted, open_shell_only=_open_shell_only(scheme, nucleus, options))


def _project(system: SpinSystem, size: int, I: float) -> SpinHamiltonian:
    """Tensors by trace orthogonality of the operators 1, S_a, I_a, S_a I_b and [I_a I_b]."""
    nuclear, n_i = _spin(I), round(2 * I) + 1
    one_s, one_i = np.eye(size), np.eye(n_i)
    norm = n_i * I * (I + 1) / 3                                              # tr I_z^2

    def trace(electron, nucleus, h):
        return float(np.einsum("ij,ji->", np.kron(electron, nucleus), h).real)

    def tensor(entry):
        return np.array([[entry(a, b) for b in range(3)] for a in range(3)])

    g_n = quadrupole = np.zeros((3, 3))
    g = coupling = splitting = bend = None
    if I:
        g_n = tensor(lambda a, b: trace(one_s, nuclear[b], system.H1[a])) / (-_MU_N * size * norm)
    if I >= 1:
        rank2 = [[(nuclear[a] @ nuclear[b] + nuclear[b] @ nuclear[a]) / 2
                  - (a == b) * I * (I + 1) / 3 * one_i for b in range(3)] for a in range(3)]
        scale = 1.5 * size * np.trace(rank2[2][2] @ rank2[2][2]).real
        quadrupole = tensor(lambda a, b: trace(one_s, rank2[a][b], system.H0)) / scale
    if size == 2:
        s = _spin(0.5)
        g = tensor(lambda a, b: trace(s[b], one_i, system.H1[a])) * 2 / n_i / _MU_B
        splitting = np.array([trace(x, one_i, system.H0) for x in s]) * 2 / n_i
        coupling = (tensor(lambda a, b: trace(s[b], nuclear[a], system.H0)) * 2 / norm
                    if I else np.zeros((3, 3)))
        bend = np.array([[[trace(x, one_i, h) for x in s] for h in row]
                         for row in system.H2]) * 2 / n_i
    chi = tensor(lambda a, b: trace(one_s, one_i, system.H2[a, b])) / (size * n_i)
    out = SpinHamiltonian(I, g, coupling, quadrupole, g_n, splitting, chi, bend,
                          (0.0, 0.0, 0.0))
    model = out.system()
    mean = np.trace(system.H0).real / system.dim * np.eye(system.dim)
    static = np.linalg.norm(system.H0 - mean - model.H0, 2)
    slope = max(np.linalg.norm(a - b, 2) for a, b in zip(system.H1, model.H1))
    curve = np.linalg.norm(system.H2 - model.H2, 2, axis=(2, 3)).max()
    return replace(out, residual=(float(static), float(slope), float(curve)))


def _spin_frame(g: np.ndarray, splitting: np.ndarray, kramers: bool) -> np.ndarray:
    """Rotation R of the effective spin (S = R S') that brings g R to the standard form."""
    u, s, vt = np.linalg.svd(g)
    if kramers:
        sign = np.ones(3)
        if np.linalg.det(u @ vt) < 0:
            isotropic = s[0] - s[2] < 1e-6 * s[0]
            planar = s[2] < 1e-9 * s[0]                          # det g = 0: turn the zero value
            unique = 0 if s[0] - s[1] > s[1] - s[2] and not planar else 2
            sign[slice(None) if isotropic else unique] = -1
        return vt.T @ np.diag(sign) @ u.T
    z = vt[0]
    x = splitting - (splitting @ z) * z
    if np.linalg.norm(x) < 1e-9:                                 # GHz: a true doublet
        x = vt[1]
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


# ---------------------------------------------------------------- ZEFOZ

def find_zefoz(system: SpinSystem, lower: int, upper: int, b_max: float, directions=None,
               starts: int = 50, tolerance: float = 1e-6, seed: int = 0) -> list[Transition]:
    """Fields where the transition frequency has zero first-order Zeeman shift (ZEFOZ points).

    Solves gradient = 0 by least squares, with the curvature tensor as the Jacobian, from B = 0 and
    ``starts`` random points; a point missed by every start is not found, so an empty list is no
    proof of absence.

    b_max : each field component (along ``directions``) is kept within +-b_max tesla.
    directions : rows span the fields searched, e.g. ``[[0, 0, 1]]``; default all. The whole
        gradient has to vanish in any case.
    tolerance : largest |gradient| accepted, GHz/T (= MHz/mT).

    Returns :class:`Transition` objects by ascending largest curvature; ``.sensitivity(dB)``
    estimates the shift for a field fluctuation dB. If -B is such a point too, both are listed;
    this is checked, because time reversal guarantees it only for the Hamiltonian of a real ion, not
    for any matrices given to :class:`SpinSystem`. In an axial system
    the points may form a ring, of which only samples are returned. Levels are numbered by
    energy, so a transition changes its identity at a true level crossing.
    """
    axes = np.eye(3) if directions is None else np.atleast_2d(np.asarray(directions, float))
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    points = np.random.default_rng(seed).uniform(-b_max, b_max, (starts, len(axes)))
    at = lru_cache(maxsize=4)(lambda x: system._transition(lower, upper, np.array(x) @ axes)[0])
    found: list[Transition] = []
    for x0 in (np.zeros(len(axes)), *points):
        try:
            fit = least_squares(lambda x: at(tuple(x)).gradient, x0,
                                jac=lambda x: at(tuple(x)).curvature @ axes.T,
                                bounds=(-b_max, b_max), xtol=1e-15, ftol=1e-15, gtol=1e-15)
        except ValueError:                      # ran into a level crossing: no derivatives there
            continue
        for x in (fit.x, -fit.x):
            try:
                point = at(tuple(x))
            except ValueError:
                continue
            new = all(np.linalg.norm(point.B - p.B) > 1e-6 * b_max for p in found)
            if new and np.linalg.norm(point.gradient) < tolerance:
                found.append(point)
    # said once, for the worst of the points, and not for every field that the search has tried
    system._check([p.B for p in found], [system._energies(p.B) for p in found])
    return sorted(found, key=lambda p: np.abs(np.linalg.eigvalsh(p.curvature)).max())
