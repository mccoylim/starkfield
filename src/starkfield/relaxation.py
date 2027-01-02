# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Spin-lattice relaxation of an ion from one coupling to one bath of phonons.

    H = H_ion + sum_ab V_ab u_ab ,   u_ab = d_b u_a, the displacement gradient at the ion

The symmetric part of u is the strain, with V from measurements or from
:func:`~starkfield.response.strain_coupling`. The antisymmetric part turns the surroundings by an
angle theta, with dH/dtheta = i[H_CF, J], which needs no parameter (E. M. Chudnovsky,
D. A. Garanin, R. Schilling, Phys. Rev. B 72, 094426 (2005)). The bath is an isotropic Debye
crystal. Averaged over the directions and polarisations of a phonon, u splits into nine
independent parts (trace, three rotations, five shears), so that the golden rule for one phonon
of energy E (cm^-1) is

    rate(i -> f) = E^3 (n + 1) sum_m |<f|A_m|i>|^2          (n without the 1 for absorption)

with A_m = sqrt(K g_m) V_m, V_m the part of V, K = (2 pi c)^3 (h c)^2 / (2 pi hbar density),
g = 1/(3 v_l^5) for the trace, 1/(3 v_t^5) for a rotation and (2/v_l^5 + 3/v_t^5)/15 for a
shear. Two phonons in second order (Raman), E1 absorbed and E2 = E1 + E_a - E_b emitted, give

    rate(a -> b) = 1/(4 pi^2 c) int dE1 E1^3 E2^3 n(E1) (n(E2) + 1) sum_mm' |X_mm'|^2 ,
    X_mm' = sum_c <b|A_m'|c><c|A_m|a> / (E_a + E1 - E_c) + <b|A_m|c><c|A_m'|a> / (E_a - E2 - E_c).

Where E1 or E2 matches a real level the integrand has a pole. With a width of the levels the
second order is the finite part (principal value) of the integral, in which no width enters, plus
the resonance: for two levels c, d at the distance delta it goes as R_c R_d* / (G + i delta),
R the product of the two elements. That is the sequence of two one-phonon steps through a level
(the Orbach process) if c = d, and the interference of two such paths if not. The one-phonon
rates hold the resonance, so the finite part is taken here. It is computed on a path above the
real axis: for a real analytic weight the real part of the integral along such a path is the
finite part on the axis (Sokhotski-Plemelj).

The resonance of two different levels is in the rates only if their coherence is kept. For levels
closer than :data:`COHERENCE_WIDTHS` widths it is: in the master equation with the jumps
L_m = sum sqrt(E^3 (n + 1)) <h|A_m|g> |h><g| the coherences decay with the widths and turn with
the distance, both fast against T1, so they are solved for and leave an addition to the rate
matrix. "Widths" is the geometric mean of the two: levels farther apart than that interfere less
than 1/COHERENCE_WIDTHS of the steps through them.
The coherence of the two states asked for is not solved for: T1 is the initial rate of
p_a - p_b, which for states split by more than their width is the whole decay.

Not in it: terms quadratic in the strain, the second order of the rotation (it needs such terms),
two-phonon emission, coherences fed by Raman, optical and dispersive phonons, anisotropy of
the sound, a phonon bottleneck, local modes, other spins.

:func:`fit_rates` (module :mod:`~starkfield.rate_fit`) goes the other way: a measured rate
against temperature as a sum of named processes.

>>> import numpy as np
>>> lattice = Lattice(density=3.2, v_l=12000, v_t=7500, debye=1300)
>>> zero = np.zeros((2, 2))
>>> coupling = {c: zero for c in COMPONENTS} | {"xy": np.array([[0, 1e4], [1e4, 0]])}
>>> ion = SpinLattice([0.0, 10.0], coupling, lattice, factor=2, because="an invented coupling")
>>> down = ion.rates(1.0)[0, 1]                       # [to, from], 1/s
>>> bool(np.isclose(ion.rates(1.0)[1, 0] / down, np.exp(-10.0 / (K_B * 1.0))))
True
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .constants import C_SI, GHZ, H_SI, K_B
from .grade import Graded
from .hamiltonian import Hamiltonian, _derivative_of
from .hyperfine import _prepare, _spin, _warn_open_shell
from .levels import check_temperature, equal_groups, finite_vector
from .rate_fit import RateFit, fit_rates
from .response import COMPONENTS, perturbed

__all__ = ["Lattice", "SpinLattice", "Relaxation", "fit_rates", "RateFit"]

log = logging.getLogger(__name__)

# The next five are judgements, not derived.
#: How far the isotropic Debye crystal is trusted for one phonon: the rates go as 1/v^5, and the
#: sound velocities of real crystals change with the direction.
LATTICE_FACTOR = 2.0
#: Two levels keep their coherence if they are closer than this many of their widths (geometric
#: mean: the interference of the paths through them goes as it over the distance).
COHERENCE_WIDTHS = 100.0
#: A level that carries the transfer and is broader than this part of its distance to the two
#: states is said so, and widens the grade by 1 + that ratio.
BROAD_RATIO = 0.2
#: If Raman takes away more than this part of everything else, no number is given.
RAMAN_CANCELS = 0.5
#: Raman between two states other than those asked for is taken where both lie within this many kT
#: of the lower of the two: what lies higher holds less than 1e-3 of the population.
POPULATED = 7.0
#: A state leaving for the slower ones this many times faster than a or b do anything is taken
#: out before the eigenvalues: the error made is (1/FAST)^2 of the rate.
FAST = 1e3
#: Pairs of close levels whose coherences are solved for at most: beyond, over 2 GB are needed.
MOST_COHERENCES = 6000
#: States that fast ones pass through before they are left: beyond this many jumps the digits of
#: a solution with them are not trusted.
MOST_JUMPS = 1e12

_C_CM = 100 * C_SI                                               # speed of light, cm/s
_HC = H_SI * _C_CM                                               # joule per cm^-1
_GAUSS = np.polynomial.legendre.leggauss(16)


@dataclass(frozen=True)
class Lattice:
    """The host as a Debye crystal.

    density : g/cm^3. v_l, v_t : longitudinal and transverse speed of sound, m/s.
    debye : Debye temperature in K; no phonon has more than k_B times it.
    """

    density: float
    v_l: float
    v_t: float
    debye: float

    def __post_init__(self):
        for name, low, high, unit in (("density", 0.3, 30, "g/cm^3"), ("v_l", 500, 25000, "m/s"),
                                      ("v_t", 300, 20000, "m/s"), ("debye", 20, 3000, "K")):
            value = getattr(self, name)
            if not low <= value <= high:
                raise ValueError(f"{name} = {value:g} is not between {low} and {high} {unit}; "
                                 f"is it given in {unit}?")
        if not self.v_t < self.v_l:
            raise ValueError(f"v_t = {self.v_t:g} must be below v_l = {self.v_l:g} m/s")

    def weights(self) -> tuple[float, float, float]:
        """(trace, rotation, shear): the factors K g_m of the module docstring."""
        K = (2 * np.pi * _C_CM) ** 3 * _HC**2 / (H_SI * 1e3 * self.density)    # 2 pi hbar = h
        slow, fast = self.v_t**-5, self.v_l**-5
        return K * fast / 3, K * slow / 3, K * (2 * fast + 3 * slow) / 15


def _operators(values, n: int, names: Sequence[str]) -> np.ndarray:
    """A stack of Hermitian n x n matrices, or ``ValueError``."""
    out = []
    for name, value in zip(names, values):
        m = np.asarray(value, complex)
        if m.shape != (n, n) or not np.isfinite(m).all():
            raise ValueError(f"the operator {name} must be a finite {n} x {n} matrix")
        if np.abs(m - m.conj().T).max() > 1e-8 * np.abs(m).max():
            raise ValueError(f"the operator {name} must be Hermitian")
        out.append((m + m.conj().T) / 2)
    return np.array(out)


def _ion_states(hamiltonian: Hamiltonian, params, B, strain_coupling, k, n_states):
    """(parameters, energies, vectors, (six strain operators, three rotation operators)) of the
    ion in the field B without its site symmetry; the operators are in the basis of the ion."""
    unknown = sorted(set(strain_coupling) - set(COMPONENTS))
    if unknown:
        raise ValueError(f"unknown strain components {unknown}; use {COMPONENTS}")
    ion = hamiltonian.ion
    values = perturbed(hamiltonian, params, {}, k=k).params            # ties of the group resolved
    bare = Hamiltonian(ion, None, truncate=hamiltonian.truncate, extra=hamiltonian._extra)
    scheme = bare.solve(values, finite_vector(B, "B (tesla)"), k=k)
    E, v = scheme.states, scheme.vectors.astype(complex)
    if n_states is not None:
        group = equal_groups(E)
        if not 2 <= n_states <= len(E) or (n_states < len(E)
                                           and group[n_states] == group[n_states - 1]):
            raise ValueError(f"n_states = {n_states} is out of range or cuts a level")
        E, v = E[:n_states], v[:, :n_states]
    plain = _derivative_of(ion)
    strain = [plain.matrix(strain_coupling.get(c, {}), csr=True) for c in COMPONENTS]
    H = bare.matrix(values)                                     # without the Zeeman term
    J = [ion.operator("J" + axis) for axis in "xyz"]
    return values, E, v, (strain, [1j * (H @ j - j @ H) for j in J])


def _between(v: np.ndarray, operator) -> np.ndarray:
    """<v| operator |v> of a Hermitian operator, Hermitian to the last digit."""
    out = v.conj().T @ (operator @ v)
    return (out + out.conj().T) / 2


def _definite(E: np.ndarray, v: np.ndarray, operator) -> np.ndarray:
    """In each level of equal energies the states of definite ``operator`` (columns of v)."""
    v, group = v.copy(), equal_groups(E)
    for g in np.unique(group):
        inside = np.flatnonzero(group == g)
        if len(inside) > 1:
            u = v[:, inside]
            v[:, inside] = u @ np.linalg.eigh(u.conj().T @ (operator @ u))[1]
    return v


class SpinLattice:
    """An ion with its coupling to the strain and rotation of a :class:`Lattice`.

    Parameters
    ----------
    energies : of all states, cm^-1; degenerate states are listed one by one.
    coupling : {"xx", "yy", "zz", "yz", "xz", "xy": matrix}, dH/de between these states in cm^-1
        per unit strain, as :data:`~starkfield.response.COMPONENTS`: "xy" is the derivative for
        e_xy = e_yx = 1. Give a zero matrix where the ion does not couple.
    lattice : :class:`Lattice`.
    rotation : three matrices dH/dtheta (cm^-1 per radian) for a rigid turn of the surroundings
        about x, y, z, or None to leave it out.
    factor, because : the grade of the coupling *squared*: the factor within which it holds and
        what it rests on ("point charges"). It covers the coupling only: errors of the energies are
        not in it (10 % in the distance D of a level at D/kT = 13 is 3.7 times in the rate through it).
    """

    def __init__(self, energies, coupling: Mapping[str, np.ndarray], lattice: Lattice,
                 rotation=None, factor: float = 10.0, *, because: str):
        E = np.asarray(energies, float)
        if E.ndim != 1 or len(E) < 2 or not np.isfinite(E).all():
            raise ValueError("energies must be a list of at least two finite numbers (cm^-1)")
        missing = [c for c in COMPONENTS if c not in coupling]
        if missing or len(coupling) != len(COMPONENTS):
            raise ValueError(f"coupling needs the six components {COMPONENTS} and no others; "
                             "give a zero matrix where the ion does not couple")
        Graded(1.0, "", factor, because)                        # refuses a wrong grade
        group = equal_groups(E)                                 # equal within rounding: equal
        E = np.array([E[group == g].mean() for g in range(group.max() + 1)])[group]
        self.energies = E - E.min()
        self.lattice, self.factor, self.because = lattice, float(factor), because
        n = len(E)
        D = _operators([coupling[c] for c in COMPONENTS], n, COMPONENTS)
        xx, yy, zz, yz, xz, xy = D
        trace, turn, shear = np.sqrt(lattice.weights())
        # the parts of V_ab, with V_aa = dH/de_aa and V_ab = V_ba = (dH/de_ab)/2
        self._strain = np.array([trace * (xx + yy + zz) / np.sqrt(3),
                                 shear * yz / np.sqrt(2), shear * xz / np.sqrt(2),
                                 shear * xy / np.sqrt(2), shear * (xx - yy) / np.sqrt(2),
                                 shear * (2 * zz - xx - yy) / np.sqrt(6)])
        self._rotation = None
        if rotation is not None:
            if len(rotation) != 3:
                raise ValueError("rotation needs three matrices, for x, y and z")
            self._rotation = turn * _operators(rotation, n, "xyz") / np.sqrt(2)

    @classmethod
    def from_field(cls, hamiltonian: Hamiltonian, params, B, strain_coupling, lattice: Lattice,
                   k: float = 1.0, *, n_states: int | None = None, factor: float = 10.0,
                   because: str) -> SpinLattice:
        """The ion of ``hamiltonian`` and ``params`` in the field B (tesla), its site symmetry
        dropped.

        strain_coupling : {component: {parameter: dB^k_q/de}}, as returned by
        :func:`~starkfield.response.strain_coupling`; components that are absent are zero.
        The rotation part is i[H_CF, J] and is always included. n_states : keep the lowest states
        (they also are the only intermediate states of the Raman process). At zero field the
        states of a degenerate level are those of definite J_z.
        """
        _, E, v, operators = _ion_states(hamiltonian, params, B, strain_coupling, k, n_states)
        v = _definite(E, v, hamiltonian.ion.operator("Jz"))
        strain, rotation = ([_between(v, x) for x in group] for group in operators)
        return cls(E, dict(zip(COMPONENTS, strain)), lattice, rotation, factor, because=because)

    @classmethod
    def from_hyperfine(cls, hamiltonian: Hamiltonian, params, isotope, B, strain_coupling,
                       lattice: Lattice, k: float = 1.0, *, n_states: int | None = None,
                       factor: float = 10.0, because: str, r3: float | None = None,
                       kappa: float = 0.0, R_Q: float = 0.0, gamma_inf: float | None = None,
                       quadrupole=None) -> SpinLattice:
        """:meth:`from_field` with the nuclear spin of ``isotope``: n_states electronic states
        (all if None) times 2I + 1, coupled by the hyperfine, quadrupole and nuclear Zeeman
        terms of :func:`~starkfield.hyperfine.hyperfine_levels`, whose r3, kappa, R_Q and
        gamma_inf these are (``quadrupole`` is its ``lattice``). The states are numbered by
        energy; at zero field degenerate ones have definite J_z + I_z.

        The second-order hyperfine shifts through electronic states that are not kept are missing
        (``hyperfine_levels(method="truncated")`` gives their size), and so are the rates through
        them: up to 1.7 times in Er3+:CaWO4 and a Yb3+ example with n_states=4 at 0.3 K; compare
        two values of n_states. For the lifetime of a nuclear spin, what often decides is not
        here: strain and rotation acting on the hyperfine and quadrupole tensors, and the
        coupling to other spins. The phonons act on the electron only, and the result says so.
        """
        ion = hamiltonian.ion
        values, E, v, operators = _ion_states(hamiltonian, params, B, strain_coupling, k, n_states)
        scheme = Hamiltonian(ion, None, truncate=hamiltonian.truncate,
                             extra=hamiltonian._extra).solve(values, k=k, vectors=False)
        options = dict(r3=r3, kappa=kappa, R_Q=R_Q, gamma_inf=gamma_inf, lattice=quadrupole)
        nucleus, couplings = _prepare(scheme, isotope, options)
        _warn_open_shell(scheme, [nucleus], options)
        n = len(couplings.nuclear)
        if len(E) * n > 256:
            raise ValueError(f"{len(E)} electronic states times {n} nuclear states is too many; "
                             "give n_states, the electronic states to keep")
        one_e, one_i = np.eye(len(E)), np.eye(n)
        nuclear = couplings.nuclear + sum(b * z for b, z in zip(B, couplings.nuclear_zeeman))
        H = np.kron(np.diag(E), one_i) + GHZ * (np.kron(one_e, nuclear) + sum(
            np.kron(v.conj().T @ (electron @ v), spin) for electron, spin in couplings.terms))
        E, u = np.linalg.eigh(H)
        Jz = v.conj().T @ (ion.operator("Jz") @ v)
        u = _definite(E, u, np.kron(Jz, one_i) + np.kron(one_e, _spin(nucleus.I)[2]))
        strain, rotation = ([_between(u, np.kron(_between(v, x), one_i)) for x in group]
                            for group in operators)
        because += "; phonons on the electron only, other spins not included"
        return cls(E, dict(zip(COMPONENTS, strain)), lattice, rotation, factor, because=because)

    # ------------------------------------------------------------ one phonon
    def _operators_of_one_phonon(self) -> np.ndarray:
        return self._strain if self._rotation is None else np.concatenate(
            [self._strain, self._rotation])

    def _gamma(self, T: float) -> np.ndarray:
        """E^3 (n + 1) for emission and E^3 n for absorption, [to, from]; 0 above the Debye
        energy."""
        emitted = self.energies[None, :] - self.energies[:, None]       # E_from - E_to
        x = np.abs(emitted)
        allowed = (x > 0) & (x <= K_B * self.lattice.debye)
        n = np.zeros_like(x)
        if T > 0:
            with np.errstate(over="ignore"):
                n[allowed] = 1 / np.expm1(x[allowed] / (K_B * T))
        return np.where(allowed, x**3 * (n + (emitted > 0)), 0.0)

    def _one_phonon(self, T: float, operators: np.ndarray) -> np.ndarray:
        """Rates [to, from] (1/s) with a zero diagonal."""
        return np.sum(np.abs(operators) ** 2, axis=0) * self._gamma(T)

    def rates(self, T: float) -> np.ndarray:
        """One-phonon rate matrix [to, from] in 1/s at T (K), with strain and rotation, between
        sharp levels (:meth:`t1` adds what the coherences of close ones change).

        The diagonal is minus the total rate out of a state, so dp/dt = rates @ p.
        """
        check_temperature(T)
        W = self._one_phonon(T, self._operators_of_one_phonon())
        return W - np.diag(W.sum(axis=0))

    # ------------------------------------------------------------ two phonons
    def raman(self, T: float, a: int, b: int) -> float:
        """Second order, a -> b (1/s): one phonon absorbed, another emitted; strain only.

        It is the finite part of the module docstring: what comes on top of the sequence of two
        one-phonon steps through real levels. Near such a level it can be a small negative number,
        and only the sum with those steps is a rate. It goes as the coupling to the fourth power:
        its grade is the square of ``factor``.
        """
        check_temperature(T)
        a, b = self._pair(a, b)
        E = self.energies
        high, low = (a, b) if E[a] >= E[b] else (b, a)
        down = self._raman_down(np.array([T], float), np.array([high]), np.array([low]))[0, 0]
        if high == a:
            return float(down)
        return 0.0 if T == 0 else float(down * np.exp(-(E[b] - E[a]) / (K_B * T)))

    def _raman_down(self, temperatures: np.ndarray, high: np.ndarray, low: np.ndarray):
        """:meth:`raman` from the states ``high`` down to ``low``, as [temperature, pair]. The
        temperatures are close together: they share the path of the first."""
        T, delta = temperatures[0], self.energies[high] - self.energies[low]
        out = np.zeros((len(temperatures), len(high)))
        # both phonons below the cut-off, and beyond 60 kT the weight is 1e-18
        top = np.minimum(K_B * self.lattice.debye - delta, 60 * K_B * T)
        for end in np.unique(top[top > 0]):                     # nearly all pairs: 60 kT
            same = np.flatnonzero(top == end)
            E1, dE = _path(end, min(K_B * T, end / 8))          # below the poles 2 pi i kT of n
            for pick in np.array_split(same, -(-len(same) // 32)):          # for the memory
                out[:, pick] = self._raman_integral(temperatures, E1, dE, high[pick], low[pick])
        return out

    def _raman_integral(self, temperatures, E1, dE, a, b):
        """The rates a[p] -> b[p] on the path E1, as [temperature, p]; X of the module docstring
        is [p, node, i, j] with the mode i absorbed and j emitted."""
        E, A = self.energies, self._strain
        n, m, pairs = len(E), len(A), np.arange(len(a))
        E2 = E1 + (E[a] - E[b])[:, None]                                         # [p, node]
        F = np.einsum("jpc,icp->pcij", A[:, b], A[:, :, a])          # <b|A_j|c><c|A_i|a>
        F[pairs, a] = F[pairs, b] = 0
        first = 1 / (E1[None, :, None] - (E - E[a][:, None])[:, None])          # [p, node, c]
        second = 1 / (E1[None, :, None] - (E[b][:, None] - E)[:, None])
        # c = a and c = b together, so that their near-cancellation costs no digits
        P = np.einsum("ip,jp->pij", A[:, a, a] - A[:, b, b], A[:, b, a])

        def amplitude(F, P):
            own = (P[:, None] / E1[:, None, None]
                   - P.swapaxes(1, 2)[:, None] / E2[:, :, None, None])
            return (first @ F.reshape(len(a), n, m * m)
                    - second @ F.swapaxes(2, 3).reshape(len(a), n, m * m)
                    + own.reshape(len(a), len(E1), m * m))

        X = amplitude(F, P)
        conjugate = X if not np.iscomplexobj(A) else amplitude(F.conj(), P.conj())
        square = np.sum(X * conjugate, axis=2)
        weight = [E1**3 * E2**3 / np.expm1(E1 / (K_B * T)) / -np.expm1(-E2 / (K_B * T))
                  for T in temperatures]
        return np.real(np.array([(w * square) @ dE for w in weight])) / (4 * np.pi**2 * _C_CM)

    # ------------------------------------------------------------ both together
    def _pair(self, a: int, b: int) -> tuple[int, int]:
        n = len(self.energies)
        a, b = range(n)[a], range(n)[b]
        if a == b:
            raise ValueError("give two different states")
        return a, b

    def _raman_matrices(self, temperatures: np.ndarray, a: int, b: int) -> list[np.ndarray]:
        """Raman rates [to, from] at each temperature: for a or b with every state, and between all
        states within :data:`POPULATED` kT (of the first temperature) of the lower of a and b."""
        E = self.energies
        near = E - min(E[a], E[b]) <= POPULATED * K_B * temperatures[0]
        wanted = np.outer(near, near)
        wanted[[a, b]] = wanted[:, [a, b]] = True
        i, j = np.nonzero(np.triu(wanted, 1))
        high = np.where(E[i] >= E[j], i, j)
        low = i + j - high
        matrices = []
        for T, down in zip(temperatures, self._raman_down(temperatures, high, low)):
            two = np.zeros((len(E), len(E)))
            two[low, high] = down
            two[high, low] = down * np.exp(-(E[high] - E[low]) / (K_B * T))
            matrices.append(two)
        return matrices

    def t1(self, T: float, a: int, b: int) -> Relaxation:
        """Relaxation time of the populations of the states a and b (numbered from 0) at T (K).

        From the rate matrix of one and two phonons between all states, with the coherences of
        close levels (module docstring): the time of the mode that carries the largest part of
        the difference p_a - p_b after it has been inverted. If a and b are closer than their
        width (a Kramers doublet at zero field), it is the initial rate of p_a - p_b for the
        states as given (:meth:`from_field`: those of definite J_z), and another choice of the
        two states has another T1.

        More states within the widths of a or b that relax with them (a cubic quartet at zero
        field) are refused: there is no single T1. Raman is taken between a or b and every state,
        and between all states that are populated: within :data:`POPULATED` kT of the lower of a
        and b, such as the nuclear states of a ground level.
        """
        a, b = self._pair(a, b)
        if not check_temperature(T) > 0:
            raise ValueError("T must be above 0 K")
        step = 1e-3
        temperatures = T * np.array([1.0, 1 - step, 1 + step])
        two = self._raman_matrices(temperatures, a, b)          # one integration for all three
        rate, weight, shares, notes, broad, close = self._rate(T, a, b, two[0])
        # the same coherences at the two temperatures beside, or the slope would jump
        low, high = (self._rate(t, a, b, x, close)[0] for t, x in zip(temperatures[1:], two[1:]))
        exponent = (np.log(high / low) / np.log((1 + step) / (1 - step))
                    if low > 0 and high > 0 else np.nan)
        # one power of the grade for one phonon, two for Raman
        g = np.exp(np.hypot(np.log(self.factor), np.log(LATTICE_FACTOR)))
        second = min(abs(shares.get("Raman", 0.0)), 1.0)      # a Raman part that takes away counts
        because = (f"coupling: {self.because}; isotropic Debye crystal, trusted within a factor "
                   f"{LATTICE_FACTOR:g} by judgement")
        if sum(value for name, value in shares.items() if name.startswith("via")) > 0.1:
            because += "; level energies as given"
        if self._rotation is None:
            because += "; no rotation term"
        for note in notes:
            log.warning("%s", note)
            because += f"; {note}"
        time = Graded(1 / rate if rate > 0 else np.inf, "s",
                      float(((1 - second) * g + second * g**2) * (1 + broad)), because)
        return Relaxation(time, shares, float(exponent), float(weight))

    def _rate(self, T: float, a: int, b: int, two: np.ndarray, close: np.ndarray | None = None):
        """(1/T1, weight, shares, notes, ratio of a broad level or 0, pairs of close levels)."""
        E = self.energies
        one = self._one_phonon(T, self._operators_of_one_phonon())
        out = one.sum(axis=0)                                   # total rate out of each state
        if close is None:
            close = _close(E, out, a, b)
        jumps = np.sqrt(self._gamma(T)) * self._operators_of_one_phonon()
        _refuse_a_ground_multiplet(E, jumps, a, b)
        term, path = _coherences(E, jumps, close, a, b)
        total = one + two + term
        rate, weight, flux, via = _slowest(total, a, b)
        # widths of the levels that carry the transfer over their distance to a and b. A state
        # within 1/BROAD_RATIO widths of a or b is of their own level (a nuclear state): no
        # broader than they are, it could not reach the ratio that is said
        width = out / (2 * np.pi * _C_CM)
        distance = np.abs(E[:, None] - E[[a, b]]).min(axis=1)
        own = distance <= max(width[a], width[b]) / BROAD_RATIO
        ratio = {y: width[y] / distance[y]
                 for y, value in via.items() if not own[y] and abs(value) > 0.01 * abs(flux)}
        y = max(ratio, key=ratio.get, default=None)
        broad = 0.0 if y is None or ratio[y] <= BROAD_RATIO else float(ratio[y])
        level = "" if not broad else (f"the level at {E[y]:.4g} cm^-1 is {width[y]:.3g} cm^-1 "
                                      f"broad at {T:g} K, {broad:.2g} times its distance to the "
                                      "states asked for")
        # Raman is the part on top of the steps through real levels: if it takes away most of
        # everything else, second order says nothing
        # The Raman part of every path is d flux / d ln(Raman rates): the flux goes with the rates
        h = 1e-4
        up, down = (_slowest(one + (1 + x) * two + term, a, b) for x in (h, -h))
        of_raman = {y: (up[3].get(y, 0.0) - down[3].get(y, 0.0)) / (2 * h) for y in via}
        second = (up[2] - down[2]) / (2 * h)
        rounding = 1e-9 * (one + two)[:, [a, b]].sum()
        if (broad > 1 or second < -RAMAN_CANCELS * (flux - second) - rounding
                or min(flux, rate) < -rounding):
            raise ValueError("the levels are not sharp enough for rates of one and two phonons"
                             + (f": {level}" if level else f" at {T:g} K")
                             + "; go to a lower temperature, or the coupling is too strong")
        if _cancelled(rate, one[:, [a, b]].sum(), close):
            rate = flux = 0.0
        notes = [level] if level else []
        if abs(E[a] - E[b]) <= (width[a] + width[b]) / 2:
            notes.append("the two states are closer than their width: the initial rate of "
                         "p_a - p_b for the states as given")
        shares = {}
        if flux > 0:
            shares = {"direct": (one[a, b] + one[b, a]) / flux, "Raman": second / flux}
            for y in range(len(E)):                    # first steps, and coherences, by level
                value = via.get(y, 0.0) + path[y] - of_raman.get(y, 0.0)          # one phonon
                if abs(value) > 1e-9 * flux:
                    name = "direct" if y in (a, b) else f"via {E[y]:.4g} cm^-1"
                    shares[name] = shares.get(name, 0.0) + value / flux
        return rate, weight, shares, notes, broad, close

    def least(self, T: float, a: int, b: int) -> Graded:
        """1/T1 (1/s) of the states a and b from the rotation of the surroundings alone, one
        phonon at a time: it needs no coupling parameter. In this isotropic crystal strain adds
        to the direct process; through other levels it is a floor where no two paths interfere."""
        a, b = self._pair(a, b)
        if self._rotation is None:
            raise ValueError("give the rotation operators")
        if not check_temperature(T) > 0:
            raise ValueError("T must be above 0 K")
        W = self._one_phonon(T, self._rotation)
        jumps = np.sqrt(self._gamma(T)) * self._rotation
        _refuse_a_ground_multiplet(self.energies, jumps, a, b)
        close = _close(self.energies, W.sum(axis=0), a, b)
        term = _coherences(self.energies, jumps, close, a, b)[0]
        rate = _slowest(W + term, a, b)[0]
        if _cancelled(rate, W[:, [a, b]].sum(), close):
            rate = 0.0
        return Graded(rate, "1/s", LATTICE_FACTOR, "rotation of the surroundings only; isotropic "
                      "Debye crystal, trusted within this factor by judgement")


# ---------------------------------------------------------------- coherences of close levels
def _refuse_a_ground_multiplet(E: np.ndarray, jumps: np.ndarray, a: int, b: int) -> None:
    """Refuses further states within the widths of a or b that relax with them, as in a cubic
    quartet at zero field: the coherences among them are not fast against T1, and there is no
    single one. A state does not count if no jump takes it to where one takes a or b: that of a
    nuclear spin that nothing couples to, if a and b have the same nuclear state."""
    out = np.sum(np.abs(jumps) ** 2, axis=(0, 1))
    width = out / (2 * np.pi * _C_CM)
    near = (np.abs(E[:, None] - E[[a, b]]) <= (width[:, None] + width[[a, b]]) / 2).any(axis=1)
    near[[a, b]] = False
    y = np.flatnonzero(near & (out > 0))
    if not len(y):
        return
    together = np.zeros(len(y), bool)
    for x in (a, b):
        overlap = np.einsum("mh,nhy->mny", jumps[:, :, x].conj(), jumps[:, :, y])
        together |= np.sum(np.abs(overlap) ** 2, axis=(0, 1)) > 1e-3 * out[x] * out[y]
    if together.any():
        raise ValueError(f"{together.sum()} more states within the widths of the two asked for "
                         f"(at {E[y][together][0]:.4g} cm^-1) relax with them: there is no single "
                         "T1; give a small field that splits them by more than their widths, or take a "
                         "and b with the same nuclear state")


def _close(E: np.ndarray, out: np.ndarray, a: int, b: int) -> np.ndarray:
    """The pairs of states (bool, n x n) whose coherence is kept. out : rate out of each state,
    1/s, its width."""
    width = np.sqrt(np.outer(out, out))
    close = (2 * np.pi * _C_CM * np.abs(E[:, None] - E[None, :]) <= COHERENCE_WIDTHS * width)
    close &= width > 0
    np.fill_diagonal(close, False)
    close[[a, b], [b, a]] = False
    return close


def _no_dark_state(E: np.ndarray, K: np.ndarray, close: np.ndarray) -> None:
    """Refuses couplings that leave a combination of degenerate levels without any phonon:
    what is in it stays there, and no single T1 follows. K = sum_m L^+ L."""
    out = K.diagonal().real
    scale = np.sqrt(np.outer(out, out))
    same = close & (2 * np.pi * _C_CM * np.abs(E[:, None] - E[None, :]) <= 1e-6 * scale)
    for i in np.flatnonzero(same.any(axis=1)):
        g = np.r_[i, np.flatnonzero(same[i])]
        if np.linalg.eigvalsh(K[np.ix_(g, g)] / scale[np.ix_(g, g)])[0] < 1e-10:
            raise ValueError(f"a combination of the degenerate levels at {E[i]:.4g} cm^-1 couples "
                             "to no phonon of these couplings (a dark state), so no single T1 "
                             "follows; give all strain components or split the levels")


def _coherences(E: np.ndarray, jumps: np.ndarray, close: np.ndarray, a: int, b: int):
    """(term, path): what the coherences between close levels add to the rate matrix.

    jumps : (m, n, n), sqrt(1/s), so that the one-phonon rates [to, from] are sum_m |jumps|^2.
    The density matrix obeys rho' = sum_m L rho L^+ - (K rho + rho K)/2 - i [H, rho] with
    K = sum_m L^+ L. The coherences rho_rs of the pairs ``close`` are solved for at rest,
    x = -(C <- C)^-1 (C <- P) p, and (P <- C) x is what they add to the populations p; its
    columns sum to zero. term : that addition, [to, from] with a zero diagonal. path[i] : the
    part of its a <-> b that runs through coherences of state i (half to each of the two).
    """
    n = len(E)
    r, s = np.nonzero(close)
    if not len(r):
        return np.zeros((n, n)), np.zeros(n)
    if len(r) > MOST_COHERENCES:
        raise ValueError(f"{len(r)} pairs of close levels are too many to solve for their "
                         "coherences; keep fewer states (n_states)")
    K = np.einsum("mhi,mhj->ij", jumps.conj(), jumps)
    _no_dark_state(E, K, close)
    turn = 2 * np.pi * _C_CM * (E[r] - E[s])
    among = np.zeros((len(r), len(r)), complex)
    for i in range(0, len(r), 512):                         # in parts: no second copy of it
        row = slice(i, i + 512)
        among[row] -= (K[np.ix_(r[row], r)] * (s[row, None] == s)
                       + (r[row, None] == r) * K[np.ix_(s[row], s)].conj()) / 2
        for L in jumps:
            among[row] += L[np.ix_(r[row], r)] * L[np.ix_(s[row], s)].conj()
    among[np.diag_indices(len(r))] -= 1j * turn
    into = np.zeros((len(r), n), complex)                   # a coherence from a population
    back = np.zeros((n, len(r)), complex)                   # a population from a coherence
    for L in jumps:
        into += L[r] * L[s].conj()
        back += L[:, r] * L[:, s].conj()
    p = np.arange(len(r))
    for state in (r, s):                                    # the parts of -(K rho + rho K)/2
        into[p, state] -= K[r, s] / 2
        back[state, p] -= K[s, r] / 2
    try:
        x = np.linalg.solve(among, into)
    except np.linalg.LinAlgError:       # a coherence nothing feeds, as between identical copies
        x = np.linalg.lstsq(among, into, rcond=None)[0]
        if np.abs(among @ x - into).max() > 1e-9 * np.abs(into).max():
            raise ValueError("the coherences of the close levels cannot be solved for these "
                             "couplings; separate the levels or give more strain components") \
                from None
    term = -(back @ x).real
    out = np.sum(np.abs(jumps) ** 2, axis=(0, 1))
    term[np.abs(term) <= 1e-12 * out] = 0.0                 # rounding of the rates out of a state
    np.fill_diagonal(term, 0.0)
    through = -(back[a] * x[:, b] + back[b] * x[:, a]).real
    path = np.zeros(n)
    np.add.at(path, r, through / 2)
    np.add.at(path, s, through / 2)
    return term, path


def _cancelled(rate: float, outflow: float, close: np.ndarray) -> bool:
    """Is the rate nothing but the rounding left when coherences undo the steps out of a and b?"""
    return bool(rate <= (1e-12 * outflow if close.any() else 0.0))


def _path(top: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights from 0 up to i height, across to top + i height, and down to top."""
    def panels(edges):
        half = np.diff(edges)[:, None] / 2
        x, w = _GAUSS
        return (edges[:-1, None] + half * (1 + x)).ravel(), (half * w).ravel()

    across, wa = panels(np.linspace(0, top, int(np.ceil(top / (2 * height))) + 1))
    # finer towards the axis, for a level close to an end
    up, wu = panels(height * np.r_[0.0, 4.0 ** np.arange(-5, 1)])
    return (np.r_[1j * up, across + 1j * height, top + 1j * up],
            np.r_[1j * wu, wa, -1j * wu])


def _reachable(step: np.ndarray, start: np.ndarray) -> np.ndarray:
    """States reached from ``start`` (bool) by the steps [to, from] (bool)."""
    seen = start.copy()
    while True:
        new = seen | step[:, seen].any(axis=1)
        if np.array_equal(new, seen):
            return seen
        seen = new


def _transfer(Q: np.ndarray, order: list, keep: int = 2) -> np.ndarray:
    """The rates [to, from] among the first ``keep`` states of ``order`` (a and b), directly and through
    all the other states, found by removing those one at a time (GTH, the elimination of
    Grassmann, Taksar and Heyman). It subtracts nothing and keeps its digits however fast the
    others are, as long as no rate is negative; between close levels a coherence can make a
    small one so."""
    M = Q[np.ix_(order, order)].copy()
    for k in range(len(order) - 1, keep - 1, -1):
        out = M[:k, k].sum()
        if out > 0:
            M[:k, :k] += np.outer(M[:k, k], M[k, :k] / out)
    return M[:keep, :keep]


def _paths(Q: np.ndarray, a: int, b: int, X: np.ndarray, M: np.ndarray) -> dict[int, float]:
    """{y: the part of the flux M[0, 1] + M[1, 0] whose first step goes to y} for the other
    states X."""
    A = np.diag(Q.sum(axis=0)[X]) - Q[np.ix_(X, X)]
    hit = np.linalg.solve(A.T, Q[np.ix_([a, b], X)].T).T     # from y: first back at a, or at b
    return {int(y): hit[1, i] * Q[y, a] + hit[0, i] * Q[y, b] for i, y in enumerate(X)}


def _left_soon(Q: np.ndarray, out: np.ndarray, F: np.ndarray, longest: float) -> np.ndarray:
    """Which states of F (indices) are left for states outside F, on average, within ``longest``
    seconds and within so few jumps that solving with F keeps its digits. None if no solving."""
    try:
        times = np.abs(np.linalg.inv(np.diag(out[F]) - Q[np.ix_(F, F)]))  # [spent in, from]
    except np.linalg.LinAlgError:
        return np.zeros(len(F), bool)
    return (times.sum(axis=0) <= longest) & (out[F] @ times <= MOST_JUMPS)


def _slowest(Q: np.ndarray, a: int, b: int) -> tuple[float, float, float, dict[int, float]]:
    """(rate, weight, flux, via) of the populations of a and b for the rates Q [to, from].

    flux : k_ab + k_ba through everything (:func:`_transfer`). via : see :func:`_paths`. weight :
    the share of the mode given in the recovery of an inverted pair.
    """
    pair = np.zeros(len(Q), bool)
    pair[[a, b]] = True
    reach = _reachable(Q > 0, pair)
    X = np.flatnonzero(reach & ~pair)
    returns = _reachable((Q > 0).T, pair)[X].all()           # every state reached comes back
    order = [a, b, *X]
    M = _transfer(Q, order)
    flux = float(M[0, 1] + M[1, 0])
    out = Q.sum(axis=0)
    lost = ("the rate asked for is lost in rounding beside those of states that relax far "
            "faster; give a higher temperature")
    try:
        via = _paths(Q, a, b, X, M) if len(X) and returns else {}
    except np.linalg.LinAlgError:
        raise ValueError(lost) from None
    # the transfer is slow against the time in the other states: all of them are taken out, and
    # the two populations are left
    alone = returns and _left_soon(Q, out, X, 1e-3 / flux if flux > 0 else np.inf).all()
    if alone and not flux > 0:
        return 0.0, 1.0, flux, via
    # the eigenmode of the rate matrix that holds most of p_a - p_b. Otherwise states that leave
    # for the others FAST times faster than a or b do anything are taken out first, or the
    # rounding of their rates would be all that is left of a slow rate. What stays of them is the
    # time spent there, C: (1 + C) dp/dt = L p, good to (rate / their rate)^2
    limit = FAST * max(out[a], out[b])
    fast = reach & ~pair & (alone | (out > limit))
    # judged as a set, not state by state: one may leave through another, and fast states that
    # pass to and fro among themselves may stay long (their sum is slow)
    while True:
        fast &= _reachable((Q > 0).T, ~fast)
        F = np.flatnonzero(fast)
        soon = _left_soon(Q, out, F, np.inf if alone or not limit > 0 else 2 / limit)
        if soon.all():
            break
        fast[F[~soon]] = False
    A = np.diag(out[F]) - Q[np.ix_(F, F)]
    S = [a, b, *np.flatnonzero(reach & ~pair & ~fast)]
    L = _transfer(Q, [*S, *F], len(S))
    np.fill_diagonal(L, 0.0)
    L -= np.diag(L.sum(axis=0))
    time = np.eye(len(S)) + (np.linalg.solve(A.T, Q[np.ix_(S, F)].T).T
                             @ np.linalg.solve(A, Q[np.ix_(F, S)]))
    B = np.linalg.solve(time, L)
    values, vectors = np.linalg.eig(B)
    inverse = np.linalg.solve(time.T, np.linalg.inv(vectors).T).T      # left vectors, on p(0)
    weights = ((vectors[0] - vectors[1]) * (inverse[:, 0] - inverse[:, 1])).real / 2
    # the stationary state: one if every state comes back, else those of the states that keep
    weights[np.argmin(np.abs(values)) if returns else -values.real <= 1e-13 * np.abs(L).max()] = 0.0
    # modes of one rate, as of copies of the ion that barely mix, are one exponential
    same = np.abs(values[:, None] - values[None, :]) <= 1e-3 * np.abs(values[:, None])
    best = same[np.argmax(np.abs(same @ weights))]
    k = int(np.argmax(np.where(best, np.abs(weights), -1.0)))
    rate = float(-values[k].real)
    # what eig rounds off, and what is left when its scaling of the states has gone wrong
    wrong = max(1e-14 * np.abs(B).max(), np.abs(B @ vectors - vectors * values).max())
    if wrong > 0.01 * abs(rate):
        raise ValueError(lost)
    return rate, float(weights[best].sum()), flux, via


@dataclass(frozen=True)
class Relaxation:
    """What :meth:`SpinLattice.t1` returns.

    t1 : the time, with its grade. shares : part of the transfer a <-> b that goes directly by
    one phonon, by Raman, and by way of each other level (first step there). exponent :
    d ln(1/T1) / d ln T. weight : share of the recovery that this one exponential holds.
    """

    t1: Graded
    shares: dict
    exponent: float
    weight: float

    def __str__(self) -> str:
        parts = ", ".join(f"{name} {100 * value:.3g} %" for name, value in
                          sorted(self.shares.items(), key=lambda s: -s[1])
                          if abs(value) >= 1e-3)
        text = f"T1 = {self.t1}\n  {parts}\n  1/T1 goes as T^{self.exponent:.2f} here"
        if self.weight < 0.95:
            text += (f"\n  not one exponential: this mode holds {100 * self.weight:.0f} % of the "
                     "recovery")
        return text
