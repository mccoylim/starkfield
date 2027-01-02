# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Crystal-field levels coupled to phonons.

    H = H_CF + sum_m E_m a_m^+ a_m + sum_m (a_m + a_m^+) V_m                          (cm^-1)

E_m = hbar omega_m is the energy of mode m and V_m an operator on the electronic states: the change
of the crystal field for the zero-point displacement x_m = sqrt(hbar^2 / (2 M_m E_m)) of the mode. H
is diagonalised in the product of the electronic states and up to n quanta per mode, so repeated
phonon emission and absorption, multi-phonon states and resonances are included.

V_m comes from first principles through :func:`coupling_from_displacement` (change of a point-charge
or superposition field with the ligand positions) and :class:`Phonons` (phonopy eigenvectors).

The physics covers PhononCEFlib.py of PyCrystalField (GPL-3.0, A. Scheie; A. Scheie et al., Phys.
Rev. B 112, 014415 (2025), 10.1103/4ps1-y3pk), which has one mode with at most one quantum. The
spectra in the tests are compared with it; its empirical factor 3 on the zero-point amplitude is not
used here.

>>> from starkfield import Hamiltonian, Ion
>>> yb = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d").solve({"B20": 300.0, "B40": -400.0})
>>> model = VibronicModel(yb, [Mode(150.0, {"B22": 40.0})], n_quanta=3)
>>> model.n_states, bool(model.convergence(8).max() < 0.1)
(32, True)
"""
from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import prod, sqrt

import numpy as np
from scipy import constants as sc
from scipy import sparse

from .constants import GHZ, MEV
from .environment import Environment
from .field import CrystalField, unit_factor
from .hamiltonian import Hamiltonian, _derivative_of
from .levels import populations
from .ligand_field import point_charge_field
from .neutron import Neutron
from .optical import Transitions, _orbital_reduction, voigt

__all__ = ["Mode", "VibronicModel", "zero_point_amplitude", "coupling_from_displacement", "Phonons",
           "read_phonopy"]

log = logging.getLogger(__name__)

_MAX_STATES = 4000
_DEGENERATE = 1e-6                                             # cm^-1, vibronic levels
_SAME_MODE = 0.01                                              # cm^-1, phonons


@dataclass(frozen=True, eq=False)
class Mode:
    """One vibration.

    energy : hbar omega in cm^-1. coupling : V in cm^-1, as crystal-field parameters (dict or
    ``CrystalField``: the changes dB^k_q for the zero-point displacement; no symmetry is required)
    or as a Hermitian matrix in the basis of the ion.
    """

    energy: float
    coupling: object
    label: str = ""

    def matrix(self, ion):
        """V in the basis of the ion."""
        v = self.coupling
        if isinstance(v, (Mapping, CrystalField)):
            return _derivative_of(ion).matrix(v, csr=True)
        v = v if sparse.issparse(v) else np.asarray(v)
        if v.shape != (ion.dim, ion.dim):
            raise ValueError(f"the coupling has shape {v.shape}; the ion has {ion.dim} states")
        if not np.isfinite(v.tocsr().data if sparse.issparse(v) else v).all():
            raise ValueError("the coupling contains nan or inf")
        if abs(v - v.conj().T).max() > 1e-8 * max(abs(v).max(), 1e-300):
            raise ValueError("the coupling must be Hermitian")
        return v


class VibronicModel:
    """Vibronic states of an ion coupled to one or several modes.

    Parameters
    ----------
    electronic : :class:`~starkfield.levels.LevelScheme` with eigenvectors (zero field or not), or a
        :class:`~starkfield.hamiltonian.Hamiltonian` together with ``params``.
    modes : :class:`Mode` objects or tuples ``(energy, coupling)`` or ``(energy, coupling, label)``.
        The model keeps a copy of each coupling; later changes of yours do not reach it.
    n_quanta : largest number of quanta, one number for all modes or one per mode. Check it with
        :meth:`convergence`; the number needed grows with (V/E)^2. Spectra at a temperature T also
        need n_quanta well above kT/E, which ``convergence`` does not test: with 3 quanta of
        100 cm^-1 at 300 K the Stokes line has 58 % of its area, with 12 quanta 98 %.
    k : orbital reduction factor of the moment, by default that of the level scheme, 1 with a
        Hamiltonian. It acts on ``neutron`` and the magnetic-dipole part of ``transitions``.
    emax : keep only the electronic levels up to this energy (cm^-1) above the lowest one. The
        coupling to the levels left out is neglected.

    Attributes
    ----------
    energies : of all vibronic states, ascending, cm^-1. They include neither the zero-point energy
        of the modes nor a shift to zero.
    vectors : ``vectors[e * n_phonon + p, i]``, amplitude of electronic state e (as in
        ``scheme.states``) and phonon state ``quanta[p]`` in the vibronic state i.
    quanta : (n_phonon, n_modes) occupation numbers of the phonon basis.
    """

    def __init__(self, electronic, modes: Sequence, n_quanta: int | Sequence[int] = 3, *,
                 params=None, emax: float | None = None, k: float | None = None):
        if isinstance(electronic, Hamiltonian):
            if params is None:
                raise ValueError("give the params of the Hamiltonian")
            electronic = electronic.solve(params, k=_orbital_reduction(None, k))
        elif params is not None:
            raise ValueError("params are only used with a Hamiltonian")
        elif k is not None:
            electronic = replace(electronic, k=_orbital_reduction(electronic, k))
        if electronic.vectors is None:
            raise ValueError("solve with vectors=True for a vibronic model")
        self.scheme = electronic
        modes = [m if isinstance(m, Mode) else Mode(*m) for m in modes]
        self.modes = [replace(m, coupling=dict(m.coupling) if isinstance(m.coupling, Mapping)
                              else deepcopy(m.coupling)) for m in modes]
        if not self.modes or any(not (np.isfinite(m.energy) and m.energy > 0) for m in self.modes):
            raise ValueError("give at least one mode, each with a positive energy")
        number = [n_quanta] * len(self.modes) if np.ndim(n_quanta) == 0 else list(n_quanta)
        if len(number) != len(self.modes) or any(
                not (np.isfinite(n) and n == int(n) and n >= 0) for n in number):
            raise ValueError("n_quanta must be a non-negative integer, or one per mode")
        self.n_quanta = tuple(int(n) for n in number)
        if emax is not None and not emax >= 0:
            raise ValueError(f"emax is measured from the lowest level and cannot be {emax}")
        self.emax = emax

        self._n_levels = (len(electronic) if emax is None
                          else int(np.sum(electronic.relative <= emax)))
        self._n_electronic = int(electronic.degeneracy[:self._n_levels].sum())
        self._basis = electronic.vectors[:, :self._n_electronic]
        self.n_states = self._n_electronic * prod(n + 1 for n in self.n_quanta)
        if self.n_states > _MAX_STATES:                # before the phonon basis takes memory
            raise ValueError(f"{self.n_states} vibronic states (limit {_MAX_STATES}): "
                             "lower n_quanta or emax")
        self.quanta = np.array(list(itertools.product(*(range(n + 1) for n in self.n_quanta))))
        self.energies, self.vectors = np.linalg.eigh(self.matrix())

    def __repr__(self) -> str:
        modes = ", ".join(f"{m.label or 'mode'} {m.energy:g} cm^-1" for m in self.modes)
        return (f"VibronicModel({self.scheme.ion.name}, {self._n_electronic} electronic states, "
                f"{modes}, n_quanta={self.n_quanta})")

    # ------------------------------------------------------------ Hamiltonian
    def _position(self, m: int) -> np.ndarray:
        """a_m + a_m^+ in the phonon basis."""
        factors = [np.eye(n + 1) for n in self.n_quanta]
        root = np.sqrt(np.arange(1, self.n_quanta[m] + 1))
        factors[m] = np.diag(root, 1) + np.diag(root, -1)
        out = np.eye(1)
        for f in factors:
            out = np.kron(out, f)
        return out

    def matrix(self) -> np.ndarray:
        """H in the product basis (cm^-1)."""
        electronic = self.scheme.states[:self._n_electronic]
        phonon = self.quanta @ np.array([m.energy for m in self.modes])
        h = np.diag(np.add.outer(electronic, phonon).ravel()).astype(self._basis.dtype)
        for i, mode in enumerate(self.modes):
            v = self._basis.conj().T @ (mode.matrix(self.scheme.ion) @ self._basis)
            h = h + np.kron((v + v.conj().T) / 2, self._position(i))
        return h

    def convergence(self, n_states: int | None = None, extra: int = 1) -> np.ndarray:
        """|change| (cm^-1) of the lowest ``n_states`` energies if every mode gets
        ``extra`` more quanta.

        Default: as many states as there are electronic ones. The highest states of a truncated
        phonon space are never converged.
        """
        n = self._n_electronic if n_states is None else n_states
        larger = VibronicModel(self.scheme, self.modes, [k + extra for k in self.n_quanta],
                               emax=self.emax)
        return np.abs(larger.energies[:n] - self.energies[:n])

    # ------------------------------------------------------------ character of the states
    @cached_property
    def _probability(self) -> np.ndarray:
        """|amplitude|^2, indexed [electronic state, phonon state, vibronic state]."""
        return np.abs(self.vectors.reshape(self._n_electronic, len(self.quanta), -1)) ** 2

    @property
    def electronic_weights(self) -> np.ndarray:
        """(n_states, n_levels): weight of each electronic level, summed over the phonons.

        Only sums over a degenerate vibronic level are independent of the choice of basis.
        """
        starts = np.r_[0, np.cumsum(self.scheme.degeneracy[:self._n_levels])[:-1]].astype(int)
        return np.add.reduceat(self._probability.sum(axis=1), starts, axis=0).T

    @property
    def phonon_weights(self) -> np.ndarray:
        """(n_states, n_phonon): weight of each set of occupation numbers ``quanta``."""
        return self._probability.sum(axis=0).T

    @property
    def mean_quanta(self) -> np.ndarray:
        """(n_states, n_modes): expectation value of a_m^+ a_m."""
        return self.phonon_weights @ self.quanta

    def to_table(self, unit: str = "cm^-1", n_levels: int | None = None,
                 components: int = 2) -> str:
        """Text table of the vibronic levels: energy above the ground state, degeneracy, mean number
        of quanta per mode, and the largest components "weight |electronic level; quanta>"."""
        edges = np.flatnonzero(np.diff(self.energies) > _DEGENERATE) + 1
        groups = np.split(np.arange(self.n_states), edges)[:n_levels]
        level = np.repeat(np.arange(self._n_levels), self.scheme.degeneracy[:self._n_levels])
        lines = [f"{'level':>5s} {'E/' + unit:>14s} {'g':>2s}  {'quanta':<{7 * len(self.modes)}s} "
                 "composition |electronic level; quanta>"]
        quanta = self.mean_quanta
        for i, group in enumerate(groups):
            energy = (self.energies[group[0]] - self.energies[0]) * unit_factor("cm^-1", unit)
            p = np.zeros((self._n_levels, len(self.quanta)))
            np.add.at(p, level, self._probability[:, :, group].mean(axis=2))
            largest = np.argsort(-np.round(p, 10), axis=None, kind="stable")[:components]
            parts = []
            for e, q in zip(*np.unravel_index(largest, p.shape)):
                parts.append(f"{p[e, q]:.2f} |{e}; {','.join(map(str, self.quanta[q]))}>")
            mean = " ".join(f"{x:6.3f}" for x in quanta[group].mean(axis=0))
            lines.append(f"{i:5d} {energy:14.4f} {len(group):2d}  {mean} {' + '.join(parts)}")
        return "\n".join(lines)

    # ------------------------------------------------------------ spectra
    def dress(self, operator) -> np.ndarray:
        """<f|O|i> between vibronic states of an electronic operator.

        operator : matrix in the electronic eigenstates (``v^+ O v``, as the ``moments`` of
            ``Neutron``), at least as large as the states kept here; a stack (..., n, n) is treated
            element-wise.
        """
        operator = np.asarray(operator)
        n = self._n_electronic
        if operator.ndim > 2:
            return np.array([self.dress(o) for o in operator])
        if operator.shape[0] != operator.shape[1] or len(operator) < n:
            raise ValueError(f"need a square matrix in at least {n} electronic states")
        psi = self.vectors.reshape(n, -1)
        image = (operator[:n, :n] @ psi).reshape(self.n_states, self.n_states)
        return self.vectors.conj().T @ image

    def neutron(self, **options) -> Neutron:
        """Magnetic neutron scattering of the vibronic states; ``options`` as for ``Neutron``.

        The moment acts on the electronic part only: phonon states appear through their admixture.
        """
        out = copy(Neutron(self.scheme, **options))
        out.moments, out.orbital = self.dress(out.moments), self.dress(out.orbital)
        out.energies = self.energies / MEV
        return out

    def transitions(self, A=None, group=None) -> Transitions:
        """Optical transitions between the vibronic states; arguments as for ``Transitions``.

        The dipole operators do not depend on the displacement (Condon approximation): vibronic
        lines appear through the coupling V only.
        """
        out = copy(Transitions(self.scheme, A=A, group=group))
        out.md, out.ed = self.dress(out.md), self.dress(out.ed)
        out.energies = self.energies
        return out

    def displacement(self, mode: int = 0) -> np.ndarray:
        """<f|a_m + a_m^+|i>, the displacement of a mode in units of its zero-point amplitude."""
        x = self._position(range(len(self.modes))[mode])
        psi = self.vectors.reshape(self._n_electronic, len(self.quanta), self.n_states)
        image = np.einsum("pq,eqi->epi", x, psi).reshape(self.n_states, self.n_states)
        return self.vectors.conj().T @ image

    def phonon_spectrum(self, E, T: float, fwhm: float, gamma: float = 0.0,
                        mode: int = 0) -> np.ndarray:
        """Response of the displacement, sum_if p_i |<f|a + a^+|i>|^2 L(E - E_f + E_i), per cm^-1.

        E and the widths in cm^-1, T in kelvin; ``fwhm`` (Gaussian) and ``gamma`` (Lorentzian) are
        both full widths at half maximum. The position of the phonon in Raman or nuclear neutron
        scattering, without its cross-section. A warning is logged if more than 1 % of the
        population is in the highest phonon level kept.
        """
        p = populations(self.energies, T)
        self._check_population(p, T)
        strength = np.abs(self.displacement(mode)) ** 2 * p
        shift = self.energies[:, None] - self.energies[None, :]
        E = np.asarray(E, float)
        out = np.zeros_like(E)
        for f, i in zip(*np.nonzero(strength > 1e-10 * strength.max())):
            out = out + strength[f, i] * voigt(E - shift[f, i], fwhm, gamma)
        return out

    def _check_population(self, p: np.ndarray, T: float):
        """Warn if the cut at n_quanta removes thermally populated states."""
        occupied = p @ self.phonon_weights
        for i, (mode, n) in enumerate(zip(self.modes, self.n_quanta)):
            top = occupied[self.quanta[:, i] == n].sum()
            if n and top > 0.01:                               # n = 0 leaves the mode out
                log.warning("%s (%g cm^-1): %.0f %% of the population at %g K is in its highest "
                            "level, %d quanta; raise n_quanta", mode.label or f"mode {i}",
                            mode.energy, 100 * top, T, n)


# ---------------------------------------------------------------- coupling from displacements

def zero_point_amplitude(energy, mass):
    """sqrt(hbar^2 / (2 M E)) in angstrom, for hbar omega = ``energy`` in cm^-1 and ``mass`` in u.

    <x^2> = amplitude^2 in the ground state, and x = amplitude (a + a^+).

    >>> round(float(zero_point_amplitude(400.0, 15.999)), 4)
    0.0513
    """
    energy, mass = np.asarray(energy, float), np.asarray(mass, float)
    if not all(np.isfinite(x).all() and (x > 0).all() for x in (energy, mass)):
        raise ValueError("a zero-point amplitude needs positive, finite energies and masses")
    joule = energy * sc.h * sc.c * 100
    return np.sqrt(sc.hbar**2 / (2 * mass * sc.atomic_mass * joule)) * 1e10


def coupling_from_displacement(env: Environment, displacements,
                               model: Callable[[Environment], object] | None = None,
                               **options) -> dict[str, float]:
    """dB^k_q/dQ (cm^-1) at Q = 0 when every ligand moves from R_j to R_j + Q u_j.

    displacements : u_j, shape (n_ligands, 3), in angstrom, in the axes of ``env`` and relative to
        the ion. With u_j the zero-point displacement of a mode the result is its coupling V. For a
        single coordinate shared by equal ligands use ``zero_point_amplitude(energy, mass) * unit
        vector / sqrt(number of ligands)``; for a crystal see :meth:`Phonons.modes`.
    model : function from an ``Environment`` to parameters (dict or ``CrystalField``), e.g.
        ``lambda e: superposition_model(e, ...)``. Default:
        :func:`~starkfield.ligand_field.point_charge_field` with ``options`` (``ion``,
        ``shielding``, ``rk``, ``k``).

    Only linear coupling is kept. The derivative is a five-point difference with displacements of at
    most 0.02 angstrom. Its error is about 1e-7 of the change of the whole field; a parameter in
    which the ligands nearly cancel has a larger relative error, and one below 1e-6 is dropped.
    """
    u = np.asarray(displacements, float)
    if u.shape != env.vectors.shape:
        raise ValueError(f"need one displacement per ligand, shape {env.vectors.shape}")
    if not np.isfinite(u).all():
        raise ValueError("the displacements contain nan or inf")
    if model is None:
        model = lambda e: point_charge_field(e, **options)     # noqa: E731
    elif options:
        raise ValueError("options are only used with the default point-charge model")
    largest = np.linalg.norm(u, axis=1).max()
    if largest == 0:
        return {}
    h = 0.01 / largest
    total: dict[str, float] = {}
    size = 0.0                                                 # of the field itself
    for n, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        field = model(replace(env, vectors=env.vectors + n * h * u))
        if isinstance(field, CrystalField):
            field = field.to("starkfield").params
        for name, value in field.items():
            if not np.isfinite(value):
                raise ValueError(f"the model returned {name} = {value}; check its parameters "
                                 "and the ligand positions")
            total[name] = total.get(name, 0.0) + weight * float(value) / (12 * h)
            size = max(size, abs(float(value)))
    floor = 1e-6 * size * largest / env.distances.min()        # rounding of forbidden terms
    return {name: value for name, value in total.items() if abs(value) > floor}


@dataclass(eq=False)
class Phonons:
    """Phonons of a crystal, from arrays or from :func:`read_phonopy`.

    lattice : rows a, b, c in angstrom. positions : fractional, (n_atoms, 3). masses : in u.
    q : (n_q, 3) in units of the reciprocal lattice vectors. energies : (n_q, n_bands), cm^-1.
    eigenvectors : (n_q, n_bands, n_atoms, 3), Cartesian, mass-weighted, normalised to
    sum_j |e_j|^2 = 1 and orthogonal to each other at one q, with phonopy's phase: atom j in cell l
    moves along e_j exp(2 pi i q.(r_j + l)).
    """

    lattice: np.ndarray
    positions: np.ndarray
    masses: np.ndarray
    q: np.ndarray
    energies: np.ndarray
    eigenvectors: np.ndarray
    symbols: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.lattice = np.array(self.lattice, float)
        self.positions = np.array(self.positions, float)
        self.masses, self.q = np.array(self.masses, float), np.atleast_2d(np.array(self.q, float))
        self.energies = np.atleast_2d(np.array(self.energies, float))
        self.eigenvectors = np.array(self.eigenvectors, complex)
        shape = (len(self.q), self.energies.shape[1], len(self.masses), 3)
        if self.eigenvectors.shape != shape or self.energies.shape != shape[:2]:
            raise ValueError(f"eigenvectors must have shape (n_q, n_bands, n_atoms, 3) = {shape}")
        for name in ("lattice", "positions", "masses", "q", "energies", "eigenvectors"):
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} of the phonons contain nan or inf")
        if not (self.masses > 0).all():
            raise ValueError("the masses must be positive")
        for vectors in self.eigenvectors.reshape(len(self.q), shape[1], -1):
            if np.abs(vectors.conj() @ vectors.T - np.eye(shape[1])).max() > 1e-3:
                raise ValueError("the eigenvectors must be mass-weighted, normalised to 1 and "
                                 "orthogonal at each q-point")

    def _rotation(self, env: Environment) -> np.ndarray:
        """Cartesian axes of the phonons -> axes of ``env``, if ``env`` came from ``Crystal``."""
        a, b, _ = self.lattice
        normal = np.cross(a, b)
        x, z = a / np.linalg.norm(a), normal / np.linalg.norm(normal)
        return env.axes @ np.array([x, np.cross(z, x), z])   # Crystal: x along a, b in the xy plane

    def _match(self, env: Environment, site: int, rotation: np.ndarray, tol: float):
        """(atom index, vector from the ion in fractional coordinates) of every ligand."""
        wanted = env.vectors @ rotation @ np.linalg.inv(self.lattice)
        atoms, vectors = [], []
        for i, v in enumerate(wanted):
            offset = v + self.positions[site] - self.positions
            miss = np.linalg.norm((offset - np.round(offset)) @ self.lattice, axis=1)
            j = int(miss.argmin())
            if miss[j] > tol:
                raise ValueError(
                    f"ligand {i} ({env.labels[i]}) is {miss[j]:.3f} angstrom from the nearest "
                    "atom of the phonon calculation. Use the same structure and cell axes, "
                    "give 'rotation', or raise 'tol'")
            atoms.append(j)
            vectors.append(self.positions[j] + np.round(offset[j]) - self.positions[site])
        return np.array(atoms), np.array(vectors)

    def displacements(self, env: Environment, site: int, q: int, band: int, *,
                      cells: float | None = None,
                      rotation=None, tol: float = 0.05) -> list[np.ndarray]:
        """Zero-point displacements u_j (angstrom) of the ligands relative to the ion, in the
        axes of ``env``.

        One array for a mode at q = -q (zone centre or boundary), where the modes are real. A solver
        returns arbitrary complex mixtures of degenerate ones; the bands within 0.01 cm^-1 of
        their neighbours are therefore replaced by a real orthonormal basis, the one closest to
        the given eigenvectors (real ones stay as they are). Use all bands of such a set.

        Any other q has a partner -q of the same energy, and the two are combined into two standing
        waves: two arrays, two real modes. Arguments as in :meth:`modes`.
        """
        energy = self.energies[q, band]
        if energy < 1.0:
            raise ValueError(f"mode {band} at q-point {q} has energy {energy:.3g} cm^-1: acoustic "
                             "or unstable modes have no zero-point amplitude")
        rotation = self._rotation(env) if rotation is None else np.asarray(rotation, float)
        if rotation.shape != (3, 3) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
            raise ValueError("rotation must be an orthogonal 3 x 3 matrix")
        atoms, vectors = self._match(env, site, rotation, tol)
        paired = np.abs(2 * self.q[q] - np.round(2 * self.q[q])).max() > 1e-6
        cells = 1 + paired if cells is None else cells
        if not cells > 0:
            raise ValueError(f"cells must be positive, not {cells}")
        amplitude = zero_point_amplitude(energy, self.masses) / sqrt(cells)
        e = self.eigenvectors[q, band] if paired else self._real_mode(site, q, band)
        moved = amplitude[:, None] * e
        phase = np.exp(2j * np.pi * vectors @ self.q[q])
        u = (phase[:, None] * moved[atoms] - moved[site]) @ rotation.T
        if paired:
            # x_q = (X1 + i X2)/sqrt 2 and x_-q = (X1 - i X2)/sqrt 2
            return [sqrt(2) * u.real, -sqrt(2) * u.imag]
        return [u.real]

    def _real_mode(self, site: int, q: int, band: int) -> np.ndarray:
        """Eigenvector of ``band`` at q = -q, in a basis in which the ligands move in real patterns.

        Without the phase exp(-2 pi i q.r_j) of phonopy's convention the eigenvectors of one energy
        span a space with a real basis R. Of all R the one with the largest overlap with the given
        vectors is taken (orthogonal Procrustes problem). The phase is put back relative to
        ``site``.
        """
        order = np.argsort(self.energies[q])
        steps = np.cumsum(np.diff(self.energies[q, order], prepend=-np.inf) > _SAME_MODE)
        bands = np.sort(order[steps == steps[order == band]])
        phase = np.exp(2j * np.pi * (self.positions - self.positions[site]) @ self.q[q])[:, None]
        e = (self.eigenvectors[q, bands] * phase).reshape(len(bands), -1)
        e = e * np.exp(-0.5j * np.angle(np.sum(e**2, axis=1)))[:, None]     # real if it can be
        _, s, basis = np.linalg.svd(np.vstack([e.real, e.imag]), full_matrices=False)
        n = len(bands)
        if s[n:].max(initial=0) > 1e-4:
            raise ValueError(
                f"band {band} at q-point {q} is not a real mode, although q = -q. Either its "
                f"degenerate partner is missing or differs by more than {_SAME_MODE} cm^-1, or the "
                "eigenvectors do not have phonopy's phase exp(2 pi i q.(r_j + l))")
        left, _, right = np.linalg.svd(e.real @ basis[:n].T)
        real = (left @ right @ basis[:n])[list(bands).index(band)]
        return real.reshape(-1, 3) * phase.conj()

    def modes(self, env: Environment, site: int, q: int, band: int,
              model: Callable | None = None, *, cells: float | None = None, rotation=None,
              tol: float = 0.05,
              **options) -> list[Mode]:
        """The mode (or the two standing waves of +-q) with its coupling to the ion.

        env : surroundings of the ion with charges; ``site`` : index of the ion among the atoms of
            the phonon calculation; ``q``, ``band`` : indices.
        model, options : see :func:`coupling_from_displacement`.
        cells : number N > 0 of primitive cells that share the mode. In a crystal V ~ 1/sqrt(N), and
            an ion sees N wavevectors. By default one wavevector (N = 1), or one pair +-q (N = 2),
            stands for the whole branch. This is right if energy and pattern hardly depend on q;
            otherwise take a mesh of N wavevectors, one of each pair +-q, with ``cells=N``.
        rotation : matrix from the Cartesian axes of the phonons to those of ``env``. Default: for
            an ``env`` made by ``Crystal.environment`` from the same unit cell.
        """
        patterns = self.displacements(env, site, q, band, cells=cells, rotation=rotation, tol=tol)
        name = f"q{q} band {band}"
        labels = [name] if len(patterns) == 1 else [name + " cos", name + " sin"]
        energy = float(self.energies[q, band])
        return [Mode(energy, coupling_from_displacement(env, u, model, **options), label)
                for u, label in zip(patterns, labels)]


def read_phonopy(path) -> Phonons:
    """Phonons from ``mesh.yaml`` or ``band.yaml`` of phonopy, written with eigenvectors.

    phonopy's default units are assumed (THz, angstrom, u). Needs PyYAML. A. Togo, J. Phys. Soc.
    Jpn. 92, 012001 (2023), 10.7566/JPSJ.92.012001.
    """
    try:
        import yaml
    except ImportError:
        raise ImportError("reading phonopy files needs PyYAML (pip install pyyaml)") from None
    with open(path, encoding="utf-8") as file:
        data = yaml.load(file, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    try:
        points, phonon = data["points"], data["phonon"]
        bands = [p["band"] for p in phonon]
        lattice = data["lattice"]
        positions = [p["coordinates"] for p in points]
        masses = [p["mass"] for p in points]
        q = [p["q-position"] for p in phonon]
        frequency = np.array([[b["frequency"] for b in band] for band in bands])
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} is not a phonopy mesh.yaml or band.yaml ({error})") from None
    if "eigenvector" not in bands[0][0]:
        raise ValueError(f"{path} has no eigenvectors; run phonopy with --eigenvectors")
    parts = np.array([[b["eigenvector"] for b in band] for band in bands], float)
    return Phonons(lattice, positions, masses, q, frequency * 1000 * GHZ,
                   parts[..., 0] + 1j * parts[..., 1], [p.get("symbol", "X") for p in points])
