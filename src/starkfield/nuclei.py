# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The nuclei around the ion: which there are, how they couple and how they modulate an echo.

Signs: H = mu_B B.g.S - mu_N g_n B.I: the moment of the electron is -mu_B g.S, that of a nucleus
+mu_N g_n I. Units: GHz, tesla, angstrom; echo delays in seconds. Positions and tensors of the
host nuclei are in the axes of the crystal field, measured from the ion.

Frozen ion: in a state with moment m = -dE/dB the ion is a classical dipole, and a nucleus sees
H = -mu_N g_n (B + B_ion(m)).I + I.Q.I. :class:`EchoModulation` says where that fails, and
:func:`with_nuclei` treats a few nuclei without it. The lattice is that of the undoped crystal:
how it relaxes around the ion is not known and is not guessed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from math import pi, prod
from typing import NamedTuple

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.spatial import cKDTree

from .cif import Crystal
from .constants import H_SI, MU_0, MU_B_SI
from .hyperfine import (_MU_N, Isotope, SpinHamiltonian, SpinSystem, _derivatives, _field, _images,
                        _isotopes, _spin, _tensor, isotope)
from .levels import finite_vector

__all__ = ["HostNucleus", "host_nuclei", "coupling", "field_at", "moment", "nuclear_hamiltonian",
           "EchoModulation", "Splitting", "with_nuclei"]

log = logging.getLogger(__name__)

_MU_N_SI = _MU_N * 1e9 * H_SI                        # J/T
_SPINLESS = {"Ar", "Th"}                             # no natural isotope with spin, not in the table
_SAME_PLACE = 0.05                                   # angstrom: two nuclei on one position
# angstrom: two partly occupied positions nearer than _SPLIT, or any two nearer than _OVERLAP, are
# alternatives (H2 is 0.74, an O-H seen by X-rays 0.68)
_SPLIT, _OVERLAP = 1.0, 0.5
_MOST_STATES, _MOST_QUADRATIC = 4096, 1024           # exact diagonalisation
_NEAREST = 32                                        # ion states each nucleus is checked with
# d and f series: symbols, electrons of the first atom outside the noble-gas core, full shell
_SERIES = [(row.split(), first, full) for row, first, full in (("Sc Ti V Cr Mn Fe Co Ni Cu Zn", 3, 10),
    ("Y Zr Nb Mo Tc Ru Rh Pd Ag Cd", 3, 10), ("Hf Ta W Re Os Ir Pt Au Hg", 4, 10),
    ("La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu", 3, 14),
    ("Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr", 3, 14))]
_CLOSED = set("Sc Y La Lu Ti Zr Hf V Nb Ta Mo W Zn Cd Hg Ag Au Ac Th".split())


@dataclass(frozen=True, eq=False)
class HostNucleus:
    """One isotope on one position near the ion.

    isotope : name ("89Y") or :class:`~starkfield.hyperfine.Isotope`, with a nuclear spin.
    position : from the ion, angstrom, crystal-field axes.
    abundance : probability that this position holds this isotope (isotope abundance times
    occupancy of the site). Nuclei on one position exclude each other.
    Q : quadrupole tensor in GHz, H = I.Q.I, crystal-field axes; None: none.
    """

    isotope: Isotope
    position: np.ndarray
    abundance: float = 1.0
    label: str = ""
    Q: np.ndarray | None = None

    def __post_init__(self):
        if isinstance(self.isotope, str):
            object.__setattr__(self, "isotope", isotope(self.isotope))
        if not self.isotope.I:
            raise ValueError(f"{self.isotope.name} has no nuclear spin")
        object.__setattr__(self, "position",
                           finite_vector(self.position, "position (angstrom)", nonzero=True))
        if not 0 <= self.abundance <= 1 + 1e-9:
            raise ValueError(f"an abundance is between 0 and 1, not {self.abundance:g}")
        if self.Q is not None:
            Q = _tensor(self.Q, "Q")
            if np.abs(Q - Q.T).max() > 1e-6 * np.abs(Q).max():
                raise ValueError("Q must be symmetric")
            object.__setattr__(self, "Q", Q)

    @property
    def distance(self) -> float:
        """From the ion, angstrom."""
        return float(np.linalg.norm(self.position))

    def __repr__(self) -> str:
        x, y, z = self.position
        return (f"HostNucleus({self.isotope.name} {self.label} at ({x:.3f}, {y:.3f}, {z:.3f}), "
                f"{self.distance:.3f} angstrom, abundance {self.abundance:.4g})")


# ---------------------------------------------------------------- from a crystal

def host_nuclei(crystal: Crystal, site: str | int, rmax: float, axes,
                isotopes=None, quadrupole=None) -> list[HostNucleus]:
    """The nuclei with spin on every position within ``rmax`` angstrom of the ion on ``site``.

    axes : 3 x 3, rows x, y, z of the crystal field in the Cartesian axes of the crystal
        (``Crystal.cartesian`` gives lattice directions; ``Environment.axes`` of an environment of
        this crystal is such a matrix), or the word "crystal" for these axes themselves. There is
        no default: a CIF file and a crystal-field fit rarely use the same axes, and nothing in the
        result shows that they were mixed up.
    isotopes : only these (names or :class:`~starkfield.hyperfine.Isotope`, which carry their
        abundance, e.g. of an enriched crystal). Default: the natural ones of every element.
    quadrupole : {site label: tensor in GHz, crystal Cartesian axes, for the atom as listed in the
        file}. It is turned with the symmetry operation that makes each neighbour. It is that of
        the most abundant isotope of the element with I >= 1; others get it times
        Q / (I (2I-1)) relative to that one.

    Returned by distance; two isotopes of a position are two entries with the same position.
    Deuterium ("D" in the file) holds 2H, all of it when 2H is named. A warning names the elements
    with an open d or f shell, whose own nuclei sit in the field of their electrons: by the
    oxidation state in the file, or without one every d or f element whose common ions are not
    closed. Split positions (two partly occupied ones closer than 1 angstrom, two full ones
    closer than 0.5, or such a split of the site of the ion) are taken as independent, with a
    warning: calculate one choice at a time. Atoms of two disorder groups farther apart are not
    noticed.
    """
    R = np.eye(3) if isinstance(axes, str) and axes == "crystal" else _tensor(axes, "axes")
    if np.abs(R @ R.T - np.eye(3)).max() > 1e-6 or np.linalg.det(R) < 0:
        raise ValueError("axes must be a right-handed set of orthogonal unit rows (or 'crystal')")
    chosen = None if isotopes is None else [
        isotope(i) if isinstance(i, str) else i for i in isotopes]
    if chosen is not None and not all(i.abundance > 0 and i.I > 0 for i in chosen):
        raise ValueError("isotopes: each needs a spin and an abundance above zero; give "
                         "Isotope(name, I, mu, Q, abundance) for one that does not occur in nature")
    tensors = {label: _site_tensor(crystal, label, t) for label, t in (quadrupole or {}).items()}
    centre, inverse = crystal.site(site).frac, np.linalg.inv(crystal.lattice)
    if tensors:
        operations = [np.array(x) for x in zip(*crystal.operations)], crystal.rotations()
    out, partly, unknown, bare, magnetic, split = [], [], set(), set(), set(), set()
    # only the sites that can hold a chosen isotope are searched (the ion's own, if none can)
    elements = None if chosen is None else tuple(
        {s.element for s in crystal.sites if _isotopes_on(s.element, chosen, set())}
    ) or (crystal.site(site).element,)
    for atom in crystal.neighbours(site, rmax=rmax, elements=elements):
        turn = None
        here = _isotopes_on(atom.element, chosen, unknown)
        if here and _open_shell(atom.element, atom.oxidation):
            magnetic.add(atom.element)
        for nucleus in here:
            Q = None
            if atom.label in tensors and nucleus.I >= 1:
                if turn is None:
                    turn = R @ _turn(crystal, atom.label, centre + atom.vector @ inverse, *operations)
                Q = _scaled(tensors[atom.label], nucleus, atom.element)
                Q = None if Q is None else turn @ Q @ turn.T
            if Q is None and nucleus.I >= 1:
                bare.add(f"{nucleus.name} on {atom.label}")
            out.append(HostNucleus(nucleus, R @ atom.vector,     # a file may round up to 1.01
                                   min(nucleus.abundance * atom.occupancy, 1.0),
                                   atom.label, Q))
            partly.append(atom.occupancy < 1 - 1e-6)
    if out:
        at = np.array([n.position for n in out])
        for i, j in cKDTree(at).query_pairs(_SPLIT):
            apart = np.linalg.norm(at[i] - at[j])
            if _SAME_PLACE <= apart < (_SPLIT if partly[i] and partly[j] else _OVERLAP):
                split |= {out[i].label, out[j].label}
    one = "in a copy of the file keep one of the alternatives (one disorder group), with "\
          "occupancy 1, and delete the others"
    if split:
        log.warning("%s: split positions, taken as independent atoms, so that both can be there at "
                    "once. Calculate one choice at a time: %s", ", ".join(sorted(split)), one)
    if _ion_split(crystal, site):
        log.warning("%s: the site of the ion is split. The nuclei are measured from the listed "
                    "position alone, and the other position of the ion is listed as a neighbour if "
                    "it has a spin. Calculate one choice at a time: %s", crystal.site(site).label, one)
    absent = [i.name for i in chosen or () if not any(n.isotope.name == i.name for n in out)]
    if absent:
        log.warning("no position within %g angstrom holds %s", rmax, ", ".join(absent))
    if magnetic:
        log.warning("%s: ions with an open d or f shell. Their nuclei sit in the field of their own "
                    "electrons, which is not here, so their numbers mean nothing unless the ion "
                    "is diamagnetic (for example Pd2+, low-spin Co3+)",
                    ", ".join(sorted(magnetic)))
    if unknown:
        log.warning("no data for the nuclei of %s: they are left out", ", ".join(sorted(unknown)))
    if bare:
        log.warning("no quadrupole tensor for %s: taken as zero, which in most crystals it is not",
                    ", ".join(sorted(bare)))
    return out


def _ion_split(crystal: Crystal, site) -> bool:
    """Whether the ion has a choice of positions: another partly occupied one within 1 angstrom, or
    its site is in a disorder group and no atom of another group takes the same position."""
    if any(a.occupancy < 1 - 1e-6 for a in crystal.neighbours(site, rmax=_SPLIT)):
        return True
    ion = crystal.site(site)
    if ion.disorder_group is None or ion.occupancy > 1 - 1e-6:
        return False
    return not any(crystal._distance(p, ion.frac) < _SAME_PLACE for s in crystal.sites
                   if s.disorder_group not in (None, ion.disorder_group)
                   for p in crystal.orbit(s.label))


def _isotopes_on(element: str, chosen, unknown: set) -> list[Isotope]:
    """The isotopes with spin of an element of a CIF file."""
    if element == "D":                      # deuterium as such; an Isotope given keeps its own
        pure = replace(isotope("2H"), abundance=1.0)
        if chosen is None:
            return [pure]
        return [pure if i == isotope("2H") else i for i in chosen if i.name == "2H"]
    if chosen is not None:
        return [i for i in chosen if _element(i.name) == element]
    natural = [i for i in _isotopes().values() if _element(i.name) == element]
    if not natural and element not in _SPINLESS:
        unknown.add(element)
    return [i for i in natural if i.I > 0 and i.abundance > 0]


def _open_shell(element: str, oxidation: float | None) -> bool:
    for symbols, first, full in _SERIES:
        if element in symbols:
            if not oxidation:
                return element not in _CLOSED
            return 0 < first + symbols.index(element) - oxidation < full
    return False


def _element(name: str) -> str:
    return name.lstrip("0123456789")


def _scaled(tensor: np.ndarray, nucleus: Isotope, element: str) -> np.ndarray | None:
    """The tensor of the reference isotope, for this one: the same field gradient."""
    element = "H" if element == "D" else element
    others = [i for i in _isotopes().values() if _element(i.name) == element and i.I >= 1]
    reference = max(others, key=lambda i: i.abundance, default=nucleus)
    if nucleus.name == reference.name:
        return tensor
    if nucleus.Q is None or not reference.Q:
        return None
    unit = [i.Q / (i.I * (2 * i.I - 1)) for i in (nucleus, reference)]
    return tensor * unit[0] / unit[1]


def _turn(crystal: Crystal, label: str, frac: np.ndarray, symmetry, rotations) -> np.ndarray:
    """Cartesian rotation of an operation that takes the listed atom of ``label`` to ``frac``;
    ``symmetry`` and ``rotations``: (W, t) and the Cartesian rotations of all operations."""
    listed = crystal.site(label).frac
    W, t = symmetry
    apart = W @ listed + t - frac
    distance = np.linalg.norm((apart - np.round(apart)) @ crystal.lattice, axis=1)
    k = int(distance.argmin())
    if distance[k] > 2 * crystal.tol:
        raise ValueError(f"no symmetry operation takes {label} to its neighbour at {frac}")
    return rotations[k]


def _site_tensor(crystal: Crystal, label: str, tensor) -> np.ndarray:
    """A quadrupole tensor checked against the symmetry of its site."""
    tensor = _tensor(tensor, f"quadrupole[{label!r}]")
    if label not in [s.label for s in crystal.sites]:
        raise ValueError(f"quadrupole: no site {label!r}; labels are "
                         f"{[s.label for s in crystal.sites]}")
    size = np.abs(tensor).max()
    if np.abs(tensor - tensor.T).max() > 1e-6 * size:
        raise ValueError(f"quadrupole[{label!r}] must be symmetric")
    for R in crystal.site_rotations(label):
        if np.abs(R @ tensor @ R.T - tensor).max() > 1e-2 * size:
            raise ValueError(f"quadrupole[{label!r}] does not have the symmetry of its site "
                             f"({crystal.site_symmetry(label)}): give it in the Cartesian axes of "
                             "the crystal, for the atom as listed in the file")
    return tensor


# ---------------------------------------------------------------- one nucleus and the ion

def _dipole(position: np.ndarray) -> np.ndarray:
    """(mu_0/4 pi)(3 r r^T/r^2 - 1)/r^3: the field (T) at r of a moment of 1 J/T, r in angstrom."""
    r = np.linalg.norm(position)
    n = position / r
    return MU_0 / (4 * pi) * (3 * np.outer(n, n) - np.eye(3)) / (r * 1e-10) ** 3


def coupling(nucleus: HostNucleus, g) -> np.ndarray:
    """A (GHz) in H = I.A.S between a host nucleus and an effective spin with the g tensor ``g``:

    A = (mu_0/4 pi) mu_B mu_N g_n (3 r r^T/r^2 - 1).g / r^3

    First index nucleus, last index effective spin, as in
    :class:`~starkfield.hyperfine.SpinHamiltonian`. Point dipoles: no contact or transferred
    hyperfine interaction, which for the nearest ligands can be as large.
    """
    scale = MU_B_SI * _MU_N_SI * nucleus.isotope.g_n / (H_SI * 1e9)
    return scale * _dipole(nucleus.position) @ _tensor(g, "g")


def field_at(nucleus: HostNucleus, moment) -> np.ndarray:
    """The field (tesla) at the nucleus of an ion with the moment ``moment`` (in mu_B)."""
    return _dipole(nucleus.position) @ (finite_vector(moment, "moment (mu_B)") * MU_B_SI)


def _state(system: SpinSystem, state: int) -> int:
    if not -system.dim <= state < system.dim:     # a negative number counts from the top
        raise ValueError(f"the ion has {system.dim} states, from 0: there is no state {state}")
    return state % system.dim


def moment(system: SpinSystem, state: int, B=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The moment -dE/dB (mu_B) of level ``state`` of the ion, numbered from 0, at the field B. A
    state of a degenerate level has none of its own (``ValueError``)."""
    B, state = _field(B), _state(system, state)
    energies, vectors = eigh(system.hamiltonian(B))
    gradient, _, _, inverse = _derivatives(system.H1, system.H2, B[None], energies[None],
                                           vectors[None], np.array([state]))
    if np.count_nonzero(inverse == 0) > 1:
        raise ValueError(f"state {state} is one of a degenerate level at B = {B} T and has no "
                         "moment of its own: give a field that splits it")
    return -gradient[0] / (MU_B_SI / H_SI / 1e9)


def nuclear_hamiltonian(nucleus: HostNucleus, moment=(0, 0, 0), B=(0, 0, 0)) -> np.ndarray:
    """H = -mu_N g_n (B + B_ion).I + I.Q.I in GHz, B_ion = :func:`field_at` of the ion's ``moment``
    (mu_B); states m_I ascending."""
    spin = _spin(nucleus.isotope.I)
    total = _field(B) + field_at(nucleus, moment)
    H = -_MU_N * nucleus.isotope.g_n * np.tensordot(total, spin, 1)
    if nucleus.Q is not None:
        H = H + np.einsum("ab,aij,bjk->ik", nucleus.Q, spin, spin)
    return H


# ---------------------------------------------------------------- echo modulation

class Splitting(NamedTuple):
    """``a``, ``b``: differences (GHz) of neighbouring nuclear levels with the ion in state a or b;
    ``contrast``: sin^2 of the angle between the two fields at a spin 1/2 (None for larger)."""

    label: str
    isotope: str
    distance: float
    abundance: float
    a: np.ndarray
    b: np.ndarray
    contrast: float | None


class EchoModulation:
    """Modulation of the two- and three-pulse echo of two states of the ion by the host nuclei.

    system : the :class:`~starkfield.hyperfine.SpinSystem` of the ion (``SpinHamiltonian.system()``),
        or a pair of them (ground, excited) for an optical line.
    a, b : the two states, numbered from 0 by energy; with a pair, a in the first and b in the
        second system.
    B : field in tesla, crystal-field axes.
    nuclei : :class:`HostNucleus` list, e.g. from :func:`host_nuclei`.

    Exact for the frozen ion (ideal pulses, nuclei at infinite temperature) and independent nuclei.
    No nucleus-nucleus coupling, direct or through the ion, and so no decay and no T2: only the
    modulation. A position holds one isotope or another, or none with spin, 1 - sum p + sum p V, and
    positions multiply as complex amplitudes (the real part of the product is returned). V is the
    amplitude of the echo: a photon echo detected as intensity shows V^2.

    ``second_order`` (GHz) is the most by which the frozen ion gets a difference of two levels of a
    nucleus wrong, mostly by the second order of the coupling. Each nucleus is diagonalised with the
    ion, so for one nucleus alone it is exact; of an ion with more than 32 states those beyond the
    nearest 32 enter in second order and it is an estimate. In the same order the nuclei act on each
    other through the ion, about as strongly, which is in neither the echo nor ``second_order``:
    just below the delay warning the echo of six equal nuclei has been wrong by 0.26.
    ``frozen`` is False where the states of the ion mix or this is not small against the splittings
    (where it is True they can still mix a little). It does not speak of the delays: two_pulse and
    three_pulse warn where 2 pi second_order delay exceeds 0.1 radian, a phase and not the error
    of the echo.
    """

    def __init__(self, system, a: int, b: int, B, nuclei):
        pair = system if isinstance(system, (tuple, list)) else (system, system)
        if not (len(pair) == 2 and all(isinstance(s, SpinSystem) for s in pair)):
            raise TypeError("system is a SpinSystem or a pair of them; of a SpinHamiltonian h "
                            "give h.system()")
        a, b = (_state(s, n) for s, n in zip(pair, (a, b)))
        if pair[0] is pair[1] and a == b:
            raise ValueError("a and b must be two different states")
        self.a, self.b, self.B = a, b, _field(B)
        self.nuclei = list(nuclei)
        self.moments = tuple(moment(s, n, self.B) for s, n in zip(pair, (a, b)))
        self._positions = _positions(self.nuclei)
        self._terms = [_Nucleus.of(n, self.moments, self.B) for n in self.nuclei]
        judged = [self._judge(s, n, k) for k, (s, n) in enumerate(zip(pair, (a, b)))]
        self.frozen = all(ok for ok, _ in judged)
        self.second_order = max(shift for _, shift in judged)
        self._told = False                                      # of delays that are too long

    def __repr__(self) -> str:
        trust = "frozen ion" if self.frozen else "frozen ion NOT justified (see the warning)"
        return (f"EchoModulation(states {self.a} and {self.b} at B = {self.B} T, "
                f"{len(self.nuclei)} nuclei on {len(self._positions)} positions; {trust}, splittings "
                f"off by up to {1e6 * self.second_order:.3g} kHz; no nucleus-nucleus coupling, no T2)")

    @property
    def frequencies(self) -> list[Splitting]:
        """One :class:`Splitting` per nucleus, in the order of ``nuclei``."""
        return [Splitting(n.label, n.isotope.name, n.distance, n.abundance,
                          np.diff(t.energies[0]), np.diff(t.energies[1]), t.contrast)
                for n, t in zip(self.nuclei, self._terms)]

    def two_pulse(self, tau) -> np.ndarray:
        """V(tau) of the echo pulse - tau - pulse - tau - echo (tau in seconds), 1 at tau = 0:
        for one nucleus Re Tr[U_b^+ U_a^+ U_b U_a]/(2I+1), U = exp(-2 pi i H tau)."""
        tau = np.asarray(tau, float)
        self._delays(np.abs(tau))
        return self._product(tau.ravel(), None, 0).real.reshape(tau.shape)

    def three_pulse(self, tau, T) -> np.ndarray:
        """V(tau, T) of the stimulated echo, pulse - tau - pulse - T - pulse - tau - echo (seconds,
        broadcast). The ion waits out T in state a or b, half the time each: the two products over
        the nuclei are added, not the factors of each nucleus. No relaxation during T."""
        tau, T = np.broadcast_arrays(np.asarray(tau, float), np.asarray(T, float))
        self._delays(np.abs(tau) + np.abs(T))
        both = [self._product(tau.ravel(), T.ravel(), stored) for stored in (0, 1)]
        return ((both[0] + both[1]) / 2).real.reshape(tau.shape)

    def _delays(self, delays: np.ndarray) -> None:
        """Warn, once, where the error of the splittings has become a phase that shows."""
        longest = float(np.max(delays, initial=0.0))
        phase = 2 * pi * 1e9 * self.second_order * longest
        if phase > 0.1 and not self._told:
            self._told = True
            log.warning("delays of %.3g us are too long for the frozen ion here: it gets splittings "
                        "wrong by up to %.3g kHz, %.2g radian (a phase, not the error of the echo), "
                        "and the nuclei act on each other through the ion, which is left out. Treat "
                        "the nuclei that couple most exactly with with_nuclei.", 1e6 * longest,
                        1e6 * self.second_order, phase)

    def _product(self, tau, T, stored) -> np.ndarray:
        total = np.ones(len(tau), complex)
        for members in self._positions:
            factor = 1 - sum(self.nuclei[k].abundance for k in members)
            for k in members:
                factor = factor + self.nuclei[k].abundance * self._terms[k].echo(tau, T, stored)
            total *= factor
        return total

    def _judge(self, system: SpinSystem, state: int, side: int) -> tuple[bool, float]:
        """Whether the ion can be taken as frozen in this state (a warning with numbers if not), and
        the most by which that gets a difference of two levels of a nucleus wrong (GHz).

        V = I.(mu_N g_n D).dH/dB mixes the state with the others j by |<j|V|s>| / gap. The error is
        too much if it is a tenth of the splitting, or more than the whole first-order effect of the
        ion, as in a state without a moment.
        """
        if not self.nuclei or system.dim < 2:
            return True, 0.0
        energies, vectors = eigh(system.hamiltonian(self.B))
        keep = np.argsort(np.abs(energies - energies[state]), kind="stable")[:_NEAREST]  # s first
        kept = vectors[:, keep]
        dH = _images(system.H1, system.H2, np.tile(self.B, (len(keep), 1)), kept.T)     # (3, n, k)
        others = np.arange(system.dim) != state
        elements = (vectors.conj().T @ dH[:, :, 0].T)[others]             # <j|dH/dB_a|s>, GHz/T
        gap = np.abs(energies - energies[state])[others]
        moments = kept.conj().T @ dH                                      # <j|dH/dB_a|k>
        drop = np.setdiff1d(np.arange(system.dim), keep)    # the states far away: second order
        away = vectors[:, drop].conj().T @ dH
        far = np.einsum("ajk,bjl,j->abkl", away.conj(), away, 1 / (energies[state] - energies[drop]))
        worst, excess, largest = None, 0.0, 0.0
        for nucleus, term in zip(self.nuclei, self._terms):
            I, g_n = nucleus.isotope.I, nucleus.isotope.g_n
            fields = _MU_N_SI * g_n * _dipole(nucleus.position)                        # tesla
            v = np.linalg.norm(elements @ fields, axis=1)                  # GHz per unit of I
            mixing = I * np.max(v / gap)
            spin = _spin(I)
            m = len(spin[0])
            both = (np.kron(np.diag(energies[keep]), np.eye(m))
                    + np.kron(np.eye(len(keep)), nuclear_hamiltonian(nucleus, B=self.B))
                    + sum(np.kron(moments[b], np.tensordot(fields[:, b], spin, 1))
                          for b in range(3)))
            turned = np.einsum("abkl,ac,bd->cdkl", far, fields, fields)
            both = both + sum(np.kron(turned[a, b], spin[a] @ spin[b])
                              for a in range(3) for b in range(3))
            levels, states = eigh(both)
            mine = np.sort(np.argsort(np.sum(np.abs(states[:m])**2, axis=0))[-m:])     # ion in s
            wrong = float(np.ptp(levels[mine] - energies[state] - term.energies[side]))
            largest = max(largest, wrong)
            own = abs(_MU_N * g_n) * np.linalg.norm(field_at(nucleus, self.moments[side]))
            over = max(mixing / 0.1,
                       wrong / (0.1 * np.ptp(term.energies[side]) + 1e-12),     # 1e-12 GHz: nothing
                       wrong / (own + 1e-9))                                   # 1e-9 GHz = 1 Hz
            if over > max(excess, 1.0):
                j = int(np.argmax(v / gap))
                worst, excess = (nucleus, gap[j], I * v[j], wrong, own), over
        if worst is None:
            return True, largest
        nucleus, distance, mixed, wrong, own = worst
        log.warning("the frozen ion does not hold for state %d: the %s at %.2f angstrom couples it "
                    "with %.3g MHz to a state %.3g MHz away. It gets the splittings wrong by up to "
                    "%.3g kHz, and the ion's first-order field gives %.3g kHz. Treat such nuclei "
                    "exactly with with_nuclei.", state, nucleus.isotope.name, nucleus.distance,
                    1e3 * mixed, 1e3 * distance, 1e6 * wrong, 1e6 * own if own > 1e-12 else 0.0)
        return False, largest


def _positions(nuclei) -> list[list[int]]:
    """Indices of the nuclei that share a position."""
    places: list[list[int]] = []
    at = np.zeros((len(nuclei), 3))
    for k, nucleus in enumerate(nuclei):
        near = np.linalg.norm(at[:len(places)] - nucleus.position, axis=1) < _SAME_PLACE
        if near.any():
            places[int(near.argmax())].append(k)
        else:
            at[len(places)] = nucleus.position
            places.append([k])
    for members in places:
        total = sum(nuclei[k].abundance for k in members)
        if total > 1.01:
            raise ValueError(f"the nuclei at {nuclei[members[0]].position} angstrom have together "
                             f"the abundance {total:g}: more than one atom on one position")
    return places


@dataclass(frozen=True)
class _Nucleus:
    """A nucleus with the ion in state a (0) and in state b (1)."""

    energies: tuple                 # GHz, ascending
    vectors: tuple
    contrast: float | None          # spin 1/2 only

    @classmethod
    def of(cls, nucleus, moments, B) -> _Nucleus:
        solved = [eigh(nuclear_hamiltonian(nucleus, m, B)) for m in moments]
        contrast = None
        if nucleus.isotope.I == 0.5:
            one, two = (B + field_at(nucleus, m) for m in moments)
            size = (one @ one) * (two @ two)
            contrast = float(np.sum(np.cross(one, two) ** 2) / size) if size else 0.0
        return cls(tuple(e for e, _ in solved), tuple(v for _, v in solved), contrast)

    def echo(self, tau, T, stored) -> np.ndarray:
        """The echo amplitude of this nucleus: two-pulse for T None, else with the ion in state
        ``stored`` during T."""
        if self.contrast is not None:                       # spin 1/2, closed form
            wa, wb = (2 * pi * 1e9 * (e[1] - e[0]) for e in self.energies)
            if T is None:
                one, two = 1 - np.cos(wa * tau), 1 - np.cos(wb * tau)
            else:
                kept, other = (wa, wb) if stored == 0 else (wb, wa)
                one, two = 1 - np.cos(other * tau), 1 - np.cos(kept * (tau + T))
            return 1 - self.contrast / 2 * one * two

        def U(side, t):                                     # exp(-2 pi i H t) for every t
            v = self.vectors[side]
            phases = np.exp(-2j * pi * 1e9 * np.outer(t, self.energies[side]))
            return (v * phases[:, None]) @ v.conj().T

        a, b = U(0, tau), U(1, tau)
        if T is None:
            ket, bra = b @ a, a @ b
        else:
            wait = U(stored, T)
            ket, bra = b @ wait @ a, a @ wait @ b
        return np.einsum("mij,mij->m", bra.conj(), ket) / len(self.energies[0])


# ---------------------------------------------------------------- ion and nuclei together

def with_nuclei(h: SpinHamiltonian | SpinSystem, nuclei) -> SpinSystem:
    """The ion and a few host nuclei as one :class:`~starkfield.hyperfine.SpinSystem`,
    diagonalised together.

    H = H_ion(B + sum_k B_k) - sum_k mu_N g_k B.I_k + sum_k I_k.Q_k.I_k
        - sum_k<l mu_N^2 g_k g_l I_k.D(r_k - r_l).I_l,     D(r) = (mu_0/4 pi)(3 r r^T/r^2 - 1)/r^3

    B_k = mu_N g_k D(r_k).I_k is the field of nucleus k at the ion. H_ion acts on it as on B, its
    own nucleus included: the part linear in B_k is, for a doublet, I_k.A_k.S with A_k of
    :func:`coupling`, and that is all for an ion without a quadratic term (then exact).

    A quadratic term (levels left out, to second order) is symmetric in the two field components,
    but those of one nucleus do not commute. What is odd in them is not in this matrix: it is zero
    for a singlet and of the size X B_k^2 for a doublet, so it grows with X and as 1/r^6 (1H at
    2.3 angstrom: 0.2 kHz in a model with X = 10 GHz/T^2, 2.6 kHz for an Er3+ doublet with
    X = -51 GHz/T^2).

    The warnings of the ion about second order are kept, but they compare its error with the span
    of all levels, which the nuclei widen: they can stay silent where the ion alone warns. Look at
    the levels of the ion alone first.

    Every nucleus given is there (``abundance`` is not used). States are
    |ion> x |m_1> x |m_2> ..., in the order given.
    """
    ion = h.system() if isinstance(h, SpinHamiltonian) else h
    nuclei = list(nuclei)
    for k, nucleus in enumerate(nuclei):
        for other in nuclei[:k]:
            if np.linalg.norm(nucleus.position - other.position) < _SAME_PLACE:
                raise ValueError(f"two nuclei at {nucleus.position} angstrom: choose one isotope "
                                 "for each position")
    sizes = [round(2 * n.isotope.I) + 1 for n in nuclei]
    size = ion.dim * prod(sizes)
    quadratic = ion.H2 is not None and np.any(ion.H2)
    most = _MOST_QUADRATIC if quadratic else _MOST_STATES
    if size > most:
        raise ValueError(f"the ion and {len(nuclei)} nuclei have {size} states, more than the "
                         f"{most} that are diagonalised exactly here: give fewer nuclei")

    def on(k):                                          # I_x, I_y, I_z of nucleus k, all nuclei
        before, after = prod(sizes[:k]), prod(sizes[k + 1:])
        return [sparse.kron(sparse.eye(before), sparse.kron(sparse.csr_array(s), sparse.eye(after)),
                            format="csr") for s in _spin(nuclei[k].isotope.I)]

    def both(electron, nuclear):
        return sparse.kron(sparse.csr_array(electron), nuclear, format="csr")

    one_ion, one_rest = sparse.eye(ion.dim), sparse.eye(prod(sizes))
    H0 = both(ion.H0, one_rest)
    H1 = [both(h1, one_rest) for h1 in ion.H1]
    spins = [on(k) for k in range(len(nuclei))]
    total = [sparse.csr_array((prod(sizes), prod(sizes)))] * 3     # sum_k B_k (T), operators
    for k, nucleus in enumerate(nuclei):
        g_n, mine = nucleus.isotope.g_n, spins[k]
        fields = _MU_N_SI * g_n * _dipole(nucleus.position)                            # tesla
        for a in range(3):
            H1[a] = H1[a] - _MU_N * g_n * both(one_ion, mine[a])
            for b in range(3):
                H0 = H0 + fields[a, b] * both(ion.H1[b], mine[a])
                total[b] = total[b] + fields[a, b] * mine[a]
                if nucleus.Q is not None:
                    H0 = H0 + nucleus.Q[a, b] * both(one_ion, mine[a] @ mine[b])
        for j, other in enumerate(nuclei[:k]):
            pair = (-_MU_N_SI**2 * g_n * other.isotope.g_n / (H_SI * 1e9)
                    * _dipole(nucleus.position - other.position))
            for a in range(3):
                for b in range(3):
                    H0 = H0 + pair[a, b] * both(one_ion, mine[a] @ spins[j][b])
    H2 = None
    if quadratic:                               # B -> B + sum_k B_k in sum_ab B_a B_b H2_ab
        for a in range(3):
            for b in range(3):
                H0 = H0 + both(ion.H2[a][b], total[a] @ total[b])
                H1[a] = H1[a] + 2 * both(ion.H2[a][b], total[b])
        H2 = np.array([[np.kron(x, one_rest.toarray()) for x in row] for row in ion.H2])
    if size <= 256:
        H0, H1 = H0.toarray(), [m.toarray() for m in H1]
    return SpinSystem(H0, H1, H2, ion._near)      # warns as the ion does, by the span of all levels
