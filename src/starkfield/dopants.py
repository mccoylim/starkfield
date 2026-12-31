# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""What the other dopants do to an ion: instantaneous diffusion, flip-flops and spectral diffusion.

The ions are point magnetic dipoles at random positions (a Poisson gas, no lattice, no clustering).
An ion is given by the moments of the two states of interest, vectors in mu_B in one frame for all
ions (:func:`moments`). Densities are in ions per cm^3 and count the ions that are in one of these
two states; subsites whose moments differ are separate groups, each with its own density. Only the
magnetic dipole interaction is here: no exchange, electric or strain coupling, which for optical
transitions and near neighbours can matter.

With the dipole energy -(mu_0/4 pi r^3) m1.D.m2, D(u) = 3 u u^T - 1, every result below is an
average of |m1.D.m2| over the direction u (:func:`dipole_average`).
"""
from __future__ import annotations

import logging
from functools import cache
from math import pi, sqrt
from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import i0e, i1e, iti0k0

from .constants import H_SI, K_B_SI, MU_0, MU_B_SI
from .grade import Graded
from .hyperfine import SpinSystem, _derivatives, _field
from .nuclei import moment

__all__ = ["Moments", "moments", "dipole_average", "instantaneous_diffusion", "flip_flop_rate",
           "spectral_diffusion", "diffusion_echo", "phase_memory"]

log = logging.getLogger(__name__)

# Factors of the grades, set so that the published cases that the docstrings name are inside.
_WIDTH_FACTOR, _FLIP_FACTOR = 15.0, 30.0
_SLOWER = 10.0           # flip_flop_rate gives this fraction of the golden rule
_FLIP_BECAUSE = "a tenth of the golden rule for a pair; measured rates scatter this much"
_HOLDS = 1e-4            # T: below this, moments() warns. Neighbours and host nuclei reach this
_NO_MOMENT = 1e-5        # mu_B: a smaller change of moment is none (a nucleus has 5e-4)
_MOST_DENSE = 2e23       # ions per cm^3: more than the atoms of any solid
_FOREVER = 1e40           # s: an echo that has not fallen by then is taken never to fall
# Levy's law of index 1/2 is that of R/(2 Z^2), Z normal: the nodes Z of an average over it
_Z = np.exp(np.arange(np.log(1e-7), np.log(9.0), 0.05))
_WEIGHT = np.exp(-_Z**2 / 2) * _Z / np.sum(np.exp(-_Z**2 / 2) * _Z)


class Moments(NamedTuple):
    """Of the transition a to b of one ion. ``change``: m_b - m_a in mu_B; ``transition``:
    <a|m|b> in mu_B, complex (its overall phase means nothing); ``frequency`` in Hz.

    ``holds`` in tesla: ``change`` typically stays as given, to about 10 %, for field changes well
    below this. It is small near another level (B = 0 with nuclear spin) and at a clock point.
    Compare it with what the neighbours make, about mu_0 mu_B n |m|/3: 0.4 uT at 1e16 cm^-3 of
    ions of 10 mu_B, 0.4 mT at 1e19. Below it the first-order (static) coupling that uses
    ``change`` is not the whole of what they do.
    """

    change: np.ndarray
    transition: np.ndarray
    frequency: float
    holds: float


def moments(system: SpinSystem, a: int, b: int, B=(0.0, 0.0, 0.0)) -> Moments:
    """The :class:`Moments` of the levels ``a`` and ``b`` (numbered from 0) at the field B (tesla),
    with m = -dH/dB. Both levels need a moment of their own (``ValueError`` if degenerate). A
    warning is logged where ``holds`` is below 0.1 mT.

    >>> spin = SpinSystem.from_tensors(g=2 * np.eye(3))
    >>> m = moments(spin, 0, 1, (0, 0, 0.1))
    >>> m.change.round(6).tolist(), round(float(np.linalg.norm(m.transition)), 4)
    ([0.0, 0.0, -2.0], 1.4142)
    >>> round(m.holds, 6)
    0.01
    """
    B = _field(B)
    change = moment(system, b, B) - moment(system, a, B)
    energies, vectors = eigh(system.hamiltonian(B))
    if np.allclose(vectors[:, a], vectors[:, b]):
        raise ValueError("a and b are the same level: a transition needs two")
    _, curvature, elements, _ = _derivatives(
        system.H1, system.H2, np.array([B, B]), np.tile(energies, (2, 1)),
        np.tile(vectors, (2, 1, 1)), np.array([a, b]))
    unit = MU_B_SI / H_SI / 1e9                                     # GHz/T of one mu_B
    transition = -elements[1, a] / unit
    # the field at which, to lowest order, the change itself is gone, or a or b mixes with a level
    slope = np.linalg.norm(curvature[1] - curvature[0], 2) / unit   # mu_B/T
    gone = np.linalg.norm(change) / slope if slope else np.inf
    coupling = np.linalg.norm(elements, axis=2)                     # GHz/T, (2, levels)
    coupling[0, a] = coupling[1, b] = 0.0
    gap = np.abs(energies - energies[[a, b], None])
    mixed = (gap[coupling > 0] / coupling[coupling > 0]).min(initial=np.inf)
    holds = 0.1 * float(min(gone, mixed))
    if holds < _HOLDS:
        log.warning("the change of moment of levels %d and %d at B = %s T holds only for field "
                    "changes below about %.2g T, and neighbours and host nuclei make such changes: "
                    "diffusion computed from it can be far off, or a zero that is none. Flip-flops "
                    "and second-order shifts remain", a, b, B, holds)
    return Moments(change, transition, abs(float(energies[b] - energies[a])) * 1e9, holds)


@cache
def _sphere():
    """(directions (3, 200, 400), Gauss weights in z) of :func:`dipole_average`."""
    z, weight = np.polynomial.legendre.leggauss(200)
    phi = 2 * pi * np.arange(400) / 400
    s = np.sqrt(1 - z**2)[:, None]
    u = np.stack([s * np.cos(phi), s * np.sin(phi), np.broadcast_to(z[:, None], (200, 400))])
    return u, weight


def dipole_average(m1, m2) -> float:
    """<|m1 . (3 u u^T - 1) . m2*|> over all directions u, in the units of m1 times m2.

    For parallel unit vectors it is 4/(3 sqrt 3). Complex vectors are transition moments.
    """
    m1, m2 = _vector(m1, "m1"), _vector(m2, "m2").conj()
    u, weight = _sphere()
    value = np.abs(3 * np.tensordot(m1, u, 1) * np.tensordot(m2, u, 1) - m1 @ m2)
    return float(weight @ value.mean(axis=1) / 2)


def instantaneous_diffusion(change, partners, density, excited) -> Graded:
    """The rate 1/T2 (1/s) at which the pulses' flipping of other ions lets a two-pulse echo decay,
    E(2 tau) = exp(-2 tau/T2):

        1/T2 = (pi^2 mu_0/(6 h)) sum_g n_g p_g <|dm . D . dm_g|>

    change : dm = m_b - m_a (mu_B) of the observed ion (:attr:`Moments.change`); for an optical
        transition the excited minus the ground :func:`~starkfield.nuclei.moment`, which gives
        excitation-induced diffusion.
    partners : dm_g of each group of ions that the refocusing pulse flips, shape (3,) or (n, 3).
    density : ions per cm^3 of each group in the two states of its transition.
    excited : the fraction of them flipped, sin^2(theta/2) averaged over their line.

    Exact for the static dipole coupling of first order (J. R. Klauder and P. W. Anderson, Phys.
    Rev. 125, 912 (1962) for one kind of spin), for tau well above 1/(shift of a nearest
    neighbour): far below 1 ns here. It holds where dm does (:attr:`Moments.holds`). ``ValueError``
    for dm = 0: at a clock point other couplings remain.

    >>> rate = instantaneous_diffusion((0, 0, 2.0023), (0, 0, 2.0023), 1e17, 1.0)
    >>> print(f"{rate.value:.4g} {rate.unit}, factor {rate.factor:g}")
    8.281e+04 1/s, factor 1
    """
    change, partners, density = _groups(_real(change), _real(partners), density)
    _moves(change)
    excited = _per_group(excited, len(partners), "excited", 1.0)
    total = sum(n * p * dipole_average(change, m)
                for m, n, p in zip(partners, density, excited) if n * p)
    rate = pi**2 * MU_0 / (6 * H_SI) * MU_B_SI**2 * total
    return Graded(float(rate), "1/s", 1.0,
                  "the static first-order coupling of magnetic dipoles at random positions, for "
                  "the densities and flipped fractions given")


def flip_flop_rate(transition, partners, density, width: float, detuning) -> Graded:
    """The typical rate R (1/s) at which an ion exchanges its state with like ions, to a factor 30.
    The excess population of a marked set of ions decays as exp(-sqrt(R t)).

    transition : <a|m|b> (mu_B) of the observed ion (:attr:`Moments.transition`).
    partners : <a|m|b> of each group of ions it can exchange with, shape (3,) or (n, 3).
    density : ions per cm^3 of each group in the states a and b.
    width : full width at half maximum (Hz) of the inhomogeneous line of the spin transition.
    detuning : centre of each group's line minus that of the observed ion (Hz); 0 for
        magnetically equivalent ions.

    A tenth of the golden rule. That rule, |<ab|H|ba>|^2 F/hbar^2 for a pair, F the overlap of the
    two lines taken as Lorentzian, width/(pi (detuning^2 + width^2)), gives for ions at random
    positions (no mean rate: the nearest one dominates it) a distribution of rates that is Levy's
    with index 1/2, <exp(-rate t)> = exp(-sqrt(R t)), R = (16 pi^3/9) (sum_g n_g
    <sqrt(rate_g r^6)>)^2. It is too fast on average: in a crystal most near neighbours stay off
    resonance, where the rule averages the overlap over the line for each pair, and an ion and one
    near partner can only pass the excess back and forth (it falls to half, not to 0).
    Er3+:Y2SiO5 against the golden rule: 1/2 to 1/100 (Car et al., arXiv:1811.10285, measured
    lifetimes), 1.5 to 2.5 times (Welinski et al., arXiv:1802.03354, 2.1e4 1/s with a 10 MHz line),
    below 1/170 (Boettger et al., Phys. Rev. B 73, 075101 (2006), "below the kilohertz level",
    with a 10 MHz line). The factor holds the last case only for a line of about 10 MHz or more.

    R is the decay rate of the memory of the state, the rates out of the two states together, and
    does not depend on temperature: as the ensemble polarises, that out of the upper state grows to
    R and that out of the lower one goes to 0. A group detuned by more than the width counts only
    through the wings of the Lorentzian; with Gaussian lines it would be nearly nothing.
    """
    t, partners, density = _groups(transition, partners, density)
    if not _positive(width, "width"):
        raise ValueError("width is the full width of the spin line in Hz, above 0")
    detuning = np.asarray(detuning, float)
    if detuning.shape not in ((), (1,), (len(partners),)) or not np.isfinite(detuning).all():
        raise ValueError(f"detuning (Hz): one number, or one for each of {len(partners)} groups")
    detuning = np.broadcast_to(detuning, (len(partners),))
    overlap = width / (pi * (detuning**2 + width**2))
    root = sum(n * sqrt(f) * dipole_average(t, m)
               for m, n, f in zip(partners, density, overlap) if n)
    hbar = H_SI / (2 * pi)
    golden = 16 * pi**3 / 9 * (MU_0 / (4 * pi * hbar) * MU_B_SI**2 * root) ** 2
    return Graded(float(golden / _SLOWER), "1/s", _FLIP_FACTOR, _FLIP_BECAUSE)


def spectral_diffusion(change, partners, density, frequency, temperature: float) -> Graded:
    """The full width at half maximum Gamma_SD (Hz) of the frequency jumps of an ion whose
    neighbours flip, to a factor 15:

        Gamma_SD = (pi mu_0/(6 h)) sum_g n_g <|dm . D . dm_g|> sech^2(h nu_g/(2 k T))

    change : dm (mu_B) of the observed transition. partners : m_b - m_a of the flipping ions, one
    vector or one per group, another species or the same; density : ions per cm^3 of each group in
    these two states; frequency : their splitting nu_g in Hz; temperature in kelvin.

    Measured over calculated, for Er3+:Y2SiO5: 1.0 to 1.6 (Boettger et al., Phys. Rev. B 73, 075101
    (2006), Table I and p. 11: B along D1, 0.0015 to 0.02 %) and 1/11.5 (Welinski et al.,
    arXiv:1802.03354: 50 ppm, 8.7 mT near D1, excited-state spin, site 1 alone as partners). For
    isotropic g factors the formula is Eq. 8 and 9 of Boettger et al.; they are not enough for
    anisotropic ones. The direction of the field matters: at 2.25 T and 1.6 K a turn by 5 degrees
    from D1 takes their 57 kHz (0.02 %) to 26 or 121 kHz.

    The width counts every neighbour that flips, slowly or fast. How much of it an echo sees
    depends on rate tau (:func:`diffusion_echo`): for groups that flip at different rates compute
    the width of each and multiply their echoes. Fast ones are not harmless, they narrow only as
    1/sqrt(rate tau): at rate tau = 10 and 100 a two-pulse echo still sees 0.47 and 0.16 of their
    width, and 0.05 of that of a group at rate tau = 0.05. Welinski et al. put site 2, which they
    expect to flip about 150 times faster than site 1, into their constant width; counted here it
    doubles the calculated one, to 1/24 measured over calculated, outside the factor.

    sech^2 is for a partner with two levels: do not give every pair of a hyperfine manifold as a
    group (16 equally filled levels so taken give 8 times too much). Only the static coupling of
    first order is here (``ValueError`` for dm = 0, a clock point).
    That the two ions of a flip-flop change together is not counted (it lowers the width).
    """
    change, partners, density = _groups(_real(change), _real(partners), density)
    _moves(change)
    frequency = _per_group(frequency, len(partners), "frequency", np.inf)
    if not (np.isfinite(temperature) and temperature >= 0):
        raise ValueError(f"a temperature is 0 K or more, not {temperature}")
    total = sum(n * _sech2(nu, temperature) * dipole_average(change, m)
                for m, n, nu in zip(partners, density, frequency) if n)
    width = pi * MU_0 / (6 * H_SI) * MU_B_SI**2 * total
    return Graded(float(width), "Hz", _WIDTH_FACTOR,
                  "independent ions at random positions; a measured width is as far off as this")


def diffusion_echo(tau, width: float, rate: float, waiting: float = 0.0,
                   linewidth: float = 0.0, flip_flops: float = 0.0) -> np.ndarray:
    """The echo amplitude under spectral diffusion, without the population decay exp(-waiting/T1).
    ``rate`` is ONE rate (1/s) shared by all neighbours, as of spin-lattice relaxation (up plus
    down). Flip-flop rates differ from one neighbour to the next, and such a bath decays faster at
    short times: give it as ``flip_flops``, the R of :func:`flip_flop_rate`, not in ``rate``.

        E = exp(-2 pi tau (linewidth + (width/2) S)),    S = 2 g - (1 + q) f,
        x = rate tau,    q = exp(-rate waiting),
        g = exp(-x) (I0(x) + I1(x)),    f = exp(-x) (1/x) int_0^x I0

    tau : delay between the first two pulses (s); waiting : between the second and third (0:
    two-pulse echo); width : Gamma_SD (Hz) of :func:`spectral_diffusion`; linewidth : the width
    (Hz) from all else. S is exact, at every tau and waiting time, for neighbours that flip up and
    down at random and equally often (h nu small against k T). For polarised ones, with sech^2 in
    the width, it is right to first order in x; far beyond, the true share goes as sech and not as
    sech^2 (1.65 times this one at x = 100 for sech^2 = 0.36) and the decay computed is too slow.
    Eq. 3 of Boettger et al. (2006) with their S (Eq. 4) replaced: theirs is rate tau + 1 - q,
    first order in rate tau without the factor q on it.

    With ``flip_flops``, S is the mean over the neighbours' rates, rate + flip_flops/(2 Z^2) with
    Z normal (their exp(-rate t) then averages to exp(-sqrt(flip_flops t))), each neighbour
    flipping by itself. This bath has not been compared with an experiment.
    """
    width, rate = _positive(width, "width"), _positive(rate, "rate")
    waiting, linewidth = _positive(waiting, "waiting"), _positive(linewidth, "linewidth")
    flip_flops = _positive(flip_flops, "flip_flops")
    tau = np.asarray(tau, float)
    if not (np.isfinite(tau).all() and (tau >= 0).all()):
        raise ValueError("tau (s) must be 0 or more")
    spread = _spread(tau, rate, flip_flops, waiting)
    return np.exp(-2 * pi * tau * (linewidth + width / 2 * spread))


def phase_memory(width, rate, waiting: float = 0.0, linewidth: float = 0.0,
                 flip_flops=0.0) -> tuple[Graded, float]:
    """(T_M, x) of :func:`diffusion_echo`: the echo amplitude falls to 1/e at 2 tau = T_M (Eq. 7
    of Boettger et al.), and near there it goes as exp(-(2 tau/T_M)^x).

    ``rate`` is ONE rate shared by all neighbours (spin-lattice relaxation); the rate of
    :func:`flip_flop_rate` differs from one neighbour to the next and goes in ``flip_flops``.
    width, rate, flip_flops : numbers or :class:`~starkfield.grade.Graded`. Where one has a factor
    above 1, T_M is taken at both ends of the width and at 17 values across the range of each rate,
    since it need not rise or fall with a rate; the factor is that of the farther end. A T_M far
    beyond any lifetime, or inf, says that spectral diffusion does next to nothing here.
    """
    if isinstance(rate, Graded) and rate.because == _FLIP_BECAUSE:
        raise ValueError("rate is one rate shared by all neighbours; a flip-flop rate differs from "
                         "one to the next and decays the echo faster: give it as flip_flops")
    grades = [v for v in (width, rate, flip_flops) if isinstance(v, Graded)]
    f, g, h = [v.factor if isinstance(v, Graded) else 1.0 for v in (width, rate, flip_flops)]
    width, rate, flip_flops = [
        _positive(v.value if isinstance(v, Graded) else v, name)
        for v, name in ((width, "width"), (rate, "rate"), (flip_flops, "flip_flops"))]
    waiting, linewidth = _positive(waiting, "waiting"), _positive(linewidth, "linewidth")

    def spread(tau):
        return _spread(tau, rate, flip_flops, waiting)

    tau = _reach(spread, width, linewidth)
    x, factor = 1.0, 1.0
    if np.isfinite(tau):
        near = tau * np.array([1 - 1e-5, 1 + 1e-5])
        low, high = near * (linewidth + width / 2 * spread(near))
        x = float(np.log(high / low) / np.log(near[1] / near[0]))
        if max(f, g, h) > 1:
            rates = rate * np.unique(np.geomspace(1 / g, g, 17))[:, None]
            flips = flip_flops * np.unique(np.geomspace(1 / h, h, 17))

            def every(t):
                return _spread(t, rates, flips, waiting)

            longest = _reach(lambda t: every(t).min(), width / f, linewidth)
            shortest = _reach(lambda t: every(t).max(), width * f, linewidth)
            factor = max(min(longest, _FOREVER) / tau, tau / shortest, 1.0)    # 1: rounding
    because = "; ".join(v.because for v in grades if v.factor > 1)
    if not np.isfinite(tau):
        because = "the inputs given: these neighbours cause no decay here"
    return Graded(float(2 * tau), "s", float(factor), because or
                  "the width and rates given, neighbours flipping up and down equally often"), x


# ---------------------------------------------------------------- the echo

def _reach(spread, width: float, linewidth: float) -> float:
    """A delay tau at which 2 pi tau (linewidth + width/2 spread(tau)) is 1; inf if none."""
    def over(tau):
        return 2 * pi * tau * (linewidth + width / 2 * spread(tau)) - 1

    high = 1e-12
    while over(high) < 0:
        high *= 10
        if high > _FOREVER:
            return np.inf
    return brentq(over, high / 10 if high > 1e-12 else 0.0, high, xtol=1e-30)


# ---------------------------------------------------------------- inputs

def _spread(tau, rate, flip_flops, waiting: float):
    """S of :func:`diffusion_echo`, of shape tau x (rate, flip_flops broadcast).

    Why. A neighbour is +-1; I and J are its integrals over the two delays, in units of tau, and it
    shifts the phase by I - J. Its share S of the width is the mean |I - J|, which is (1 - q) M +
    q D: q of it the state is kept over the waiting time, D = E|I - J| with no waiting, and after
    a long one E|I - J| = E|I + J| = E max(|I|, |J|) = M. Given the states between, |I| does not
    depend on them, so M is the same for every waiting time, and |I - J| + |I + J| = 2 max at none
    gives D = 2 M - 2 g, 2 g the known mean |integral| over both delays together. With the
    characteristic functions of I, Parseval gives M - D = f. So M = 2 g - f, D = 2 g - 2 f.
    """
    nodes, weight = (_Z, _WEIGHT) if np.any(flip_flops) else (np.ones(1), np.ones(1))
    own = np.asarray(rate)[..., None] + np.asarray(flip_flops)[..., None] / (2 * nodes**2)
    q = np.exp(-own * waiting)
    x = np.multiply.outer(tau, own)
    y = np.maximum(x, 1e-7)
    far = np.maximum(y, 100.0)          # f: two terms of its series, good to 1e-4 of f out there
    f = np.where(y < 100, iti0k0(np.minimum(y, 100.0))[0] * np.exp(-y) / y,
                 (1 + 0.625 / far) / np.sqrt(2 * pi * far) / far)
    share = 2 * (i0e(y) + i1e(y)) - (1 + q) * f
    return np.where(x < 1e-7, 1 - q * (1 - x), share) @ weight       # M = 1, D = x


def _moves(change: np.ndarray) -> None:
    size = np.linalg.norm(change)
    if size < _NO_MOMENT:
        raise ValueError(f"the change of moment is {size:.2g} mu_B: a clock transition, or a field "
                         "at which the levels have no moment of their own. The static coupling of "
                         "first order is gone there and this formula would give a zero that is "
                         "none: second-order shifts by the neighbours' fields and flip-flops with "
                         "like ions (flip_flop_rate) remain")


def _sech2(frequency: float, temperature: float) -> float:
    """sech^2(h nu / 2 k T): 1 for two equally filled states, 0 for a polarised pair."""
    if temperature == 0:
        return 0.0 if frequency else 1.0
    y = np.exp(-H_SI * frequency / (2 * K_B_SI * temperature))
    return float((2 * y / (1 + y * y)) ** 2)


def _positive(value, name: str) -> float:
    if isinstance(value, Graded):
        raise ValueError(f"{name}: give the number (.value of the graded number)")
    if not (np.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be 0 or more, not {value}")
    return float(value)


def _array(value) -> np.ndarray:
    try:
        out = np.asarray(value)
    except ValueError:                                  # a whole Moments, or ragged rows
        out = None
    if out is None or out.dtype.kind not in "iufc":
        raise ValueError("moments are 3-vectors of numbers (mu_B): of a Moments give .change "
                         "or .transition")
    return out


def _real(value) -> np.ndarray:
    out = _array(value)
    if np.abs(out.imag).max(initial=0) > 1e-9 * np.abs(out).max(initial=0):
        raise ValueError("a change of moment is real: give .change of moments(), not .transition")
    return out.real


def _vector(value, name: str) -> np.ndarray:
    vector = _array(value)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a 3-vector of finite numbers (mu_B)")
    return vector


def _per_group(value, n: int, name: str, most: float) -> np.ndarray:
    """One number for each of the n groups, from one number or from n of them."""
    out = np.asarray(value, float)
    if out.shape not in ((), (1,), (n,)):
        raise ValueError(f"{name}: one number, or one for each of the {n} groups, not {out.size}")
    if not (np.isfinite(out).all() and (out >= 0).all() and (out <= most).all()):
        limit = f" and {most:g} at most" if np.isfinite(most) else ""
        raise ValueError(f"{name} must be 0 or more{limit}, not {value}")
    return np.broadcast_to(out, (n,))


def _groups(central, partners, density):
    """(the vector of the observed ion, (n, 3) vectors of the groups, their densities in m^-3)."""
    partners = np.atleast_2d(_array(partners))
    if partners.ndim != 2 or partners.shape[1] != 3 or not np.isfinite(partners).all():
        raise ValueError("partners: one 3-vector (mu_B) or one row for each group")
    if np.asarray(density).size != len(partners):
        raise ValueError(f"density (ions per cm^3): one for each of the {len(partners)} groups")
    density = _per_group(density, len(partners), "density (ions per cm^3)", _MOST_DENSE)
    return _vector(central, "the moment of the observed ion"), partners, density * 1e6
