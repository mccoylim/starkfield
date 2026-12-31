# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The limit that the nuclei of the host set to an echo: a cluster-correlation expansion.

The ion is frozen (:mod:`starkfield.nuclei`): in state a or b it is a fixed moment m_s, and the
host nuclei evolve under H_a or H_b,

    H_s = sum_i [ -mu_N g_i (B + B_ion(m_s)).I_i + I_i.(Q_i + f_i M^s f_i).I_i ]
          + sum_i<j I_i.(C_ij + J^s_ij).I_j
    C_ij = -mu_N^2 g_i g_j D(r_i - r_j),      D(r) = (mu_0/4 pi)(3 r r^T/r^2 - 1)/r^3
    J^s_ij = f_i 2 Re(M^s) f_j,               f_i = mu_N g_i D(r_i)
    M^s_ab = sum_{k != s} <s|dH/dB_a|k><k|dH/dB_b|s> / (E_s - E_k)

The terms with M^s are the second order of the coupling to the ion, different in a and b: J couples
two nuclei through the ion, f M f acts on one nucleus (its real part like a quadrupole tensor, its
imaginary part like a field). The echo of pulse - tau - pulse - tau - echo, with the nuclei at
infinite temperature, is L(2 tau) = Tr[U_b^+ U_a^+ U_b U_a]/dim with U_s = exp(-2 pi i H_s tau). The
cluster-correlation expansion (W. Yang and R.-B. Liu, Phys. Rev. B 78, 085315 (2008)) writes L as a
product over clusters of nuclei, each propagated exactly: L = prod_C F_C,
F_C = L_C / prod of F over the clusters inside C.

With n ideal pi pulses at t (k - 1/2)/n (CPMG) the two branches alternate between U_a and U_b:
with V = U_b(s) U_a(s), V' = U_a(s) U_b(s), s = t/(2n), the branch that starts in a is
W_a = (V' V)^(n/2) for even n and V (V' V)^((n-1)/2) for odd n; W_b has V and V' exchanged, and
L(t) = Tr[W_b^+ W_a]/dim. An ion that is not frozen is in :mod:`starkfield.clock_echo`.
"""
from __future__ import annotations

import logging
import textwrap
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import ceil, e, pi, prod

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .constants import H_SI, K_B_SI, MU_0, MU_B_SI
from .hyperfine import _MU_N, SpinSystem, _images, _spin
from .nuclei import _MU_N_SI, _SAME_PLACE, EchoModulation, nuclear_hamiltonian, with_nuclei

__all__ = ["nuclear_echo", "NuclearEcho", "T2Limit"]

log = logging.getLogger(__name__)

_SMALL = 0.1                # a divisor of the expansion below this is counted
_NEGLECT = 1e-8             # below this a quotient has no digits left: the factor is 1 (counted)
_DECIDE = 0.02              # flagged clusters that move the envelope by more decide it
_OVER = 1e-6                # |L| above 1 by more than rounding: no echo does that
_PHASE = 0.02               # 2 pi third_order t above this is warned (radian), see the report
_NEAR = 0.2                 # a gap of the ion this close to two nuclear splittings is warned
_CHECKED = 8                # nearest drawn nuclei of each isotope diagonalised with the ion
_STATES = 32                # ion states in that diagonalisation, the nearest to a or b
_CHUNK = 2**21              # complex numbers in one batch of clusters


# ---------------------------------------------------------------- results

@dataclass(frozen=True)
class T2Limit:
    """What :meth:`NuclearEcho.t2` returns. ``seconds`` is None where there is no time to give."""

    seconds: float | None
    x: float | None = None          # exp(-(t/T2)^x)
    since: float = 0.0              # the fit used the times from here
    until: float = 0.0              # to here (s)
    modulation: float = 0.0         # largest distance of the curve from the envelope in that range
    left_out: int = 0               # times in that range that are not usable, and not used
    why: str = ""                   # why there is no time
    bare: int = 0                   # nuclei of a bath with I >= 1 and no quadrupole tensor
    drawn: int = 0                  # of this many
    revival: float = 0.0            # a rise of the envelope after that range, if above 0.1
    pulses: int = 1                 # 1: Hahn echo; n: CPMG with n pi pulses
    of: str = "envelope"            # what was fitted; "curve" for clock_echo, which gives no limit
    estimate: str = ""              # why the time is not a limit or what it rests on

    def __str__(self) -> str:
        sequence = "" if self.pulses == 1 else f"CPMG with {self.pulses} pi pulses"
        if self.seconds is None:
            kind = "estimate" if self.of == "curve" else "upper limit"
            text = f"no T2 {kind}{' for ' + sequence if sequence else ''}: {self.why}"
        else:
            text = f"T2 upper limit {1e3 * self.seconds:.4g} ms"
            reasons = []
            if self.bare:
                reasons.append(
                    f"no quadrupole tensor for {self.bare} of {self.drawn} nuclei; where symmetry "
                    "forbids one (the cubic sites of MgO) give a zero tensor, elsewhere the real echo "
                    "can last longer")
            if self.estimate:
                reasons.append(self.estimate)
            if self.of == "curve":
                text = f"T2 estimate {1e3 * self.seconds:.4g} ms: " + "; ".join(reasons)
            elif reasons:
                text = (f"T2 estimate {1e3 * self.seconds:.4g} ms, not a limit: "
                        + "; ".join(reasons))
            time = "t = total free evolution" if sequence else "t = 2 tau"
            text += (f" (host nuclei alone{'; ' + sequence if sequence else ''}; exp(-(t/T2)^x), "
                     f"x = {self.x:.3g}, {time}, fitted to the {self.of} from "
                     f"{1e3 * self.since:.3g} to {1e3 * self.until:.3g} ms)")
            if self.modulation > 0.01:
                text += f"; echo modulation, not in T2, moves the curve by up to {self.modulation:.2f}"
            if self.left_out:
                text += f"; {self.left_out} times left out that are not usable"
            if self.revival:
                text += (f"; after that range the {self.of} rises again by {self.revival:.2f} "
                         "(a revival of a small bath): the time "
                         + ("is that of" if self.of == "curve" else "limits")
                         + " the first decay for this bath")
        return text


@dataclass(frozen=True, eq=False, repr=False)
class NuclearEcho:
    """The echo of :func:`nuclear_echo`. The arrays go with ``times`` (s, total free evolution:
    2 tau for the Hahn echo); ``pulses`` is the number of pi pulses.

    curve : mean over the occupations; spread : its standard deviation over them.
    envelope : the factors of pairs and larger clusters alone; modulation : those of single nuclei.
    Each is averaged by itself, so curve is their product only for one occupation.
    flagged : the fraction of the clusters whose divisor nears zero; envelope_without leaves them
    out. impossible : True where |curve| of an occupation exceeds 1: the expansion failed there.
    convergence : the envelope with 0.8 of r_pair, of the radius and, from order 3, one order lower;
    "error", its standard error over the occupations (nan for one, which shows no scatter).
    bare : (nuclei of a bath with I >= 1 and no quadrupole tensor, nuclei of a bath). The others are
    those of :func:`nuclear_echo`, in GHz and K.
    """

    times: np.ndarray
    curve: np.ndarray
    spread: np.ndarray
    envelope: np.ndarray
    modulation: np.ndarray
    envelope_without: np.ndarray
    flagged: np.ndarray
    impossible: np.ndarray
    convergence: dict
    order: int
    r_pair: float | None
    radius: float
    count: float                    # nuclei in an occupation, mean
    occupations: int
    bare: tuple
    checked: int                    # nuclei diagonalised with the ion
    third_order: float
    through_ion: float
    direct: float
    mixing: float
    min_temperature: float
    pulses: int = 1

    @property
    def usable(self) -> np.ndarray:
        """False from the first time at which |curve| of an occupation exceeds 1, and where the
        clusters whose divisor nears zero decide the envelope: such a time is wrong or uncertain. A
        time that is not marked is not proven right: in dense baths of strongly coupled near nuclei
        (nine 19F) order 2 was off by 0.4 to 0.7 without a mark."""
        first = self.times[self.impossible].min(initial=np.inf)
        return (self.times < first) & (np.abs(self.envelope - self.envelope_without) <= _DECIDE)

    def t2(self) -> T2Limit:
        """The time at which exp(-(2 tau/T2)^x), fitted to the envelope (the mean over the
        occupations) until it falls below 0.05, reaches 1/e. It is an upper limit for the given
        nuclei, tensors and point-dipole couplings and for the mean over the baths: a single ion can
        last longer. With nuclei of I >= 1 and no quadrupole tensor it is an estimate, not a limit.
        The error of the expansion itself is not in it: compare ``order`` 3 (:attr:`usable`).
        Times that are not :attr:`usable` are not used (``left_out`` counts them). No time, with
        the reason, where more than a quarter of the times are of that kind, or the envelope does
        not decay through 1/e, rises again within the fitted range, comes back above 1/e after it
        (a revival of a small bath: use a larger one) or is not a stretched exponential. A smaller
        later rise is told with the time, which then limits the first decay for this bath."""
        k = np.argsort(self.times, kind="stable")
        t, envelope, curve = self.times[k], self.envelope[k], self.curve[k]
        good = self.usable[k]
        low = np.flatnonzero(good & (envelope < 0.05))           # below this a tail adds nothing
        end = low[0] + 1 if len(low) else len(t)
        left_out = int(np.count_nonzero(~good[:end]))
        t, envelope, curve = t[good], envelope[good], curve[good]
        last = end - left_out
        known = {"bare": self.bare[0], "drawn": self.bare[1], "pulses": self.pulses}
        broken = "" if not left_out else (
            f"the expansion fails at {left_out} of {end} times (from the first |L| above 1 on, or "
            "where clusters whose divisor nears zero decide)")

        def no(why):
            return T2Limit(None, why=f"{broken}; and {why}" if broken else why, **known)

        if left_out > end / 4:              # a fit through what is left would be a guess
            return T2Limit(None, why=f"{broken}: it cannot be trusted here", **known)
        if self.order < 2:
            return no("order 1 has no coupling between the nuclei: its envelope is 1, and what the "
                      "curve shows is echo modulation")
        if not (len(t) and envelope.min() < 1 / e):
            other = f"order, r_pair or bath{', or fewer pulses' if self.pulses > 1 else ''}"
            if self.impossible.any():       # nothing from the first such time on is ever used
                then = (", and after an |L| above 1 no later time is used, so longer times cannot "
                        f"help: try another {other}; none of these is sure to")
            elif left_out:
                then = (": longer times count only where the expansion holds, and it already fails "
                        f"at some; try them, or another {other}")
            else:
                then = ": give longer times; if it levels off, that is the floor of a small bath"
            return no(f"the envelope stays above 1/e (lowest {envelope.min(initial=1):.2f}){then}")
        risen = envelope - np.minimum.accumulate(envelope)
        rise = risen[:last].max(initial=0.0)                            # up to the end of the fit
        if rise > 0.1:                      # a decay does not come back: five times _DECIDE
            return no(f"the envelope rises again by {rise:.2f} (modulation or a revival of a small "
                      "bath)")
        back = envelope[last:].max(initial=0.0)
        if back > 1 / e:                    # then 1/e was not passed for good
            return no(f"after its decay the envelope comes back to {back:.2f}, above 1/e (a revival "
                      "of a small bath): use a larger one")
        t_fit, env_fit = t[:last], envelope[:last]
        if len(np.unique(t_fit[(env_fit > 0.1) & (env_fit < 0.9)])) < 4:     # for two parameters
            return no("fewer than 4 times where the envelope is between 0.1 and 0.9: give a finer "
                      "time axis")
        start = t[np.argmax(envelope < 1 / e)]
        fit = least_squares(lambda p: np.exp(-(t_fit / (p[0] * start)) ** p[1]) - env_fit,
                            [1.0, 2.0], bounds=([0.1, 0.3], [10.0, 8.0]))
        if np.abs(fit.fun).max() > 0.05:    # a curve that far off is another curve
            few = ""                        # many pulses bring out the rare strong occupations
            if self.pulses > 1 and not getattr(self, "exhaustive", False):
                few = f", or too few occupations ({self.occupations}): give more"
            return no(f"exp(-(t/T2)^x) misses the envelope by {np.abs(fit.fun).max():.2f}: a floor "
                      f"or a second time scale{few}")
        seconds = float(fit.x[0] * start)
        later = float(risen[last:].max(initial=0.0))
        return T2Limit(seconds, float(fit.x[1]), float(t_fit[0]), float(t_fit[-1]),
                       float(np.abs(curve - envelope)[:last].max()), left_out,
                       revival=later if later > 0.1 else 0.0, **known)

    def __repr__(self) -> str:
        longest, good = float(self.times.max()), self.usable
        change = {name: np.abs(value - self.envelope)[good].max(initial=0.0)
                  for name, value in self.convergence.items() if name != "error"}
        less = {"r_pair": "with 0.8 r_pair", "radius": "with 0.8 of the radius",
                "order": "one order lower"}
        told = "".join(f"{less[name]} {value:.2g}, " for name, value in change.items())
        lines = [f"NuclearEcho: {self.t2()}"]
        if not good.all():
            lines.append(f"  NOT usable at {np.sum(~good)} of {len(good)} times, first at "
                         f"{1e3 * self.times[~good].min():.3g} ms (see .usable)")
        lines += [
            f"  order {self.order}"
            + (f", r_pair {self.r_pair:g} angstrom" if self.order > 1 else "")
            + f"; {self.count:.0f} nuclei within {self.radius:.1f} angstrom, {self.occupations} "
            f"occupations; "
            + ("2 tau" if self.pulses == 1
               else f"CPMG with {self.pulses} pi pulses; total free evolution")
            + f" up to {1e3 * longest:.3g} ms",
            f"  largest change of the envelope: {told}standard error over the occupations "
            + (f"{self.convergence['error'][good].max(initial=0.0):.2g}" if self.occupations > 1
               else "unknown (one occupation)"),
            f"  frozen ion, {self.checked} nuclei diagonalised with it: splittings still wrong by up "
            f"to {1e9 * self.third_order:.3g} Hz "
            f"({2 * pi * 1e9 * self.third_order * longest:.2g} rad by the longest time), ion flips "
            f"{self.mixing:.1g}; through the ion (included) {1e9 * self.through_ion:.3g} Hz rms per "
            f"pair against {1e9 * self.direct:.3g} Hz direct; nuclei at infinite temperature, right "
            f"far above {self.min_temperature:.1g} K",
            "  left out: contact hyperfine interaction (point dipoles only), other dopants, "
            "instantaneous diffusion, spin-lattice relaxation"]
        return "\n".join(textwrap.fill(line, 96, subsequent_indent="    ") for line in lines)


# ---------------------------------------------------------------- the calculation

def nuclear_echo(system, a: int, b: int, B, nuclei, times, order: int = 2,
                 r_pair: float | None = None, occupations: int = 50, seed: int = 0,
                 pulses: int = 1) -> NuclearEcho:
    """The echo of two states of a frozen ion with the nuclei of its host, and from it
    (:meth:`NuclearEcho.t2`) a time: an upper limit of how long a measured echo takes to decay, for
    the given nuclei, tensors and point-dipole couplings and for the mean over the baths.

    system, a, b, B : as in :class:`~starkfield.nuclei.EchoModulation` (B in tesla).
    nuclei : :class:`~starkfield.nuclei.HostNucleus` list, e.g. ``host_nuclei`` within a radius.
        Each occupation puts on each position one isotope, or none with spin, by the abundances.
        A nucleus with I >= 1 needs its quadrupole tensor Q: without it the nuclei of one kind
        flip freely and the time comes out too short (about half, for a dense bath of 51V). A
        zero tensor says that there is none.
    times : total free evolution in seconds, 2 tau for the Hahn echo (some papers plot against tau).
    order : largest number of nuclei in a cluster. 1 is the echo modulation alone, no decay; 2 adds
        pairs; 3 is for the check of convergence, and too slow for spin 7/2 (512 states a triple).
    r_pair : the nuclei of a cluster are all within this of each other (angstrom); from order 2.
    occupations, seed : number of random occupations and the seed of the generator.
    pulses : 1 is the two-pulse (Hahn) echo; n ideal pi pulses at t (k - 1/2)/n otherwise (CPMG).
        With ideal pulses and a frozen ion XY4 and XY8 give the same echo as CPMG.

    A frozen ion is a condition: ``ValueError`` where the second order is not ten times smaller
    than what the moments of a and b move a near nucleus by (clock points, zero-field singlets), and
    where a drawn nucleus mixes the states of the ion (leave its position out of the list: ions
    with such a neighbour are a group of their own).

    What is left out: third and higher orders of the coupling to the ion, which change a splitting
    of one nucleus by up to ``third_order`` (warned where 2 pi third_order t exceeds 0.02 radian;
    between pairs through the ion it is not estimated); flips of the ion by the nuclei, of
    probability ``mixing`` = sum_i <V_i^+ V_i>/gap^2; two nuclei flipping together with the ion,
    where a gap of the ion is close to the sum of their splittings (warned within 20 % of the two
    largest only; off by 0.3 to 0.4 for 171Yb at 2 mT with two 1H); contact and transferred hyperfine
    interaction; larger clusters and farther nuclei (``convergence``); other dopants and defects,
    their spins and instantaneous diffusion, and spin-lattice relaxation, which this module cannot
    estimate. Infinite temperature holds where k_B T is far above h nu of every nucleus
    (``min_temperature``).

    A truncated expansion can fail: where the nuclei are dense and modulate the echo, |curve| of an
    occupation can exceed 1 by many orders of magnitude. That is warned, :attr:`NuclearEcho.usable`
    marks the times, and nothing is clipped or left out of the mean.
    ``through_ion`` and ``direct`` : rms over the pairs of J and C (Frobenius norm, GHz).
    """
    times = np.asarray(times, float)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times) & (times >= 0)):
        raise ValueError("times must be a list of total free evolution times 2 tau in s, none "
                         "negative")
    if (order != int(order) or order < 1 or occupations != int(occupations) or occupations < 1
            or pulses != int(pulses) or pulses < 1):
        raise ValueError("order, occupations and pulses are whole numbers, at least 1")
    if order > 1 and not (r_pair is not None and r_pair > 0):
        raise ValueError("from order 2 the largest distance r_pair (angstrom) within a cluster is "
                         "needed; a few nearest-neighbour distances, then check the convergence")
    nuclei = list(nuclei)
    if not nuclei:
        raise ValueError("no nuclei: there is nothing to decay the echo")
    echo = EchoModulation(system, a, b, B, [])          # states, field and moments, checked
    pair = system if isinstance(system, (tuple, list)) else (system, system)
    bath = _bath(echo, pair, nuclei)
    rows, weight = np.unique(_draw(nuclei, occupations, seed), axis=0, return_counts=True)
    weight = weight / occupations
    drawn = np.unique(rows[rows >= 0])
    checked, third_order = _judge(echo, pair, bath, nuclei, drawn)
    radius = float(np.linalg.norm(bath.position, axis=1).max())

    each = [_expand(bath, row[row >= 0], times / (2 * pulses), order, r_pair, 0.8 * radius,
                    int(pulses)) for row in rows]
    values = {name: np.array([out[name] for out in each]) for name in each[0]}
    mean = {name: weight @ value for name, value in values.items()}
    spread = {name: np.sqrt(weight @ np.abs(values[name].real - mean[name].real) ** 2)
              for name in ("curve", "envelope")}

    convergence = {name: mean[name].real for name in ("r_pair", "radius", "order")
                   if order > (2 if name == "order" else 1)}
    convergence["error"] = (spread["envelope"] / np.sqrt(occupations - 1) if occupations > 1
                            else np.full(len(times), np.nan))      # one bath says nothing of it
    pairs = max(mean["pairs"], 1.0)
    through, direct = (float(np.sqrt(mean[name] / pairs)) for name in ("through", "direct"))
    if through > 0.1 * direct:
        log.warning("nuclei couple through the ion with %.3g Hz rms per pair, against %.3g Hz "
                    "directly (%.2g radian by the longest time). It is in the pairs to second "
                    "order", 1e9 * through, 1e9 * direct, 2 * pi * 1e9 * through * times.max())
    phase = 2 * pi * 1e9 * third_order * times.max()
    if phase > _PHASE:
        log.warning("third and higher orders of the coupling to the ion, not in this result, change "
                    "splittings of one nucleus by up to %.3g Hz: %.2g radian by the longest time",
                    1e9 * third_order, phase)
    step = np.sort(bath.splitting[drawn] / (bath.dim[drawn] - 1))[-2:]      # two flips at once
    if len(step) == 2 and np.any(np.abs(bath.gaps - step.sum()) < _NEAR * step.sum()):
        log.warning("a gap of the ion to another state is within %.0f %% of the %.3g MHz of the two "
                    "largest splittings of the nuclei together: the ion can flip with two nuclei, "
                    "which is not in this result", 100 * _NEAR, 1e3 * step.sum())
    over = np.abs(values["curve"]) > 1 + _OVER                  # no echo does this
    nu = bath.splitting[drawn].max(initial=0.0)
    unset = np.array([n.Q is None and n.isotope.I >= 1 for n in nuclei])
    bare = ceil(weight @ [unset[row[row >= 0]].sum() for row in rows] - 1e-9)     # rounded up
    out = NuclearEcho(
        times=times, curve=mean["curve"].real, spread=spread["curve"],
        envelope=mean["envelope"].real, modulation=mean["modulation"].real,
        envelope_without=mean["envelope_without"].real,
        flagged=mean["flagged"] / np.maximum(mean["clusters"], 1.0), impossible=over.any(0),
        convergence=convergence, order=int(order), r_pair=r_pair, radius=radius,
        count=float(mean["count"]), occupations=int(occupations),
        bare=(bare, max(bare, round(float(mean["count"])))),
        checked=checked, third_order=third_order, through_ion=through, direct=direct,
        mixing=float(mean["mixing"]), min_temperature=float(H_SI * 1e9 * nu / K_B_SI),
        pulses=int(pulses))
    bad = ~out.usable
    if bad.any():
        why = []
        if over.any():
            why.append(f"|L| above 1, which no echo has, in {round(weight[over.any(1)].sum() * occupations)} "
                       f"of {occupations} occupations (largest {np.abs(values['curve']).max():.3g}; such "
                       "an occupation spoils the mean and is not left out)")
        if (np.abs(out.envelope - out.envelope_without) > _DECIDE).any():
            why.append("clusters whose divisor nears zero decide the envelope")
        log.warning("the expansion fails at %d of %d times, first at %s = %.3g us: %s; see "
                    "NuclearEcho.usable", bad.sum(), len(times),
                    "2 tau" if pulses == 1 else "total free evolution", 1e6 * times[bad].min(),
                    ", and ".join(why))
    return out


def _dipoles(r: np.ndarray) -> np.ndarray:
    """(mu_0/4 pi)(3 r r^T/r^2 - 1)/r^3 for every row of r (angstrom), tesla per J/T."""
    size = np.linalg.norm(r, axis=1)
    n = r / size[:, None]
    return (MU_0 / (4 * pi) / (size * 1e-10) ** 3)[:, None, None] * (
        3 * n[:, :, None] * n[:, None, :] - np.eye(3))


@dataclass(frozen=True)
class _Bath:
    """The nuclei and what the ion does to them, as arrays; sides 0 and 1 are the states a, b."""

    position: np.ndarray            # (N, 3) angstrom
    g: np.ndarray                   # (N,) nuclear g factor
    dim: np.ndarray                 # (N,) 2 I + 1
    v: tuple                        # per side (N, 3): H = v.I, GHz
    Q: np.ndarray                   # (N, 3, 3) GHz
    f: np.ndarray                   # (N, 3, 3) mu_N g D(r), tesla
    M: tuple                        # per side (3, 3) complex, GHz/T^2
    mixed: np.ndarray               # (2, N) amplitude by which the nucleus mixes the ion state
    flip: np.ndarray                # (N,) probability that this nucleus flips the ion
    splitting: np.ndarray           # (N,) GHz, at least the width of its levels
    gaps: np.ndarray                # |E_k - E_s| from the states a and b to every other, GHz

    def direct(self, i, j) -> np.ndarray:
        scale = -_MU_N_SI**2 / (H_SI * 1e9) * self.g[i] * self.g[j]
        return scale[:, None, None] * _dipoles(self.position[i] - self.position[j])

    def through(self, i, j, side) -> np.ndarray:
        return self.f[i] @ (2 * self.M[side].real) @ self.f[j]

    def alone(self, i, side) -> np.ndarray:
        return self.f[i] @ self.M[side] @ self.f[i]


def _bath(echo: EchoModulation, pair, nuclei) -> _Bath:
    position = np.array([n.position for n in nuclei])
    g = np.array([n.isotope.g_n for n in nuclei])
    I = np.array([n.isotope.I for n in nuclei])
    D = _dipoles(position)
    f = _MU_N_SI * g[:, None, None] * D
    M, mixed, flip, gaps = [], [], 0.0, []
    for ion, state in zip(pair, (echo.a, echo.b)):
        energies, vectors = eigh(ion.hamiltonian(echo.B))
        images = _images(ion.H1, ion.H2, echo.B[None], vectors[None, :, state])[:, :, 0]
        others = np.arange(ion.dim) != state
        elements = vectors[:, others].conj().T @ images.T                   # <k|dH/dB_a|s>
        gap = energies[state] - energies[others]
        gaps.extend(np.abs(gap))
        second = (elements.conj().T / gap) @ elements
        if ion.H2 is not None:                      # the ion's own quadratic term, <s|H2_ab|s>
            s = vectors[:, state]
            second = second + np.einsum("i,abij,j->ab", s.conj(), ion.H2, s, optimize=True)
        M.append(second)
        squared = ((elements.conj().T / gap**2) @ elements).real
        flip = np.maximum(flip, I * (I + 1) / 3 * np.einsum("iab,bd,iad->i", f, squared, f))
        ratio = np.linalg.norm(elements @ f, axis=2) / np.abs(gap)          # (nuclei, k)
        mixed.append(I * ratio.max(axis=1, initial=0.0))
    Q = np.array([np.zeros((3, 3)) if n.Q is None else n.Q for n in nuclei])
    v = tuple(-_MU_N * g[:, None] * (echo.B + D @ (m * MU_B_SI)) for m in echo.moments)
    splitting = 2 * I * np.maximum(*(np.linalg.norm(x, axis=1) for x in v))
    splitting += 2 * I**2 * np.abs(Q).sum((1, 2))
    return _Bath(position, g, np.rint(2 * I + 1).astype(int), v, Q, f, tuple(M), np.array(mixed),
                 flip, splitting, np.array(gaps))


def _judge(echo: EchoModulation, pair, bath: _Bath, nuclei, drawn) -> tuple[int, float]:
    """Refuse an ion that is not frozen, judged with the nuclei that were drawn. The nearest of each
    isotope are diagonalised with the ion; returns how many, and the most by which the first and
    second order get a difference of two of their levels wrong (GHz)."""
    seen, near = Counter(), []
    for k in drawn[np.argsort(np.linalg.norm(bath.position[drawn], axis=1), kind="stable")]:
        seen[nuclei[k].isotope.name] += 1
        if seen[nuclei[k].isotope.name] <= _CHECKED:
            near.append(k)
    if not near:
        return 0, 0.0
    second, left = (0.0, near[0]), 0.0      # beyond the first order (and where), beyond the second
    for ion, state, moment in zip(pair, (echo.a, echo.b), echo.moments):
        energies, vectors = eigh(ion.hamiltonian(echo.B))
        keep = np.argsort(np.abs(energies - energies[state]), kind="stable")[:_STATES]  # s first
        kept, energies = vectors[:, keep], energies[keep] - energies[state]
        images = _images(ion.H1, ion.H2, np.tile(echo.B, (len(keep), 1)), kept.T)
        P = np.array([kept.conj().T @ x for x in images])                   # <k|dH/dB_a|k'>
        H2 = np.zeros((3, 3, len(keep), len(keep)))         # the quadratic term between the kept
        if ion.H2 is not None:
            H2 = np.einsum("ik,abij,jl->abkl", kept.conj(), ion.H2, kept, optimize=True)
        H1 = P - 2 * np.einsum("b,abkl->akl", echo.B, H2)   # P = H1 + 2 B.H2
        H0 = np.diag(energies) - np.tensordot(echo.B, H1, 1)
        H0 = H0 - np.einsum("a,b,abkl->kl", echo.B, echo.B, H2)
        small = SpinSystem(H0, list(H1), None if ion.H2 is None else H2)
        M = (P[:, 0, 1:] / -energies[1:]) @ P[:, 1:, 0].T + H2[:, :, 0, 0]
        for k in near:
            levels, states = eigh(with_nuclei(small, [nuclei[k]]).hamiltonian(echo.B))
            m = bath.dim[k]
            mine = np.sort(np.argsort(np.sum(np.abs(states[:m]) ** 2, axis=0))[-m:])  # ion in s
            first = nuclear_hamiltonian(nuclei[k], moment, echo.B)
            N, spin = bath.f[k] @ M @ bath.f[k], _spin((m - 1) / 2)
            own = np.linalg.eigvalsh(first + np.einsum("ab,aij,bjk->ik", N, spin, spin))
            second = max(second, (float(np.ptp(levels[mine] - np.linalg.eigvalsh(first))), k))
            left = max(left, float(np.ptp(levels[mine] - own)))

    difference = (echo.moments[0] - echo.moments[1]) * MU_B_SI
    moved = max(abs(_MU_N * bath.g[k]) * np.linalg.norm(
        _dipoles(bath.position[[k]])[0] @ difference) for k in near)

    def refuse(k, why):
        n = nuclei[k]
        raise ValueError(
            f"{why} (for the {n.isotope.name} {n.label} at "
            f"{np.round(n.position, 3)} angstrom, abundance {n.abundance:.3g}). Where one position "
            "does this, leave it out of the list: ions with such a neighbour are a group of their "
            "own. starkfield.clock_echo.clock_echo keeps the levels of the ion in every cluster "
            "and takes such cases. No echo decay is calculated here.")

    if not second[0] < 0.1 * moved:
        refuse(second[1], f"refused for states {echo.a} and {echo.b} at B = {echo.B} T: their "
               f"moments differ by {np.linalg.norm(difference) / MU_B_SI:.3g} mu_B, which changes "
               f"the splitting of a near nucleus by at most {1e6 * moved:.3g} kHz, and the second "
               f"order of the coupling, up to {1e6 * second[0]:.3g} kHz, is not ten times smaller (a "
               "clock point, states without a moment or a nucleus too close)")
    mixed = bath.mixed[:, drawn]
    side, at = np.unravel_index(mixed.argmax(), mixed.shape)
    if mixed[side, at] > 0.1:                                   # as EchoModulation judges it
        refuse(drawn[at], "the ion is not frozen next to this nucleus, which mixes state "
                          f"{(echo.a, echo.b)[side]} with another by {mixed[side, at]:.2g} (limit 0.1)")
    return len(near), left


def _draw(nuclei, occupations: int, seed: int) -> np.ndarray:
    """(occupations, positions): the index of the nucleus on each position, -1 for none. Positions
    go by distance, so that a larger radius keeps the inner draws."""
    position = np.array([n.position for n in nuclei])
    first = np.arange(len(nuclei))                  # of the nuclei that share a position
    for i, j in sorted(cKDTree(position).query_pairs(_SAME_PLACE)):
        first[j] = min(first[j], first[i])
    places: dict = {}
    for k in sorted(range(len(nuclei)), key=lambda k: nuclei[k].isotope.name):
        places.setdefault(first[k], []).append(k)
    near = np.round(position, 3)
    key = np.array(list(places))
    key = key[np.lexsort((*near[key].T, np.round(np.linalg.norm(position[key], axis=1), 3)))]
    most = max(len(m) for m in places.values())
    members = np.full((len(key), most + 1), -1)
    below = np.zeros((len(key), most))              # abundance up to and with each isotope
    for row, k in enumerate(key):
        inside = places[k]
        members[row, :len(inside)] = inside
        below[row] = np.cumsum([nuclei[m].abundance for m in inside]
                               + [0.0] * (most - len(inside)))
        if below[row, -1] > 1.01:
            raise ValueError(f"the nuclei at {nuclei[k].position} angstrom have together the "
                             f"abundance {below[row, -1]:g}: more than one atom on one position")
    u = np.random.default_rng(seed).random((len(key), occupations)).T   # position by position
    return members[np.arange(len(key)), (u[:, :, None] >= below).sum(-1)]


def _expand(bath: _Bath, ids, tau, order, r_pair, inner, pulses=1) -> dict:
    """The product over the clusters of one occupation, with the variants that test it."""
    n = len(ids)
    if n ** min(order, max(n, 1)) > 2**62:
        raise ValueError(f"order {order} with {n} nuclei is too much: lower the order")
    position = bath.position[ids]
    inside = np.linalg.norm(position, axis=1) <= inner
    single = _cluster_echo(bath, ids[:, None], tau, pulses)
    tables = {1: (np.arange(n), single)}  # factors by size, to divide the larger clusters by
    out = {name: np.ones(len(tau), complex)
           for name in ("envelope", "envelope_without", "r_pair", "radius", "order")}
    out.update(flagged=np.zeros(len(tau)), clusters=0, pairs=0, through=0.0, direct=0.0, count=n,
               mixing=float(bath.flip[ids].sum()))
    for members in _clusters(position, order, r_pair):
        size, held = members.shape[1], []
        block = max(1, _CHUNK // 2 // len(tau))     # pairs can be millions: a block at a time
        for start in range(0, len(members), block):
            part = members[start:start + block]
            divisor = np.ones((len(part), len(tau)), complex)
            for smaller, (keys, factors) in tables.items():
                for columns in combinations(range(size), smaller):
                    key = _key(part[:, columns], n)
                    at = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
                    found = keys[at] == key         # not joined: no factor, that is 1
                    divisor[found] *= factors[at[found]]
            small = np.abs(divisor) < _SMALL
            lost = np.abs(divisor) < _NEGLECT
            factor = np.where(lost, 1, _cluster_echo(bath, ids[part], tau, pulses)
                              / np.where(lost, 1, divisor))
            out["envelope"] *= factor.prod(0)
            out["envelope_without"] *= np.where(small, 1, factor).prod(0)
            out["r_pair"] *= factor[_span(position, part) <= 0.8 * r_pair].prod(0)
            out["radius"] *= factor[inside[part].all(1)].prod(0)
            if size < order:
                out["order"] *= factor.prod(0)
                held.append(factor)
            out["flagged"] += small.sum(0)
            out["clusters"] += len(part)
            if size == 2:
                i, j = ids[part].T
                out["pairs"] += len(part)
                out["direct"] += np.sum(bath.direct(i, j) ** 2)
                out["through"] += sum(np.sum(bath.through(i, j, s) ** 2) for s in (0, 1)) / 2
        if held:
            tables[size] = (_key(members, n), np.concatenate(held))
    out["modulation"] = single.prod(0)
    out["curve"] = out["modulation"] * out["envelope"]
    return out


def _key(members: np.ndarray, n: int) -> np.ndarray:
    """One number per row, ascending where the rows ascend."""
    key = members[:, 0].astype(np.int64)
    for column in members.T[1:]:
        key = key * n + column
    return key


def _clusters(position: np.ndarray, order: int, r_pair):
    """The clusters of 2 to ``order`` positions of which every two are within r_pair: for each size
    an (m, size) array, rows ascending and sorted. Every part of such a cluster is one too; with
    chains instead, the coupling of their ends would be counted once for every link between."""
    if order < 2 or len(position) < 2:
        return
    tree = cKDTree(position)
    bonds = tree.query_pairs(r_pair, output_type="ndarray")
    bonds = bonds[np.lexsort(bonds.T[::-1])]           # i < j in each row
    yield bonds
    if order == 2:
        return
    degree = np.bincount(bonds[:, 0], minlength=len(position))     # partners above each one
    start = np.cumsum(degree) - degree
    clusters = bonds
    for _ in range(3, order + 1):                   # add a partner of the last, above it
        last = clusters[:, -1]
        row = np.repeat(np.arange(len(clusters)), degree[last])
        within = np.arange(len(row)) - np.repeat(np.cumsum(degree[last]) - degree[last], degree[last])
        new = bonds[start[last][row] + within, 1]
        near = np.all(np.linalg.norm(position[clusters[row]] - position[new, None], axis=2)
                      <= r_pair, axis=1)
        clusters = np.column_stack([clusters[row[near]], new[near]])
        yield clusters


def _span(position: np.ndarray, members: np.ndarray) -> np.ndarray:
    """The largest distance within each cluster."""
    if members.shape[1] == 2:                       # pairs, the many
        return np.linalg.norm(position[members[:, 0]] - position[members[:, 1]], axis=1)
    at = position[members]
    return np.linalg.norm(at[:, :, None] - at[:, None], axis=-1).max((1, 2))


def _cluster_echo(bath: _Bath, members: np.ndarray, tau: np.ndarray, pulses: int = 1) -> np.ndarray:
    """L of each cluster (rows of nucleus indices) at each tau, (m, len(tau)); clusters with the
    same spins go through one call."""
    out = np.empty((len(members), len(tau)), complex)
    dims = bath.dim[members]
    for kind in np.unique(dims, axis=0):
        rows = np.flatnonzero((dims == kind).all(1))
        size = int(prod(kind.tolist()))
        spins = []                                  # I_x, I_y, I_z of each member, whole cluster
        for k, d in enumerate(kind):
            left, right = np.eye(int(prod(kind[:k].tolist()))), np.eye(int(prod(kind[k + 1:].tolist())))
            spins.append(np.array([np.kron(np.kron(left, s), right) for s in _spin((d - 1) / 2)]))
        twice = [[np.einsum("axy,byz->abxz", p, q) for q in spins] for p in spins]
        step = max(1, _CHUNK // (size * max(size, len(tau))))
        for start in range(0, len(rows), step):
            part = rows[start:start + step]
            ids = members[part]
            H = [0, 0]
            for k, spin in enumerate(spins):
                i = ids[:, k]
                for side in (0, 1):
                    H[side] = (H[side] + np.tensordot(bath.v[side][i], spin, 1)
                               + np.tensordot(bath.Q[i] + bath.alone(i, side), twice[k][k], 2))
                for l in range(k):
                    j = ids[:, l]
                    direct = bath.direct(j, i)
                    for side in (0, 1):
                        H[side] = H[side] + np.tensordot(direct + bath.through(j, i, side),
                                                         twice[l][k], 2)
            out[part] = _echo(H[0], H[1], tau, pulses)
    return out


def _echo(Ha: np.ndarray, Hb: np.ndarray, tau: np.ndarray, pulses: int = 1) -> np.ndarray:
    """Tr[U_b^+ U_a^+ U_b U_a]/d for stacks of H (m, d, d) in GHz and delays in s: (m, len(tau)).
    In the eigenstates of H_a and H_b, with M their overlap and K = M exp(2 pi i E_b tau) M^+:
    sum_ij |K_ij|^2 exp(2 pi i (E_a_j - E_a_i) tau) / d. With more ``pulses``, ``tau`` is t/(2n)
    and the result is that of :func:`_sequence`."""
    Ea, Va = np.linalg.eigh(Ha)
    Eb, Vb = np.linalg.eigh(Hb)
    M = Va.conj().swapaxes(1, 2) @ Vb
    if pulses > 1:
        return _sequence(M, Ea, Eb, tau, pulses)
    a = np.exp(2j * pi * 1e9 * Ea[:, :, None] * tau)
    b = np.exp(2j * pi * 1e9 * Eb[:, :, None] * tau)
    total = 0
    for i in range(Ha.shape[1]):                    # row by row: no array of size d^3
        K = (M[:, i, None, :] * M.conj()) @ b
        total = total + a[:, i].conj() * np.sum((K.real**2 + K.imag**2) * a, axis=1)
    return total / Ha.shape[1]


def _sequence(M, Ea, Eb, tau, pulses: int) -> np.ndarray:
    """Tr[W_b^+ W_a]/d of n > 1 pulses (module docstring), in the eigenstates of H_a: s = tau."""
    d = Ea.shape[1]
    out = np.empty((len(Ea), len(tau)), complex)
    step = max(1, _CHUNK // (d * d * len(tau)))
    for start in range(0, len(Ea), step):
        part = slice(start, start + step)
        a = np.exp(-2j * pi * 1e9 * Ea[part, None, :] * tau[:, None])          # (m, T, d)
        b = np.exp(-2j * pi * 1e9 * Eb[part, None, :] * tau[:, None])
        Ub = (M[part, None] * b[:, :, None, :]) @ M[part, None].conj().swapaxes(2, 3)
        V, W = Ub * a[:, :, None, :], a[:, :, :, None] * Ub                     # U_b U_a, U_a U_b
        Wa = np.linalg.matrix_power(W @ V, pulses // 2)
        Wb = np.linalg.matrix_power(V @ W, pulses // 2)
        if pulses % 2:
            Wa, Wb = V @ Wa, W @ Wb
        out[part] = np.einsum("mtij,mtij->mt", Wb.conj(), Wa) / d
    return out
