# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The echo of an ion that is not frozen: its levels are in every cluster of host nuclei.

At a clock transition a and b have the same moment: zero in a zero-field singlet, but it can be
large at a clock field. To first order the transition then does not tell the neighbours apart, and
what is left changes the states of the ion: it is not frozen, and
:func:`starkfield.coherence.nuclear_echo` refuses. Here each cluster C holds the ion and the
nuclei of C, propagated exactly; the other nuclei stay in a product state J drawn at random and act
by their static field. This is the generalised cluster-correlation expansion with sampled bath
states (M. Onizhuk et al., PRX Quantum 2, 010311 (2021); G.-L. Zhang, W.-L. Ma and R.-B. Liu,
Phys. Rev. B 102, 245303 (2020)):

    H = sum_k E_k |k><k| + sum_a P_a G_a + sum_ab X_ab G_a G_b
        + sum_i [ I_i.(-mu_N g_i B + sum_j C_ij <I_j>) + I_i.Q_i.I_i ] + sum_i<l I_i.C_il.I_l
    G_a = h_a + sum_i (f_i I_i)_a,    h = sum_j f_j <I_j>,    f_i = mu_N g_i D(r_i)

with i, l in C and j outside C; C_il and D(r) as in :mod:`starkfield.coherence`. E_k, |k> are the
levels of the ion at B and P_a = <k|dH/dB_a|k'>. X is the quadratic term of the ion, with the
second order of the levels that are left out. The ion starts in (|a> + |b>)/sqrt 2, each pi pulse
swaps a and b (ideal, the levels of the ion at B without the nuclei), and
L_C(t) = <a|rho(t)|b>/(1/2). For each J the expansion is a product over clusters, L_J = L_0 prod_C
F_C, F_C = L_C / (L_0 prod of F inside C), L_0 the ion alone in the static field of all nuclei;
the result is the mean of L_J over the J.
"""
from __future__ import annotations

import logging
import textwrap
from dataclasses import dataclass, replace
from itertools import combinations, permutations, product
from math import pi, prod

import numpy as np
from scipy.linalg import eigh

from .coherence import (_CHUNK, _DECIDE, _NEGLECT, _PHASE, _SMALL, NuclearEcho, T2Limit,
                        _clusters, _dipoles, _draw, _key, _span)
from .constants import H_SI, K_B_SI
from .hyperfine import _MU_N, SpinHamiltonian, SpinSystem, _field, _images, _spin
from .nuclei import _MU_N_SI, _state

__all__ = ["clock_echo", "ClockEcho"]

log = logging.getLogger(__name__)

_MIXED = 1e-4       # an ion level that one nucleus mixes into a or b by more than this is kept
_APART = 1e-6       # GHz: levels of the ion closer than this are one degenerate level
_SCATTER = 0.05     # a standard error over the bath states above this gives no time
_TIE = 1e-13        # GHz: quantises a degenerate nucleus along the field the ion responds to
_LARGEST = 4096     # states of the ion and one cluster


@dataclass(frozen=True, eq=False, repr=False)
class ClockEcho(NuclearEcho):
    """The echo of :func:`clock_echo`: a :class:`~starkfield.coherence.NuclearEcho` of the whole
    coherence. ``curve`` and ``envelope`` are both the mean over the bath states (at a clock point
    single nuclei are part of the decay, so nothing is divided out); ``modulation`` is the result
    with one nucleus at a time. ``spread`` is over the bath states, ``occupations`` their number.
    ``third_order`` (GHz) estimates what the levels of the ion that are left out change, ``mixing``
    is the largest amplitude by which one nucleus mixes such a level into a or b. ``impossible`` is
    True where the bath states with |L| above 1.02 move the mean by more than 0.02; ``usable`` is
    False from the first such time on, and where the clusters whose divisor nears zero decide the
    mean. A usable time is not proven right.
    """

    kept: int = 0               # levels of the ion in every cluster
    ion_levels: int = 0         # of this many
    dimension: int = 0          # of the largest matrix
    pairs: int = 0              # in one bath state, mean
    exhaustive: bool = False    # every product state taken once

    def t2(self) -> T2Limit:
        """As :meth:`NuclearEcho.t2`, fitted to the whole curve, and always an estimate: unlike the
        frozen ion's envelope, the curve is not held to be a limit on either side. ``estimate`` of
        the result tells the largest change from one order lower over the fitted times (not
        converged above 0.05), or at order 2 that the truncation is not checked. No time for order
        1, for one bath state and where the standard error over the bath states exceeds 0.05: give
        more."""
        def no(why):
            return T2Limit(None, why=why, bare=self.bare[0], drawn=self.bare[1],
                           pulses=self.pulses, of="curve")

        if self.order < 2:
            return no("order 1 has no coupling between the nuclei: give order 2")
        if not self.exhaustive:
            if self.occupations < 2:
                return no("one bath state shows no scatter: give more samples")
            scatter = self.convergence["error"][self.usable].max(initial=0.0)
            if scatter > _SCATTER:
                return no(f"the {self.occupations} bath states leave the curve uncertain by "
                          f"{scatter:.2g} (standard error): give more samples")
        out = super().t2()
        why = out.why.replace("envelope", "curve").replace("too few occupations",
                                                           "too few bath states").replace(
            "from the first |L| above 1 on, or where clusters",
            "from the first time at which bath states with |L| above 1.02 move the mean on, or where "
            "clusters")
        out = replace(out, of="curve", why=why)
        if out.seconds is None:
            return out
        if self.order == 2:
            return replace(out, estimate="the truncation at order 2 is not checked, compare order=3")
        fitted = self.usable & (self.times >= out.since) & (self.times <= out.until)
        change = np.abs(self.convergence["order"] - self.envelope)[fitted].max(initial=0.0)
        told = f"one order lower changes the curve by {change:.2g}"
        if change > _SCATTER:
            told += ": the expansion has not converged"
        return replace(out, estimate=told)

    def __repr__(self) -> str:
        good = self.usable
        change = {name: np.abs(value - self.envelope)[good].max(initial=0.0)
                  for name, value in self.convergence.items() if name != "error"}
        less = {"r_pair": "with 0.8 r_pair",
                "radius": "without the flips beyond 0.8 of the radius", "order": "one order lower"}
        lines = [f"ClockEcho: {self.t2()}"]
        if not good.all():
            lines.append(f"  NOT usable at {np.sum(~good)} of {len(good)} times, first at "
                         f"{1e3 * self.times[~good].min():.3g} ms (see .usable)")
        if self.order == 2:
            lines.append("  the truncation at order 2 is not checked: in small baths of near nuclei "
                         "at clock points it was off by more than 0.1, at usable times, in up to a "
                         "third (compare order=3)")
        states = (f"all {self.occupations} bath states" if self.exhaustive
                  else f"{self.occupations} random bath states")
        sequence = ("2 tau" if self.pulses == 1
                    else f"CPMG with {self.pulses} pi pulses; total free evolution")
        if self.exhaustive:
            scatter = (f"no sampling error, every product state taken once (the clusters still "
                       f"stop at order {self.order})")
        elif self.occupations > 1:
            scatter = ("standard error over the bath states "
                       f"{self.convergence['error'][good].max(initial=0.0):.2g}")
        else:
            scatter = "scatter unknown (one bath state)"
        lines += [
            f"  order {self.order}"
            + (f", r_pair {self.r_pair:g} angstrom" if self.order > 1 else "")
            + f"; {self.count:.0f} nuclei within {self.radius:.1f} angstrom, {self.pairs} pairs, "
            f"{states}; {sequence} up to {1e3 * self.times.max():.3g} ms",
            f"  {self.kept} of {self.ion_levels} levels of the ion in every cluster, matrices up to "
            f"{self.dimension}; the levels left out are in second order (rest about "
            f"{1e9 * self.third_order:.2g} Hz)",
            "  largest change of the curve: "
            + "".join(f"{less[name]} {value:.2g}, " for name, value in change.items()) + scatter,
            "  left out: contact hyperfine interaction (point dipoles only), other dopants, "
            "instantaneous diffusion, spin-lattice relaxation, electric field noise"]
        return "\n".join(textwrap.fill(line, 96, subsequent_indent="    ") for line in lines)


def clock_echo(system, a: int, b: int, B, nuclei, times, order: int = 2,
               r_pair: float | None = None, samples: int = 50, seed: int = 0, pulses: int = 1,
               levels: int | None = None) -> ClockEcho:
    """The echo of the transition a-b of an ion that need not be frozen (clock transitions,
    zero-field singlets) with the nuclei of its host. ``t2()`` of the result fits a time to the
    curve, always an estimate, never a limit. L = <a|rho|b> counts the two levels alone: what a
    pulse or the nuclei move out of them counts as decay.

    system : the :class:`~starkfield.hyperfine.SpinSystem` of the ion; a, b : two of its levels at
        B, numbered from 0, neither degenerate.
    B, nuclei, times : as in :func:`~starkfield.coherence.nuclear_echo` (tesla; times = total free
        evolution in s). Nuclei with I >= 1 need their quadrupole tensor.
    order, r_pair : largest number of nuclei in a cluster and the largest distance within it
        (angstrom). Order 1 gives no time.
    samples : number of random bath states, each with its own occupation of the positions. Where
        there are no more product states than this, each is taken once and the mean is exact.
    pulses : 1 is the Hahn echo; n ideal pi pulses at t (k - 1/2)/n otherwise (CPMG). Each swaps
        a and b, with no phase against the other levels of the ion, which it leaves. (A real pi
        pulse puts a phase there; it matters by the order of their admixture, and XY4 and XY8
        need not give the CPMG result here.)
    levels : levels of the ion in every cluster, those nearest in energy to a or b. Default: a, b
        and every level that one of the nuclei mixes into them by more than 1e-4. All others act in
        second order. Raise it to test.

    The bath states are eigenstates of each nucleus alone (field, quadrupole tensor, mean moment of
    a and b). Where those are degenerate, as at zero field, the nucleus is quantised along the
    field to which the ion responds most, so that its static part is static.

    Cost. Every bath state needs every cluster once; the matrix of a pair has
    (levels) x (2 I1 + 1)(2 I2 + 1) rows and its time grows as the cube. ``samples=1`` with the
    same other arguments takes 1/samples of the time and shows nuclei, pairs and matrix size. On
    one core, 50 times: 313 29Si and 13C around a spin-1 ion, 751 pairs, 50 states, 2 s; 106 51V
    and 89Y around 171Yb3+, 304 pairs, matrices of 256, 1.2 s per state (242 nuclei: 3.1 s).

    Order 2 is an approximation, and the ion couples every nucleus to every other (G.-L. Zhang et
    al.). In 30 small baths of near nuclei at clock points it was off the exact echo by more than
    0.1 at usable times in up to a third, by up to 0.4; order 3 can state a time 14 % shorter than
    the exact echo's where one order lower changes the curve by 0.013 only. Where one nucleus
    alone takes the coherence through zero the expansion can leave every bound: such times are
    marked (:attr:`ClockEcho.usable`), and nothing is clipped. Compare ``order`` 3, ``r_pair`` and
    the radius.
    """
    if isinstance(system, SpinHamiltonian):
        raise TypeError("system is a SpinSystem; of a SpinHamiltonian h give h.system()")
    if not isinstance(system, SpinSystem):
        raise TypeError("system is one SpinSystem, with the levels a and b of one ion")
    times = np.asarray(times, float)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times) & (times >= 0)):
        raise ValueError("times must be a list of total free evolution times in s, none negative")
    if (order != int(order) or order < 1 or samples != int(samples) or samples < 1
            or pulses != int(pulses) or pulses < 1):
        raise ValueError("order, samples and pulses are whole numbers, at least 1")
    if order > 1 and not (r_pair is not None and r_pair > 0):
        raise ValueError("from order 2 the largest distance r_pair (angstrom) within a cluster is "
                         "needed; a few nearest-neighbour distances, then check the convergence")
    nuclei = list(nuclei)
    if not nuclei:
        raise ValueError("no nuclei: there is nothing to decay the echo")
    a, b, B = _state(system, a), _state(system, b), _field(B)
    if a == b:
        raise ValueError("a and b must be two different levels")

    bath = _Bath.of(nuclei)
    ion = _Ion.of(system, a, b, B, bath, levels)
    bath = ion.quantise(bath, nuclei, B)
    rows, states, weight, exhaustive = _samples(nuclei, bath, int(samples), seed)
    radius = float(np.linalg.norm(bath.position, axis=1).max())
    largest = ion.K * int(prod(sorted(bath.dim)[-min(int(order), len(nuclei)):]))
    if largest > _LARGEST:
        raise ValueError(f"the ion with a cluster has up to {largest} states, more than "
                         f"{_LARGEST}: lower order or levels")

    each = [_expand(ion, bath, B, row[row >= 0], state, times / (2 * pulses), int(pulses),
                    int(order), r_pair, 0.8 * radius) for row, state in zip(rows, states)]
    values = {name: np.array([out[name] for out in each]) for name in each[0]}
    mean = {name: weight @ value for name, value in values.items()}
    spread = np.sqrt(weight @ np.abs(values["curve"].real - mean["curve"].real) ** 2)
    convergence = {name: mean[name].real for name in ("r_pair", "radius", "order")
                   if order > (2 if name == "order" else 1)}
    if exhaustive:
        convergence["error"] = np.zeros(len(times))
    elif len(rows) > 1:
        convergence["error"] = spread / np.sqrt(len(rows) - 1)
    else:
        convergence["error"] = np.full(len(times), np.nan)

    drawn = np.unique(rows[rows >= 0])
    unset = np.array([n.Q is None and n.isotope.I >= 1 for n in nuclei])
    bare = int(np.ceil(weight @ [unset[row[row >= 0]].sum() for row in rows] - 1e-9))
    over = np.abs(values["curve"]) > 1 + _DECIDE
    kept_weight = weight @ ~over                # and what the states with |L| above 1.02 move:
    rest = weight @ np.where(over, 0, values["curve"]) / np.maximum(kept_weight, 1e-300)
    disputed = weight @ np.where(over, np.abs(values["curve"] - rest), 0)
    pairs = float(mean["pairs"])
    curve = mean["curve"].real
    out = ClockEcho(
        times=times, curve=curve, spread=spread, envelope=curve,
        modulation=mean["modulation"].real, envelope_without=mean["without"].real,
        flagged=mean["flagged"] / np.maximum(mean["clusters"], 1.0),
        impossible=(disputed > _DECIDE) | (kept_weight == 0),
        convergence=convergence, order=int(order), r_pair=r_pair, radius=radius,
        count=float(mean["count"]), occupations=len(rows),
        bare=(bare, max(bare, round(float(mean["count"])))), checked=0,
        third_order=ion.rest, through_ion=np.nan,
        direct=float(np.sqrt(mean["direct"] / max(pairs, 1.0))), mixing=ion.mixing,
        min_temperature=float(H_SI * 1e9 * ion.splitting(bath, drawn, B) / K_B_SI), pulses=int(pulses),
        kept=ion.K, ion_levels=system.dim, dimension=largest, pairs=round(pairs),
        exhaustive=exhaustive)

    if 2 * pi * 1e9 * ion.rest * times.max() > _PHASE:
        log.warning("the levels of the ion left out of the clusters change more than second order "
                    "says, about %.2g Hz (%.2g radian by the longest time): raise levels",
                    1e9 * ion.rest, 2 * pi * 1e9 * ion.rest * times.max())
    bad = ~out.usable
    if bad.any():
        log.warning("the expansion fails at %d of %d times, first at %.3g us: |L| above 1.02 in %d of "
                    "%d bath states (largest %.3g), or clusters whose divisor nears zero decide; "
                    "see ClockEcho.usable", bad.sum(), len(times), 1e6 * times[bad].min(),
                    over.any(1).sum(), len(rows), np.abs(values["curve"]).max())
    return out


@dataclass(frozen=True)
class _Bath:
    """The nuclei as arrays; chi[i] are their states (columns), mean[i] their <I> (3, 2I+1)."""

    position: np.ndarray            # (N, 3) angstrom
    g: np.ndarray
    dim: np.ndarray
    f: np.ndarray                   # (N, 3, 3) mu_N g D(r), tesla
    Q: np.ndarray                   # (N, 3, 3) GHz
    chi: tuple = ()
    mean: tuple = ()

    @classmethod
    def of(cls, nuclei) -> _Bath:
        position = np.array([n.position for n in nuclei])
        g = np.array([n.isotope.g_n for n in nuclei])
        dim = np.array([round(2 * n.isotope.I) + 1 for n in nuclei])
        Q = np.array([np.zeros((3, 3)) if n.Q is None else n.Q for n in nuclei])
        return cls(position, g, dim, _MU_N_SI * g[:, None, None] * _dipoles(position), Q)

    def direct(self, i, j) -> np.ndarray:
        scale = -_MU_N_SI**2 / (H_SI * 1e9) * self.g[i] * self.g[j]
        return scale[:, None, None] * _dipoles(self.position[i] - self.position[j])


@dataclass(frozen=True)
class _Ion:
    """The kept levels of the ion at the field, and what the others add to them."""

    E: np.ndarray                   # (K,) GHz
    P: np.ndarray                   # (3, K, K) <k|dH/dB_a|k'>, GHz/T
    X: np.ndarray | None            # (3, 3, K, K) quadratic term, GHz/T^2
    a: int                          # position of a and b among the kept
    b: int
    mixing: float
    rest: float                     # GHz
    moment: np.ndarray              # (2, 3) -dE/dB of a and b, J/T
    sensitive: np.ndarray           # unit field direction to which the ion responds most

    @property
    def K(self) -> int:
        return len(self.E)

    @classmethod
    def of(cls, system: SpinSystem, a: int, b: int, B, bath: _Bath, levels) -> _Ion:
        E, vectors = eigh(system.hamiltonian(B))
        for s in (a, b):
            gap = np.abs(np.delete(E, s) - E[s])
            if len(gap) and gap.min() < _APART:
                raise ValueError(f"level {s} of the ion is degenerate at B = {B} T (another within "
                                 f"{1e6 * gap.min():.3g} kHz) and is no state of its own: give a "
                                 "field that splits it")
        images = _images(system.H1, system.H2, np.tile(B, (len(E), 1)), vectors.T)
        P = np.array([vectors.conj().T @ x for x in images])
        P = (P + P.conj().transpose(0, 2, 1)) / 2
        near = np.minimum(np.abs(E - E[a]), np.abs(E - E[b]))
        # the amplitude by which the strongest nucleus mixes level k into a or b
        mix, third = np.zeros(len(E)), np.zeros(len(E))     # per level, and V^3 / gap^2
        size = (bath.dim - 1) / 2
        for s in (a, b):
            gap = np.abs(E - E[s])
            coupled = np.linalg.norm(np.einsum("ak,iab->ikb", P[:, :, s], bath.f), axis=2)
            coupled = (size[:, None] * coupled).max(0)
            one = np.where(gap > _APART, coupled / np.maximum(gap, _APART), 0)
            mix, third = np.maximum(mix, one), np.maximum(third, one**3 * gap)
        if levels is None:
            keep = mix > _MIXED
        else:
            if levels != int(levels) or not 2 <= levels <= len(E):
                raise ValueError(f"levels is a whole number from 2 to the {len(E)} of the ion")
            keep = np.zeros(len(E), bool)
            order = np.argsort(near, kind="stable")
            order = np.concatenate([[a, b], order[(order != a) & (order != b)]])
            keep[order[:int(levels)]] = True
        keep[[a, b]] = True
        for k in np.flatnonzero(keep):                  # a degenerate level is not cut
            keep |= np.abs(E - E[k]) < _APART
        k, d = np.flatnonzero(keep), np.flatnonzero(~keep)
        X = None
        if system.H2 is not None and np.any(system.H2):
            H2 = np.asarray(system.H2, complex)
            X = np.array([[vectors[:, k].conj().T @ x @ vectors[:, k] for x in row] for row in H2])
        if len(d):
            over = 1 / (E[k][:, None] - E[d][None, :])                          # (K, D)
            V = P[:, k][:, :, d]
            second = np.einsum("akd,bld,kd->abkl", V, V.conj(), over) / 2
            second = second + np.einsum("akd,bld,ld->abkl", V, V.conj(), over) / 2
            X = second if X is None else X + second
        mixing = float(mix[d].max(initial=0.0))
        rest = float(third[d].max(initial=0.0))
        G = np.zeros((3, 3))
        for s in (a, b):
            other = np.abs(E - E[s]) > _APART
            row = P[:, other, s]
            G += ((row / np.abs(E - E[s])[other]) @ row.conj().T).real
        moment = -np.array([P[:, s, s].real for s in (a, b)]) * H_SI * 1e9
        return cls(E[k] - (E[a] + E[b]) / 2, P[:, k][:, :, k], X, int(np.searchsorted(k, a)),
                   int(np.searchsorted(k, b)), mixing, rest, moment, eigh(G)[1][:, -1])

    def quantise(self, bath: _Bath, nuclei, B) -> _Bath:
        """The bath with its states: eigenstates of each nucleus in the field B and that of the
        mean moment of a and b, ties resolved along the field to which the ion responds."""
        D = _dipoles(bath.position)
        total = B + D @ self.moment.mean(0)
        axis = bath.f @ self.sensitive
        chi, mean = [], []
        for i, nucleus in enumerate(nuclei):
            spin = _spin(nucleus.isotope.I)
            n = axis[i] / np.linalg.norm(axis[i]) if np.any(axis[i]) else np.array([0, 0, 1.0])
            H = np.tensordot(-_MU_N * bath.g[i] * total[i] + _TIE * n, spin, 1)
            H = H + np.einsum("ab,aij,bjk->ik", bath.Q[i], spin, spin)
            v = eigh(H)[1]
            chi.append(v)
            mean.append(np.array([np.einsum("im,ij,jm->m", v.conj(), s, v).real for s in spin]))
        return replace(bath, chi=tuple(chi), mean=tuple(mean))

    def splitting(self, bath: _Bath, drawn, B) -> float:
        """The largest splitting of a nucleus, GHz (a bound)."""
        if not len(drawn):
            return 0.0
        D = _dipoles(bath.position[drawn])
        field = np.max([np.linalg.norm(B + D @ m, axis=1) for m in self.moment], axis=0)   # per nucleus
        spin = (bath.dim[drawn] - 1) / 2
        nu = 2 * spin * np.abs(_MU_N * bath.g[drawn]) * field
        return float((nu + 2 * spin**2 * np.abs(bath.Q[drawn]).sum((1, 2))).max())


def _samples(nuclei, bath: _Bath, samples: int, seed: int):
    """(occupations, state of the nucleus at each index, weight, whether every state is there)."""
    certain = all(n.abundance >= 1 - 1e-9 for n in nuclei)
    if certain and prod(bath.dim.tolist()) <= samples:
        states = np.array(list(product(*[range(d) for d in bath.dim])))
        rows = np.tile(_draw(nuclei, 1, seed), (len(states), 1))
        return rows, states, np.full(len(states), 1 / len(states)), True
    rows = _draw(nuclei, samples, seed)
    near = np.round(bath.position, 3)
    order = np.lexsort((*near.T, np.round(np.linalg.norm(bath.position, axis=1), 3)))
    u = np.empty((samples, len(nuclei)))        # by distance: a larger radius keeps the inner draws
    u[:, order] = np.random.default_rng([seed, 1]).random((len(nuclei), samples)).T
    return rows, (u * bath.dim).astype(int), np.full(samples, 1 / samples), False


def _expand(ion: _Ion, bath: _Bath, B, ids, state, tau, pulses, order, r_pair, inner) -> dict:
    """The product over the clusters for one occupation and bath state, with its variants."""
    n = len(ids)
    if n ** min(order, max(n, 1)) > 2**62:
        raise ValueError(f"order {order} with {n} nuclei is too much: lower the order")
    position = bath.position[ids]
    inside = np.linalg.norm(position, axis=1) <= inner
    spin = np.zeros((len(bath.g), 3))                   # <I> of every nucleus that is there
    for i in ids:
        spin[i] = bath.mean[i][:, state[i]]
    at_ion = np.einsum("iab,ib->ia", bath.f, spin)      # tesla
    at_nucleus = -_MU_N * bath.g[:, None] * B           # v.I, GHz: Zeeman energy and, below, C <I>
    block = max(1, _CHUNK // 16 // max(n, 1))
    for start in range(0, n, block):
        i = np.repeat(ids[start:start + block], n)
        j = np.tile(ids, len(i) // n)
        other = i != j
        np.add.at(at_nucleus, i[other],
                  np.einsum("cab,cb->ca", bath.direct(i[other], j[other]), spin[j[other]]))
    static = (spin, at_ion, at_nucleus)

    def echo(members):
        return _cluster(ion, bath, members, state, static, tau, pulses)

    alone = echo(np.empty((1, 0), int))[0]
    out = {name: alone.copy() for name in ("curve", "without", "r_pair", "radius", "order",
                                            "modulation")}
    out.update(flagged=np.zeros(len(tau)), clusters=0, pairs=0, direct=0.0, count=n)
    tables = {}                                 # factors by size, to divide larger clusters by
    single = np.arange(n)[:, None]
    for members in (single, *_clusters(position, order, r_pair)) if n else ():
        size, held = members.shape[1], []
        step = max(1, _CHUNK // 2 // len(tau))
        for start in range(0, len(members), step):
            part = members[start:start + step]
            divisor = np.tile(alone, (len(part), 1))
            for smaller, (keys, factors) in tables.items():
                for columns in combinations(range(size), smaller):
                    key = _key(part[:, columns], n)
                    at = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
                    found = keys[at] == key             # not joined: no factor, that is 1
                    divisor[found] *= factors[at[found]]
            small = np.abs(divisor) < _SMALL
            lost = np.abs(divisor) < _NEGLECT
            factor = np.where(lost, 1, echo(ids[part]) / np.where(lost, 1, divisor))
            out["curve"] *= factor.prod(0)
            out["without"] *= np.where(small, 1, factor).prod(0)
            out["r_pair"] *= factor[_span(position, part) <= 0.8 * (r_pair or 0)
                                    if size > 1 else slice(None)].prod(0)
            out["radius"] *= factor[inside[part].all(1)].prod(0)
            if size < order:
                out["order"] *= factor.prod(0)
                held.append(factor)
            if size == 1:
                out["modulation"] *= factor.prod(0)
            out["flagged"] += small.sum(0)
            out["clusters"] += len(part)
            if size == 2:
                out["pairs"] += len(part)
                out["direct"] += np.sum(bath.direct(*ids[part].T) ** 2)
        if held:
            tables[size] = (_key(members, n), np.concatenate(held))
    return out


def _cluster(ion: _Ion, bath: _Bath, members, state, static, tau, pulses) -> np.ndarray:
    """L of the ion with each cluster (rows of nucleus indices), (m, len(tau)), ``tau`` the time
    before the first pulse; clusters with the same spins go through one call."""
    out = np.empty((len(members), len(tau)), complex)
    dims = bath.dim[members]
    for kind in np.unique(dims, axis=0):
        rows = np.flatnonzero((dims == kind).all(1))
        d = int(prod(kind.tolist()))
        size = ion.K * d
        spins = []                                  # I_x, I_y, I_z of each member, whole cluster
        for k, m in enumerate(kind):
            left, right = np.eye(int(prod(kind[:k].tolist()))), np.eye(int(prod(kind[k + 1:].tolist())))
            spins.append(np.array([np.kron(np.kron(left, s), right) for s in _spin((m - 1) / 2)]))
        twice = [[np.einsum("axy,byz->abxz", p, q) for q in spins] for p in spins]
        step = max(1, _CHUNK // (size * max(size, len(tau))))
        for start in range(0, len(rows), step):
            part = rows[start:start + step]
            ids = members[part]                                             # (m, clusters' size)
            field, v = _outside(bath, static, ids)
            G = field[:, :, None, None] * np.eye(d)                         # (m, 3, d, d)
            nuclear = np.zeros((len(part), d, d), complex)
            ket = np.ones((len(part), 1), complex)
            for k, s in enumerate(spins):
                i = ids[:, k]
                G = G + np.einsum("mab,bxy->maxy", bath.f[i], s)
                for l in range(k):
                    nuclear += np.tensordot(bath.direct(i, ids[:, l]), twice[k][l], 2)
                nuclear += np.tensordot(v[:, k], s, 1) + np.tensordot(bath.Q[i], twice[k][k], 2)
                chi = np.array([bath.chi[x][:, state[x]] for x in i])
                ket = (ket[:, :, None] * chi[:, None, :]).reshape(len(part), -1)
            out[part] = _echo(ion, _hamiltonian(ion, G, nuclear, bath, ids), ket, tau, pulses)
    return out


def _outside(bath: _Bath, static, ids):
    """The static fields of the nuclei outside each cluster ``ids`` (m, k): on the ion (m, 3) in
    tesla, and on each member (m, k, 3) as v of v.I in GHz, with its Zeeman energy."""
    spin, at_ion, at_nucleus = static
    v = at_nucleus[ids]
    for k, l in permutations(range(ids.shape[1]), 2):      # a member is not static: take it out
        v[:, k] -= np.einsum("mab,mb->ma", bath.direct(ids[:, k], ids[:, l]), spin[ids[:, l]])
    return at_ion.sum(0) - at_ion[ids].sum(1), v


def _hamiltonian(ion: _Ion, G, nuclear, bath: _Bath, ids) -> np.ndarray:
    """(m, K d, K d): the ion in the field operator G, and the nuclei (``nuclear``, m d d)."""
    m, d = len(ids), nuclear.shape[1]
    H = np.einsum("akl,maxy->mkxly", ion.P, G, optimize=True)
    H = H + np.einsum("k,kl,xy->kxly", ion.E, np.eye(ion.K), np.eye(d))[None]
    H = H + np.eye(ion.K)[None, :, None, :, None] * nuclear[:, None, :, None, :]
    if ion.X is not None:
        H = H + np.einsum("abkl,maxz,mbzy->mkxly", ion.X, G, G, optimize=True)
    return H.reshape(m, ion.K * d, ion.K * d)


def _echo(ion: _Ion, H, ket, tau, pulses) -> np.ndarray:
    """2 sum_nuclei <a n|psi><psi|b n> after the sequence, psi(0) = (|a> + |b>) |ket> / sqrt 2."""
    m, size = H.shape[:2]
    d = size // ion.K
    E, V = np.linalg.eigh(H)
    a = slice(ion.a * d, (ion.a + 1) * d)
    b = slice(ion.b * d, (ion.b + 1) * d)
    psi = np.zeros((m, size), complex)
    psi[:, a] = psi[:, b] = ket / np.sqrt(2)
    swapped = V.copy()
    swapped[:, a], swapped[:, b] = V[:, b], V[:, a]
    pulse = V.conj().swapaxes(1, 2) @ swapped                   # in the eigenstates of H
    first = np.exp(-2j * pi * 1e9 * E[:, :, None] * tau)
    x = first * (V.conj().swapaxes(1, 2) @ psi[:, :, None])
    for k in range(pulses):
        x = (pulse @ x) * (first**2 if k < pulses - 1 else first)
    return 2 * np.sum((V[:, a] @ x) * (V[:, b] @ x).conj(), axis=1)
