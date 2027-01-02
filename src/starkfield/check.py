# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""What looks wrong before a fit, and which known mistake would explain a misfit.

:func:`advice` compares data with what the free ion allows and looks for the traces of damaged
files: a moment above saturation, a chi T above that of the free ion or one that only another ion
has, columns of M and B that look exchanged, a field or an axis in another unit, a column that does
not change, a flat top, data that are given twice. It costs nothing, changes nothing and is only a
question: a set that it names is fitted like any other. It is silent on data that are merely
noisy, so each limit is wide.

:func:`explain` takes a result that misses data and tries the usual mistakes (oersted as tesla,
meV against cm^-1, chi T declared as chi, a wrong amount, another ion), each in one new search.
It says that a misfit goes away only if no set is missed then. A change that takes away most of
the misfit of its sets and worsens no other is named as that, if no change does more.

>>> from starkfield import Hamiltonian, Ion
>>> from starkfield.fit.datasets import Magnetization
>>> yb = Hamiltonian(Ion("Yb3+"), "D2d")
>>> advice(yb, [Magnetization([1.0, 3.0, 5.0], [500.0, 900.0, 1100.0], 2.0, name="mh")])[0][:49]
"'mh': the moment reaches 1.1e+03 mu_B per magneti"
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.stats import mannwhitneyu

from .constants import FIELD_USUAL, GHZ, K_B, K_B_SI, MEV, MU_B, N_A
from .field import unit_factor
from .fit._claims import NO_ERRORS
from .fit.datasets import (EPR_GHZ, DataSet, EPRSpectrum, GValues, HeatCapacity, Levels, Lines,
                           Magnetization, NeutronSpectrum, OpticalSpectrum, ResonanceFields,
                           Susceptibility, _EMU_PER_MOL, _LEAST_VALUE, _MOLAR, _Spectrum)
from .fit.result import chi2_text
from .freeion import free_ion
from .hamiltonian import Hamiltonian
from .ion import Ion
from .optical import from_wavenumber
from .symmetry import PointGroup

log = logging.getLogger(__name__)

__all__ = ["advice", "explain"]

#: emu K/mol of chi T per g^2 J(J+1), and per g^2 J^2 along the easy axis of an Ising doublet
_CURIE, _EASY = 0.125049, 0.375147
_MARGIN = 1.25                  # a value counts as above the free ion from this factor on
_FAR = 50.0                     # and as far below it from this factor on (4f ions)
_ACTINIDES = ("Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf")
_FLAT = 5                       # neighbouring points at the very top: a flat top
_SMOOTH = 12                    # last digits: a rounded smooth top falls by less one length further
_KINK = 0.28                    # and a flat one (two merged lines) by little in the first half
_SPLIT = {3: (5.0, 6000.0), 5: (5.0, 2e4)}      # "f": the span a crystal field can give, cm^-1
#: "f": (cm^-1, part of the free-ion energy) by which the mean of the given levels of a multiplet,
#: counted from the ground level, can differ from the free ion: the crystal field, the ground
#: level below its multiplet, levels not given, and the free ion of another host
_MEAN_OFF = {3: (1500.0, 0.05), 5: (5000.0, 0.15)}
_INSIDE = {3: 2000.0, 5: 6000.0}    # cm^-1: lines inside one multiplet can lie up to here
_NEAR_MULTIPLET = 3000.0        # cm^-1 around a free-ion transition where its lines can lie
_AIR = 1.000277                 # refractive index of air, visible to near infrared
_NM_FLOOR, _NM_ASKED = 800.0, 600.0    # cm^-1 from which an axis may be nm: in advice, in explain
#: cm^-1 by which lines can lie off a transition of the free ion. The splitting of the ground level
#: takes them up in absorption and down in emission, by up to _NM_WIDE; the other way they go by
#: _NM_SPREAD, and by what is warm. In the level tables of examples/literature the ground levels are
#: split by up to 940, lines lie up to 790 off on the first side and up to 190 on the other. One line
#: may lie that far off; a list or an axis that covers the split levels needs no such room, so what
#: exceeds _NM_SPREAD shrinks by the width of an axis, or by _NM_PER_LINE for each further line.
_NM_WIDE, _NM_SPREAD, _NM_PER_LINE = 1000.0, 400.0, 200.0
_READ_MOST = 45000.0             # cm^-1: no axis or line list is read as an energy above this
_STEP = 0.05                    # a scatter of the steps below this: the column was set
_ROUND = 200                    # digits this coarse against its range: B may have been set too
_SEGMENTS = 3                   # a sweep in up to this many runs of equal steps was set as well
_BENDS = 1.15                   # M / B at the highest against the lowest fields: the curve bends up
_SLOPE = 4.0                    # low-field M / B against chi of another set: a factor this large
#: lowest chi T of a powder at 150, 200 and 300 K as a part of the free-ion value, over random
#: crystal fields that split the ground multiplet by up to _CF_SPAN (3000 draws for each ion in
#: twelve point groups; at most 1 above). The largest splitting in the example files is 940 cm^-1.
_CF_SPAN = 1500.0
_CHIT_T = (150.0, 200.0, 300.0)
_CHIT_LOW = {"Ce3+": (0.344, 0.379, 0.450), "Pr3+": (0.238, 0.317, 0.469),
             "Nd3+": (0.478, 0.533, 0.623), "Gd3+": (1.0, 1.0, 1.0), "Tb3+": (0.474, 0.590, 0.741),
             "Dy3+": (0.683, 0.752, 0.840), "Ho3+": (0.742, 0.790, 0.857),
             "Er3+": (0.683, 0.752, 0.840), "Tm3+": (0.472, 0.588, 0.740),
             "Yb3+": (0.254, 0.303, 0.390)}
_CHIT_HIGH = 350.0               # no limit is used above this: excited multiplets add to chi T
_WEISS = 0.02                    # chi T still this much changed at the top: exchange is asked first
#: chi T of a powder that falls on warming by more than this part of its highest value above
#: _FALL_FROM K. Random crystal fields (ground multiplet, splitting up to 2000 cm^-1) give a fall
#: of 0.11 at most (Yb3+, others 0.07); a ferromagnetic Weiss temperature of 5 K gives 0.05
_FALL, _FALL_FROM = 0.15, 80.0
_CHIT_MARGIN = 0.10             # mass, exchange of a few kelvin, mixing of multiplets
_IONS_ASKED = 4                 # ions that are tried as the right one
_SCATTER = 0.05                 # a set with errors estimated anew: rms at most this of its largest
_ABSURD, _KNOWN = 10.0, 0.1     # a size beyond this, or below its inverse, is named for most of a
#                                 misfit only within this of a factor that a unit or amount gives
_ANGSTROM_AS_CM = "the energies are wavelengths in angstrom, not cm^-1"
_CELSIUS = "the temperatures are in degrees Celsius"
#: a field is in a wrong unit where the g that it needs is this many times above the largest of a
#: doublet (half-field transitions reach 2 times), or below _G_LEAST (13 T at X band). Above
#: _ZERO_FIELD a small field can be right at any g, from a splitting of the crystal field near h nu
_G_BEYOND, _G_LEAST = 10.0, 0.05
_ZERO_FIELD = 0.01              # T
_NEGATIVE = 0.1                 # J/(mol K): a subtraction leaves less than this below zero
_NUCLEI = 8                     # states of the largest nuclear spin of a rare earth, I = 7/2


# ------------------------------------------------------------------------------ the ion

class _Free:
    """What the free ion allows: moments in mu_B, chi T in emu K/mol."""

    def __init__(self, hamiltonian):
        ion = self.ion = hamiltonian.ion
        self.name = ion.name
        level = ion.levels[0] if ion.basis == "multiplet" else ion.ground
        S, L, J = float(level.S), float(level.L), float(level.J)
        g = ion.lande_g(level) if J else 0.0
        self.J, self.gJ = J, g * J
        # 4f ions with a large J keep g_J J; where J is small (Sm, Eu) or the field of the ligands
        # quenches the orbital moment (d shells), only S and L bound the moment
        self.lande = ion.l == 3 and 3 <= ion.n <= 13 and self.gJ >= 2 and ion.name[-2:] != "2+"
        self.four_f = self.lande and not self.name.startswith(_ACTINIDES)
        self.ground_bounds = False
        if self.lande:
            self.moment = self.gJ
            self.curie = _CURIE * g * g * J * (J + 1)
            self.easy = max(_EASY * (g * J) ** 2, self.curie)
        else:
            self.moment = L + 2 * S
            # S and L alone, or the ground multiplet: a shell more than half filled has J = L + S,
            # and 4 L.S more there
            apart, ground = L * (L + 1) + 4 * S * (S + 1), g * g * J * (J + 1)
            self.curie = _CURIE * max(apart, ground)
            self.easy = max(_EASY * (L + 2 * S) ** 2, self.curie)
            # that limit is the whole moment, so nothing comes on top of it; a half filled shell has
            # L = 0 and the same limit either way
            self.ground_bounds = L > 0 and ground > apart


def _sigma(s: DataSet) -> float:
    """The given sigma in internal units (the largest), 0 if it is estimated."""
    return float(np.max(s.shape)) if s.known else 0.0


def _moment(s: Magnetization, free: _Free) -> list[str]:
    if s.scale or s.chi0 or not free.moment:
        return []
    M, B, out = s.y, s.B, []
    largest, sigma = float(np.abs(M).max()), _sigma(s)
    if largest > _MARGIN * free.moment + 5 * sigma:
        out.append(f"the moment reaches {largest:.3g} mu_B per magnetic ion, but {free.name} "
                   f"cannot exceed {free.moment:.3g}. Check the unit of the moment, the sample "
                   "mass, the molar mass, the number of ions per formula unit and the column that "
                   "was read; or is there another magnetic ion or an impurity?")
    signed = (M * np.sign(B))[B != 0]
    # noise about zero gives either sign: most points must be negative, and by more than it
    enough = s.known and len(signed) >= 5 or len(signed) >= 10
    if enough and np.mean(signed < 0) >= 0.9 and np.median(signed) < -3 * sigma:
        out.append("the moment points against the field in most points. Is the sign reversed, "
                   "or the diamagnetism of a holder or host not subtracted?")
    if free.four_f:
        strong = np.abs(B) >= 0.1
        if strong.any():
            T = np.maximum(s.T[strong], 30.0)
            # the Curie law of the free ion, at 30 K at least: singlets stay far below it colder
            expected = np.minimum(free.moment, free.curie / _CURIE * MU_B / K_B
                                  * np.abs(B[strong]) / (3 * T))
            if np.all(np.abs(M[strong]) + 5 * sigma < expected / _FAR):
                out.append(f"the moment is more than {_FAR:g} times smaller than that of a "
                           f"{free.name} compound at these fields. Check the unit of the moment "
                           "and of the field, the sample mass and the molar mass; is this a "
                           "dilute crystal with the host's diamagnetism left in; or does this "
                           "direction carry hardly any moment?")
    return out


def _stepped(values: np.ndarray) -> bool:
    """Equal steps (or ratios) in one sweep, or in up to _SEGMENTS runs: a column that was set.
    Round numbers are no sign of it, for measured values are rounded too."""
    steps = np.diff(np.unique(values))
    if len(steps) < 6 or len(steps) + 1 < 0.45 * len(values):    # one value often: nothing to see
        return False
    if _uneven(values) < _STEP:
        return True
    ends = np.flatnonzero(np.abs(np.diff(steps)) > 1e-3 * np.maximum(steps[1:], steps[:-1])) + 1
    runs = np.diff([0, *ends, len(steps)])
    return bool(len(steps) >= 8 and len(runs) <= _SEGMENTS
                and runs[runs >= 3].sum() >= 0.9 * len(steps))


def _set_like(values: np.ndarray) -> bool:
    """A field column that may have been set: in steps, evenly, or in round numbers."""
    if len(np.unique(values)) < 0.45 * len(values):
        return False
    step = _resolution(values)
    return (_uneven(values) < _STEP or _stepped(values)
            or bool(step) and step * _ROUND >= float(np.ptp(values)))


def _exchanged_columns(s: Magnetization, free: _Free | None) -> list[str]:
    """A field sweep whose columns of M and B may be the other way round, seen in the numbers.

    A measured moment does not come in equal steps; a field that was set often does. A paramagnet
    starts at the origin and mostly bends down (M / B falls), so the exchanged curve bends up.
    And an ion carries at most g J mu_B. Neither sign is enough alone: a level crossing
    or a metamagnet bends up, and pulsed fields are uneven. So a field column that was set is never
    asked about, and two signs are needed."""
    if s.chi0 or len(s) < 6 or np.ptp(s.T) != 0:
        return []
    B, moment = s.B, s.to_data(s.y)
    if not np.ptp(moment) > 0 or not np.ptp(B) > 0 or _set_like(B):
        return []
    used = B != 0
    order = np.argsort(np.abs(B[used]))
    a, m = np.abs(B[used])[order], (s.y * np.sign(B))[used][order]
    third = max(len(a) // 3, 2)
    low, high = (float(np.median(m[part] / a[part])) for part in (slice(third), slice(-third, None)))
    bends = len(a) >= 6 and low > 0 and high > _BENDS * low
    limit = 0.0 if free is None or s.scale else free.moment
    # within the ground multiplet a lanthanide carries g J (Sm and Eu mix in the next one)
    if limit and free.ion.l == 3 and not free.name.startswith((*_ACTINIDES, "Sm", "Eu")) \
            and free.name[-2:] != "2+":
        limit = free.gJ
    largest = float(np.abs(s.y).max())
    above = bool(limit) and largest > _MARGIN * limit
    evenly = _stepped(moment)
    if not (evenly and (bends or above) or bends and above):
        return []
    found = []
    if evenly:
        found.append("the values read as the moment rise in even steps, as a set field does, "
                     "and those read as the field do not")
    if bends:
        found.append("the moment per tesla grows from the lowest fields to the highest (that of a "
                     "paramagnet mostly falls)")
    if above:
        found.append(f"the largest moment, {largest:.3g} mu_B, is above the {limit:.3g} that "
                     f"{free.name} can carry")
    return [f"{'; '.join(found)}. Are the columns of M and B exchanged?"]


def _small_field(s: Magnetization, free: _Free) -> list[str]:
    """More moment than the Curie law allows at these fields: chi of one multiplet is at most
    (g J mu_B)^2 / (k T) (Bogoliubov's inequality), so M is at most that times B."""
    if s.scale or s.chi0 or not free.moment:
        return []
    used = (s.B != 0) & (s.T > 0)
    if used.sum() < 3 or np.abs(s.y).max() > _MARGIN * free.moment:
        return []                                       # above saturation is said by _moment
    bound = free.moment**2 * MU_B / K_B * np.abs(s.B[used]) / s.T[used]
    signed = (s.y * np.sign(s.B))[used]
    sigma = s.shape[used] if s.known else 0.0
    if np.mean(signed - 5 * sigma > _MARGIN * bound) < 0.5:
        return []
    return [f"the moment is {float(np.median(signed / bound)):.3g} times the largest that "
            f"{free.name} can have in fields this small (up to {float(np.abs(s.B).max()):.3g} T). "
            "Are the numbers of the field in tesla although another unit was declared (mT, Oe, "
            "kOe), is the moment in another unit, or is the sample magnetically ordered?"]


def _slopes(data: list, said: set, free: _Free | None) -> list[str]:
    """The low-field slope of a magnetisation against the susceptibility of another set."""
    out = []
    moment = free.moment if free is not None and free.moment else 10.0      # 10: no 4f ion more
    chis = [c for c in data if isinstance(c, Susceptibility)
            and not (c.scale or c.chi0) and abs(c.field) <= 1.0]
    for s in data:
        if (not isinstance(s, Magnetization) or s.scale or s.chi0 or s.name in said
                or np.ptp(s.T) != 0):
            continue
        used = np.flatnonzero(s.B != 0)
        used = used[np.argsort(np.abs(s.B[used]))][:3]
        if len(used) < 3 or np.abs(s.B[used[-1]]) < 2 * np.abs(s.B[used[0]]):
            continue
        slopes = s.y[used] / s.B[used]
        if not (slopes.min() > 0 and slopes.max() <= 1.2 * slopes.min()) or (
                s.known and np.any(np.abs(s.y[used]) < 5 * s.shape[used])):
            continue                                    # not the straight part of the curve
        T = float(s.T[0])
        for c in chis:
            if not (c.T.min() <= T <= c.T.max()) or not np.array_equal(
                    np.asarray(c.directions), np.asarray(s.directions)):
                continue
            if moment * MU_B * abs(c.field) > K_B * T:
                continue                    # chi was taken at a field at which the ion saturates
            order = np.argsort(c.T)
            chi = float(np.interp(T, c.T[order], c.y[order])) / _MOLAR
            if not chi > 0:
                continue
            ratio = float(np.median(slopes)) / chi
            if not 1 / _SLOPE <= ratio <= _SLOPE:
                times = f"{ratio:.3g} times" if ratio > 1 else f"1/{1 / ratio:.3g} of"
                out.append(f"'{s.name}': at its lowest fields the moment per tesla at {T:g} K is "
                           f"{times} what the susceptibility of '{c.name}' gives there. Is the "
                           "field or the moment in another unit, or the susceptibility, or is "
                           "the sample of one of them another?")
                break
    return out


def _chi_t_ion(s: Susceptibility, free: _Free) -> list[str]:
    """A question if chi T of a powder at high temperature is further from the free ion than its
    crystal field can bring it, and another ion would have it."""
    low = _CHIT_LOW.get(free.name)
    hot = np.flatnonzero((s.T >= _CHIT_T[0]) & (s.T <= _CHIT_HIGH))
    if low is None or s.directions is not None or s.scale or s.chi0 or not len(hot):
        return []
    hot = hot[np.argsort(s.T[hot])][-max(len(hot) // 3, 1):]
    T = float(np.median(s.T[hot]))
    chiT = s.y * s.T
    value = float(np.median(chiT[hot]))
    sigma = float(np.median((s.shape * s.T)[hot])) if s.known else 0.0
    if not np.std(chiT[hot]) <= 0.1 * abs(value):
        return []                                       # too noisy to say anything
    # a crystal field takes chi T down on cooling; where it rises instead, exchange (up) or a
    # diamagnetic host (the other way on warming) is at work and no ion need be asked about
    half = (s.T > 0.35 * T) & (s.T < 0.65 * T)
    if half.any() and float(np.median(chiT[half])) > 1.05 * value + 3 * sigma:
        return []
    own = _free_curie(free.name)
    part = float(np.interp(T, _CHIT_T, low))           # above 300 K the limit of 300 K
    least, most = ((1 - _CHIT_MARGIN) * part * own, (1 + _CHIT_MARGIN) * own)
    if least - 3 * sigma <= value <= most + 3 * sigma:
        return []
    ions = []
    for name, limits in _CHIT_LOW.items():
        curie = _free_curie(name)
        if name != free.name and (1 - _CHIT_MARGIN / 2) * np.interp(T, _CHIT_T, limits) * curie \
                <= value <= (1 + _CHIT_MARGIN / 2) * curie:
            ions.append((abs(np.log(value / curie)), f"{name} ({curie:.3g})"))
    if not ions:
        return []
    named = " or ".join(text for _, text in sorted(ions)[:3])
    # chi T that is still on its way to the free ion at the top, as a Weiss temperature leaves it:
    # exchange is asked first, and for Gd3+, which no crystal field splits much, always
    mid = (s.T >= 0.65 * T) & (s.T <= 0.85 * T)
    change = 1 - float(np.median(chiT[mid])) / value if mid.any() else 0.0
    exchange = free.name == "Gd3+" or (change if value < own else -change) > (
        _WEISS + 3 * sigma / abs(value))
    leaves = f"mostly leaves {part * own:.3g} to {own:.3g}" if part < 1 else f"leaves {own:.3g}"
    head = (f"chi T is {value:.3g} emu K/mol at {T:.3g} K. A crystal field that splits the ground "
            f"multiplet by up to {_CF_SPAN:g} cm^-1 {leaves} for {free.name} there. ")
    if exchange:
        kind = "antiferromagnetic" if value < own else "ferromagnetic"
        return [f"{head}Is there {kind} exchange between the ions? Or is the ion {named} instead? "
                "A wrong amount or unit, an impurity or the diamagnetism of a host left in could "
                "do the same."]
    return [f"{head}Is the ion {named} instead? A wrong amount or unit, an impurity, exchange or "
            "the diamagnetism of a host left in could do the same."]


def _chi_t_falls(s: Susceptibility, free: _Free) -> list[str]:
    """A question if chi T of a powder of a lanthanide falls on warming far more than a crystal
    field allows, as a diamagnetic holder or host that is left in makes it."""
    used = np.flatnonzero((s.T >= _FALL_FROM) & (s.T <= _CHIT_HIGH))
    if free.name not in _CHIT_LOW or s.directions is not None or s.scale or s.chi0 or len(used) < 9:
        return []
    used = used[np.argsort(s.T[used])]
    T, chiT = s.T[used], (s.y * s.T)[used]
    # medians of five neighbours: a single bad point is neither the highest value nor the last
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(chiT, 5), axis=1)
    at = int(np.argmax(smooth))
    peak, last = float(smooth[at]), float(smooth[-1])
    noise = float(np.median(np.abs(np.diff(chiT, 2)))) / 1.65       # the trend drops out
    if s.known:
        noise = max(noise, float(np.median(s.shape[used] * T)))
    if not (peak > 0 and peak - last > _FALL * peak + 3 * noise):
        return []
    return [f"chi T falls on warming, from {peak:.3g} emu K/mol at {T[at + 2]:.3g} K to "
            f"{last:.3g} at {T[-3]:.3g} K. A crystal field does not take it down that far above "
            f"{_FALL_FROM:g} K. Is the diamagnetism of a holder, a host or the ligands still in "
            "the data? It can be subtracted, or fitted as a constant. A wrong subtraction, an "
            "impurity or ferromagnetic exchange could do the same."]


def _free_curie(name: str) -> float:
    ion = Ion(name, "multiplet")
    g, J = ion.lande_g(ion.levels[0]), float(ion.levels[0].J)
    return _CURIE * g * g * J * (J + 1)


def _curie(s: Susceptibility, free: _Free) -> list[str]:
    if s.scale or s.chi0 or not free.curie:
        return []
    chiT, sigma, out = s.y * s.T, s.shape * s.T if s.known else 0 * s.T, []
    hot = np.argsort(s.T)[-max(len(s) // 3, 3):]       # exchange acts at low temperatures
    value = float(np.quantile((chiT - 3 * sigma)[hot], 0.1))     # noise must not do it
    T = float(np.median(s.T[hot]))
    limit = (free.easy if s.directions is not None else free.curie)
    # Van Vleck terms grow as T: room for them where S and L alone bound the moment
    bounded = free.lande or free.ground_bounds and limit == free.curie
    room = _MARGIN * limit + (0 if bounded else 2e-3 * T)
    if value > room:
        out.append(f"chi T is {float(np.median(chiT[hot])):.3g} emu K/mol at {T:g} K, but the "
                   f"free {free.name} ion has at most {limit:.3g}. Is it ferromagnetic exchange "
                   "between the ions, or another magnetic ion or an impurity? If not, check the "
                   "unit of chi (emu/mol or m^3/mol, factors of 4 pi), the sample mass, the molar "
                   "mass and the number of ions per formula unit.")
    warm = s.T >= 100
    least = free.curie / (20 if s.directions is None else 200)
    if free.four_f and warm.any() and np.all(chiT[warm] + 5 * np.asarray(sigma)[warm] < least):
        out.append(f"chi T stays below {least:.2g} emu K/mol above 100 K, more than "
                   f"{free.curie / least:g} times under the {free.curie:.3g} of the free "
                   f"{free.name} ion. Is the diamagnetism of a host or holder still in the data? "
                   "If not, check the unit of chi (emu/mol or m^3/mol), the sample mass and the "
                   "molar mass.")
    return out


def _uneven(values: np.ndarray) -> float:
    """How far the numbers are from equal steps or equal ratios: the scatter of the steps."""
    ordered = np.unique(values)
    if len(ordered) < 3:
        return np.inf
    steps = [np.diff(ordered)] + ([np.diff(np.log(ordered))] if ordered[0] > 0 else [])
    return float(min(np.std(d) / np.mean(d) for d in steps))


def _quantity(s: Susceptibility, free: _Free) -> list[str]:
    """Traces of another quantity, or of exchanged columns, in data given as chi."""
    if s.scale or s.chi0 or s.quantity != "chi" or len(s) < 9 or s.T.min() <= 0:
        return []
    values = s.y
    # exchanged: the values given as chi are the evenly set ones (an Ising axis at low
    # temperatures has such numbers too, with the temperatures evenly set)
    if (s.T.max() < 30 and values.max() > 250 and values.min() > 1.5
            and _uneven(values) < 0.05 and _uneven(s.T) > 3 * max(_uneven(values), 0.02)):
        return [f"the temperatures end at {s.T.max():.3g} K while chi runs up to "
                f"{values.max():.3g} emu/mol. Are the columns of T and chi exchanged?"]
    # the powder chi of a Kramers ion falls with temperature, apart from ordering
    if not (free.four_f and free.ion.n % 2 and s.directions is None and s.T.max() >= 3 * s.T.min()):
        return []
    order, third = np.argsort(s.T), len(s) // 3
    cold, hot = order[:third], order[-third:]
    low, high = float(np.median(values[cold])), float(np.median(values[hot]))
    if low > 0 and high > 1.2 * low + 3 * _sigma(s):
        return [f"chi rises with temperature, but the chi of a {free.name} compound falls, except "
                "below an ordering temperature. Are these values chi T or 1/chi, declared as chi?"]
    return []


def _declared(s: Susceptibility, free: _Free) -> list[str]:
    """chi, chi T and 1/chi declared as one another. Read as the wrong one, the numbers give a chi T
    that the free ion cannot have and that changes by about one power of T more or less."""
    low = _CHIT_LOW.get(free.name)
    if low is None or s.directions is not None or s.scale or s.chi0:
        return []
    hot = (s.T >= 100) & (s.T <= _CHIT_HIGH)
    if hot.sum() < 5 or s.T[hot].max() < 1.5 * s.T[hot].min():
        return []
    T, numbers = s.T[hot], s.to_data(s.y)[hot]
    if not np.all(numbers > 0):
        return []
    readings = {"chi": numbers * s.per * T, "chiT": numbers * s.per,      # chi T of each
                "inverse": s.per * T / numbers}
    middle, own = float(np.median(T)), _free_curie(free.name)
    least = (1 - _CHIT_MARGIN) * float(np.interp(middle, _CHIT_T, low)) * own
    most = (1 + _CHIT_MARGIN) * own

    def fits(q):
        return least <= np.median(readings[q]) <= most

    slope = {q: abs(float(np.polyfit(np.log(T), np.log(v), 1)[0])) for q, v in readings.items()}
    others = [q for q in readings if q != s.quantity and fits(q)
              and slope[s.quantity] > slope[q] + 0.25]
    if fits(s.quantity) or not others:
        return []
    other = min(others, key=slope.get)
    words = {"chi": "chi", "chiT": "chi T", "inverse": "1/chi"}
    return [f"above 100 K the numbers given as {words[s.quantity]} change with temperature as "
            f"{words[other]} does: read as {words[other]}, they give a chi T of "
            f"{float(np.median(readings[other])):.3g} emu K/mol at {middle:.3g} K, as a free "
            f"{free.name} ion can have; as given it is "
            f"{float(np.median(readings[s.quantity])):.3g}. Are these values {words[other]}, "
            f"declared as {words[s.quantity]}?"]


def _capacity(s: HeatCapacity) -> list[str]:
    cold, out = s.T < 20, []
    if not s.scale and cold.any() and np.median(s.y[cold]) > 100:
        out.append(f"the heat capacity is {np.median(s.y[cold]):.3g} J/(mol K) below 20 K, far "
                   "above what one ion and its lattice have there. Is it in mJ/(mol K), or per "
                   "gram or sample, does it hold the lattice of a host per mole of a dilute ion, "
                   "or is this the peak of an ordering transition?")
    sigma = s.shape if s.known else s.noise() * s.factor
    below = (s.y + 5 * sigma < 0) & (s.y < -_NEGATIVE)
    if below.sum() >= 3:
        out.append(f"the heat capacity is below zero by more than its errors at {below.sum()} "
                   f"temperatures (down to {s.y.min():.3g} J/(mol K)), which no sample has. Was a "
                   "lattice part, a holder or an addenda subtracted that is too large?")
    return out


def _states(hamiltonian, params, T: float) -> int:
    """The states that can hold entropy at T: those of the ground multiplet (of the ground term for
    a d shell), or, if the free ion has more multiplets within the reach of a crystal field and
    k T, of all of those. 0 where that is not known (J = 0 without the free-ion parameters)."""
    ion = hamiltonian.ion
    level = ion.levels[0] if ion.basis == "multiplet" else ion.ground
    L, S, J = float(level.L), float(level.S), float(level.J)
    ground = round(2 * J + 1) if ion.l == 3 else round((2 * L + 1) * (2 * S + 1))
    if _multiplets(hamiltonian, params) is None:
        return ground if ground > 1 else 0
    free = {n: v for n, v in params.items() if n in ion.configuration.scalar_names}
    energies = hamiltonian.solve(free).energies
    return max(ground, int(np.sum(energies - energies.min() <= K_B * T + _CF_SPAN)))


def _entropy(s: HeatCapacity, hamiltonian, params) -> list[str]:
    """More entropy under C/T than the ion has states: the lattice is left in, or a wrong amount.
    Only what lies inside the measured temperatures counts, so it is a lower limit."""
    if s.scale or s.lattice:                    # an unknown amount; the fit takes the lattice
        return []
    T, which = np.unique(s.T, return_inverse=True)
    states = _states(hamiltonian, params, float(T[-1])) if len(T) >= 5 else 0
    if not states:
        return []
    count = np.bincount(which)
    C = np.bincount(which, s.y) / count
    sigma = np.sqrt(np.bincount(which, (s.shape if s.known else 0 * s.shape) ** 2)) / count
    a, b, step = C[:-1], C[1:], np.diff(np.log(T))
    # the logarithmic mean is exact for a power of T and lies below the mean of both ends
    curved = (a > 0) & (b > 0) & ~np.isclose(a, b)
    mean = (a + b) / 2
    mean[curved] = (b - a)[curved] / np.log(b[curved] / a[curved])
    S = float(mean @ step)
    weight = (np.r_[step, 0] + np.r_[0, step]) / 2
    error = float(np.linalg.norm(weight * sigma))
    R = N_A * K_B_SI
    nuclei = _NUCLEI if T[0] < 1 else 1         # nuclear spins add their part below 1 K
    most = R * np.log(states * nuclei)
    if not S - 3 * error > _MARGIN * most:
        return []
    what = f"{states} states" + (f" and {nuclei} of a nuclear spin" if nuclei > 1 else "")
    return [f"the entropy under C/T from {T[0]:.3g} to {T[-1]:.3g} K is {S:.3g} J/(mol K), but "
            f"{what} of {hamiltonian.ion.name} can hold {most:.3g} at most. Is the heat capacity "
            "of the lattice still in these data (subtract that of a non-magnetic relative, or "
            "let the fit take T and T^3 terms), is it per formula unit with several magnetic "
            "ions, or in another unit?"]


def _g_most(ion, level) -> float:
    """The largest |g| of a doublet: of the multiplet that ``level`` names, of the ground
    multiplet for the lowest level, else of any multiplet."""
    if isinstance(level, (tuple, list)):
        chosen = [m for m in ion.levels if m.label == level[0]] or list(ion.levels)
    elif level == 0:
        chosen = [ion.levels[0] if ion.basis == "multiplet" else ion.ground]
    else:
        chosen = list(ion.levels)
    lande = ion.l == 3 and 3 <= ion.n <= 13 and ion.name[-2:] != "2+"
    out = 0.0
    for m in chosen:
        L, S, J = float(m.L), float(m.S), float(m.J)
        g_J = ion.lande_g(m) * J if J else 0.0
        out = max(out, 2 * (g_J if lande and g_J >= 2 else L + 2 * S))
    return out


def _g(s: GValues, ion) -> list[str]:
    largest, most = float(s.y.max()), _g_most(ion, s.level)
    if most and largest > 1.1 * most + 3 * _sigma(s):
        return [f"g = {largest:.3g} is above {most:.3g}, the largest that a doublet of "
                f"{ion.name} can have here. Is the value a splitting, a field or a column of "
                "another quantity?"]
    return []


def _instrument(s: DataSet) -> list[str]:
    """Fields, microwave frequencies and neutron energies that few instruments reach."""
    if isinstance(s, NeutronSpectrum):
        if s.Ei is not None and s.Ei > 5000:
            return [f"Ei = {s.Ei:.6g} meV is more than a neutron experiment on a crystal field "
                    "has. Is it in ueV, or in another unit?"]
        return []
    if isinstance(s, (Magnetization, Lines)):
        fields = s.B
    elif isinstance(s, (Susceptibility, HeatCapacity)):
        fields = s.field
    elif isinstance(s, ResonanceFields):
        fields = s.y
    elif isinstance(s, EPRSpectrum):
        fields = s.axis
    else:
        return []
    out = []
    largest = float(np.max(np.abs(fields), initial=0.0))
    if largest > FIELD_USUAL:
        out.append(f"a field of {largest:.6g} T is above {FIELD_USUAL:g} T, which only pulsed "
                   "magnets pass. Is it in oersted, gauss or mT?")
    if isinstance(s, (ResonanceFields, EPRSpectrum)):
        if s.frequency > EPR_GHZ[1]:
            out.append(f"the frequency is {s.frequency:.6g} GHz. Terahertz spectrometers reach "
                       "this; if this is not one, is the number in MHz?")
        elif s.frequency < EPR_GHZ[0]:
            out.append(f"the frequency is {s.frequency:.3g} GHz, below that of usual EPR. Is the "
                       "number in another unit than GHz?")
    return out


def _field_unit(s: ResonanceFields | EPRSpectrum, ion) -> list[str]:
    """A field column in a unit that cannot be: the g that the frequency and the fields would need
    lies far outside what the states of the ion allow."""
    fields = np.abs(s.y if isinstance(s, ResonanceFields) else s.axis)
    largest, middle, most = float(fields.max()), float(np.median(fields)), _g_most(ion, 0)
    if isinstance(s, EPRSpectrum):              # not the middle of the sweep: where the signal is
        rest = np.abs(s.y - np.polyval(np.polyfit(s.axis, s.y, 1), s.axis))
        middle = float(fields[rest >= rest.max() / 2].min())
    if not (most and largest and EPR_GHZ[0] <= s.frequency <= EPR_GHZ[1]):
        return []                                       # an odd frequency is asked about as such
    g_tesla = GHZ * s.frequency / MU_B                  # g B of a resonance
    if g_tesla / largest > _G_BEYOND * most and largest <= _ZERO_FIELD:
        return [f"at {s.frequency:g} GHz these fields (up to {largest:.3g} T) need g of "
                f"{g_tesla / largest:.3g} or more, but no doublet of {ion.name} has more than "
                f"{most:.3g}. Are the numbers in tesla although mT or gauss was declared?"]
    if largest <= FIELD_USUAL and middle and g_tesla / middle < _G_LEAST:
        return [f"at {s.frequency:g} GHz these fields (around {middle:.3g} T) need g of only "
                f"{g_tesla / middle:.2g}. Are the numbers in mT or gauss although tesla was "
                "declared?"]
    return []


def _phase(s: EPRSpectrum) -> list[str]:
    """A first derivative with the opposite sign: its running integral, the absorption, cannot be
    negative. Asked only where both ends of the sweep are flat about one straight line, the
    integral comes back to zero and the lowest point stands before the highest, so that a right line
    cut by the end of the sweep or on a bent baseline is seldom taken for it."""
    B, which = np.unique(s.axis, return_inverse=True)
    if not s.derivative or len(B) < 30:
        return []
    y = np.bincount(which, s.y) / np.bincount(which)
    edge = max(len(B) // 10, 5)
    ends = np.r_[:edge, len(B) - edge:len(B)]
    rest = y - np.polyval(np.polyfit(B[ends], y[ends], 1), B)
    noise = float(np.median(s.shape)) if s.known else s.noise()
    if np.sqrt(np.mean(rest[ends] ** 2)) > 2 * noise:
        return []
    step = np.diff(B)
    area = np.r_[0, np.cumsum((rest[1:] + rest[:-1]) / 2 * step)]
    error = noise * np.sqrt(step @ step + (B[-1] - B[0]) ** 2 / len(ends))
    low, high = -float(area.min()), float(area.max())
    if not (low > 10 * error and low > 5 * high and abs(area[-1]) < 0.2 * low
            and np.argmin(rest) < np.argmax(rest)):     # a right line has its highest point first
        return []
    return ["the running integral of this first-derivative spectrum is negative "
            f"({-low:.3g} signal x T at its lowest), which no absorption gives. Is the sign (the "
            "phase of the detector) reversed, or is the baseline bent? The fit cannot turn a "
            "reversed spectrum round: it scales it by a positive number."]


def _energy_gain(s: NeutronSpectrum) -> list[str]:
    """A peak where a sample at T can hardly give energy to the neutron (below -5 k T, where
    detailed balance leaves less than 1 % of the peak on the other side), and nothing like it on the
    side of energy loss: there anything outside the elastic line counts, also the flank of a line
    that the elastic window cuts."""
    kT = K_B * s.T / MEV
    shift = s._fixed.get("shift", 0.0)
    wide = s._cut[1] if s._cut else 3 * s._fixed.get("fwhm", 0.0)        # the elastic line
    start = max(5 * kT, wide) + abs(shift)
    elastic = s._cut[1] if s._cut else 2 * s._fixed.get("fwhm", 0.0)
    if not elastic and s.elastic == "fit":                               # of unknown width
        elastic = start
    x, y = s.x - shift, s.y
    noise = s.shape if s.known else np.full(len(y), s.noise())

    def side(rows):
        """The points of one side from the lowest energy up, smoothed over three."""
        rows = np.flatnonzero(rows)
        rows = rows[np.argsort(x[rows], kind="stable")]
        if len(rows) < 5:
            return rows, np.zeros(len(rows))
        return rows, np.median(np.stack([y[rows], np.r_[y[rows][0], y[rows][:-1]],
                                         np.r_[y[rows][1:], y[rows][-1]]]), axis=0)

    def beyond(v):                          # the lowest value at or further out than each point
        return np.minimum.accumulate(v[::-1])[::-1]

    rows, v = side(x < -start)
    if len(rows) < 5:
        return []
    height = v - np.maximum(np.minimum.accumulate(v), beyond(v))         # over the higher foot
    gain, row = float(height.max()), int(rows[np.argmax(height)])
    _, v = side(x > elastic)
    loss = float(np.max(v - beyond(v), initial=0.0))
    if not (gain > 8 * noise[row] and gain > 3 * loss):
        return []
    return [f"there is a peak at {s.x[row]:.3g} meV, more than 5 k T = {5 * kT:.3g} meV on the "
            f"side of energy gain, where a sample at {s.T:g} K gives next to nothing, and no "
            "peak like it on the other side. Is the sign of the energy transfer reversed "
            "(positive is energy lost by the neutron), or is the sample warmer than "
            f"{s.T:g} K?"]


def _multiplets(hamiltonian, params) -> list[tuple[float, str]] | None:
    """Free-ion multiplets (energy, label) without a crystal field; None if not to be had."""
    ion = hamiltonian.ion
    scalars = {*ion.configuration.scalar_names}
    free = {n: v for n, v in (params or {}).items() if n in scalars}
    if ion.basis != "full" or ion.l != 3 or "zeta" not in free:
        return None
    scheme = hamiltonian.solve(free)
    out = [(float(m.energies.mean()), m.label) for m in scheme.multiplets()]
    low = min(e for e, _ in out)
    return [(e - low, label) for e, label in out]


#: unit: (what the numbers would be, cm^-1 from the numbers, what to do)
_READINGS = {
    "nm": ("wavelengths in nm", lambda v: 1e7 / v, "state that unit"),
    "angstrom": ("wavelengths in angstrom", lambda v: 1e8 / v, "divide by 10 and state nm"),
    "cm^-1": ("energies in cm^-1", lambda v: v, "state that unit"),
    "eV": ("energies in eV", lambda v: v * 1000 * MEV, "multiply by 1000 and state meV"),
    "meV": ("energies in meV", lambda v: v * MEV, "state that unit"),
    "THz": ("frequencies in THz", lambda v: v * unit_factor("THz", "cm^-1"), "state that unit"),
    "GHz": ("frequencies in GHz", lambda v: v * unit_factor("GHz", "cm^-1"), "state that unit"),
}


def _nm(s: OpticalSpectrum | Lines, hamiltonian, params, floor: float) -> str | None:
    """A question if an axis, or a list of lines, has no line of the free ion to expect in the unit
    declared, and has one with the numbers read in another. Not asked where the file states the
    unit, or of an axis of detunings."""
    ion = hamiltonian.ion
    listed = isinstance(s, Lines)
    unit = "cm^-1" if s.unit == "cm-1" else s.unit
    if getattr(s, "unit_stated", False) or (f"{s.name}.shift" in s.parameters):
        return None
    energies = s.y if listed else s.x                   # cm^-1
    low, high = float(energies.min()), float(energies.max())
    wavelengths = unit in ("nm", "nm_air")
    actinide = ion.name.startswith(_ACTINIDES)
    if low < (_INSIDE[5] if actinide else 0.0 if wavelengths else floor):
        return None                                     # lines inside one multiplet lie there
    levels = _multiplets(hamiltonian, params)
    window = (s.upper or s.initial) if listed else s.window
    if levels is None or window is not None and not isinstance(window, str):
        return None
    start = window if window is not None else min(levels)[1]
    origin = next((e for e, label in levels if label == start), None)
    if origin is None:
        return None
    sign = -1 if s.emission else 1
    ends = [(sign * (e - origin), label) for e, label in levels
            if label != start and sign * (e - origin) > 0]
    warm = [start] if window is not None or listed and s.T is None else [
        label for e, label in levels if e <= 3 * K_B * (s.T or 0) + _NEAR_MULTIPLET]
    all_ends = [sign * (e - first) for first, a in levels if a in warm
                for e, label in levels if label != a and sign * (e - first) > 0]

    # an assigned line may start from any level, so warm ones may count
    assigned = listed and np.any(s.assigned >= 0)
    warmth = _NM_WIDE if assigned else min(3 * K_B * (s.T or 0.0), _NM_WIDE)
    below, above = _NM_WIDE, _NM_SPREAD + warmth            # of a transition of the free ion
    if not s.emission:
        below, above = above, below
    if listed:  # lines within 1 cm^-1 of each other count as one
        shrink = _NM_PER_LINE * np.count_nonzero(np.diff(np.sort(energies)) > 1.0)
    else:
        shrink = high - low
    below, above = (max(r - shrink, _NM_SPREAD) for r in (below, above))

    def there(a, b):
        return [label for e, label in ends if a - above < e < b + below]

    if any(low - above < e < high + below for e in all_ends) or there(low, high):
        return None
    if unit in ("nm", "nm_air", "THz", "cm^-1"):
        numbers = from_wavenumber(energies, unit)
    else:
        numbers = energies * unit_factor("cm^-1", unit)
    found = []
    for name, (words, to_cm, what) in _READINGS.items():
        # numbers that may be lines inside one multiplet are only ever asked about as nm
        if name == unit or (name == "nm" and wavelengths) or (
                name != "nm" and low < _INSIDE[5 if actinide else 3]):
            continue
        read = to_cm(np.asarray(numbers, float))
        a, b = float(read.min()), float(read.max())
        if a >= floor and b <= _READ_MOST and (lines := there(a, b)):
            found.append((name, f"as {words} {'they' if listed else 'it'} would be {a:.0f} to "
                                f"{b:.0f} cm^-1, where {start} -> {lines[0]} lies", what))
    if not found:
        return None
    given = f"{float(np.min(numbers)):.6g} to {float(np.max(numbers)):.6g} {s.unit}"
    if unit != "cm^-1":
        given += f" ({low:.6g} to {high:.6g} cm^-1)"
    names = " or ".join(name for name, _, _ in found)
    if not listed and any(name == "nm" for name, _, _ in found):
        ask = f"Is the axis in {names}?"
    else:
        ask = f"Are the numbers in {names}?"
    then = found[0][2]
    if len(found) > 1:                              # each unit with what to do for it
        then = "; ".join(f"for {name} {what}" for name, _, what in found)
    other = ""
    if window is None:                              # the file does not say where they start
        other = (" Or do the lines start from an excited multiplet, or need two photons?"
                 if listed else
                 " Or does the spectrum start from an excited multiplet, or need two photons?")
    return (f"the {'lines' if listed else 'axis'} {'run' if listed else 'runs'} from {given}, "
            f"where {ion.name} has no line from {start} to another multiplet; "
            f"{'; '.join(text for _, text, _ in found)}. {ask} Then {then}.{other}")


def _window(s: OpticalSpectrum, hamiltonian, params) -> list[str]:
    """Does any transition of the free ion lie near the energies of the spectrum?"""
    if text := _nm(s, hamiltonian, params, _NM_FLOOR):
        return [text]
    ion = hamiltonian.ion
    low, high = float(s.x.min()), float(s.x.max())
    # lines inside one multiplet, or an axis of detunings: nothing can be said
    if (low < _INSIDE[5 if ion.name.startswith(_ACTINIDES) else 3]
            or f"{s.name}.shift" in s.parameters):
        return []
    levels = _multiplets(hamiltonian, params)
    if levels is None or s.window is not None and not isinstance(s.window, str):
        return []
    energies = np.array([e for e, _ in levels])
    if isinstance(s.window, str):
        near = [e for e, label in levels if label == s.window]
        if not near:
            return []
        ends = energies[energies != near[0]] - near[0]
        ends = -ends if s.emission else ends
    else:                               # from the ground multiplet and what is warm above it
        start = energies[energies <= 3 * K_B * s.T + _NEAR_MULTIPLET]
        ends = (energies[None, :] - start[:, None]).ravel()
    reach = _NEAR_MULTIPLET + abs(s._fixed.get("shift", 0.0))
    if np.any((ends > low - reach) & (ends < high + reach) & (ends > 0)):
        return []
    return [f"the spectrum runs from {low:.6g} to {high:.6g} cm^-1, but {ion.name} has no "
            "transition near these energies. Is the unit of the energies right, or do the lines "
            "come from something else?"]


def _unit_name(unit: str) -> str:
    return {"cm-1": "cm^-1", "K": "kelvin"}.get(unit, unit)


def _multiplet_means(s: Levels, hamiltonian, params, seen: list) -> list[str]:
    """Is the mean of the levels given for a multiplet where the free ion has it? If not, and
    another unit puts all multiplets right, ask about the unit, else about the label."""
    free = _multiplets(hamiltonian, params)
    if free is None or s.offset != "ground":
        return []
    free = {label: energy for energy, label in free}
    given = {m: np.array([v.energy for v in seen if v.multiplet == m])
             for m in dict.fromkeys(v.multiplet for v in seen) if m in free}
    name = hamiltonian.ion.name
    base, part = _MEAN_OFF[5 if name.startswith(_ACTINIDES) else 3]

    def off(change) -> list:
        return [m for m, v in given.items()
                if abs(float(np.mean(change(v))) - free[m]) > base + part * free[m]]

    wrong = off(lambda v: v)
    if not wrong:
        return []
    f = s.unit_factor                   # the numbers as given: energy / f
    read = {unit: lambda v, g=unit_factor(unit, "cm^-1"): v / f * g
            for unit in ("cm^-1", "meV", "K", "THz") if unit_factor(unit, "cm^-1") != f}
    read["nm"] = lambda v: np.divide(1e7 * f, v, out=np.zeros_like(v), where=v != 0)
    units = [_unit_name(unit) for unit, change in read.items() if not off(change)]
    what = [f"the levels of {m} average {float(np.mean(given[m])):.5g} cm^-1, but {name} has {m} "
            f"near {free[m]:.5g} cm^-1, further off than a crystal field can move them"
            for m in wrong]
    if units:
        return [f"{'; '.join(what)}. Are the numbers in {' or '.join(units)}, not "
                f"{_unit_name(s.unit)}?"]
    return [f"{text}. Is the label of the multiplet right?" for text in what]


def _levels(s: Levels, hamiltonian, params=None) -> list[str]:
    ion, out = hamiltonian.ion, []
    seen = [v for v in s.levels if v.energy is not None and np.isfinite(v.energy)]
    if not seen:
        return []
    energy = np.array([v.energy for v in seen])
    if energy.min() < 0 and s.offset == "ground":
        out.append(f"a level lies below the ground level ({energy.min():.6g} cm^-1). Are these "
                   "differences, or is one line assigned to the wrong level?")
    if len(energy) > 2 and np.ptp(energy) == 0 and ion.configuration.ground.L:
        out.append("all levels have one energy. Was the right column read?")
    if ion.l == 3 and s.offset != "common":
        most = _SPLIT[5 if ion.name.startswith(_ACTINIDES) else 3][1]
        for multiplet in {v.multiplet for v in seen}:
            part = [v.energy for v in seen if v.multiplet == multiplet]
            if multiplet is not None and np.ptp(part) > most:
                out.append(f"the levels of {multiplet} span {np.ptp(part):.4g} cm^-1, more than "
                           "a crystal field gives. Check the unit (cm^-1, meV, K) and the labels "
                           "of the multiplets.")
    values, count = np.unique(energy[energy != 0], return_counts=True)
    doubled = int(np.sum(count == 2))
    if ion.n % 2 and doubled >= 2 and 2 * doubled >= len(values) and not any(v.irrep
                                                                          for v in seen):
        out.append(f"the levels come in equal pairs. Every level of {ion.name} is a Kramers "
                   "doublet or more: give each doublet once.")
    return out + _multiplet_means(s, hamiltonian, params, seen)


# ------------------------------------------------------------------------------ all kinds

def _rows(s: DataSet) -> np.ndarray | None:
    """One row per datum of everything that describes it; None for level data."""
    columns = []
    for attribute in s._per_datum:
        value = getattr(s, attribute, None)
        if attribute in ("shape", "factor") or value is None:
            continue
        value = np.asarray(value)
        if len(value) != len(s):
            return None
        value = value.reshape(len(s), -1)
        if value.dtype.kind not in "biuf":
            value = np.unique(value.astype(str), return_inverse=True)[1].reshape(value.shape)
        columns.append(value.astype(float))
    return np.hstack(columns) if columns else None


def _sweeps(s: DataSet) -> bool:
    """One sweep up and one down (or the other way round): equal rows are then measurements."""
    if s.axis is None:
        return False
    step = np.sign(np.diff(s.axis))
    step = step[step != 0]
    return bool(min(np.sum(step > 0), np.sum(step < 0)) >= 3 and np.sum(np.diff(step) != 0) <= 2)


def _resolution(values: np.ndarray) -> float:
    """The last decimal that the values are written with; 0 for full precision."""
    for digits in range(-3, 9):
        scaled = values * 10.0**digits
        if np.all(np.abs(scaled - np.round(scaled)) < 1e-6):
            return 10.0**-digits
    return 0.0


def _flat_top(s: DataSet, y: np.ndarray) -> list[str]:
    """A signal that was cut off: several neighbours at the very top, and next to them a fall that
    the last digit of the values does not explain. A smooth top that was only rounded also shows
    equal neighbours, but it stays near that value over the same length again on each side."""
    for part in s.curves():
        values = y[part]
        top, step = float(values.max()), _resolution(values)
        if top <= 0 or len(np.unique(values)) < 10:
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, values == top, False].astype(int)))
        start, stop = max(edges.reshape(-1, 2).tolist(), key=lambda e: e[1] - e[0])
        length = stop - start
        if length < (_FLAT + 1 if isinstance(s, Magnetization) else _FLAT):
            continue

        def falls(distance):            # by how much the signal is lower that far on each side
            sides = ((start > 0, max(start - distance, 0)),
                     (stop < len(values), min(stop + distance - 1, len(values) - 1)))
            return np.array([top - values[i] for there, i in sides if there])

        near, half, far = falls(1), falls(max(length // 2, 1)), falls(length)
        jump = bool(near.size) and near.min() > 3 * step
        if isinstance(s, Magnetization):    # saturation arrives ever more slowly, a cut does not
            if not jump or start < 2 or np.ptp(np.abs(s.B[part][start:stop])) == 0:
                continue
            if not 0.05 * top < values[start - 1] - values[start - 2] < 0.5 * top:
                continue
        elif not (jump or (far.size and far.min() > _SMOOTH * step
                          and np.all(half > _KINK * far))):
            continue
        return [f"the largest value, {top:.6g}, stands {length} times in a row: a flat top. "
                "Was the signal cut off (saturated detector, a limit of the instrument)?"]
    return []


def _common(s: DataSet) -> list[str]:
    """What shows in the numbers alone."""
    if isinstance(s, (Levels, GValues)) or len(s) < 5:
        return []
    out, y = [], s.to_data(s.y)
    y = np.asarray(y, float)
    if np.all(y == y[0]):
        return [f"all {len(y)} values are {y[0]:.6g}. Check which column of the file was read, "
                "and the separator of the columns."]
    conditions = [np.asarray(getattr(s, a)) for a in ("B", "T") if getattr(s, a, None) is not None
                  and np.ndim(getattr(s, a))]
    if isinstance(s, (Magnetization, Susceptibility, HeatCapacity)) and conditions and all(
            np.ptp(c) == 0 for c in conditions):
        out.append(f"all {len(y)} points have the same temperature"
                   + (" and field" if len(conditions) > 1 else "")
                   + ". Check which columns of the file were read.")
    rows = _rows(s)
    if rows is not None and not _sweeps(s):
        rows = np.column_stack([rows, s.y])
        copies = len(rows) - len(np.unique(rows, axis=0))
        if 2 * copies >= len(rows):
            out.append(f"{copies} of {len(rows)} rows are exact copies of other rows. Copies "
                       "count as new measurements and make the error bars too small.")
    if s.known and np.median(s.shape / s.factor) > 3 * np.ptp(y):
        out.append(f"the errors given ({np.median(s.shape / s.factor):.3g}) are far larger than "
                   f"the whole variation of the data ({np.ptp(y):.3g}). Are they in percent, or "
                   "the wrong column?")
    if not isinstance(s, (Susceptibility, HeatCapacity)):
        out += _flat_top(s, y)
    return out


def _twice(data: list) -> list[str]:
    out = []
    for i, a in enumerate(data):
        for b in data[i + 1:]:
            if type(a) is not type(b) or len(a) != len(b) or len(a) < 2 or isinstance(a, Levels):
                continue
            ra, rb = _rows(a), _rows(b)
            if ra is None or rb is None or ra.shape != rb.shape or not (
                    np.array_equal(a.y, b.y) and np.array_equal(ra, rb)):
                continue
            if any(not np.array_equal(getattr(a, n, None), getattr(b, n, None))
                   for n in ("directions", "direction", "field", "T", "frequency", "emission",
                             "quantity", "window", "Ei")):
                continue
            out.append(f"'{a.name}' and '{b.name}' hold the same data. They count twice, and the "
                       "error bars are too small: leave one out.")
    return out


def _splitting(hamiltonian, params) -> list[str]:
    """Does the ground multiplet split as a crystal field can?"""
    ion, group = hamiltonian.ion, hamiltonian.group
    level = ion.levels[0] if ion.basis == "multiplet" else ion.ground
    scalars = {*ion.configuration.scalar_names, *hamiltonian._extra}
    field = {n: v for n, v in (params or {}).items() if n not in scalars and v}
    if (ion.l != 3 or not field or not float(level.L) or float(level.J) < 1
            or group is not None and group.name in ("Oh", "O", "Td", "Th", "T", "Ih", "I")):
        return []
    if ion.basis != "multiplet" and "zeta" not in params:
        return []                                   # said by the program in its own words
    ground = hamiltonian.solve(params).multiplets()[0]
    span = float(np.ptp(ground.energies))
    low, high = _SPLIT[5 if ion.name.startswith(_ACTINIDES) else 3]
    if low <= span <= high:
        return []
    return [f"the given crystal-field parameters split the ground multiplet of {ion.name} by "
            f"{span:.3g} cm^-1, " + ("far less" if span < low else "far more")
            + " than in real crystals. Are they Stevens parameters (say the convention) or in "
              "another unit? They are read as cm^-1 unless a unit is given."]


#: words of the questions that do not decide which set the trials of :func:`explain` take first
_ADDED_QUESTIONS = ("columns of M and B exchanged", "can have in fields this small",
                    "A crystal field that splits", "at its lowest fields the moment",
                    "the lines run from", "above 100 K the numbers given as",
                    "the entropy under C/T", "below zero by more than its errors",
                    "need g of", "running integral", "side of energy gain")


def advice(problem, data=None, params=None) -> list[str]:
    """Sentences about what looks wrong in data or in a problem, before a fit; [] if nothing does.

    problem : a :class:`~starkfield.io.Problem`, a :class:`~starkfield.hamiltonian.Hamiltonian`,
    or None (then only what shows in the numbers is looked at). data : data sets of
    :mod:`~starkfield.fit.datasets`; None: those of the problem. params : parameters in cm^-1, for
    the energies of the free ion and the splitting of given crystal-field values; default: those of
    the problem.

    These are suggestions: nothing is changed, and a wrong one does no harm.
    """
    hamiltonian = problem
    if problem is not None and hasattr(problem, "data_sets"):
        hamiltonian = problem.hamiltonian
        if params is None:
            params = problem._known()
        if data is None:
            data = problem.data_sets()
    data = [data] if isinstance(data, DataSet) else list(data or [])
    free = None if hamiltonian is None else _Free(hamiltonian)
    out, named = [], set()
    for s in data:
        said = _common(s) + _instrument(s)
        swapped = _exchanged_columns(s, free) if isinstance(s, Magnetization) else []
        said += swapped
        if free is not None:
            if isinstance(s, Magnetization):
                said += _moment(s, free) + ([] if swapped else _small_field(s, free))
            elif isinstance(s, Susceptibility):
                found = _curie(s, free) + (_quantity(s, free) or _declared(s, free))
                found += _chi_t_ion(s, free)
                said += found or _chi_t_falls(s, free)
            elif isinstance(s, GValues):
                said += _g(s, hamiltonian.ion)
            elif isinstance(s, Levels):
                said += _levels(s, hamiltonian, params)
            elif isinstance(s, OpticalSpectrum):
                said += _window(s, hamiltonian, params)
            elif isinstance(s, Lines) and (text := _nm(s, hamiltonian, params, _NM_FLOOR)):
                said.append(text)
            elif isinstance(s, (ResonanceFields, EPRSpectrum)):
                said += _field_unit(s, hamiltonian.ion)
            elif isinstance(s, HeatCapacity):
                said += _entropy(s, hamiltonian, params)
        if isinstance(s, EPRSpectrum):
            said += _phase(s)
        elif isinstance(s, NeutronSpectrum):
            said += _energy_gain(s)
        if isinstance(s, HeatCapacity):
            said += _capacity(s)
        out += [f"'{s.name}': {t}" for t in said]
        if said:
            named.add(s.name)
    out += _slopes(data, named, free) + _twice(data)
    if hamiltonian is not None and params:
        try:
            out += _splitting(hamiltonian, params)
        except ValueError as error:             # incomplete parameters: the fit will say it
            log.info("no check of the splitting: %s", error)
    return out


# ------------------------------------------------------------------------------ explain

#: parts of chi2: next to the elastic window a set is blamed on the line shape above this share
_WINDOW_SHARE = 0.5
_GONE = 0.5             # chi2 (or an estimated sigma, relative) that must be left at most
_NEAR = 0.03            # a fitted size this close to a known factor is called that factor
_SAME = 0.01            # sizes this close to 1: the data fit as they are
_LIMIT = 25.0           # chi2 between causes that the data do not decide
#: factors to both sides of a size found, to see how well it is fixed
_STEPS = (1.05, 1.15, 1.35, 2.0)
_WIDE = 1.04            # a range this wide is shown: the size is then known to worse than 5 %
_MOST = 0.9             # part of the misfit above the noise that a change must remove to be named
#                         as removing most of it
_WORSE = 1.1            # and by this factor no set may get worse with it (chi2 also by _LIMIT)
_BULK = (Magnetization, Susceptibility, HeatCapacity)
_RARE_EARTHS = ("Ce3+", "Pr3+", "Nd3+", "Pm3+", "Gd3+", "Tb3+", "Dy3+", "Ho3+", "Er3+", "Tm3+",
                "Yb3+")         # without Sm and Eu, whose chi T has no Curie value
_CAUSES = ("Possible causes, in this order: a wrong amount (mass, molar mass, ions per formula "
           "unit), another ion or an impurity, the unit, or exchange between the ions.")
_CANNOT = ("These trials cannot recognise a small impurity, exchange between the ions, two sites, "
           "an offset common to all energies, a wrong point group, axis or temperature, or a "
           "powder taken for a crystal. A wrong ion is looked for among rare-earth ions only, "
           "at most four and with susceptibility or magnetisation data; it and exchanged columns "
           "of M and B can be missed.")
_NONE = "No single mistake that was tried explains the misfit."
_UNFINISHED = ("The time limit ended the fit before it was finished, so no cause was looked "
               "for. Finish the fit first (give a larger max_seconds).")

#: {kind: (factor of the data, what gives it)}
_FACTORS = {
    Magnetization: (
        (_EMU_PER_MOL, "emu/mol given as mu_B per ion"),
        (1 / _EMU_PER_MOL, "mu_B per ion given as emu/mol"),
        (1e3, "a mass or molar mass that is 1000 times off (g for mg)"),
        (1e-3, "a mass or molar mass that is 1000 times off (g for mg)"),
        (2.0, "a formula unit with two magnetic ions, not divided by them"),
        (0.5, "a formula unit with two ions, divided by them once too often")),
    Susceptibility: (
        (4e-6 * np.pi, "m^3/mol (SI) given as emu/mol"),
        (1 / (4e-6 * np.pi), "emu/mol given as m^3/mol"),
        (4 * np.pi, "a factor 4 pi too many"),
        (1 / (4 * np.pi), "a missing factor 4 pi"),
        (1e3, "a mass or molar mass that is 1000 times off (g for mg)"),
        (1e-3, "a mass or molar mass that is 1000 times off (g for mg)"),
        (2.0, "a formula unit with two magnetic ions, not divided by them"),
        (0.5, "a formula unit with two ions, divided by them once too often")),
    HeatCapacity: (
        (1e3, "mJ/(mol K) given as J/(mol K)"),
        (1e-3, "J/(mol K) given as mJ/(mol K)")),
}


def _scaled(s: DataSet, y=1.0, B: float = 1.0, T: float = 0.0,
            quantity: str | None = None) -> DataSet:
    """A copy of a bulk or resonance set with data and errors times ``y`` (a number or one per
    point), fields times ``B`` and temperatures shifted by ``T``. quantity: what the numbers of a
    susceptibility then are. The numbers of the data stay as given (``to_data``)."""
    new = copy.copy(s)
    new.y, new.shape = s.y * y, s.shape * np.abs(y)
    new.factor = s.factor * np.abs(y)
    if quantity:
        new.quantity = quantity
    elif isinstance(s, Susceptibility):
        new.per = s.per * y                             # y is one number here: a size
    if B != 1:
        new.B = s.B * B
        new.axis = new.B
    if T:
        new.T = s.T + T
        if s.kind == "magnetization":
            new.series = np.unique(new.T, return_inverse=True)[1]
        else:
            new.axis = new.T
    if hasattr(new, "floor"):
        new._grid, new.floor, new.rough = None, (0, 0), False
    return new


def _exchanged(s: Magnetization) -> Magnetization:
    """A field sweep with the columns of M and B the other way round (B in tesla)."""
    per = s.to_data(np.ones_like(s.y))              # data units of one mu_B per ion
    moment = s.B / per
    new = _scaled(s)
    new.B, new.y = s.to_data(s.y), moment
    new.axis = new.B
    # the errors given belonged to the column that was read as the moment: estimated anew
    new.known, new.shape = False, s.factor.copy()
    return new


def _free_scale(s: DataSet) -> DataSet:
    """The set with its size left to the fit."""
    new = _scaled(s)
    new.scale = True
    return new


def _stretched(s, factor: float) -> DataSet:
    """A copy of a spectrum or a level set with all energies times ``factor``."""
    new = copy.copy(s)
    if isinstance(s, Levels):
        new.levels = [replace(v, energy=None if v.energy is None else v.energy * factor,
                              sigma=None if v.sigma is None else v.sigma * factor)
                      for v in s.levels]
        new.y = s.y * factor
        if s.known:
            new.sigma, new.shape = s.sigma * factor, s.shape * factor
        return new
    new.x = s.x * factor
    new.axis = new.x
    new._step, new._range = s._step * factor, s._range * factor
    # start and bounds of fitted widths were taken from the axis
    new.parameters = {k: tuple(v * factor for v in p) for k, p in s.parameters.items()}
    if isinstance(s, NeutronSpectrum):          # widths are given in the unit of the energies
        new._fixed = {k: v * factor for k, v in s._fixed.items()}
        new.Ei = None if s.Ei is None else s.Ei * factor
        new._cut = None if s._cut is None else (s._cut[0] * factor, s._cut[1] * factor,
                                                *s._cut[2:])
    return new


def _inverted(s: OpticalSpectrum) -> OpticalSpectrum:
    """The spectrum with numbers given as cm^-1 read as wavelengths in nm, and the other way
    round."""
    where = {"upper" if s.emission else "initial": s.window}
    given = {k: s._fixed[k] for k in ("fwhm",) if k in s._fixed}
    wavelengths = s.unit in ("nm", "nm_air")
    energy = from_wavenumber(s.x, s.unit) if wavelengths else 1e7 / s.x
    return OpticalSpectrum(energy, s.y, s.T, s.shape if s.known else None,
                           kind="emission" if s.emission else "absorption", A=s.A,
                           pol=s.geometry[0], k=s.geometry[1], n=s.n, local=s.local,
                           populated=s.populated, background=s._background, name=s.name,
                           **where, **given)


#: (unit, factor that puts the fields right)
_FIELD_UNITS = (("the field is in oersted or gauss, not tesla", 1e-4),
                ("the field is in mT, not tesla", 1e-3), ("the field is in kOe, not tesla", 0.1),
                ("the field is in tesla, not oersted or gauss", 1e4),
                ("the field is in tesla, not mT", 1e3))


def _energies(s, others=("cm^-1", "meV", "K")) -> list:
    """(what would have gone wrong, factor that puts the energies right): the numbers are in
    another unit of energy than the one that was declared."""
    return [(f"the energies are in {_unit_name(unit)}, not {_unit_name(s.unit)}",
             unit_factor(unit, s.unit)) for unit in others if unit_factor(unit, s.unit) != 1]


def _optical_units(s: OpticalSpectrum) -> list:
    """(what would have gone wrong, a function that gives the set put right) of an optical
    spectrum, by the unit that was declared for its axis."""
    def by(factor):
        return lambda: _stretched(s, factor)

    if s.unit in ("cm^-1", "cm-1"):
        return [("the energies were taken from wavelengths in air without the air correction",
                 by(1 / _AIR)),
                ("the energies were taken from vacuum wavelengths with an air correction",
                 by(_AIR)),
                ("the energies are in meV, not cm^-1", by(MEV)),
                ("the energies are wavelengths in nm, not cm^-1", lambda: _inverted(s)),
                (_ANGSTROM_AS_CM, lambda: _stretched(_inverted(s), 10.0))]
    if s.unit in ("nm", "nm_air"):
        air = (("the wavelengths are in air, not in vacuum (say the unit nm_air)", by(1 / _AIR))
               if s.unit == "nm" else
               ("the wavelengths are in vacuum, not in air (say the unit nm)", by(_AIR)))
        return [air, (f"the energies are in cm^-1, not {s.unit}", lambda: _inverted(s)),
                (f"the wavelengths are in angstrom, not {s.unit}", by(10.0))]
    return [(text, by(factor)) for text, factor in _energies(s, ("cm^-1", "meV"))]


def _units(s: DataSet) -> list:
    """(what would have gone wrong, a function that gives the set put right): mistakes of units
    and columns that a change of size does not imitate."""
    if isinstance(s, Magnetization):
        out = [(text, lambda f=f: _scaled(s, B=f)) for text, f in _FIELD_UNITS]
        if np.ptp(s.T) == 0:
            out.append(("the columns of M and B are exchanged", lambda: _exchanged(s)))
        return out
    if isinstance(s, Susceptibility):
        out = []

        def other(y, quantity):
            return lambda: _scaled(s, y=y, quantity=quantity)

        inverted = (s.per / s.y)**2                     # takes chi to 1/chi and back
        if s.quantity == "chi":
            out += [("the values given as chi are chi T", other(1 / s.T, "chiT")),
                    ("the values given as chi are 1/chi", other(inverted, "inverse"))]
        elif s.quantity == "chiT":
            out += [("the values given as chi T are chi", other(s.T, "chi"))]
        else:
            out += [("the values given as 1/chi are chi", other(inverted, "chi"))]
        if s.T.max() < 100:
            # chi T was divided by the temperature given to get chi: by the one in kelvin instead
            ratio = s.T / (s.T + 273.15) if s.quantity == "chiT" else 1.0
            out.append((_CELSIUS,
                        lambda: _scaled(s, y=ratio, T=273.15, quantity=s.quantity)))
        return out
    if isinstance(s, ResonanceFields):
        return [(f"the fields are in {unit}, not tesla", lambda f=f: _scaled(s, y=f))
                for unit, f in (("mT", 1e-3), ("gauss", 1e-4))]
    if isinstance(s, (NeutronSpectrum, Levels)):
        return [(text, lambda f=f: _stretched(s, f)) for text, f in _energies(s)]
    if isinstance(s, OpticalSpectrum):
        return _optical_units(s)
    return []


def _score(s: DataSet, free: _Free) -> float:
    """How far the size of a bulk set is from what the free ion does; 0 where a crystal field can
    bring it. In closed form, to try the likelier mistakes first."""
    if isinstance(s, Magnetization) and free.J and free.moment:
        used = (s.B != 0) & (s.T > 0)
        if not used.any():
            return 0.0
        J, moment = free.J, free.moment
        x = np.maximum(moment * MU_B * np.abs(s.B[used]) / (K_B * s.T[used]), 1e-3)
        a, b = (2 * J + 1) / (2 * J), 1 / (2 * J)
        ratio = float(np.median(np.abs(s.y[used]) / (moment * (a / np.tanh(a * x)
                                                               - b / np.tanh(b * x)))))
    elif isinstance(s, Susceptibility) and free.curie:
        hot = np.argsort(s.T)[-max(len(s) // 3, 3):]
        ratio = float(np.median((s.y * s.T)[hot])) / free.curie
    else:
        return 0.0
    if not ratio > 0:
        return 100.0
    if isinstance(s, Magnetization) and s.directions is not None:
        # a crystal along a hard axis can have any small moment, along an easy one up to this
        return 3 * max(np.log(ratio * (free.J + 1) / (3 * free.J)), 0.0)
    return 3 * max(np.log(ratio), 0.0) + max(-np.log(ratio) - np.log(5.0), 0.0)


def _plausible(new: DataSet, free: _Free, hamiltonian, params) -> bool:
    """Would the set as put right still be impossible for this ion?"""
    if (B := getattr(new, "B", None)) is not None and np.abs(B).max() > FIELD_USUAL:
        return False
    if isinstance(new, Magnetization):
        # only more moment than the ion has: a hard axis carries as little as it likes
        return not any("cannot exceed" in t for t in _moment(new, free))
    if isinstance(new, Susceptibility):
        return not _curie(new, free)
    if isinstance(new, Levels):
        return not _levels(new, hamiltonian, params)
    if isinstance(new, OpticalSpectrum):
        return not _window(new, hamiltonian, params)
    return True


def _left(s: DataSet, chi2: float, sigma: float) -> float:
    """How badly a set is missed: chi2 for a given sigma, else the estimated sigma as a part of
    the spread of the data."""
    return chi2 if s.known else sigma / (float(np.std(s.to_data(s.y))) or 1.0)


def _scatter(s: DataSet, chi2: float, sigma: float) -> float:
    """The rms of the residual of a set as a part of its largest value."""
    rms = float(np.sqrt(chi2 / len(s)) * sigma * np.median(s.shape))
    return rms / (float(np.abs(s.y).max()) or 1.0)


def _trial(result, sets: list, n_starts: int, starts: list = (), *, other: tuple = None,
           wide: bool = False, lost: set = frozenset(), physical=None):
    """The search of a fit with ``sets`` as the data, without errors and rivals:
    (no set is missed, {set: _left}, {set: fitted size}, cost, {set: (least, largest size)},
    {name: value}). cost: -2 ln of the likelihood up to a constant. The sizes range over the
    solutions that are within _LIMIT of the best. starts: {name: value} of other trials.
    other: (Hamiltonian, arguments of DataFit) of another ion. wide: a screen of its own, four
    times as wide, beside the solution of the result. lost: sets whose given errors the trial
    could not keep; their _left is :func:`_scatter`, and they count in the cost as fitted within
    their noise. physical: (values, names of those at a bound) -> bool; ValueError is raised if
    it does not hold for the best solution."""
    from .fit._core import _collect
    from .fit.data import DataFit, _on_all_points, _reduced_problem

    old = result.problem
    sets = [copy.copy(s) for s in sets]     # their powder grids settle anew: not the caller's
    hamiltonian, made = (old.hamiltonian, old.made) if other is None else other
    fit = DataFit(hamiltonian, sets, **made)
    for s in sets:
        if hasattr(s, "floor"):
            s._grid, s.floor, s.rough = None, (0, 0), False
    problem = fit.problem._copy()

    def point(on, values):
        return np.clip([values.get(n, (a + b) / 2) for n, a, b in zip(on.names, on.lo, on.hi)],
                       on.lo, on.hi)

    work = _reduced_problem(problem)
    x0 = (point(problem, result.values)[:len(work.names)]
          if work is problem else point(work, result.values))
    points = fit._starts(work, x0, 0, n_starts, 512 if wide else 128)
    if starts:
        points = np.vstack([*(point(work, v) for v in starts), points])
    found = fit._reweight(work, _collect(work, points, "multistart", None))
    if work is not problem:
        found = fit._reweight(problem, _on_all_points(problem, work, found))

    def sizes_at(x):
        out = {}
        for s in problem.data:
            if s.name not in problem.level_problems and s.scale:
                solved = problem.solved(x, s)
                out[s.name] = float(solved.coefficients[solved.curve.terms.index("scale")])
        return out

    x, match = found.best.x, found.best.match
    if physical is not None:
        stuck = [n for n, v, a, b in zip(problem.names, x, problem.lo, problem.hi)
                 if min(v - a, b - v) <= 1e-3 * (b - a)]
        if not physical(dict(zip(problem.names, x)), stuck):
            raise ValueError("fits only with a crystal field that no crystal has")
    good = not problem.misfit(x, match) and all(
        part >= 0.5 for part in problem.explained(x, match).values())
    residual, left, cost = problem.residual(x, match), {}, 0.0
    for s, part in zip(problem.data, problem.slices().values()):
        r = residual[part][:len(s)]
        chi2, scale = float(r @ r), float(problem.scales[s.name])
        if s.name in lost:
            left[s.name], cost = _scatter(s, chi2, scale), cost + len(s)
            continue
        left[s.name] = _left(s, chi2, scale)
        cost += chi2 if s.known else len(s) * float(np.log(max(scale**2 * chi2 / len(s), 1e-300)))
    sizes = sizes_at(x)
    near = [sizes_at(m.x) for m, _ in found.minima if m.chi2 <= found.best.chi2 + _LIMIT]
    spread = {n: (min(v[n] for v in [sizes, *near]), max(v[n] for v in [sizes, *near]))
              for n in sizes}
    return good, left, sizes, cost, spread, dict(zip(problem.names, x))


def _excess(s: DataSet, left: float) -> float:
    """The misfit of a set above its noise, from :func:`_left`: chi2 less the number of data for a
    given sigma; for an estimated one, whose noise is not known, all of the squared residual."""
    return max(left - len(s), 0.0) if s.known else left**2


@dataclass
class _Cause:
    """A trial that repairs the fit, or most of it (``most``)."""

    cost: float
    names: list                 # the sets that it changes
    unit: str | None            # what is wrong with a unit or column; None: the size of the sets
    sizes: dict = field(default_factory=dict)       # {set: size} of those that are off
    spread: dict = field(default_factory=dict)      # {set: (least, largest) size that fits}
    rough: bool = False         # the range of the sizes was not looked for
    most: list = field(default_factory=list)        # sets of which most of the misfit goes, not
    #                                                 all; empty: no set is missed with it
    ion: tuple | None = None                        # (the ion that fits, the one given)
    span: float = 0.0           # cm^-1: by which its crystal field splits the ground multiplet


def _ion_candidates(data: list, free: _Free) -> list[str]:
    """Up to _IONS_ASKED rare-earth ions that the sizes of the data allow, the likeliest first:
    by chi T of a powder at high temperature and by the largest moment, the neighbours of the
    given ion in the list among them."""
    listed = [n for n in _CHIT_LOW]                 # in the order of the periodic table
    chi = [s for s in data if isinstance(s, Susceptibility) and not (s.scale or s.chi0)]
    mags = [s for s in data if isinstance(s, Magnetization) and not (s.scale or s.chi0)]
    if not (chi or mags):
        return []
    largest = max((float(np.abs(s.y).max()) for s in mags), default=0.0)
    scores = {}
    for i, name in enumerate(listed):
        if name == free.name:
            continue
        ion = Ion(name, "multiplet")
        g, J = ion.lande_g(ion.levels[0]), float(ion.levels[0].J)
        moment, curie = g * J, _free_curie(name)
        if largest > (1 + _CHIT_MARGIN) * moment:
            continue
        misses, powder = [], False
        for s in chi:
            hot = np.flatnonzero((s.T >= _CHIT_T[0]) & (s.T <= _CHIT_HIGH))
            if not len(hot):
                continue
            hot = hot[np.argsort(s.T[hot])][-max(len(hot) // 3, 1):]
            value, T = float(np.median((s.y * s.T)[hot])), float(np.median(s.T[hot]))
            if s.directions is not None:
                if value > (1 + _CHIT_MARGIN) * max(_EASY * (g * J) ** 2, curie):
                    misses.append(np.inf)
                continue
            least = float(np.interp(T, _CHIT_T, _CHIT_LOW[name]))
            powder = True
            misses.append(abs(np.log(value / curie)) if value > 0 and (
                (1 - _CHIT_MARGIN) * least * curie <= value <= (1 + _CHIT_MARGIN) * curie)
                else np.inf)
        if np.inf in misses:
            continue
        if not powder:                              # the saturation alone
            misses = [abs(np.log(moment / largest)) if largest > 0 else 0.0]
        scores[name] = (max(misses), i)
    near = [name for name in scores if free.name in listed
            and abs(listed.index(name) - listed.index(free.name)) == 1]
    chosen = near + [n for n in sorted(scores, key=scores.get) if n not in near]
    return sorted(chosen[:_IONS_ASKED], key=scores.get)


def _other_hamiltonian(old, name: str) -> tuple:
    """(Hamiltonian, arguments of DataFit) with another ion on the same site: its crystal field
    wholly free, its free ion from the tables where the basis needs one."""
    h = old.hamiltonian
    ion = Ion(name, h.ion.basis)
    group = h.group or PointGroup("C1")
    J = float(ion.levels[0].J) if ion.basis == "multiplet" else float(2 * ion.l)
    other = [n for n in old.made["free"] if not n.startswith("B")]
    made = {"params": {} if ion.basis == "multiplet" else free_ion(name),
            "free": [*group.free_parameters(min(2 * ion.l, int(2 * J))), *other],
            "bounds": {n: v for n, v in old.made["bounds"].items() if "." in n},
            "k": old.made["k"]}
    return Hamiltonian(ion, h.group, truncate=h.truncate), made


def _crystal_span(hamiltonian, made: dict, values: dict) -> float:
    """cm^-1 by which the fitted crystal field of a trial splits the ground multiplet."""
    params = {**made["params"],
              **{n: v for n, v in values.items() if n in made["free"] and "." not in n}}
    return float(np.ptp(hamiltonian.solve(params).multiplets()[0].energies))


def _crystal_ok(hamiltonian, made: dict, values: dict, stuck: list) -> bool:
    """A crystal field that a crystal can have: it splits the ground multiplet by at most
    _CF_SPAN, and none of its parameters ended at a bound (stuck: the names of those that did)."""
    span = _crystal_span(hamiltonian, made, values)
    return span <= _CF_SPAN and (span < 1 or not any(
        n.startswith("B") and "." not in n for n in stuck))


class _Search:
    """The trials of :func:`explain` on one result."""

    def __init__(self, result, missed: list, n_starts: int):
        problem = result.problem
        self.result, self.missed, self.n_starts = result, missed, n_starts
        self.data = list(problem.data)
        self.free = _Free(problem.hamiltonian)
        self.params = problem.all_params(result.x)
        self.old = {s.name: _left(s, result.sets[s.name][0], result.sigmas[s.name][0])
                    for s in self.data}
        self.starts = []                        # solutions of the trials that repaired
        self.untried = None                     # trials that the time limit left
        self.withheld = False                   # a unit of the field repairs, but is not named
        # sets whose columns advice asked about: the exchange is tried first, else after the sizes
        self.swapped = {t.split("'")[1] for t in problem.checked
                        if t.startswith("'") and "columns of M and B exchanged" in t}

    def removes_most(self, must: list, left: dict) -> bool:
        """Whether most of the misfit of each set of ``must`` is gone and no set is worse."""
        for s in self.data:
            old, new = self.old[s.name], left[s.name]
            if s.name in must:
                before = _excess(s, old)
                if not (before > 0 and _excess(s, new) <= (1 - _MOST) * before):
                    return False
            elif new > _WORSE * old + (_LIMIT if s.known else 0.0):
                return False
        return True

    def repairs(self, new: dict, unit: str | None, n_starts: int = 0) -> _Cause | None:
        """The cause, if no set is missed with the sets of ``new`` = {name: set} and those that
        were missed come at least twice as close; also, marked by ``most``, if a set is still
        missed but most of the misfit of those is gone and no set is worse; else None."""
        sets = [new.get(s.name, s) for s in self.data]
        exchange = bool(unit) and "columns of M and B" in unit
        lost = {s.name for s in self.data if s.known and not new.get(s.name, s).known}
        try:
            good, left, sizes, cost, spread, values = _trial(
                self.result, sets, n_starts or (2 if exchange else 1) * self.n_starts,
                self.starts, **({"wide": True} if exchange else {}),
                **({"lost": lost} if lost else {}))
        except (ValueError, KeyError, ZeroDivisionError, np.linalg.LinAlgError) as error:
            log.info("trial on %s: %s", ", ".join(new), error)
            return None
        # a change of a set that is not missed must still bring the missed ones closer
        must = [n for n in new if n in self.missed] or self.missed

        def closer(name):
            if name not in lost:
                return left[name] <= _GONE * self.old[name]
            s = next(s for s in self.data if s.name == name)
            before = _scatter(s, self.result.sets[name][0], self.result.sigmas[name][0])
            return left[name] <= min(_GONE * before, _SCATTER)

        full = good and all(closer(n) for n in must)
        # where the errors had to be estimated, how much of the misfit goes cannot be told
        if not full and (good or lost or not self.removes_most(must, left)):
            return None
        if lost:
            unit += ", with the errors of that set estimated anew"
        if full:
            self.starts.append(values)
        # an estimated sigma counts in the units of the numbers given. Where the errors were
        # multiplied with the values (quantity, size) it already does; levels in another unit and
        # exchanged columns still need the factor of their density
        for s in self.data:
            if s.name in new and not s.known:
                ratio = np.abs(new[s.name].y / s.y * (s.shape / new[s.name].shape))
                ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
                cost -= 2 * float(np.sum(np.log(ratio)))
        # only the sizes that this trial has freed: a set that was fitted as a scale from the
        # start (counts of a neutron cut) has whatever size it has
        freed = {s.name for s in self.data
                 if s.name in new and new[s.name].scale and not s.scale}
        off = {n: v for n, v in sizes.items()
               if n in freed and abs(v - 1) > (_NEAR if unit else _SAME)}
        if not (full or unit or off):       # nothing was changed: only a better search
            return None
        return _Cause(cost, list(new), unit, off, {n: spread[n] for n in off},
                      most=[] if full else must)

    def ion_repairs(self, name: str) -> _Cause | None:
        """:meth:`repairs` for another ion with all the data as they are. Only with a crystal field
        that a crystal can have: a free one can bend another ion to the data."""
        old = self.result.problem
        try:
            hamiltonian, made = _other_hamiltonian(old, name)
            good, left, _, cost, _, values = _trial(
                self.result, self.data, self.n_starts, self.starts, other=(hamiltonian, made),
                physical=lambda values, stuck: _crystal_ok(hamiltonian, made, values, stuck))
            span = _crystal_span(hamiltonian, made, values)
        except (ValueError, KeyError, ZeroDivisionError, np.linalg.LinAlgError) as error:
            log.info("trial of %s: %s", name, error)
            return None
        full = good and all(left[n] <= _GONE * self.old[n] for n in self.missed)
        if not full and (good or not self.removes_most(self.missed, left)):
            return None
        if full:
            self.starts.append(values)
        return _Cause(cost, list(self.missed), None, most=[] if full else list(self.missed),
                      ion=(name, old.hamiltonian.ion.name), span=span)

    def candidates(self, sets: list) -> list:
        """(text, {name: set}) of the mistakes of units that all of ``sets`` can share, the
        likeliest first; those that make their sizes less likely are left out."""
        before = sum(_score(s, self.free) for s in sets)
        out = []
        for trials in zip(*(_units(s) for s in sets)):
            new = {s.name: make() for s, (_, make) in zip(sets, trials)}
            if not all(_plausible(n, self.free, self.result.problem.hamiltonian, self.params)
                       for n in new.values()):
                continue
            after = sum(_score(n, self.free) for n in new.values())
            asked = "columns of M and B" in trials[0][0] and set(new) <= self.swapped
            if after <= before + 0.1 or asked:
                out.append((not asked, after, len(out), trials[0][0], new))
        return [(text, new) for *_, text, new in sorted(out, key=lambda c: c[:3])]

    def trials(self, first: list) -> list:
        """(what would be wrong with a unit or None for a size, {name: set}), in the order in
        which they are tried. first: names of the sets that ``advice`` spoke of."""
        missed = sorted((s for s in self.data if s.name in self.missed), key=lambda s: (
            s.name not in first, -self.result.misfit.get(s.name, 0.0)))
        out = []
        for kind in (Magnetization, NeutronSpectrum):       # one mistake in all of them
            sets = [s for s in self.data if isinstance(s, kind)]
            if len(sets) > 1 and any(s.name in self.missed for s in sets):
                out += self.candidates(sets)
        for s in missed:
            out += self.candidates([s])
        # a wrong unit of a field can be taken up by the parameters and show in another set
        for s in self.data:
            if isinstance(s, Magnetization) and s.name not in self.missed:
                out += [c for c in self.candidates([s]) if c[0].startswith("the field is")]
        sizes = []
        bulk = [s for s in self.data if isinstance(s, _BULK) and not s.scale]
        if len(bulk) > 1 and any(s.name in self.missed for s in bulk):
            sizes.append({s.name: _free_scale(s) for s in bulk})
        sizes += [{s.name: _free_scale(s)} for s in missed
                  if isinstance(s, (*_BULK, NeutronSpectrum)) and not s.scale]
        # another ion, after the sizes: none is named where a size was not tried
        ions = []
        if any(isinstance(s, (Magnetization, Susceptibility)) for s in missed):
            ions = [(f"ion:{name}", {s.name: s for s in missed})
                    for name in _ion_candidates(self.data, self.free)]

        def place(trial):
            """0: exchanged columns that advice asked about, before all; 1: a unit; 3: angstrom
            typed as cm^-1, and 4: exchanged columns not asked about, both after the sizes (2),
            since they are slow or rarely the cause."""
            text, new = trial
            if "columns of M and B" in text:
                return 0 if set(new) <= self.swapped else 4
            return 3 if text == _ANGSTROM_AS_CM else 1

        trials = out + [(None, new) for new in sizes]
        return sorted(trials, key=lambda t: 2 if t[0] is None else place(t)) + ions

    def held(self, name: str, factor: float, free: list) -> _Cause | None:
        """The cause, if the fit is repaired with the values of ``name`` taken as ``factor`` times
        what the model gives, and the sizes of the sets of ``free`` left to the fit."""
        by_name = {s.name: s for s in self.data}
        new = {name: _scaled(by_name[name], y=1 / factor)}
        found = self.repairs(new | {n: _free_scale(by_name[n]) for n in free}, "size")
        return None if found is not None and found.most else found

    def probe(self, cause: _Cause, name: str, factor: float) -> bool:
        """Whether the data fit as well with the size of ``name`` held at ``factor``. Then the
        factor belongs to the range of the cause, and replaces its size if it fits better."""
        found = self.held(name, factor, [n for n in cause.sizes if n != name])
        if found is None or found.cost > cause.cost + _LIMIT:
            return False
        ranges = dict(found.spread) | {name: (factor, factor)}
        if found.cost < cause.cost:         # better than what the first search found
            cause.cost, cause.sizes = found.cost, {name: factor} | found.sizes
        for n, (low, high) in ranges.items():
            a, b = cause.spread.get(n, (low, high))
            cause.spread[n] = (min(a, low), max(b, high))
        return True

    def measure(self, cause: _Cause, found: list) -> None:
        """How well the data fix the sizes of ``cause``: known factors near a size, and factors to
        both sides of it, are tried."""
        by_name = {s.name: s for s in self.data}
        for name in list(cause.sizes):
            size = cause.sizes[name]
            table = next((t for kind, t in _FACTORS.items() if isinstance(by_name[name], kind)), ())
            for factor in dict.fromkeys(f for f, _ in table):
                if not (0.5 <= size / factor <= 2 and abs(size / factor - 1) > _SAME):
                    continue
                if len(cause.sizes) == 1:
                    self.probe(cause, name, factor)
                # of several sizes, this one with its known factor may be all that is wrong
                elif ((one := self.held(name, factor, [])) is not None
                        and one.cost <= cause.cost + _LIMIT):
                    found.append(_Cause(one.cost, [name], None, {name: factor},
                                        {name: (factor, factor)}))
            for side in (1, -1):
                for step in _STEPS:
                    if name not in cause.sizes or not self.probe(cause, name, size * step**side):
                        break

    def causes(self, first: list, out: list) -> None:
        """Try all, and append to ``out`` what repairs the fit; also when the time ends."""
        trials, found, tried = self.trials(first), [], 0
        self.untried = trials
        try:
            for unit, new in trials:
                cause = (self.ion_repairs(unit[4:]) if unit and unit.startswith("ion:")
                         else self.repairs(new, unit))
                if cause is not None:
                    cause.rough = unit is None and not cause.ion
                    found.append(cause)
                tried += 1
                self.untried = trials[tried:]
            # where one unit of the field repairs the fit, the others get a wider search
            units = {c.unit for c in found
                     if not c.most and c.unit and c.unit.startswith("the field is")}
            for unit, new in trials if units else ():
                if unit and unit.startswith("the field is") and unit not in units:
                    if (cause := self.repairs(new, unit, 6 * self.n_starts)) is not None:
                        found.append(cause)
            for cause in _undecided([c for c in found if not c.most]):
                if cause.unit is None and not cause.ion:
                    self.measure(cause, found)
                    cause.rough = False
        finally:
            # causes of most of the misfit count only if none repairs the fit
            chosen = [c for c in found if not c.most] or _one_change(
                [c for c in found if not _absurd(c, self.data)])
            # a unit of the field is named only when every other one has been tried
            if any(u and u.startswith("the field is") for u, _ in trials[tried:]):
                kept = [c for c in chosen
                        if not (c.unit and c.unit.startswith("the field is"))]
                self.withheld = any(not c.most for c in chosen if c not in kept)
                chosen = kept
            out += _cause_texts(_undecided(_shifted(chosen, self.data)), self.data,
                                tried < len(trials))

    def time_up(self, seconds: float) -> list[str]:
        """What to say if the time limit ended the trials."""
        if self.untried is None or self.untried:
            out = [f"Not every known mistake was tried within {seconds:g} s."]
            left = {}
            for unit, new in self.untried or ():
                what = (f"the ion is {unit[4:]}" if unit and unit.startswith("ion:")
                        else unit or "the size of the values")
                left.setdefault(_named(new), []).append(what)
            out += [f"Left untried for {names}: {'; '.join(what)}." for names, what in left.items()]
        else:
            out = [f"Every known mistake was tried, but the {seconds:g} s ran out before the "
                   "search was finished: the ranges of the sizes, or a wider search for other "
                   "units of the field, are missing."]
        if self.withheld:
            out.append("A unit of the field that was tried removes the misfit, but it is not "
                       "named before every other one has been tried: allow more time.")
        return out


def _known(size: float, s: DataSet) -> bool:
    """Is it a factor that a wrong unit or amount gives, for a set of this kind?"""
    table = next((t for kind, t in _FACTORS.items() if isinstance(s, kind)), ())
    return any(abs(abs(size) / factor - 1) <= _KNOWN for factor, _ in table)


def _shifted(causes: list, data: list) -> list:
    """Without the sizes that no unit or amount gives where temperatures in degrees Celsius, a
    change without any free number, repair the same sets and fit at least as well."""
    by_name = {s.name: s for s in data}
    shifts = [c for c in causes if c.unit == _CELSIUS and not c.most]

    def spare(c) -> bool:
        return (c.unit is None and bool(c.sizes) and not c.ion
                and not any(_known(v, by_name[n]) for n, v in c.sizes.items())
                and any(set(c.sizes) <= set(t.names) and t.cost <= c.cost for t in shifts))

    return [c for c in causes if not spare(c)]


def _absurd(cause: _Cause, data: list) -> bool:
    """A size of more than _ABSURD times, or below its inverse, that takes away only most of a
    misfit and is none that a wrong unit or amount gives: no hint that anyone can use."""
    if not cause.most or cause.unit or cause.ion:
        return False
    by_name = {s.name: s for s in data}
    return any(not (1 / _ABSURD <= abs(size) <= _ABSURD or _known(size, by_name[name]))
               for name, size in cause.sizes.items())


def _one_change(causes: list) -> list:
    """Of the causes of most of the misfit: those that are one change (the sizes of several sets
    only if one factor fits them; free sizes of their own also take up errors of the model), and
    of these the ones that no other covers more sets than."""
    single = [c for c in causes if len(c.sizes) < 2 or _alike(c) is not None]
    return [c for c in single if not any(set(o.most) > set(c.most) for o in single)]


def _undecided(found: list) -> list:
    """The causes between which the data do not decide, the best first."""
    if not found:
        return []
    found = sorted(found, key=lambda c: c.cost)
    out = []
    for c in (c for c in found if c.cost <= found[0].cost + _LIMIT):
        if c.unit is None and not c.ion:
            # one more set left free must improve chi2 by more than noise does
            if any(o.unit is None and not o.ion and set(o.sizes) < set(c.sizes)
                   and o.cost <= c.cost + 9 for o in found):
                continue
            # the same sets with ranges that meet are one cause
            if same := next((o for o in out if o.unit is None and not o.ion
                             and set(o.sizes) == set(c.sizes)
                             and all(_meet(o, c, n) for n in o.sizes)), None):
                for n in same.sizes:
                    (a, b), (low, high) = _range(same, n), _range(c, n)
                    same.spread[n] = (min(a, low), max(b, high))
                continue
        out.append(c)
    return out


def _range(cause: _Cause, name: str) -> tuple:
    return cause.spread.get(name, (cause.sizes[name],) * 2)


def _meet(one: _Cause, other: _Cause, name: str) -> bool:
    (a, b), (c, d) = _range(one, name), _range(other, name)
    return a <= d * (1 + _NEAR) and c <= b * (1 + _NEAR)


def _wide(cause: _Cause, name: str) -> bool:
    """Is the size of ``name`` known to worse than 5 %?"""
    (low, high), size = _range(cause, name), cause.sizes[name]
    return high > _WIDE * size or low < size / _WIDE


def _ranged(size: float, low: float, high: float) -> str:
    digits = 3 if high < 1.25 * low else 2
    return f"about {size:.{digits}g} times (between {low:.{digits}g} and {high:.{digits}g})"


def _times(name: str, cause: _Cause) -> str:
    if _wide(cause, name):
        return _ranged(cause.sizes[name], *_range(cause, name))
    return f"{'about ' if cause.rough else ''}{cause.sizes[name]:.3g} times"


def _all_times(cause: _Cause, factor: float) -> str:
    """:func:`_times` for several sets with one factor."""
    low = min(_range(cause, n)[0] for n in cause.sizes)
    high = max(_range(cause, n)[1] for n in cause.sizes)
    if high > 1.15 * low or any(_wide(cause, n) for n in cause.sizes):
        return _ranged(factor, low, high)
    return f"{'about ' if cause.rough else ''}{factor:.3g} times"


def _alike(cause: _Cause) -> float | None:
    """The one factor of several sets, if their sizes agree."""
    values = list(cause.sizes.values())
    if len(values) > 1 and max(values) <= 1.1 * min(values):
        return float(np.exp(np.mean(np.log(values))))
    return None


def _phrase(cause: _Cause) -> str:
    """One cause, as part of a sentence with several."""
    if cause.ion:
        split = (f" (the ground multiplet split by {cause.span:.0f} cm^-1)" if cause.span >= 1
                 else "")
        return (f"the ion is {cause.ion[0]}, not {cause.ion[1]}, with its crystal field fitted "
                f"freely{split}")
    if cause.unit:
        return f"{cause.unit} (in {_named(cause.names)})"
    if not cause.sizes:
        return "the data are right as they are and the first search missed the solution"
    if (factor := _alike(cause)) is not None:
        return (f"the values of {_named(cause.sizes)} are all {_all_times(cause, factor)} what "
                "the model gives")
    return " and ".join(f"the values of '{n}' are {_times(n, cause)} what the model gives"
                        for n in cause.sizes)


def _cause_texts(causes: list, data: list, stopped: bool) -> list[str]:
    """The sentences on the causes."""
    if not causes:
        return []
    by_name = {s.name: s for s in data}
    so_far = "Of the mistakes tried in the time, " if stopped else ""
    sized = [c for c in causes if c.unit is None and c.sizes]
    factors = ""
    if sized and (value := _alike(sized[0]) or (next(iter(sized[0].sizes.values()))
                                                if len(sized[0].sizes) == 1 else None)):
        factors = _factor_text([by_name[n] for n in sized[0].sizes], value)
    if causes[0].most:
        return [_NONE, _most_text(causes, stopped) + (f" {_CAUSES}" if sized else "") + factors]
    if len(causes) > 1:
        many = " or ".join(f"({i}) {_phrase(c)}" for i, c in enumerate(causes, 1))
        return [f"{so_far}{'t' if so_far else 'T'}he misfit goes away in {len(causes)} ways and "
                f"the data do not decide between them (chi2 within {_LIMIT:g}), the best first: "
                f"either {many}. The data were not changed."
                + (f" {_CAUSES}" if sized else "") + factors]
    cause = causes[0]
    head = f"{so_far}{'t' if so_far else 'T'}he misfit"
    if cause.ion:
        return [f"{head} goes away if {_phrase(cause)}. Check this; the data were not changed."]
    if cause.unit:
        where = (f" goes away if, in {_named(cause.names)}, {cause.unit}" if len(cause.names) > 1
                 else f" of {_named(cause.names)} goes away if {cause.unit}")
        return [f"{head}{where}. Check this; the data were not changed."]
    if not cause.sizes:
        return [f"{so_far}{'a' if so_far else 'A'} wider search fits the data as they are: fit "
                "again with more starts."]
    if len(cause.sizes) == 1:
        (name, _), = cause.sizes.items()
        return [f"{head} of '{name}' goes away if its values are {_times(name, cause)} what the "
                f"model gives. {_CAUSES}{factors}"]
    if (value := _alike(cause)) is not None:
        return [f"{head} goes away if the values of {_named(cause.sizes)} are all "
                f"{_all_times(cause, value)} what the model gives. {_CAUSES}{factors}"]
    each = " and ".join(f"{_times(n, cause)} ('{n}')" for n in cause.sizes)
    return [f"{head} goes away if the size of each set is left free: the values then come out as "
            f"{each} what the model gives. {_CAUSES}"]


def _most_text(causes: list, stopped: bool) -> str:
    """The changes that leave a set missed but take most of the misfit of theirs away."""
    head = "Of the mistakes tried in the time, " if stopped else ""
    share = f"{_MOST:.0%} of it or more above the noise"
    if len(causes) == 1:
        text = (f"{head}{'o' if head else 'O'}ne change removes most of the misfit of "
                f"{_named(causes[0].most)}, not all ({share}): {_phrase(causes[0])}.")
    else:
        many = " or ".join(f"({i}) {_phrase(c)}, for the misfit of {_named(c.most)}"
                           for i, c in enumerate(causes, 1))
        text = (f"{head}{len(causes)} changes each remove most of the misfit, not all ({share}), "
                f"and the data do not decide between them: either {many}.")
    return (f"{text} A set is still missed with it: something else may be wrong as well, the "
            "model may not be complete, or the search with this change may not have found the "
            "best values. Check this; the data were not changed.")


def _named(names) -> str:
    quoted = [f"'{n}'" for n in names]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " and " + quoted[-1]


def _factor_text(sets: list, factor: float) -> str:
    """What has the factor, if all sets know it."""
    texts = []
    for s in sets:
        table = next((t for kind, t in _FACTORS.items() if isinstance(s, kind)), ())
        texts.append(next((text for f, text in table if abs(factor / f - 1) <= _NEAR), None))
    if not texts or None in texts or len(set(texts)) > 1:
        return ""
    return f" The factor would fit {texts[0]}."


def _other_ion(s: Susceptibility, free: _Free) -> str | None:
    """A question if chi T of a powder at high temperature is that of another free ion."""
    hot = s.T >= 150
    if s.directions is not None or s.scale or s.chi0 or not free.four_f or hot.sum() < 3:
        return None
    value, T = float(np.median((s.y * s.T)[hot])), float(np.median(s.T[hot]))
    if abs(value / free.curie - 1) <= 0.05:
        return None
    others = []
    for name in _RARE_EARTHS:
        ion = Ion(name, "multiplet")
        g, J = ion.lande_g(ion.levels[0]), float(ion.levels[0].J)
        curie = _CURIE * g * g * J * (J + 1)
        # chi T cannot tell two ions apart whose free values are close (Pr and Nd)
        if abs(curie / free.curie - 1) > 0.1 and abs(value / curie - 1) <= 0.05:
            others.append(f"{name} ({curie:.3g})")
    if not others:
        return None
    return (f"At {T:.3g} K, chi T of '{s.name}' is {value:.3g} emu K/mol: close to that of a free "
            f"ion of {' or '.join(others)}, not to that of {free.name} ({free.curie:.3g}). Is the "
            "ion right, or is there another magnetic ion or an impurity? A wrong amount or unit "
            "could do the same.")


def _window_text(result, s: NeutronSpectrum) -> str | None:
    """A sentence if the misfit of a neutron cut stands next to its elastic window."""
    if (s.elastic != "exclude" or s._cut is None or s.name not in result.misfit
            or result.state == "failed"):
        return None
    centre, window = s._cut[:2]
    r = result.problem.residual(result.x)[result.problem.slices()[s.name]][:len(s)]
    near = np.abs(s.x - centre) < 2 * window
    share = float(r[near] @ r[near]) / max(float(r @ r), 1e-300)
    if not near.any() or share < max(_WINDOW_SHARE, 3 * near.mean()):
        return None
    sides = [float(np.sum(r[near & side] ** 2)) for side in (s.x < centre, s.x > centre)]
    lopsided = ("" if min(sides) * 4 > max(sides) else
                " The misfit is mostly on one side: the elastic peak may stand off zero energy, "
                "so give its position or let it be fitted.")
    return (f"Most of the misfit of '{s.name}' stands right next to the window around the elastic "
            "line: the shape of that line (asymmetric, Lorentzian wings, quasi-elastic "
            "scattering) is the likely cause. Let the elastic line be fitted, widen the window "
            "around it, or let a Lorentzian width be fitted." + lopsided)


def _scatter_text(result) -> list[str]:
    """Sets whose given errors are far larger than what the fit leaves."""
    out = []
    for s in result.problem.data:
        chi2, count = result.sets[s.name]
        if s.known and count >= 20 and chi2 < 0.1 * count and not isinstance(s, Levels):
            out.append(f"'{s.name}': the fit comes {np.sqrt(count / max(chi2, 1e-300)):.0f} times "
                       "closer to the data than their given errors allow. Are these errors in "
                       "percent, variances, or of another column? The error bars of the "
                       "parameters follow them.")
    return out


def explain(result, *, max_seconds: float = 120.0, n_starts: int = 4) -> list[str]:
    """Known mistakes that would remove the misfit of a fit, as sentences.

    result : of :meth:`~starkfield.fit.data.DataFit.fit`. Each mistake is put right in the data and
    all data are searched again (``n_starts`` starts); the misfit goes away with it only if no set
    is missed then and the missed sets come at least twice as close. If none does that, one is
    named as removing most of the misfit if, for each set that it changes and that was missed, it
    takes away 90 % of chi2 above the number of data (for an estimated sigma: of the squared
    residual) and no other set gets worse by more than 10 %. All are tried before any is named,
    and those whose chi2 lie within 25 of the best are named together: the data do not decide
    between them. After ``max_seconds`` the trials end, and those left are listed. Without a
    misfit no search is made, nor for a fit that the time limit stopped. Nothing is changed: the
    sentences say what to check.

    With a misfit of a susceptibility or a magnetisation, other rare-earth ions are tried too: at
    most four, chosen by chi T at high temperature and the largest moment, the neighbours in the
    list first, each with the same point group and a crystal field fitted freely. Exchanged columns
    of M and B are searched from more starts, with the errors of that set estimated anew (the
    given ones belong to the other column): first of all where `advice` asked about the columns, and
    else after the sizes, in what time is left. A size of more than 10 times (or below a tenth) that
    would take away only most of a misfit, and is no factor of a unit or an amount, is not named.
    Nor is such a size where temperatures in degrees Celsius repair the same sets and fit at least
    as well: that change needs no free number.
    """
    from .fit._core import OutOfTime, time_limit
    from .fit.data import DataResult
    if not isinstance(result, DataResult):
        return []
    if not max_seconds > 0:
        raise ValueError("max_seconds must be positive")
    if result.stopped or result.state == "unfinished":
        return [_UNFINISHED]
    problem = result.problem
    out = _scatter_text(result)
    missed = [*result.misfit, *(n for n, part in result.explained.items() if part < 0.5)]
    params = problem.all_params(result.x)
    nm = [f"'{s.name}': {text}" for s in problem.data if isinstance(s, OpticalSpectrum)
          and (text := _nm(s, problem.hamiltonian, params, _NM_ASKED))]
    if not (missed or result.state == "failed"):
        return [*out, *nm, "No set is missed, so no wrong unit, amount or ion was looked for; a "
                           "fit without a misfit can still rest on one."]
    missed = missed or [s.name for s in problem.data]
    free = _Free(problem.hamiltonian)
    ions = []
    for s in problem.data:
        if s.name not in missed:
            continue
        if isinstance(s, NeutronSpectrum) and (text := _window_text(result, s)):
            out.append(text)
        if isinstance(s, Susceptibility) and (text := _other_ion(s, free)):
            ions.append(text)
    causes, search = [], None
    if getattr(problem, "made", None) is not None:
        try:
            with time_limit(max_seconds):
                # these questions say little about the cause of a misfit: they move no set forward
                named = [t.split("'")[1] for t in problem.checked
                         if t.startswith("'") and not any(q in t for q in _ADDED_QUESTIONS)]
                search = _Search(result, missed, n_starts)
                search.causes(named, causes)
        except OutOfTime:
            causes += (search.time_up(max_seconds) if search else
                       [f"Not every known mistake was tried within {max_seconds:g} s."])
    said = (_NONE, "The misfit", "Of the mistakes", "A wider")
    if not (search and search.withheld) and not any(t.startswith(said) for t in causes):
        causes.insert(0, _NONE)
    named_nm = [c for c in causes if "wavelengths in nm" in c]   # not asked a second time
    nm = [t for t in nm if not any(f"'{t.split(chr(39))[1]}'" in c for c in named_nm)]
    # a size or unit that fits without changing the ion comes before the question of the ion
    if any("the ion is " in c and "fitted freely" in c for c in causes):
        ions = []                                           # the question has its answer
    out += causes + ions + nm
    out.append(_CANNOT)
    return out


# ------------------------------------------------------------------------------ what a result claims

_SCALE_STEP = 0.01      # the error of a sample mass or molar mass whose effect is stated
_NO_GAIN = 10.0         # chi2 that a crystal field gains on noise, plus 2 per parameter; by simulation
_GROWS = 2.0            # ratio of the scatter at large and small signal that is said
_GROWS_P = 1e-5         # and how sure it must be
_NOISE = 1e-4           # an estimated sigma below this part of the spread is no noise
# the other error model, sigma proportional to the value (see _other_weights)
_SPAN = 5.0             # calculated values that span less than this factor hardly tell them apart
_MOVED = 2.0            # error bars by which a parameter must move, to be said
_DECIDES = 3.0          # difference of log-likelihoods, per correlation length, that names a model


def _newton(jacobian: np.ndarray) -> np.ndarray:
    """The pseudo-inverse of the jacobian, with columns of any size."""
    length = np.linalg.norm(jacobian, axis=0)
    length = np.where(length > 0, length, 1.0)
    return np.linalg.pinv(jacobian / length) / length[:, None]


def _scale_note(problem, result, jacobian: np.ndarray) -> list[str]:
    """How far the parameters move if the size of a set is wrong by 1 %. A fit cannot see such an
    error: no test of the data replaces the knowledge of the mass. The linear estimate is checked
    by two evaluations at the moved parameters, and left out where it does not hold."""
    errors = np.sqrt(np.diag(result.covariance))
    inside = np.flatnonzero(np.isfinite(errors)
                            & ~np.isin(problem.names, result.optimality.active))
    if not len(inside):
        return []
    inverse = _newton(jacobian[:, inside])
    out = []
    for s, part in zip(problem.data, problem.slices().values()):
        if s.scale or not isinstance(s, (*_BULK, NeutronSpectrum)):
            continue
        solved = problem.solved(result.x, s)
        change = np.zeros(part.stop - part.start)
        change[:len(s)] = _SCALE_STEP * s.y / solved.sigma
        change -= solved.basis @ (solved.basis.T @ change)     # what a background takes up
        shift = inverse[:, part] @ change
        ratio = np.abs(shift) / errors[inside]
        ratio[inside >= len(problem.ham_names)] = 0             # widths of a set are not asked
        worst = int(np.argmax(ratio))
        if not ratio[worst] > 1:
            continue
        steps = [shift]             # Gauss-Newton steps towards the minimum of the changed data
        try:
            for _ in range(2):
                moved = np.array(result.x, float)
                moved[inside] += steps[-1]
                residual = problem.residual(np.clip(moved, problem.lo, problem.hi),
                                            result.context[0].best.match).copy()
                residual[part] -= change
                steps.append(steps[-1] - inverse @ residual)
        except ValueError:
            continue
        linear, first, total = (step[worst] for step in steps)
        size = abs(total) / errors[inside][worst]
        # the linear estimate must hold, and the second step must confirm the first
        if not (1 / 1.5 <= first / linear <= 1.5 and 1 / 1.2 <= total / first <= 1.2 and size > 1):
            continue
        name = problem.names[inside[worst]]
        out.append(f"A {_SCALE_STEP:.0%} error in the size of '{s.name}' (sample mass, molar "
                   f"mass, normalisation) would move {name} by roughly "
                   f"{float(f'{abs(total):.2g}'):g}, "
                   f"{size:.2g} times its error bar, and no error bar contains that. If the size "
                   "is not known so well, fit it as a scale, with your uncertainty as its prior.")
    return out


def _with_errors(problem, s: DataSet, x, weight: np.ndarray):
    """(a copy of the problem, its set) with errors of ``s`` proportional to ``weight`` (values in
    the units of the data). Their size keeps the share of chi2 that the set has at x, and the
    linear terms of the set (scale, background, lattice) are solved with these errors."""
    old = problem.solved(x, s)
    difference = old.residual[:len(s)] * old.sigma              # calculated - observed
    new, other = problem._copy(), copy.copy(s)
    other.shape = s.factor * weight
    new.data = [other if d is s else d for d in problem.data]
    size = float(np.sqrt(np.mean((difference / other.shape) ** 2)))
    new.scales[s.name] = size
    r = new.solved(x, other).residual[:len(s)]
    new.scales[s.name] = size * float(np.sqrt(r @ r / np.sum(old.residual[:len(s)] ** 2)))
    new._clear()
    return new, other


def _likelihood(s: DataSet, constant: np.ndarray, proportional: np.ndarray,
                weight: np.ndarray) -> float:
    """log L(sigma_i = c weight_i) - log L(sigma_i = s), each with its best size c or s and with
    the residuals of its own fit (calculated - observed, internal units). Gaussian and independent:
    n ln(rms(d_s) / rms(d_c / weight)) - sum ln(weight_i), d in the units of the data."""
    one = np.mean((constant / s.factor) ** 2)
    two = np.mean((proportional / (s.factor * weight)) ** 2)
    return float(0.5 * len(s) * np.log(one / two) - np.sum(np.log(weight)))


def _rounded(value: float, error: float) -> tuple[str, str]:
    """A value and its error, both to the second digit of the error."""
    digits = max(0, 1 - int(np.floor(np.log10(error))))
    return f"{value:.{digits}f}", f"{error:.{digits}f}"


def _proportional_fits(problem, result):
    """Of each bulk set without errors that tells the two error models apart: (set, place in x of
    the parameter that moves furthest, how far, log-likelihood ratio per correlation length).
    Sigma_i = c |calculated_i| instead of one sigma: Gauss-Newton steps from the minimum found,
    no new fit. A set in whose parameters nothing can move much is passed over. Where the steps
    leave the bounds they are no estimate of a fit within them: how far is then infinite, and the
    parameter the one of the largest first step."""
    errors = np.sqrt(np.diag(result.covariance))
    inside = np.flatnonzero(np.isfinite(errors)
                            & ~np.isin(problem.names, result.optimality.active))
    asked = inside < len(problem.ham_names)                 # widths of a set are not asked
    if not asked.any():
        return
    x, match = np.array(result.x, float), result.context[0].best.match
    for s, part in zip(problem.data, problem.slices().values()):
        if (s.known or not isinstance(s, _BULK)
                or not problem.scales[s.name] > _NOISE * np.std(s.to_data(s.y))):
            continue
        old = problem.solved(x, s)
        difference = old.residual[:len(s)] * old.sigma
        size = np.abs(s.to_data(s.y + difference))          # the calculated values
        if not (np.isfinite(size).all() and size.max() > _SPAN * size.min()):
            continue
        weight = np.maximum(size, _LEAST_VALUE * size.max())
        try:
            new, other = _with_errors(problem, s, x, weight)
            inverse = _newton(new.jacobian(x, match)[:, inside])
            steps = [-inverse @ new.residual(x, match)]
            if not np.any(np.abs(steps[0])[asked] > 0.5 * _MOVED * errors[inside][asked]):
                continue
            moved = x.copy()
            for _ in range(2):
                moved[inside] = x[inside] + steps[-1]
                residual = new.residual(np.clip(moved, problem.lo, problem.hi), match)
                steps.append(steps[-1] - inverse @ residual)
            moved[inside] = x[inside] + steps[-1]
            outside = any(np.any((x[inside] + step < problem.lo[inside])
                                 | (x[inside] + step > problem.hi[inside])) for step in steps)
            solved = new.solved(np.clip(moved, problem.lo, problem.hi), other)
        except ValueError:
            continue
        linear, first, total = steps
        # as for the size of a set: the linear estimate must hold, and the second step confirm
        with np.errstate(divide="ignore", invalid="ignore"):
            holds = ((first / linear >= 1 / 1.5) & (first / linear <= 1.5)
                     & (total / first >= 1 / 1.2) & (total / first <= 1.2))
        ratio = (np.where(asked, np.abs(linear) / errors[inside], 0.0) if outside else
                 np.where(asked & holds, np.abs(total) / errors[inside], 0.0))
        worst = int(np.argmax(ratio))
        if outside:             # a first step that is too short to be said stays as it is
            total = np.where(ratio > _MOVED, np.inf, linear)
        if not ratio[worst] > 0:
            continue
        again = solved.residual[:len(s)] * solved.sigma
        score = _likelihood(s, difference, again, weight)
        score /= max(1.0, problem._tau(s, solved.residual[:len(s)]))
        yield s, int(inside[worst]), float(total[worst]), score


def _other_weights(problem, result) -> dict[str, str]:
    """Bulk sets without errors whose parameters depend on what was assumed about them. One size
    of the noise is estimated for each; the noise of a curve that spans decades is often
    proportional to the value instead. Said where a parameter would move by more than ``_MOVED``
    of its error bars, unless the residuals clearly speak for one size: then the move is that of
    a fit which gives the noisiest points the largest weight, and means nothing. The set is then
    named in ``result.sigma_doubted``: the values rest on an assumption that the data do not
    support. {set: warning}."""
    out = {}
    errors = np.sqrt(np.diag(result.covariance))
    for s, j, shift, score in _proportional_fits(problem, result):
        if not abs(shift) > _MOVED * errors[j] or score < -_DECIDES:
            continue
        if s.name not in result.sigma_doubted:      # the claim of the fit says it too
            result.sigma_doubted.append(s.name)
        says = ("the scatter of the data fits that better, or the model misses something that "
                "grows with the signal" if score > _DECIDES else
                "the scatter of the data does not decide between the two")
        value, error = _rounded(result.x[j], errors[j])
        other = (f"would be {_rounded(result.x[j] + shift, errors[j])[0]} instead of {value} +- {error}"
                 if np.isfinite(shift) else
                 f"would leave its bounds or move towards them, from {value} +- {error}")
        out[s.name] = (f"'{s.name}' has no errors, and one size for all of them was assumed. With "
                       f"errors proportional to the value {problem.names[j]} {other}; {says}. Give sigma (0.5% is taken as half "
                       "a percent of each value).")
    return out


def _no_line(problem, result) -> list[str]:
    """Spectra that the crystal field describes hardly better than a background does."""
    out = []
    x = result.x
    residual = problem.residual(x, result.context[0].best.match)
    for s, part in zip(problem.data, problem.slices().values()):
        if not isinstance(s, _Spectrum) or s.name in result.misfit:
            continue
        rows = np.arange(len(s))
        if getattr(s, "elastic", "") == "fit":
            rows = rows[s.beyond_elastic(problem.own_values(x))]
        terms = problem.solved(x, s).curve.terms
        count = (len(problem.ham_names) + len(s.parameters)
                 + sum(t.startswith("line ") for t in terms))
        if len(rows) - count < 8:
            continue
        chi2 = float(np.sum(residual[part][rows] ** 2))
        gain = (problem.bare_chi2(x, s) - chi2) / max(chi2 / (len(rows) - count), 1e-300)
        if gain < _NO_GAIN + 2 * count:
            out.append(f"'{s.name}' hardly shows the crystal field: the fit is better than a "
                       "background alone by no more than noise can give. It says next to nothing "
                       "about the crystal field, and no error bar should be taken from it.")
    return out


def _grows(problem, result, said=()) -> list[str]:
    """Sets whose one estimated sigma stands for a scatter that grows with the signal. The second
    differences of the residuals are looked at: an error of the model, smooth along the axis,
    drops out of them. said: sets that have a warning about their one sigma already."""
    out = []
    for s, part in zip(problem.data, problem.slices().values()):
        # an estimated sigma below 1e-4 of the spread of the data is rounding, not noise (as for
        # the misfit of a set)
        if (s.known or s.name in said or s.name in problem.level_problems or s.name in result.misfit
                or not problem.scales[s.name] > _NOISE * np.std(s.to_data(s.y))):
            continue
        r = problem.residual(result.x, result.context[0].best.match)[part][:len(s)]
        size = np.abs(problem.calculated(result.x, s))
        noise, level = [], []
        for rows in s.curves():
            if len(rows) >= 8:
                noise.append(np.abs(np.diff(r[rows], 2)))
                level.append(size[rows][1:-1])
        if not noise or (n := sum(map(len, noise))) < 24:
            continue
        noise, level = np.concatenate(noise), np.concatenate(level)
        order = np.argsort(level, kind="stable")
        low, high = noise[order[:n // 3]], noise[order[-(n // 3):]]
        if (np.median(high) > _GROWS * np.median(low)
                and mannwhitneyu(high, low, alternative="greater").pvalue < _GROWS_P):
            ratio = np.median(high) / max(np.median(low), 1e-300)
            times = "more than 100" if ratio > 100 else f"about {ratio:.2g}"
            out.append(f"The scatter of '{s.name}' grows with the signal ({times} times larger "
                       "where it is large), but one constant error was estimated for all its "
                       "points: the error bars of the parameters may be wrong by several times, "
                       "either way. Give an error for each point (a column of the file, if it "
                       "has one"
                       + (", or sigma=0.5% for half a percent of each value)."
                          if isinstance(s, _BULK) else ")."))
    return out


_UNJUDGED = 25.0              # chi2 of data that no rule judges from which on a result says it


def _unjudged(problem, result) -> list[str]:
    """Warnings of a large chi2 that no rule judges: of each set with less than one spare point
    and a chi2 above ``_UNJUDGED``; else, in a fit with as many unknowns as data and a total above
    it, of the set with the largest part of that total."""
    rows = [(s.name, len(r), spare, float(r @ r))
            for s, r, spare in problem._spare_rows(result.x, result.match)]

    def said(name, n, chi2):
        return f"{name}: chi2 = {chi2_text(chi2, 3)} for {n} {'datum' if n == 1 else 'data'}"

    check = "values, their errors and units, the ion, the point group and the bounds."
    out = [f"{said(name, n, chi2)}, but the parameters leave {max(spare, 0.0):.2g} spare points "
           f"of {'it' if n == 1 else 'them'}, and below one such a set is not judged. The model "
           f"may not describe it: check its {check}"
           for name, n, spare, chi2 in rows
           if spare < 1 and chi2 > _UNJUDGED]        # misfit() and explained() pass it over
    if not out and result.dof == 0 and result.chi2 > _UNJUDGED:
        name, n, _, chi2 = max(rows, key=lambda row: row[3])
        out = [f"{said(name, n, chi2)}, the largest part of the total "
               f"{chi2_text(result.chi2, 3)} of a fit with as many unknowns as data. The model may "
               f"not describe the data: check their {check}"]
    return out


def claims(problem, result, jacobian: np.ndarray) -> tuple[list[str], list[str]]:
    """(warnings, notes) about what the numbers of a result can bear; used by the fit."""
    warnings, notes = _unjudged(problem, result), []
    if result.state in NO_ERRORS:
        return warnings, notes
    if result.dof == 0 and result.chi2 <= _UNJUDGED:          # above: _unjudged says it
        warnings.append("There are as many unknowns as data: the fit reproduces them by "
                        "construction, nothing tests the model, and the errors say only how the "
                        "errors of the data carry over.")
    other = _other_weights(problem, result)
    warnings += (_no_line(problem, result) + _grows(problem, result, other)
                 + list(other.values()))
    notes += _scale_note(problem, result, jacobian)
    return warnings, notes
