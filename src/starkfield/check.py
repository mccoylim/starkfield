"""What looks wrong before a fit, and which known mistake would explain a misfit.

:func:`advice` compares data with what the free ion allows and looks for the traces of damaged
files: a moment above saturation, a chi T above that of the free ion, a column that does not
change, a flat top, data that are given twice. It costs nothing, changes nothing and is only a
suggestion: a set that it names is fitted like any other. It is silent on data that are merely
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

from .constants import FIELD_USUAL, K_B, MEV, MU_B
from .field import unit_factor
from .fit.datasets import (EPR_GHZ, DataSet, EPRSpectrum, GValues, HeatCapacity, Levels, Lines,
                           Magnetization, NeutronSpectrum, OpticalSpectrum, ResonanceFields,
                           Susceptibility, _EMU_PER_MOL, _Spectrum)
from .fit.result import chi2_text
from .ion import Ion
from .optical import from_wavenumber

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
_NM_SPREAD = 400.0              # cm^-1 about a free-ion transition where its lines are looked for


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
        if self.lande:
            self.moment = self.gJ
            self.curie = _CURIE * g * g * J * (J + 1)
            self.easy = max(_EASY * (g * J) ** 2, self.curie)
        else:
            self.moment = L + 2 * S
            self.curie = _CURIE * (L * (L + 1) + 4 * S * (S + 1))
            self.easy = max(_EASY * (L + 2 * S) ** 2, self.curie)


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


def _curie(s: Susceptibility, free: _Free) -> list[str]:
    if s.scale or s.chi0 or not free.curie:
        return []
    chiT, sigma, out = s.y * s.T, s.shape * s.T if s.known else 0 * s.T, []
    hot = np.argsort(s.T)[-max(len(s) // 3, 3):]       # exchange acts at low temperatures
    value = float(np.quantile((chiT - 3 * sigma)[hot], 0.1))     # noise must not do it
    T = float(np.median(s.T[hot]))
    limit = (free.easy if s.directions is not None else free.curie)
    # Van Vleck terms grow as T: room for them in the light and the S = L ions
    room = _MARGIN * limit + (0 if free.lande else 2e-3 * T)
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


def _capacity(s: HeatCapacity) -> list[str]:
    cold = s.T < 20
    if not s.scale and cold.any() and np.median(s.y[cold]) > 100:
        return [f"the heat capacity is {np.median(s.y[cold]):.3g} J/(mol K) below 20 K, far above "
                "what one ion and its lattice have there. Is it in mJ/(mol K), or per gram or "
                "sample, does it hold the lattice of a host per mole of a dilute ion, or is this "
                "the peak of an ordering transition?"]
    return []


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


def _nm(s: OpticalSpectrum, hamiltonian, params, floor: float) -> str | None:
    """A question if an axis taken as cm^-1 has no line to expect there, and as wavelengths in nm
    has one. Not asked where the file states the unit, or of an axis of detunings."""
    ion = hamiltonian.ion
    if s.unit != "cm^-1" or s.unit_stated or f"{s.name}.shift" in s.parameters:
        return None
    low, high = float(s.x.min()), float(s.x.max())
    if low < (_INSIDE[5] if ion.name.startswith(_ACTINIDES) else floor):
        return None
    levels = _multiplets(hamiltonian, params)
    if levels is None or s.window is not None and not isinstance(s.window, str):
        return None
    start = s.window if s.window is not None else min(levels)[1]
    origin = next((e for e, label in levels if label == start), None)
    if origin is None:
        return None
    sign = -1 if s.emission else 1
    ends = [(sign * (e - origin), label) for e, label in levels
            if label != start and sign * (e - origin) > 0]

    def there(a, b):
        return [label for e, label in ends if a - _NM_SPREAD < e < b + _NM_SPREAD]

    if there(low, high) or not (found := there(1e7 / high, 1e7 / low)):
        return None
    return (f"the axis runs from {low:.6g} to {high:.6g} cm^-1, where {ion.name} has no line from "
            f"{start} to another multiplet; as wavelengths in nm it would be {1e7 / high:.0f} to "
            f"{1e7 / low:.0f} cm^-1, where {start} -> {found[0]} lies. Is the axis in nm? Then "
            "state that unit.")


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
    out = []
    for s in data:
        said = _common(s) + _instrument(s)
        if free is not None:
            if isinstance(s, Magnetization):
                said += _moment(s, free)
            elif isinstance(s, Susceptibility):
                said += _curie(s, free) + _quantity(s, free)
            elif isinstance(s, GValues):
                said += _g(s, hamiltonian.ion)
            elif isinstance(s, Levels):
                said += _levels(s, hamiltonian, params)
            elif isinstance(s, OpticalSpectrum):
                said += _window(s, hamiltonian, params)
        if isinstance(s, HeatCapacity):
            said += _capacity(s)
        out += [f"'{s.name}': {t}" for t in said]
    out += _twice(data)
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
           "powder taken for a crystal, and they often miss a wrong ion and exchanged columns of "
           "M and B.")
_NONE = "No single mistake that was tried explains the misfit."
_UNFINISHED = ("The time limit ended the fit before a minimum was reached, so no cause was looked "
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


def _scaled(s: DataSet, y=1.0, B: float = 1.0, T: float = 0.0) -> DataSet:
    """A copy of a bulk or resonance set with data and errors times ``y`` (a number or one per
    point), fields times ``B`` and temperatures shifted by ``T``."""
    new = copy.copy(s)
    new.y, new.shape = s.y * y, s.shape * np.abs(y)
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
    new.shape = s.shape * (np.std(moment) / np.std(s.y))
    new.axis = new.B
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
                ("the energies are wavelengths in nm, not cm^-1", lambda: _inverted(s))]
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
        if s.quantity == "chi":
            out += [("the values given as chi are chi T", lambda: _scaled(s, y=1 / s.T)),
                    ("the values given as chi are 1/chi", lambda: _scaled(s, y=(s.per / s.y)**2))]
        elif s.quantity == "chiT":
            out += [("the values given as chi T are chi", lambda: _scaled(s, y=s.T))]
        else:
            out += [("the values given as 1/chi are chi", lambda: _scaled(s, y=(s.per / s.y)**2))]
        if s.T.max() < 100:
            out.append(("the temperatures are in degrees Celsius",
                        lambda: _scaled(s, T=273.15)))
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


def _trial(result, sets: list, n_starts: int, starts: list = ()):
    """The search of a fit with ``sets`` as the data, without errors and rivals:
    (no set is missed, {set: _left}, {set: fitted size}, cost, {set: (least, largest size)},
    {name: value}). cost: -2 ln of the likelihood up to a constant. The sizes range over the
    solutions that are within _LIMIT of the best. starts: {name: value} of other trials."""
    from .fit._core import _collect
    from .fit.data import DataFit, _on_all_points, _reduced_problem

    old = result.problem
    sets = [copy.copy(s) for s in sets]     # their powder grids settle anew: not the caller's
    fit = DataFit(old.hamiltonian, sets, **old.made)
    for s in sets:
        if hasattr(s, "floor"):
            s._grid, s.floor, s.rough = None, (0, 0), False
    problem = fit.problem._copy()

    def point(on, values):
        return np.clip([values.get(n, (a + b) / 2) for n, a, b in zip(on.names, on.lo, on.hi)],
                       on.lo, on.hi)

    work = _reduced_problem(problem)
    points = fit._starts(work, point(problem, result.values)[:len(work.names)]
                         if work is problem else point(work, result.values), 0, n_starts, 128)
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
    good = not problem.misfit(x, match) and all(
        part >= 0.5 for part in problem.explained(x, match).values())
    residual, left, cost = problem.residual(x, match), {}, 0.0
    for s, part in zip(problem.data, problem.slices().values()):
        r = residual[part][:len(s)]
        chi2, scale = float(r @ r), float(problem.scales[s.name])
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
        try:
            good, left, sizes, cost, spread, values = _trial(self.result, sets,
                                                             n_starts or self.n_starts,
                                                             self.starts)
        except (ValueError, KeyError, ZeroDivisionError, np.linalg.LinAlgError) as error:
            log.info("trial on %s: %s", ", ".join(new), error)
            return None
        # a change of a set that is not missed must still bring the missed ones closer
        must = [n for n in new if n in self.missed] or self.missed
        full = good and not any(left[n] > _GONE * self.old[n] for n in must)
        if not full and (good or not self.removes_most(must, left)):
            return None
        if full:
            self.starts.append(values)
        for s in self.data:                 # data put in other units: their density changes
            if s.name in new and not s.known:
                ratio = np.abs(new[s.name].y / s.y)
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
            if after <= before + 0.1:
                out.append((after, len(out), trials[0][0], new))
        return [(text, new) for _, _, text, new in sorted(out, key=lambda c: c[:2])]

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
        return out + [(None, new) for new in sizes]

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
                if (cause := self.repairs(new, unit)) is not None:
                    cause.rough = unit is None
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
                if cause.unit is None:
                    self.measure(cause, found)
                    cause.rough = False
        finally:
            # causes of most of the misfit count only if none repairs the fit
            chosen = [c for c in found if not c.most] or _one_change(found)
            # a unit of the field is named only when every other one has been tried
            if any(u and u.startswith("the field is") for u, _ in trials[tried:]):
                kept = [c for c in chosen
                        if not (c.unit and c.unit.startswith("the field is"))]
                self.withheld = any(not c.most for c in chosen if c not in kept)
                chosen = kept
            out += _cause_texts(_undecided(chosen), self.data, tried < len(trials))

    def time_up(self, seconds: float) -> list[str]:
        """What to say if the time limit ended the trials."""
        if self.untried is None or self.untried:
            out = [f"Not every known mistake was tried within {seconds:g} s."]
            left = {}
            for unit, new in self.untried or ():
                left.setdefault(_named(new), []).append(unit or "the size of the values")
            out += [f"Left untried for {names}: {'; '.join(what)}." for names, what in left.items()]
        else:
            out = [f"Every known mistake was tried, but the {seconds:g} s ran out before the "
                   "search was finished: the ranges of the sizes, or a wider search for other "
                   "units of the field, are missing."]
        if self.withheld:
            out.append("A unit of the field that was tried removes the misfit, but it is not "
                       "named before every other one has been tried: allow more time.")
        return out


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
        if c.unit is None:
            # one more set left free must improve chi2 by more than noise does
            if any(o.unit is None and set(o.sizes) < set(c.sizes) and o.cost <= c.cost + 9
                   for o in found):
                continue
            # the same sets with ranges that meet are one cause
            if same := next((o for o in out if o.unit is None and set(o.sizes) == set(c.sizes)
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
    """
    from .fit._core import OutOfTime, time_limit
    from .fit.data import DataResult
    if not isinstance(result, DataResult):
        return []
    if not max_seconds > 0:
        raise ValueError("max_seconds must be positive")
    if result.stopped:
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
                named = [t.split("'")[1] for t in problem.checked if t.startswith("'")]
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
    out += causes + ions + nm
    out.append(_CANNOT)
    return out


# ------------------------------------------------------------------------------ what a result claims

_SCALE_STEP = 0.01      # the error of a sample mass or molar mass whose effect is stated
_NO_GAIN = 10.0         # chi2 that a crystal field gains on noise, plus 2 per parameter; by simulation
_GROWS = 2.0            # ratio of the scatter at large and small signal that is said
_GROWS_P = 1e-5         # and how sure it must be
_NOISE = 1e-4           # an estimated sigma below this part of the spread is no noise


def _scale_note(problem, result, jacobian: np.ndarray) -> list[str]:
    """How far the parameters move if the size of a set is wrong by 1 %. A fit cannot see such an
    error: no test of the data replaces the knowledge of the mass. The linear estimate is checked
    by two evaluations at the moved parameters, and left out where it does not hold."""
    errors = np.sqrt(np.diag(result.covariance))
    inside = np.flatnonzero(np.isfinite(errors)
                            & ~np.isin(problem.names, result.optimality.active))
    if not len(inside):
        return []
    length = np.linalg.norm(jacobian[:, inside], axis=0)
    length = np.where(length > 0, length, 1.0)
    inverse = np.linalg.pinv(jacobian[:, inside] / length) / length[:, None]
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


def _grows(problem, result) -> list[str]:
    """Sets whose one estimated sigma stands for a scatter that grows with the signal. The second
    differences of the residuals are looked at: an error of the model, smooth along the axis,
    drops out of them."""
    out = []
    for s, part in zip(problem.data, problem.slices().values()):
        # an estimated sigma below 1e-4 of the spread of the data is rounding, not noise (as for
        # the misfit of a set)
        if (s.known or s.name in problem.level_problems or s.name in result.misfit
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
                       "has one).")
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
    if result.state == "failed":
        return warnings, notes
    if result.dof == 0 and result.chi2 <= _UNJUDGED:          # above: _unjudged says it
        warnings.append("There are as many unknowns as data: the fit reproduces them by "
                        "construction, nothing tests the model, and the errors say only how the "
                        "errors of the data carry over.")
    warnings += _no_line(problem, result) + _grows(problem, result)
    notes += _scale_note(problem, result, jacobian)
    return warnings, notes
