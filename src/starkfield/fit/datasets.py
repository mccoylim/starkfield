r"""What a measurement of each kind means for a Hamiltonian: the data sets of :class:`.data.DataFit`.

Every data set says what was measured; its ``curve`` gives the calculated values as

    calculated = offset(x) + columns(x) c,

where x are the Hamiltonian parameters and the data set's own nonlinear ones (``<name>.fwhm`` ...)
and c are linear terms (a scale, backgrounds, one strength per spectral line, a lattice heat
capacity), which the fit solves for inside every evaluation. Each term may have a prior,
``priors={"scale": (1.0, 0.05)}`` = value and standard deviation, which counts as one more datum.

``sigma`` is the standard deviation of the data, one number or one per point, in the units of the
data. None: it is estimated from the residuals of this data set (see :mod:`.data`).

A laboratory adds its own kind by a subclass with ``physics`` (or ``curve``)::

    @kind("our-probe")
    class OurProbe(DataSet):
        def __init__(self, x, y, sigma=None, name="probe"):
            super().__init__(name, y, sigma, axis=x, scale=True)

        def physics(self, model, values):               # values: own nonlinear parameters
            return some_function(model.scheme, self.axis), None    # None: numerical derivative

An installed package offers its kinds through the entry-point group ``starkfield.datasets``; each
entry point names a module that registers kinds when imported.
"""
from __future__ import annotations

import copy
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from importlib import metadata

import numpy as np
from scipy import sparse

from ..constants import G_S, K_B, K_B_SI, MEV, GHZ, MU_0, MU_B, MU_B_SI, N_A
from ..epr import rotation_pattern
from ..field import unit_factor
from ..hyperfine import SpinSystem
from ..levels import finite_vector
from ..magnetism import _merged_grid, _powder_axis, _refined_grid, sphere_quadrature
from ..neutron import SIGMA_0, Neutron
from ..optical import (_MD_LENGTH_CM, _geometry, dipole_operator, local_field, to_wavenumber,
                       voigt)
from .infield import _profile
from .levels import OFFSETS, _auto_offset, _read_levels

log = logging.getLogger(__name__)

__all__ = ["DataSet", "Curve", "kind", "kinds", "Levels", "OpticalSpectrum", "NeutronSpectrum",
           "Magnetization", "Susceptibility", "HeatCapacity", "GValues", "ResonanceFields"]

_FIELD = {"T": 1.0, "mT": 1e-3, "G": 1e-4, "Oe": 1e-4}
#: emu/mol per mu_B per tesla and ion.
_MOLAR = N_A * MU_B_SI * MU_0 * 1e6 / (4 * np.pi)
_EMU_PER_MOL = N_A * MU_B_SI * 1e3          # emu/mol of one mu_B per ion (1 A m^2 = 1000 emu)
_CHI = {"emu/mol": 1.0, "cm^3/mol": 1.0, "m^3/mol": 1e6 / (4 * np.pi)}
_HEAT = {"J/(mol K)": 1.0, "J/(K mol)": 1.0, "mJ/(mol K)": 1e-3, "mJ/(K mol)": 1e-3}
_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
_ELASTIC = 1e-4                             # meV: transfers below this are elastic
_CHUNK = 256                                # field directions diagonalised at once
# coarse refinements: factor on the tolerance of the powder grid, change that asks for a new check
_ROUGH, _ROUGH_MOVE = 20.0, 0.2

_KINDS: dict[str, type] = {}
_loaded = _loading = False
_lock = threading.RLock()                       # re-entrant: a module being loaded may ask too


def kind(name: str, *, replace: bool = False) -> Callable:
    """Class decorator: register a :class:`DataSet` subclass as kind ``name``."""
    def register(cls):
        if name in _KINDS and not replace:
            raise ValueError(f"the kind {name!r} exists; use replace=True to replace it")
        cls.kind = name
        _KINDS[name] = cls
        return cls
    return register


def kinds() -> dict[str, type]:
    """All kinds of data by name, those of installed packages included; other threads wait."""
    global _loaded, _loading
    if _loaded:
        return dict(_KINDS)
    with _lock:
        if _loaded or _loading:
            return dict(_KINDS)
        _loading = True
        try:
            for entry in metadata.entry_points(group="starkfield.datasets"):
                try:
                    entry.load()
                except Exception as error:      # a broken add-on must not take the others with it
                    log.warning("the data kinds of %s could not be loaded: %s", entry.value, error)
            _loaded = True
        finally:
            _loading = False
    return dict(_KINDS)


@dataclass
class Curve:
    """Calculated values offset + columns @ c of one data set, in its internal units.

    terms : names of the linear terms c. lower : their lower bounds (0 or -inf).
    derivative : c -> (d/d(Hamiltonian parameters) of offset + columns c, shape (n, p), or None
    for a numerical one; {own parameter: derivative (n,)}, missing ones numerical).
    lines : of a spectrum, (energy, initial level, final level) of each line.
    """

    offset: np.ndarray
    columns: np.ndarray
    terms: list[str]
    lower: np.ndarray
    derivative: Callable | None = None
    lines: list = field(default_factory=list)


class DataSet:
    """One measurement. See the module docstring for the parts and how to add a kind.

    name : unique in a fit, without a dot. y : the data, in internal units. sigma : in the units of
    the data, None to estimate it. per_data : |d y/d(data)| if the internal units differ.
    axis, series : abscissa and curve number of each point, for data that are a curve.
    scale : fit a factor before the calculation. priors : {term: (value, sigma)}.

    parameters : own nonlinear parameters, {"<name>.p": (start, lowest, highest)}.
    notes : sentences about what was assumed; a result repeats them.
    """

    kind = "custom"
    guess = None                      # first estimate of an unknown sigma, for data without curves
    _left_out: str | None = None      # what the model of this kind does not have
    _per_datum: tuple = ("y", "shape", "axis", "series", "factor")

    def __init__(self, name: str, y, sigma=None, *, per_data=1.0, axis=None, series=None,
                 scale: bool = False, priors=None):
        if not name or name == "all" or "." in name:
            raise ValueError(f"a data set needs a name other than 'all' and without a dot: {name!r}")
        self.name, self.y = name, _column(y, f"{name}: the data")
        n = len(self.y)
        self.factor = np.array(np.broadcast_to(np.abs(per_data), n), float)
        self.known = sigma is not None
        self.shape = self.factor.copy()
        if self.known:
            sigma = _each(sigma, n, name, "errors (sigma)")
            if not np.all(np.isfinite(sigma) & (sigma > 0)):
                raise ValueError(f"{name}: sigma must be positive and finite")
            self.shape = self.factor * sigma
        self.axis = None if axis is None else _column(axis, f"{name}: the axis", n)
        self.series = (np.zeros(n, int) if series is None
                       else np.unique(np.broadcast_to(series, n), return_inverse=True)[1])
        self.scale, self.priors = scale, dict(priors or {})
        for term, prior in self.priors.items():
            if len(prior) != 2 or not (np.isfinite(prior[0]) and prior[1] > 0):
                raise ValueError(f"{name}: the prior of {term!r} is (value, sigma), sigma > 0")
        self.parameters: dict[str, tuple[float, float, float]] = {}
        self.notes: list[str] = ([f"{name}: not in the model: {self._left_out}"]
                                 if self._left_out else [])

    def __len__(self) -> int:
        return len(self.y)

    # ------------------------------------------------------------ to be given by a kind
    def physics(self, model, values: dict):
        """(calculated values, function () -> their derivative (n, p) or None)."""
        raise NotImplementedError

    def background(self) -> list[tuple[str, np.ndarray, float]]:
        """Further linear terms: (name, column, lower bound)."""
        return []

    def _say(self, about: str, text: str | None) -> None:
        """The note ``about`` of this set: replaced, or removed if ``text`` is None."""
        prefix = f"{self.name}: {about}"
        notes = [n for n in self.notes if not n.startswith(prefix)]      # a new list: copies of
        self.notes = notes + ([] if text is None else [prefix + text])   # the set keep theirs

    def _off_degeneracy(self, model) -> None:
        """Say that ``model`` was moved off a degeneracy (see :mod:`._model`), once for all sets."""
        if model.moved and not model.noted:
            model.noted = True
            self._say("parameters at an exact degeneracy", " (e.g. a start at zero or at a cubic "
                      "point) have no derivatives; the calculation was made a tiny step away.")

    def curve(self, model, values: dict) -> Curve:
        """The calculated values with their linear terms."""
        self._off_degeneracy(model)
        y, slope = self.physics(model, values)
        extra = self.background()
        columns = ([y] if self.scale else []) + [c for _, c, _ in extra]
        terms = (["scale"] if self.scale else []) + [t for t, _, _ in extra]
        lower = ([0.0] if self.scale else []) + [lo for _, _, lo in extra]

        def derivative(c):
            if slope is None:
                return None, {}
            return slope() * (c[0] if self.scale else 1.0), {}

        return Curve(np.zeros_like(y) if self.scale else y,
                     np.array(columns).reshape(len(columns), len(y)).T, terms, np.array(lower),
                     derivative)

    # ------------------------------------------------------------ used by the fit
    def to_data(self, values: np.ndarray) -> np.ndarray:
        """Internal values in the units of the data."""
        return values / self.factor

    def after_fit(self, values: dict) -> list[str]:
        """Warnings about this set at the fitted values of its own parameters; asked for only if the
        model does not describe it."""
        return []

    def noise(self) -> float:
        """A first guess of an unknown sigma, in the units of the data."""
        if self.guess is not None:
            return float(self.guess)
        data = self.to_data(self.y)
        steps = [np.diff(data[rows], 2) for rows in self.curves() if len(rows) > 3]
        size = float(np.std(data)) or float(np.abs(data).max()) or 1.0
        if not steps:
            return 0.02 * size
        return max(float(np.median(np.abs(np.concatenate(steps)))) / (0.6745 * np.sqrt(6)),
                   1e-3 * size)

    def curves(self) -> list[np.ndarray]:
        """Rows of each curve, ordered along the axis; none for data without an axis."""
        if self.axis is None:
            return []
        order = np.lexsort((self.axis, self.series))
        return np.split(order, np.flatnonzero(np.diff(self.series[order])) + 1)

    def subset(self, keep: np.ndarray) -> DataSet:
        """The same measurement with the rows of ``keep`` only."""
        new = copy.copy(self)
        for attribute in self._per_datum:
            if (value := getattr(self, attribute, None)) is not None:
                setattr(new, attribute, value[keep])
        return new


# ------------------------------------------------------------------------------ levels

@kind("levels")
class Levels(DataSet):
    """Observed level energies, with irreps and g values as in
    :class:`~starkfield.fit.levels.LevelFit`, which does the matching and the shifts.

    levels : as for ``LevelFit``; energies in ``unit`` (cm^-1, meV, K, GHz, THz). sigma : of the
    levels that have none of their own, None to estimate one sigma for all. offset : "auto",
    "ground", "common", "multiplet" or None.
    """

    _left_out = "shifts by phonons (vibronic coupling), hyperfine and exchange splittings."

    def __init__(self, levels, sigma: float | None = None, *, offset: str | None = "auto",
                 unit: str = "cm^-1", name: str = "levels"):
        if offset not in OFFSETS:
            raise ValueError(f"offset must be 'auto', 'ground', 'common', 'multiplet' or None, "
                             f"not {offset!r}")
        f = unit_factor(unit, "cm^-1")
        if sigma is not None and not (np.ndim(sigma) == 0 and np.isfinite(sigma) and sigma > 0):
            raise ValueError(f"{name}: sigma must be positive and finite")
        observed = [replace(v, energy=v.energy * f, sigma=None if v.sigma is None else v.sigma * f)
                    for v in _read_levels(levels)]
        if sigma is None and any(v.sigma is not None for v in observed):
            raise ValueError(f"{name}: some levels have their own sigma; give sigma= for the "
                             "others (only one sigma for all can be estimated)")
        self.levels = observed
        self.offset = _auto_offset(observed) if offset == "auto" else offset
        # data left after the zero and the fitted offsets have taken theirs; g values count too
        taken = {"ground": int(any(v.energy == 0 for v in observed)), "common": 1,
                 "multiplet": len({v.multiplet for v in observed})}.get(self.offset, 0)
        if len(observed) <= taken and all(v.g is None for v in observed):
            raise ValueError(
                f"'{name}': one level at 0 only defines the zero; give at least one more level."
                if self.offset == "ground" else
                f"'{name}': one level for each fitted zero of the energies says nothing, the zero "
                "takes it up. Give at least one more level, or take the energies as absolute "
                "(offset none).")
        super().__init__(name, [v.energy for v in observed], per_data=f)
        self.known, self.sigma, self.unit_factor = sigma is not None, sigma, f
        self.guess = 1.0 / f


# ------------------------------------------------------------------------------ spectra

@dataclass
class _Lines:
    """Lines between sets of equal states: energies (cm^-1), population per state of the initial
    level, strength sum |<f|O|i>|^2, level numbers, and derivative() -> (dE, dpop, dstrength)."""

    energy: np.ndarray
    population: np.ndarray
    strength: np.ndarray
    initial: np.ndarray
    final: np.ndarray
    derivative: Callable


def _level_lines(model, ops, T: float, window: tuple[float, float], sign: int, threshold: float,
                 initial=None, ensemble=None) -> _Lines:
    """Lines from the thermally populated levels with sign (E_f - E_i) inside ``window``.

    ops : (O, its adjoint) in the basis of the ion whose |<f|O|i>|^2 add up. ensemble : the
    states that
    share the population; initial : those that a line may start from (masks).
    """
    p, dp = model.populations(T, ensemble)
    start = p >= threshold * p.max()
    if initial is not None:
        start &= initial
    I = np.flatnonzero(start)
    energies, group = model.energies, model.group
    low, high = window
    if len(I):
        first, last = energies[I].min(), energies[I].max()
        ends = (first + low, last + high) if sign > 0 else (first - high, last - low)
        F = np.flatnonzero((energies >= ends[0]) & (energies <= ends[1]))
    else:
        F = I
    # states of one level follow each other, so their sum is a reduction over runs
    starts_i, starts_f = (np.flatnonzero(np.diff(group[s], prepend=-1)) for s in (I, F))

    def gather(matrix):                              # sum over the states of each level
        if not matrix.size:
            return np.zeros((len(starts_f), len(starts_i)))
        return np.add.reduceat(np.add.reduceat(matrix, starts_f, axis=0), starts_i, axis=1)

    elements = [model.operator(op, I) for op, _ in ops]                 # (n, I)
    strength = gather(sum(np.abs(m[F]) ** 2 for m in elements) if ops
                      else np.zeros((len(F), len(I))))
    state_i, state_f = I[starts_i], F[starts_f]                         # one state of each level
    energy = sign * (energies[state_f][:, None] - energies[state_i][None, :])
    apart = group[state_f][:, None] != group[state_i][None, :]
    f, i = np.nonzero(apart & (energy >= low) & (energy <= high))
    level = np.repeat(np.arange(len(model.scheme)), model.scheme.degeneracy)

    def derivative():
        columns = np.union1d(I, F)
        mixing = model.mix(columns)
        x_i = mixing[:, :, np.searchsorted(columns, I)]
        x_f = mixing[:, :, np.searchsorted(columns, F)]
        other = [model.operator(adjoint, F) for _, adjoint in ops]       # (n, F)
        de = sign * (model.dE[:, state_f[f]] - model.dE[:, state_i[i]])
        ds = np.empty((len(model.names), len(f)))
        for n in range(len(model.names)):
            total = np.zeros((len(F), len(I)))
            for m, o in zip(elements, other):
                change = o.conj().T @ x_i[n] + x_f[n].conj().T @ m
                total += 2 * np.real(m[F].conj() * change)
            ds[n] = gather(total)[f, i]
        return de, dp[:, state_i[i]], ds

    return _Lines(energy[f, i], p[state_i[i]], np.asarray(strength)[f, i], level[state_i[i]],
                  level[state_f[f]], derivative)


class _Spectrum(DataSet):
    """A spectrum against energy: lines broadened by a Voigt profile."""

    _per_datum = (*DataSet._per_datum, "x")

    def _spectrum(self, name, x, y, sigma, background, scale, priors, per_data=1.0):
        if np.ndim(x) == 1 and len(x) != len(np.atleast_1d(y)):
            raise ValueError(f"'{name}': {len(x)} energies but {len(np.atleast_1d(y))} values")
        x = _column(x, f"{name}: the energies", len(np.atleast_1d(y)))
        if background not in (None, "constant", "linear"):
            raise ValueError("background must be None, 'constant' or 'linear'")
        DataSet.__init__(self, name, y, sigma, per_data=per_data, axis=x, scale=scale,
                         priors=priors)
        self.x, self._background = x, background
        steps = np.diff(np.unique(x))
        if not len(steps):
            raise ValueError(f"{name}: a spectrum needs at least two energies")
        self._step, self._range = float(np.median(steps)), float(np.ptp(x))
        self._fixed: dict = {}

    def _width(self, key: str, value, start: float, low: float, high: float):
        """A number is fixed; None is fitted as ``<name>.key``."""
        if value is None:
            start = float(np.clip(start, low, high))
            self.parameters[f"{self.name}.{key}"] = (start, low, high)
        else:
            if not np.isfinite(value) or (value < 0 and "shift" not in key):
                raise ValueError(f"{self.name}: {key} must be finite and not negative")
            self._fixed[key] = float(value)

    def _own(self, values: dict, key: str) -> float:
        return values.get(f"{self.name}.{key}", self._fixed.get(key, 0.0))

    def background(self):
        if self._background is None:
            return []
        out = [("constant", np.ones(len(self.x)), -np.inf)]
        if self._background == "linear":
            out.append(("slope", self.x - (self.x.max() + self.x.min()) / 2, -np.inf))
        return out

    def smoother(self, width: float):
        """Sparse matrix that smooths a curve on the axis by a Gaussian of this FWHM."""
        order = np.argsort(self.x, kind="stable")
        x = self.x[order]
        first = np.searchsorted(x, x - 2 * width)
        last = np.searchsorted(x, x + 2 * width, side="right")
        rows = np.repeat(np.arange(len(x)), last - first)
        columns = np.concatenate([np.arange(a, b) for a, b in zip(first, last)])
        weight = np.exp(-4 * np.log(2) * ((x[rows] - x[columns]) / width) ** 2)
        weight /= np.bincount(rows, weight)[rows]
        return sparse.csr_matrix((weight, (order[rows], order[columns])), (len(x), len(x)))

    def _built_operators(self, model) -> list:
        """(operator, adjoint) of ``_operators``, built once: they do not depend on the
        parameters."""
        if getattr(self, "_built", (None,))[0] is not model.hamiltonian:
            ops = [(op, op.conj().T) for op in self._operators(model)]
            self._built = model.hamiltonian, ops
        return self._built[1]

    def _profiles(self, energy, values, offset=0.0) -> np.ndarray:
        """Unit-area profile of each line on the data axis, shape (n, lines)."""
        shift, gamma = self._own(values, "shift"), self._own(values, "gamma")
        width = self._widths(energy + offset, values)
        distance = self.x[:, None] - (energy + offset + shift)[None, :]
        if np.ndim(width) == 0:
            return voigt(distance, float(width), gamma)
        if np.all(width > 3e-3 * gamma):
            return _profile(distance, width, gamma, gamma > 0)[0]
        return np.array([voigt(d, w, gamma) for d, w in zip(distance.T, width)]
                        ).reshape(len(energy), len(self.x)).T

    def _slopes(self, energy, values) -> np.ndarray:
        """d profile/d(line energy)."""
        h = 1e-4 * (np.min(self._widths(energy, values), initial=np.inf)
                    + self._own(values, "gamma")) if len(energy) else 1.0
        return (self._profiles(energy, values, h) - self._profiles(energy, values, -h)) / (2 * h)

    def _own_derivatives(self, values: dict, build: Callable) -> dict:
        """Central differences of ``build(values)`` with respect to the fitted widths and shift."""
        out = {}
        for name, (_, low, high) in self.parameters.items():
            value = values[name]
            h = 1e-6 * max(abs(value), self._step)
            up, down = min(value + h, high), max(value - h, low)
            out[name] = (build(values | {name: up}) - build(values | {name: down})) / (up - down)
        return out


@kind("optical-spectrum")
class OpticalSpectrum(_Spectrum):
    """Absorption or emission against energy at one temperature.

    energy : in ``unit``: "cm^-1", "nm" (vacuum), "nm_air", "THz", "meV", "K" or "GHz". signal : any
    unit. T : K. kind : "absorption" (absorbance or cross-section) or "emission" (photon rate).
    per : of an emission spectrum, what the signal is a density in: "cm^-1" (photons per
    wavenumber) or "axis" (per unit of the energies given, e.g. counts per nm, as most
    spectrometers record them), as in :func:`~starkfield.optical.emission_spectrum`. With ``A``
    the difference is up to the ratio of nu^2 between the lines; without it each line strength
    absorbs the factor.

    The strength of a line is not known from the levels. Without ``A``, each line from a thermally
    populated level (population at least ``populated`` of the largest) to a level in the range of
    the data has a strength of its own >= 0, solved for inside the fit; only the positions say
    something about the parameters. With ``A`` (intensity parameters A^lambda_tp, cm), the
    strengths follow from the states, with ``pol``, ``k``, ``n``, ``local`` as in
    :class:`~starkfield.optical.Transitions`, and one scale is fitted.

    initial : absorption only from this multiplet, or window (lo, hi) in cm^-1 above the ground
    state. upper : the emitting multiplet or window, required for emission.
    fwhm (Gaussian), gamma (Lorentzian), shift (added to all calculated energies, e.g. for the
    error of the free-ion energy of a multiplet) : in cm^-1; None fits them.
    background : None, "constant" or "linear". Stimulated emission is not subtracted from an
    absorption: with ``A`` that matters only for lines at energies of a few k_B T.
    """

    _per_datum = (*_Spectrum._per_datum, "per_axis")

    def __init__(self, energy, signal, T: float, sigma=None, *, unit: str = "cm^-1",
                 kind: str = "absorption", per: str = "cm^-1", initial=None, upper=None,
                 fwhm: float | None = None,
                 gamma: float | None = 0.0, shift: float | None = 0.0, A=None, pol="isotropic",
                 k=None, n: float = 1.0, local: str = "virtual", populated: float = 0.01,
                 background: str | None = None, name: str = "optical", priors=None):
        if kind not in ("absorption", "emission"):
            raise ValueError("kind must be 'absorption' or 'emission'")
        if (kind == "emission") != (upper is not None) or (kind == "emission" and initial):
            raise ValueError("emission needs upper= (the emitting multiplet or window); "
                             "absorption can take initial=")
        if not T > 0:
            raise ValueError("T must be positive (K)")
        if per not in ("cm^-1", "axis") or (per == "axis" and kind != "emission"):
            raise ValueError("per must be 'cm^-1' or, for emission, 'axis'")
        energy = np.asarray(energy, float)
        axis_units = ("cm^-1", "nm", "nm_air", "THz")
        x = (to_wavenumber(energy, unit) if unit in axis_units
             else energy * unit_factor(unit, "cm^-1"))
        self._spectrum(name, x, signal, sigma, background, A is not None, priors)
        self.per_axis = np.ones(len(x))             # |d nu/d(axis)| where the signal is per axis
        if per == "axis" and unit in axis_units:
            step = 1e-5 * np.abs(energy).max()
            ends = to_wavenumber(energy + step, unit), to_wavenumber(energy - step, unit)
            self.per_axis = np.abs(ends[0] - ends[1]) / (2 * step)
        elif per == "axis":
            self.per_axis *= unit_factor(unit, "cm^-1")
        self.notes.append(f"{name}: not in the model: hyperfine and exchange splittings of the "
                          "lines, and phonon or vibronic structure.")
        if unit in ("nm", "nm_air") and kind == "emission" and per == "cm^-1" and A is not None:
            self.notes.append(f"{name}: the signal is taken as photons per cm^-1; for a signal "
                              "per nm give per='axis'.")
        self.T, self.emission, self.window = float(T), kind == "emission", upper or initial
        self.A = None if A is None else dict(A)
        self.geometry, self.n, self.local = (pol, k), float(n), local
        self.populated = populated
        start = np.clip(4 * self._step, self._range / 200, self._range / 20)
        narrow = max(self._step / 2, self._range / 4000)
        self._width("fwhm", fwhm, start, narrow, self._range / 4)
        self._width("gamma", gamma, start / 4, 0.0 if fwhm is None or fwhm > 0 else narrow,
                    self._range / 4)
        self._width("shift", shift, 0.0, -min(200.0, self._range), min(200.0, self._range))
        if fwhm == 0 and gamma == 0:
            raise ValueError(f"{name}: a line needs a Gaussian or a Lorentzian width")

    def _widths(self, energy, values):
        return self._own(values, "fwhm")

    def _profiles(self, energy, values, offset=0.0) -> np.ndarray:
        return super()._profiles(energy, values, offset) * self.per_axis[:, None]

    def _operators(self, model) -> list:
        """sqrt-weighted operators whose squared matrix elements are the intensity."""
        if self.A is None:
            return []
        ion = model.ion
        electric = dipole_operator(ion, self.A, model.hamiltonian.group)
        magnetic = [(ion.operator("L" + a) + G_S * ion.operator("S" + a)).toarray() for a in "xyz"]
        f_local = float(local_field(self.n, self.local))
        length = self.n * _MD_LENGTH_CM
        geometry = _geometry(*self.geometry)
        if geometry is None:
            return ([f_local / np.sqrt(3) * d for d in electric]
                    + [length / np.sqrt(3) * m for m in magnetic])
        e, direction = geometry
        if direction is None:
            raise ValueError(f"{self.name}: give k, the magnetic-dipole amplitude depends on it")
        cross = np.cross(direction, e)
        op = (f_local * np.tensordot(e, electric, 1)
              + length * sum(c * m for c, m in zip(cross, magnetic)))
        # emission of a photon (k, E) has the conjugate amplitude of its absorption
        return [op.conj().T if self.emission else op]

    def _mask(self, model):
        if self.window is None:
            return None
        if isinstance(self.window, str):
            index = model.scheme.multiplet(self.window).indices
            level = np.repeat(np.arange(len(model.scheme)), model.scheme.degeneracy)
            return np.isin(level, index)
        lo, hi = self.window
        above = model.energies - model.energies.min()
        return (above >= lo) & (above <= hi)

    def curve(self, model, values: dict) -> Curve:
        shift = self._own(values, "shift")
        total = self._own(values, "fwhm") + self._own(values, "gamma")
        margin = 1.5 * total if self.A is None else 5 * total + 10 * self._own(values, "gamma")
        window = (max(self.x.min() - margin - shift, 1e-6), self.x.max() + margin - shift)
        self._off_degeneracy(model)
        mask = self._mask(model)
        self._say("no state in the window", None if mask is None or mask.any() else
                  f" {self.window} (cm^-1 above the ground state) at these parameters, so no "
                  "lines.")
        lines = _level_lines(model, self._built_operators(model), self.T, window,
                             -1 if self.emission else 1,
                             self.populated if self.A is None else 1e-6,
                             initial=mask, ensemble=mask if self.emission else None)
        power = 3 if self.emission else 1
        if self.A is None:
            weight, terms = lines.population, [f"line {i}->{f}" for i, f in
                                               zip(lines.initial, lines.final)]
        else:
            weight = lines.population * lines.strength * lines.energy**power
        profiles = self._profiles(lines.energy, values)
        extra = self.background()
        back = np.array([c for _, c, _ in extra]).reshape(len(extra), len(self.x)).T
        if self.A is None:
            columns = profiles * weight
        else:
            columns, terms = (profiles @ weight)[:, None], ["scale"]
        columns = np.hstack([columns, back])
        lower = np.r_[np.zeros(len(terms)), [lo for _, _, lo in extra]]
        terms = terms + [t for t, _, _ in extra]

        def derivative(c):
            de, dpop, ds = lines.derivative()
            slopes = self._slopes(lines.energy, values)
            if self.A is None:
                strength = c[:len(weight)]
                change = profiles @ (strength * dpop).T + slopes @ (strength * weight * de).T

                def build(v):
                    return self._profiles(lines.energy, v) @ (strength * weight)
            else:
                nu = lines.energy**power
                dw = (dpop * lines.strength * nu + lines.population * ds * nu
                      + weight * power * de / lines.energy)
                change = c[0] * (profiles @ dw.T + slopes @ (weight * de).T)

                def build(v):
                    return c[0] * (self._profiles(lines.energy, v) @ weight)
            return change, self._own_derivatives(values, build)

        return Curve(np.zeros(len(self.x)), columns, terms, lower, derivative,
                     [(float(e), int(i), int(f)) for e, i, f in
                      zip(lines.energy, lines.initial, lines.final)])


def _peak(x, y, noise, centre: float, reach: float, widest: float) -> tuple[float, float] | None:
    """(full width at half height, height) of the peak that stands at ``centre``; None if there
    is no clear one.

    reach : the highest point this close to the centre is the top of the peak. widest : wider
    peaks do not count; the baseline is the 10th percentile of the points this close to the top.
    On a side the peak ends where y falls below half height (noise: confirmed by the next point);
    a side that ends in the data or rises again before that is not used. A side that is much the
    wider (a line close by) counts as 1.5 times the other at most.
    """
    order = np.argsort(x, kind="stable")
    x, y, noise = x[order], y[order], np.broadcast_to(noise, len(x))[order]
    near = np.flatnonzero(np.abs(x - centre) <= reach)
    if not len(near):
        return None
    top = near[np.argmax(y[near])]
    base = np.percentile(y[np.abs(x - x[top]) <= widest], 10)
    height = y[top] - base
    if not height > 5 * noise[top]:
        return None
    half, sides = base + height / 2, []
    for step in (-1, 1):
        i, lowest = top + step, y[top]
        while 0 <= i < len(x):
            rise = max(4 * noise[i], 0.1 * height)
            if y[i] > y[top] + rise:        # the flank of something higher: no peak here
                return None
            if y[i] < half and (y[i] < half - 2 * noise[i] or not 0 <= i + step < len(x)
                                or y[i + step] < half):
                before = i - step
                part = (y[before] - half) / (y[before] - y[i]) if y[before] > y[i] else 0.0
                sides.append(abs(x[before] + part * (x[i] - x[before]) - x[top]))
                break
            if y[i] > lowest + rise:        # another line before the half height
                break
            lowest, i = min(lowest, y[i]), i + step
    if not sides:
        return None
    narrow = min(sides)
    width = narrow + min(max(sides), 1.5 * narrow)         # one side: twice that side
    spacing = float(np.median(np.diff(np.unique(x))))
    at_centre = abs(x[top] - centre) <= max(width / 2, 1.5 * spacing)
    return (float(width), float(height)) if at_centre and 0 < width <= widest else None


@kind("neutron-spectrum")
class NeutronSpectrum(_Spectrum):
    """Inelastic neutron intensity against energy transfer, as
    :meth:`starkfield.neutron.Neutron.spectrum` calculates it (dipole approximation).

    energy : transfer in ``unit`` ("meV", "cm^-1", "K", "THz", "GHz"); the widths and shifts
    given here are in the same unit, fitted ones come out in meV. intensity : in mb/sr/meV/ion with
    ``absolute=True``, else any unit (a scale is fitted). T : K. Ei : incident energy; None: the
    data are taken as already multiplied by k_i/k_f.
    Q : |Q| in 1/angstrom, or (Qmin, Qmax): the factors of the matrix elements are then averaged
    uniformly over the range. form_factor : an ion with tabulated <j0>, <j2>, or a function f(Q);
    default: the ion of the model if Q is not 0. msd : <u^2> in angstrom^2. direction : of Q in
    the crystal frame, None for a powder.

    resolution : Gaussian FWHM: a number, a table [(energy, FWHM), ...], a function of the energy
    transfer, or None to fit one width. gamma : Lorentzian FWHM, None to fit it.
    shift : of the energy zero, added to every line, the elastic one too; None to fit it.
    elastic : "exclude" drops the points within ``elastic_window`` of zero transfer (about
    ``shift`` if that is given); "fit" adds an elastic peak of free area and keeps them. The default
    window is two resolution widths plus gamma, more for a very strong peak, until a Gaussian tail
    is a tenth of the noise; without ``resolution`` the widths are not known yet, so the width at
    half height of the peak in the data is taken, if two starting widths are not more.
    elastic_shift : how far the elastic peak lies from ``shift``, for a
    pulse that is not symmetric; None to fit it; only with elastic="fit".
    background : None, "constant" or "linear".
    """

    def __init__(self, energy, intensity, T: float, sigma=None, *, unit: str = "meV",
                 Ei: float | None = None, Q=0.0, resolution=None, gamma: float | None = 0.0,
                 shift: float | None = 0.0, direction=None, form_factor=None, msd: float = 0.0,
                 absolute: bool = False, elastic: str = "exclude",
                 elastic_window: float | None = None, elastic_shift: float | None = 0.0,
                 background: str | None = None,
                 name: str = "neutron", priors=None):
        if not T > 0:
            raise ValueError("T must be positive (K)")
        if elastic not in ("exclude", "fit"):
            raise ValueError("elastic must be 'exclude' or 'fit'")
        if elastic == "exclude" and elastic_shift != 0:
            raise ValueError("elastic_shift is for elastic='fit'")
        f = unit_factor(unit, "meV")
        x = np.asarray(energy, float) * f
        self._spectrum(name, x, intensity, sigma, background, not absolute, priors)
        self.T, self.Ei = float(T), None if Ei is None else float(Ei) * f
        if self.Ei is not None and not x.max() < self.Ei:
            raise ValueError(f"{name}: energy transfers must be below Ei")
        self.direction = None if direction is None else _unit(direction)
        if direction is None:
            self.notes.append(f"{name}: no direction, so a powder average.")
        if np.ndim(Q) and np.shape(Q) != (2,):
            raise ValueError(f"{name}: Q is one number or a range (Qmin, Qmax)")
        Q = np.linspace(*Q, 21) if np.ndim(Q) else np.array([float(Q)])
        self.Q, self.form_factor, self.msd = Q, form_factor, float(msd)
        self._resolution = None
        start = np.clip(4 * self._step, self._range / 200, self._range / 20)
        narrow = max(self._step / 2, self._range / 4000)
        if callable(resolution):
            self._resolution = _Scaled(resolution, f)
        elif np.ndim(resolution) == 2:
            table = np.asarray(resolution, float)
            table = table[np.argsort(table[:, 0])] * f
            if table.shape[1] != 2 or not np.all(table[:, 1] > 0):
                raise ValueError(f"{name}: a resolution table has rows (energy, FWHM > 0)")
            self._resolution = _Table(table)
        else:
            self._width("fwhm", None if resolution is None else resolution * f, start, narrow,
                        self._range / 4)
        # a Gaussian width of zero leaves no profile without a Lorentzian one
        self._width("gamma", None if gamma is None else gamma * f, start / 4,
                    narrow if self._fixed.get("fwhm") == 0 else 0.0, self._range / 4)
        self._width("shift", None if shift is None else shift * f, 0.0, -self._range / 20,
                    self._range / 20)
        self.elastic, self._cut = elastic, None
        if elastic == "fit":
            self._width("elastic_shift", None if elastic_shift is None else elastic_shift * f, 0.0,
                        -self._range / 20, self._range / 20)
        if elastic == "exclude":
            now = {n: v[0] for n, v in self.parameters.items()}
            width = (float(np.max(self._widths(np.zeros(1), now)))
                     + self._own(now, "gamma"))
            window, reach = 2 * width if elastic_window is None else elastic_window * f, 2.0
            centre = self._fixed.get("shift", 0.0)
            how = ("as set" if elastic_window is not None else
                   "two widths of the resolution and line width")
            if elastic_window is None:
                noise = self.shape if self.known else self.noise()
                peak = _peak(self.x, self.y, noise, centre, max(window, 2 * self._step),
                             self._range / 4)
                if resolution is None:
                    how = "the default: no wider peak was found there in the data"
                if peak:
                    # r widths from its centre a Gaussian has fallen to 2^(-4 r^2) of its height:
                    # far enough for a tenth of the noise, and never less than two widths
                    reach = max(2.0, np.sqrt(np.log2(10 * peak[1] / np.median(noise))) / 2)
                    wide = peak[0] if resolution is None else width
                    if reach * wide > window and np.any(np.abs(self.x - centre) > reach * wide):
                        window = reach * wide
                        how = (f"{reach:.3g} times the "
                               + ("width at half height of the peak there in the data"
                                  if resolution is None else "width of the resolution and line")
                               + f", {wide / f:.3g} {unit}")
            keep = np.abs(self.x - centre) > window
            if not keep.all():
                self._cut = centre, window, reach, f, unit
                if not keep.any():
                    raise ValueError(f"{name}: all points lie in the elastic window")
                for attribute in self._per_datum:
                    setattr(self, attribute, getattr(self, attribute)[keep])
                around = f"the shift {shift:g}" if shift else "zero transfer"
                self.notes.append(f"{name}: {int((~keep).sum())} points within {window / f:.3g} "
                                  f"{unit} of {around} (elastic line) are left out; the window is "
                                  f"{how}. A crystal-field line inside it is lost with it.")
        if np.any(Q) and form_factor is None:
            self.notes.append(f"{name}: form factor of the ion of the model.")
        if self.Ei is None:
            self.notes.append(f"{name}: no Ei, so no factor k_f/k_i.")
        self.notes.append(f"{name}: not in the model: exchange (dispersion of the excitations) "
                          "and hyperfine splitting, phonon scattering and vibronic structure.")

    def after_fit(self, values: dict) -> list[str]:
        """A warning if points were cut and the fitted widths reach further than the window."""
        fitted = {f"{self.name}.fwhm", f"{self.name}.gamma"} & set(self.parameters)
        if self._cut is None or not fitted:
            return []
        centre, window, reach, f, unit = self._cut
        width = float(np.max(self._widths(np.zeros(1), values))) + self._own(values, "gamma")
        need = reach * width
        if (need <= max(window + self._step, 1.1 * window)
                or not np.any(np.abs(self.x - centre) < need)):
            return []
        cut, asked, full = (f"{v / f:.3g} {unit}" for v in (window, need, width))
        return [f"{self.name}: {cut} on each side of the elastic line were cut, "
                f"but the fitted width at half height, {full}, asks for {asked}: a tail of the "
                "elastic line may be left in the data and spoil the fit. If no crystal-field line "
                f"lies that close to it, set the elastic window to {asked} and fit again."]

    def beyond_elastic(self, values: dict) -> np.ndarray:
        """The points further than two widths from the elastic line."""
        at = self._own(values, "shift") + self._own(values, "elastic_shift")
        width = float(np.max(self._widths(np.zeros(1), values))) + self._own(values, "gamma")
        return np.abs(self.x - at) > 2 * width

    def _widths(self, energy, values):
        if self._resolution is None:
            return self._own(values, "fwhm")
        return self._resolution(np.asarray(energy, float))

    def _operators(self, model) -> list:
        """Operators whose squared matrix elements are |M_perp(Q)|^2, averaged over Q."""
        ion = model.ion
        name = self.form_factor
        if name is None and np.any(self.Q):
            name = ion.name
        factors = Neutron._weights(self.Q, name, self.msd).mean(axis=-1)
        w = np.array([[factors[0], 0], [0, 0]]) if len(factors) == 1 else \
            np.array([[factors[0], factors[1]], [factors[1], factors[2]]])
        value, vector = np.linalg.eigh(w)
        orbital = [ion.operator("L" + a) for a in "xyz"]
        moment = [o + G_S * ion.operator("S" + a) for o, a in zip(orbital, "xyz")]
        if self.direction is None:
            across, share = np.eye(3), 2 / 3
        else:
            across, share = np.linalg.svd(self.direction[None, :])[2][1:], 1.0
        out = []
        for e in across:
            m = sum(c * o for c, o in zip(e, moment) if c)
            l = sum(c * o for c, o in zip(e, orbital) if c)
            out += [np.sqrt(share * v) * (u[0] * m + u[1] * l)
                    for v, u in zip(value, vector.T) if v > 1e-14 * value.max()]
        return out

    def curve(self, model, values: dict) -> Curve:
        meV = MEV                                     # cm^-1 per meV
        shift = self._own(values, "shift")
        width = float(np.max(self._widths(self.x, values))) + self._own(values, "gamma")
        margin = 5 * width + 10 * self._own(values, "gamma")
        window = ((self.x.min() - margin - shift) * meV, (self.x.max() + margin - shift) * meV)
        self._off_degeneracy(model)
        lines = _level_lines(model, self._built_operators(model), self.T, window, 1, 1e-6)
        energy = lines.energy / meV
        inelastic = np.abs(energy) >= _ELASTIC
        energy = energy[inelastic]
        area = SIGMA_0 * lines.population[inelastic] * lines.strength[inelastic]
        kinematic = (np.ones(len(self.x)) if self.Ei is None
                     else np.sqrt((self.Ei - self.x) / self.Ei))[:, None]
        profiles = kinematic * self._profiles(energy, values)
        model_curve = profiles @ area

        def peak(v):                       # the elastic line stands at the zero of the energies
            width = float(np.max(self._widths(np.zeros(1), v)))
            at = self._own(v, "shift") + self._own(v, "elastic_shift")
            return kinematic[:, 0] * voigt(self.x - at, width, self._own(v, "gamma"))

        columns = [model_curve] if self.scale else []
        terms = ["scale"] if self.scale else []
        if self.elastic == "fit":
            columns.append(peak(values))
            terms.append("elastic")
        lower = [0.0] * len(terms)
        for term, column, low in self.background():
            columns.append(column)
            terms.append(term)
            lower.append(low)

        def derivative(c):
            de, dpop, ds = lines.derivative()
            de, dpop, ds = de[:, inelastic] / meV, dpop[:, inelastic], ds[:, inelastic]
            s = lines.strength[inelastic]
            da = SIGMA_0 * (dpop * s + lines.population[inelastic] * ds)
            scale = c[0] if self.scale else 1.0
            gamma, width = self._own(values, "gamma"), self._widths(energy, values)
            fitted = f"{self.name}.gamma" in self.parameters
            distance = self.x[:, None] - (energy + shift)[None, :]
            _, slopes, by_width, *by_gamma = _profile(distance, width, gamma,
                                                      fitted or gamma > 0, True)
            own = {"shift": slopes, "fwhm": by_width, "gamma": by_gamma[0] if fitted else None}
            if self._resolution is not None:            # the width follows the energy of the line
                h = 1e-4 * (np.min(width, initial=1.0) + gamma)
                change = (self._widths(energy + h, values) - self._widths(energy - h, values))
                slopes = slopes + by_width * change / (2 * h)
            slopes = kinematic * slopes
            change = scale * (profiles @ da.T + slopes @ (area * de).T)

            out = {n: scale * (kinematic * own[n.removeprefix(f"{self.name}.")]) @ area
                   for n in self.parameters if n != f"{self.name}.elastic_shift"}
            if self.elastic == "fit":
                line = self._own_derivatives(values, lambda v: c[terms.index("elastic")] * peak(v))
                out = {n: out.get(n, 0.0) + line[n] for n in self.parameters}
            return change, out

        return Curve(np.zeros(len(self.x)) if self.scale else model_curve,
                     np.array(columns).reshape(len(columns), len(self.x)).T, terms,
                     np.array(lower), derivative,
                     [(float(e), int(i), int(f)) for e, i, f in
                      zip(energy, lines.initial[inelastic], lines.final[inelastic])])


@dataclass(frozen=True)
class _Scaled:
    """A resolution function of another energy unit (a class, so that it can be pickled)."""

    function: Callable
    factor: float

    def __call__(self, energy):
        return np.array([self.function(e / self.factor) for e in np.atleast_1d(energy)]
                        ) * self.factor


@dataclass(frozen=True, eq=False)
class _Table:
    table: np.ndarray

    def __call__(self, energy):
        return np.interp(energy, *self.table.T)


# ------------------------------------------------------------------------------ bulk quantities

class _Bulk(DataSet):
    """A bulk quantity: along one direction of the field, or averaged over a powder.

    The powder grid chooses its own size, as in
    :func:`~starkfield.magnetism.powder_magnetization`: it is compared with finer ones at the first
    parameters and again whenever the low levels or the susceptibility have moved by more than 2 %,
    so also close to the solution of a fit, and refined until they differ by less than 0.05 sigma
    (and, where sigma is estimated, by less than 1e-4 of the largest value). ``quadrature=n``
    instead takes the fixed ``sphere_quadrature(n)``, halved, without any check.
    Of directions that the symmetry of the site makes equal only one is calculated. While a coarse
    refinement looks where a start leads (``rough``) the tolerance is 20 times larger; every
    chi2 that leaves it is calculated again on the checked grid.
    """

    _per_datum = (*DataSet._per_datum, "T")

    def _set_average(self, direction, quadrature, powder: bool = True):
        """powder: whether a missing direction means an average (not so for C in zero field)."""
        if quadrature is not None and not quadrature >= 1:
            raise ValueError(f"{self.name}: quadrature must be None or a positive number")
        self.directions = None if direction is None else _unit(direction)[None]
        self.quadrature = quadrature
        self._grid = None                   # (low levels, susceptibility, (n_theta, n_phi))
        self.floor = (0, 0)                 # fewest points; see fit.data, "one grid"
        self.rough = False                  # a larger tolerance, for coarse refinements
        if direction is None and powder:
            self.notes.append(f"{self.name}: no direction, so a powder average.")

    def _powder(self, low, average, strongest: float):
        """(directions, weights, values) of the field at these parameters. average(directions,
        weights) -> the calculated values; values is their result, None if it is still to be
        calculated. strongest: the largest field (T)."""
        if self.directions is not None:
            return self.directions, np.ones(1), None
        if self.quadrature is not None:
            directions, weights = sphere_quadrature(self.quadrature)
            upper = (directions[:, 2] > 1e-12) | ((np.abs(directions[:, 2]) <= 1e-12)
                                                  & (directions[:, 1] > 0))
            return directions[upper], 2 * weights[upper], None
        T = float(self.T.min())
        kT = K_B * T
        chi = _chi_tensor(low, T)
        axis, group = tuple(_powder_axis(chi)), low.model.hamiltonian.group
        levels, values = low.E[:16], None
        loose = _ROUGH if self.rough else 1.0
        if self._grid is None or _moved(self._grid[:2], levels, chi, kT,
                                               _ROUGH_MOVE if self.rough else 0.02):
            few = max(int(np.count_nonzero(low.E < 5 * kT)), min(4, len(low.E)))
            moment = max(np.abs(np.linalg.eigvalsh(z[:few, :few])).max() for z in low.Z)
            sigma = self.shape if self.known else self.noise() * self.factor
            largest = np.abs(self.y).max() or 1.0
            in_sigma = [0.0]

            def allowed(values):
                size = np.abs(values).max()
                unit = sigma * (size / largest if self.scale else 1.0)    # sigma of the model
                out = 0.05 * loose * unit
                if not self.known:
                    out = np.minimum(out, 1e-4 * loose * size)
                out = out + 1e-9 * size + 1e-300
                in_sigma[0] = float(np.max(out / np.maximum(unit, 1e-300)))
                return out

            grid, values, worst = _refined_grid(
                lambda *number: average(*_merged_grid(group, axis, *number)), allowed,
                2 * MU_B * strongest * moment / kT,
                self._grid[2] if self.rough and self._grid else None)
            if grid[0] < self.floor[0] or grid[1] < self.floor[1]:
                grid, values = (max(grid[0], self.floor[0]), max(grid[1], self.floor[1])), None
            self._grid = levels, chi, grid
            self._say("powder average not converged", None if worst <= 1 else (
                f": even {grid[0]} x {grid[1]} directions may be wrong by about "
                f"{worst * in_sigma[0]:.2g} sigma"
                + ("" if self.known else " (sigma guessed from the data)")
                + "; do not trust the errors of the parameters."))
        return (*_merged_grid(group, axis, *self._grid[2]), values)


def _chi_tensor(low, T: float) -> np.ndarray:
    """Zero-field susceptibility (3, 3) at T, in mu_B per tesla."""
    pairs = ((0, 1), (0, 2), (1, 2))
    n = np.vstack([np.eye(3), *((np.eye(3)[a] + np.eye(3)[b]) / np.sqrt(2) for a, b in pairs)])
    value = low.chi(n, np.array([T]))[0][0]
    out = np.diag(value[:3])
    for (a, b), v in zip(pairs, value[3:]):
        out[a, b] = out[b, a] = v - (value[a] + value[b]) / 2
    return out


def _moved(checked, levels, chi, kT: float, part: float = 0.02) -> bool:
    """True if the low levels or the susceptibility differ by more than ``part`` from the checked
    ones."""
    E, tensor = checked
    return (len(E) != len(levels) or bool(np.any(np.abs(levels - E) > part * (E + kT)))
            or bool(np.linalg.norm(chi - tensor) > part * np.linalg.norm(tensor)))


@kind("magnetization")
class Magnetization(_Bulk):
    """Magnetisation against field and temperature.

    B, T : one value or one per point. M : in ``unit``: "mu_B" (per ion), "emu/mol" (per mole of
    the ion), "emu/g" or "A m^2/kg" (with ``molar_mass``, g per mole of the ion). field_unit:
    "T", "mT", "Oe", "G". direction : of the field in the crystal frame, "x", "y", "z" or a vector,
    with M along it; None for a powder. quadrature : None, the powder grid refines itself until it
    is good to well below sigma (else the result warns); a number fixes it. scale : fit a factor
    (unknown amount of ions). chi0 : fit a linear term chi0 B (chi0 in mu_B per ion and tesla),
    e.g. for a diamagnetic holder.
    """

    _per_datum = (*_Bulk._per_datum, "B")

    def __init__(self, B, M, T, sigma=None, *, direction=None, unit: str = "mu_B",
                 field_unit: str = "T", molar_mass: float | None = None, scale: bool = False,
                 chi0: bool = False, quadrature: int | None = None, name: str = "magnetization",
                 priors=None):
        M = _column(M, f"{name}: M")
        if unit in ("emu/g", "A m^2/kg"):
            if not (molar_mass and molar_mass > 0):
                raise ValueError(f"{name}: M in {unit} needs molar_mass, g per mole of the ion")
            factor = molar_mass / _EMU_PER_MOL
        elif unit in ("mu_B", "emu/mol"):
            factor = 1.0 if unit == "mu_B" else 1 / _EMU_PER_MOL
        else:
            raise ValueError(f"unit must be 'mu_B', 'emu/mol', 'emu/g' or 'A m^2/kg', not {unit!r}")
        B = _column(_each(B, len(M), name, "fields"), f"{name}: B") * _lookup(_FIELD, field_unit)
        T = _temperatures(_each(T, len(M), name, "temperatures"), name)
        super().__init__(name, M * factor, sigma, per_data=factor, axis=B, series=T, scale=scale,
                         priors=priors)
        self.B, self.T, self.chi0 = B, T, chi0
        self._set_average(direction, quadrature)
        self.notes.append(f"{name}: not in the model: exchange (molecular field) between the ions"
                          + (" and demagnetisation." if chi0 else ", demagnetisation and, without "
                             "chi0=True, diamagnetic and sample-holder signals."))

    def background(self):
        return [("chi0", self.B.copy(), -np.inf)] if self.chi0 else []

    def physics(self, model, values):
        low = model.low(max(3000.0, 30 * K_B * self.T.max()))
        B, iB = np.unique(self.B, return_inverse=True)
        T, iT = np.unique(self.T, return_inverse=True)
        wanted = np.zeros((len(T), len(B)), bool)
        wanted[iT, iB] = True

        def evaluate(directions, weights, derivative=False):
            return low.moment(B, directions, weights, T, derivative, wanted)[derivative][iT, iB]

        directions, weights, value = self._powder(low, evaluate, np.abs(B).max())
        if value is None:
            value = evaluate(directions, weights)
        return value, lambda: evaluate(directions, weights, True)


@kind("susceptibility")
class Susceptibility(_Bulk):
    """Molar susceptibility against temperature.

    chi : ``quantity`` "chi", "chiT" or "inverse" (1/chi), in the units that belong to ``unit``:
    "emu/mol" (cm^3/mol) or "m^3/mol", per mole of the ion. field : the applied field in
    ``field_unit``: M/H is then calculated; 0 gives the zero-field derivative. direction,
    quadrature : as for :class:`Magnetization` (a powder in zero field needs no grid). scale : fit
    a factor. chi0 : fit a constant term (emu/mol, whatever ``unit`` says).

    1/chi is turned into chi before the fit (sigma to first order, sigma chi^2); an unknown sigma
    is taken as constant in the quantity that was given.
    """

    def __init__(self, T, chi, sigma=None, *, quantity: str = "chi", unit: str = "emu/mol",
                 direction=None, field: float = 0.0, field_unit: str = "T", scale: bool = False,
                 chi0: bool = False, quadrature: int | None = None, name: str = "susceptibility",
                 priors=None):
        data = _column(chi, f"{name}: chi")
        T = _temperatures(_each(T, len(data), name, "temperatures"), name)
        per = _lookup(_CHI, unit)
        if quantity == "chi":
            y, factor = data * per, per
        elif quantity == "chiT":
            y, factor = data * per / T, per / T
        elif quantity == "inverse":
            if np.any(data == 0):
                raise ValueError(f"{name}: 1/chi must not be 0")
            y, factor = per / data, per / data**2
        else:
            raise ValueError("quantity must be 'chi', 'chiT' or 'inverse'")
        super().__init__(name, y, sigma, per_data=factor, axis=T, scale=scale, priors=priors)
        self.T, self.chi0, self.quantity, self.per = T, chi0, quantity, per
        self.field = float(field) * _lookup(_FIELD, field_unit)
        self._set_average(direction, quadrature)
        if not self.field:
            self.notes.append(f"{name}: field 0, so the zero-field derivative dM/dH.")
        self.notes.append(f"{name}: not in the model: exchange (molecular field) between the ions"
                          + (" and demagnetisation." if chi0 else ", demagnetisation and, without "
                             "chi0=True, diamagnetic and sample-holder signals."))

    def to_data(self, values):
        if self.quantity == "chiT":
            return values * self.T / self.per
        if self.quantity == "inverse":
            with np.errstate(divide="ignore"):
                return self.per / values
        return values / self.per

    def background(self):
        return [("chi0", np.ones(len(self.T)), -np.inf)] if self.chi0 else []

    def physics(self, model, values):
        low = model.low(max(3000.0, 30 * K_B * self.T.max()))
        temperatures, which = np.unique(self.T, return_inverse=True)
        if not self.field:
            # the response is linear: the three axes give the powder average exactly
            n = np.eye(3) if self.directions is None else self.directions

            def linear(derivative):
                value = low.chi(n, temperatures, derivative)[derivative]
                return _MOLAR * np.einsum("td...->t...", value)[which] / len(n)

            return linear(False), lambda: linear(True)

        def evaluate(directions, weights, derivative=False):
            value = low.moment(np.array([self.field]), directions, weights, temperatures,
                               derivative)[derivative]
            return _MOLAR * value[which, 0] / self.field

        directions, weights, value = self._powder(low, evaluate, abs(self.field))
        if value is None:
            value = evaluate(directions, weights)
        return value, lambda: evaluate(directions, weights, True)


@kind("heat-capacity")
class HeatCapacity(_Bulk):
    """Heat capacity against temperature, per mole of the ion.

    C : in ``unit``: "J/(mol K)" or "mJ/(mol K)". lattice : True or a tuple of "T", "T3": fit
    a T + b T^3 (a, b >= 0, in J/(mol K^2) and J/(mol K^4)) for the lattice and electrons; a
    low-temperature form only. field, direction : an applied field (tesla by default); None as
    direction averages over a powder, with ``quadrature`` as for :class:`Magnetization`.
    """

    def __init__(self, T, C, sigma=None, *, unit: str = "J/(mol K)", lattice=False,
                 field: float = 0.0, field_unit: str = "T", direction=None, scale: bool = False,
                 quadrature: int | None = None, name: str = "heat_capacity", priors=None):
        data = _column(C, f"{name}: C")
        T = _temperatures(_each(T, len(data), name, "temperatures"), name)
        factor = _lookup(_HEAT, unit)
        super().__init__(name, data * factor, sigma, per_data=factor, axis=T, scale=scale,
                         priors=priors)
        self.T = T
        self.lattice = ("T", "T3") if lattice is True else tuple(lattice or ())
        if set(self.lattice) - {"T", "T3"}:
            raise ValueError("lattice must be True, False or a tuple of 'T' and 'T3'")
        self.field = float(field) * _lookup(_FIELD, field_unit)
        self._set_average(direction, quadrature, bool(self.field))
        self.notes.append(f"{name}: not in the model: the nuclear (hyperfine) heat capacity and "
                          "exchange between the ions" + ("." if self.lattice else ", nor, without "
                          "lattice=, the heat capacity of the lattice and electrons."))

    def background(self):
        return [(t, self.T ** (1 if t == "T" else 3), 0.0) for t in self.lattice]

    def physics(self, model, values):
        low = model.low(max(3000.0, 30 * K_B * self.T.max()))
        temperatures, which = np.unique(self.T, return_inverse=True)
        beta = 1 / (K_B * temperatures)[:, None, None]                  # (T, 1, 1)
        R = N_A * K_B_SI

        def statistics(energies):
            """p, <E>, (E - <E>)^2 and its mean for energies (fields, states), (T, fields, .)."""
            energies = energies - energies.min(axis=1, keepdims=True)
            p = np.exp(-beta * energies[None])
            p /= p.sum(axis=2, keepdims=True)
            mean = np.sum(p * energies, axis=2, keepdims=True)
            spread = (energies - mean) ** 2
            return energies, p, mean, spread, np.sum(p * spread, axis=2, keepdims=True)

        def capacity(energies, weights):
            variance = statistics(energies)[4]
            return R * ((beta**2 * variance)[:, :, 0] @ weights)

        def slope(energies, de, weights):
            """d C/dp (T, p) from the derivatives de (fields, p, states) of the energies."""
            energies, p, mean, spread, variance = statistics(energies)
            total = 0.0
            for d, e, w, pt, m, s, v in zip(de, energies, weights, p.swapaxes(0, 1),
                                            mean.swapaxes(0, 1), spread.swapaxes(0, 1),
                                            variance.swapaxes(0, 1)):
                dmean_p = pt @ d.T                                      # <dE>, (T, p)
                dp = -beta[:, 0] [:, :, None] * pt[:, None, :] * (d[None] - dmean_p[:, :, None])
                dvar = (2 * np.einsum("tk,tk,pk->tp", pt, e - m, d)
                        + np.einsum("tpk,tk->tp", dp, s - v))
                total = total + w * R * beta[:, 0]**2 * dvar
            return total

        if not self.field:
            value = capacity(low.E[None], np.ones(1))
            return value[which], lambda: slope(low.E[None], low.dE[None], np.ones(1))[which]

        def chunks(directions, weights):
            for start in range(0, len(directions), _CHUNK):
                part = slice(start, start + _CHUNK)
                yield self.field * directions[part], weights[part]

        def evaluate(directions, weights):
            return sum(capacity(np.linalg.eigvalsh(low.hamiltonian(B)), w)
                       for B, w in chunks(directions, weights))[which]

        def derivative(directions, weights):
            total = 0.0
            for B, w in chunks(directions, weights):
                energies, vectors = np.linalg.eigh(low.hamiltonian(B))
                de = np.array([np.einsum("ik,pij,jk->pk", v.conj(), low.dhamiltonian(b), v,
                                         optimize=True).real for b, v in zip(B, vectors)])
                total = total + slope(energies, de, w)
            return total[which]

        directions, weights, value = self._powder(low, evaluate, abs(self.field))
        if value is None:
            value = evaluate(directions, weights)
        return value, lambda: derivative(directions, weights)


# ------------------------------------------------------------------------------ resonance

@kind("g-values")
class GValues(DataSet):
    """|g| of one doublet against the direction of the field.

    values : |g|; directions : "x", "y", "z" or vectors, one per value. level : number of the
    doublet by energy (0 = ground state) or (multiplet, number inside it). The number is the place
    in the order of the energies at the parameters of each step. Where that level is not a doublet
    (a singlet of a non-Kramers ion, at parameters on the way) the doublet nearest to it in energy
    is taken; the result says so if this holds at the solution.
    A site without any doublet raises ``ValueError``: an even number of electrons and a group
    without two-dimensional representations (as C2v or no group), or a cubic site where all levels
    are four-fold (Cr3+ in Oh).

    A quasi-doublet (two singlets close in energy, as Tb3+ or Ho3+ often have) is not supported:
    give its splitting with :class:`Levels`, and its moment with magnetisation or EPR data.
    """

    _per_datum = (*DataSet._per_datum, "directions")

    def __init__(self, values, directions, sigma=None, *, level=0, name: str = "g", priors=None):
        values = _column(np.atleast_1d(values), f"{name}: g")
        super().__init__(name, np.abs(values), sigma, priors=priors)
        self.directions = _directions(directions, len(values), name)
        self.level = level
        self.guess = 0.1
        self.notes.append(f"{name}: not in the model: exchange and hyperfine terms.")

    def _doublet(self, model) -> int:
        """The level that is compared."""
        scheme = model.scheme
        if isinstance(self.level, (tuple, list)):
            multiplet = scheme.multiplet(self.level[0])
            index, number = list(multiplet.indices), self.level[1]
            states = int(sum(scheme.degeneracy[i] for i in index))
        else:
            index, number = list(range(len(scheme))), self.level
            states = int(scheme.degeneracy.sum())
        if not -states <= number < states:
            raise ValueError(f"{self.name}: there is no level {self.level}")
        # fewer levels than usual where levels coincide
        asked = index[min(max(number + len(index) if number < 0 else number, 0), len(index) - 1)]
        doublets = np.flatnonzero(scheme.degeneracy == 2)
        energies = scheme.energies
        if not len(doublets) and model.ion.n % 2:
            raise ValueError(
                f"{self.name}: no level of {model.ion.name} is a doublet: on this cubic site all "
                "are four-fold, and a four-fold level has no single |g| per direction. Give "
                "magnetisation or EPR data instead.")
        if not len(doublets):           # levels go by irreps: the same at all parameters
            group = model.hamiltonian.group.name if model.hamiltonian.group else "none"
            raise ValueError(
                f"{self.name}: no level of {model.ion.name} is a doublet by symmetry: it has an "
                f"even number of electrons and the site (group {group}) has no two-dimensional "
                "representation, so |g| of one level is not defined. For an axial or cubic crystal "
                "field give the Hamiltonian its point group. A quasi-doublet is not supported: "
                "give its splitting with Levels and its moment with magnetisation or EPR data.")
        used = int(doublets[np.argmin(np.abs(energies[doublets] - energies[asked]))])
        text = None
        if used != asked or not -len(index) <= number < len(index):
            text = (f" {self.level} is not a doublet at these parameters; the doublet nearest in "
                    f"energy, number {used} by energy, is compared.")
        self._say("level", text)
        return used

    def physics(self, model, values):
        level = self._doublet(model)
        n = self.directions
        start = int(model.scheme.degeneracy[:level].sum())
        low = model.low(model.energies[start] - model.energies.min() + 1.0)
        pair = slice(start, start + 2)

        def traceless(z):
            return z - np.trace(z, axis1=-2, axis2=-1)[..., None, None] / 2 * np.eye(2)

        t = traceless(low.Z[:, pair, pair])
        tensor = 2 * np.einsum("aij,bji->ab", t, t).real
        g = np.sqrt(np.clip(np.einsum("na,ab,nb->n", n, tensor, n), 0, None))

        def derivative():
            dt = traceless(low.dZ[:, :, pair, pair])
            half = 2 * np.einsum("paij,bji->pab", dt, t).real
            change = half + half.swapaxes(1, 2)
            return (np.einsum("na,pab,nb->np", n, change, n, optimize=True)
                    / (2 * np.maximum(g, 1e-9))[:, None])

        return g, derivative


@kind("resonance-fields")
class ResonanceFields(DataSet):
    """EPR line fields against the direction of the field, at one microwave frequency.

    fields : resonance fields in ``unit`` ("T", "mT", "G", "Oe"). directions : of B, one per field
    or one for all. frequency : GHz. T : K. Each observed field is compared with the nearest
    calculated resonance (:func:`~starkfield.epr.resonance_fields`) whose intensity is at least
    1e-3 of the strongest in that direction; a field without any counts as ``b_max`` (default 1.5
    times the largest observed field + 0.2 T). The states from the ground
    state up to the next gap between levels above 3000 cm^-1 are diagonalised in the field, the
    others act on them in second order, as for the bulk kinds.
    """

    _per_datum = (*DataSet._per_datum, "directions")

    def __init__(self, fields, directions, frequency: float, T: float, sigma=None, *,
                 unit: str = "T", b_max: float | None = None, name: str = "epr", priors=None):
        f = _lookup(_FIELD, unit)
        fields = _column(np.atleast_1d(fields), f"{name}: the fields") * f
        super().__init__(name, fields, sigma, per_data=f, priors=priors)
        self.directions = _directions(directions, len(fields), name)
        if not (frequency > 0 and T > 0):
            raise ValueError(f"{name}: frequency (GHz) and T (K) must be positive")
        self.frequency, self.T = float(frequency), float(T)
        self.b_max = 1.5 * fields.max() + 0.2 if b_max is None else float(b_max) * f
        self.guess = 0.002 / f
        self.notes.append(f"{name}: not in the model: hyperfine splitting, exchange and dipolar "
                          "fields between the ions, demagnetisation.")

    def physics(self, model, values):
        low = model.low(3000.0)       # the states above act in second order, see ._model
        symmetric = (low.T + low.T.swapaxes(0, 1)) / 2
        system = SpinSystem(np.diag(low.E) / GHZ, [MU_B * z / GHZ for z in low.Z],
                            None if low.complete else -MU_B**2 * symmetric / GHZ)
        unique, which = np.unique(self.directions.round(12), axis=0, return_inverse=True)
        pattern = rotation_pattern(system, self.frequency, unique, self.b_max, T=self.T).resonances
        chosen = []
        for observed, k in zip(self.y, np.ravel(which)):
            strongest = max((line.intensity for line in pattern[k]), default=0.0)
            near = [line for line in pattern[k] if line.intensity > 1e-3 * strongest]
            chosen.append(min(near, key=lambda line: abs(line.B - observed), default=None))
        out = np.array([self.b_max if line is None else line.B for line in chosen])

        def derivative():
            rows = np.zeros((len(out), len(model.names)))
            for i, (line, n) in enumerate(zip(chosen, self.directions)):
                if line is None or abs(line.slope * GHZ) < 1e-6:
                    continue
                v = np.linalg.eigh(low.hamiltonian(line.B * n[None])[0])[1]
                change = low.dhamiltonian(line.B * n)
                lower, upper = (np.einsum("i,pij,j->p", v[:, k].conj(), change, v[:, k]).real
                                for k in (line.lower, line.upper))
                rows[i] = -(upper - lower) / (line.slope * GHZ)
            return rows

        return out, derivative


# ------------------------------------------------------------------------------ input

def _column(values, what: str, n: int | None = None) -> np.ndarray:
    out = np.array(values, float)
    if out.ndim != 1 or not len(out) or (n is not None and len(out) != n):
        raise ValueError(f"{what} must be a list of numbers"
                         + (f" of length {n}" if n is not None else ""))
    if not np.isfinite(out).all():
        raise ValueError(f"{what} must be finite; mask missing points before the fit")
    return out


def _each(values, n: int, name: str, what: str) -> np.ndarray:
    """``values`` for each of ``n`` data, given as one number or one per datum."""
    out = np.asarray(values, float)
    if out.ndim > 1:
        raise ValueError(f"'{name}': the {what} must be one list of numbers, not a table")
    if out.ndim and len(out) not in (1, n):
        raise ValueError(f"'{name}': {len(out)} {what} but {n} value{'s' * (n != 1)}")
    return np.broadcast_to(out, n)


def _temperatures(T, name: str) -> np.ndarray:
    T = _column(T, f"{name}: T")
    if not np.all(T > 0):
        raise ValueError(f"{name}: T must be positive (K)")
    return T


def _lookup(table: dict, unit: str) -> float:
    if unit not in table:
        raise ValueError(f"unknown unit {unit!r}; use one of {', '.join(table)}")
    return table[unit]


def _unit(direction) -> np.ndarray:
    n = finite_vector(_AXES.get(direction, direction) if isinstance(direction, str)
                      else direction, "direction", nonzero=True)
    return n / np.linalg.norm(n)


def _directions(directions, n: int, name: str) -> np.ndarray:
    """(n, 3) unit vectors from one direction or one per datum."""
    if isinstance(directions, str) or np.ndim(directions[0]) == 0 and not isinstance(
            directions[0], str):
        directions = [directions] * n
    if len(directions) != n:
        raise ValueError(f"'{name}': {len(directions)} direction{'s' * (len(directions) != 1)} "
                         f"but {n} value{'s' * (n != 1)}; give one direction or one per value")
    return np.array([_unit(d) for d in directions])
