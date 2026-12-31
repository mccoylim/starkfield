# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""Fits of optical intensity maps against magnetic field or field angle, jointly with levels.

For every field B in the crystal frame the states of the two manifolds of a transition follow from

    H(B) = H_0 + mu_B B.(k L + g_s S) - (e^2 <r^2> / 12 m_e) B^2 sum_i P2(cos(B, r_i)) + H_nuclear
           + mu_B B_ex.X

(isotropic diamagnetic shift dropped, k = k_par along z and k_perp along x and y). The Zeeman term
is diagonalised inside a manifold; all other levels act in second order (van Vleck). H_nuclear, see
:mod:`starkfield.hyperfine`, acts between the electronic states of a few neighbouring levels.

**Exchange field.** In a magnetically ordered crystal an ion sees a constant molecular field B_ex
besides the applied one. X = k L + g_s S (``exchange="moment"``: it acts on the moment like the
applied field, as in :func:`~starkfield.magnetism.susceptibility` and in eq. 6 of Hiraishi et al.,
arXiv:2511.07747) or X = g_s S (``"spin"``: Heisenberg exchange acts on the spin only, so the
splittings of two J multiplets change by different factors; inside a free multiplet "spin" is
g_s (g_J - 1) / ((g_s - 1) g_J) times "moment"). B_ex makes no diamagnetic shift and does not act
on the nuclei. It is not self-consistent: it depends neither on the applied field nor on the
temperature, and in a rotation it stays fixed in the crystal frame, which holds only while the
ordered moments do not turn.

What the data cannot tell apart:

- One sublattice, B along B_ex, ``"moment"``: only B + B_ex enters, so B_ex along the field and
  ``B0`` (= -B_ex / scale) are one parameter. Only the diamagnetic and nuclear Zeeman terms, which
  are weak, see the difference. With ``"spin"`` they differ as far as the two levels of a line
  have different ratios of spin and moment.
- Two sublattices on identical sites with opposite B_ex: exchanging them changes nothing, so the
  sign of B_ex is not determined.
- A free operator W turns with a symmetry operation of the site. If it leaves the applied field
  unchanged, B_ex and its image give the same map (e.g. either sign of B_ex perpendicular to B on
  a twofold axis).

**A small fitted exchange field is not a detection.** Near B_ex = 0 chi2 is often not a parabola.
With free operators it can have a cusp with its maximum at 0, where a small B_ex brings in parts of
W that the data leave open at B_ex = 0: two opposite sublattices, a spectrum at B = 0, or B_ex
across a symmetry axis that holds B. Noise alone then gives a field with a small error bar. In 200
simulations without exchange of two sublattices with free operators, 15 % gave a field above 3
error bars and 17.5 % a rise of chi2 above 9 in the fit without it (0.27 % for a parabola), and
:func:`~starkfield.fit.uncertainty.profile`, which steps outwards, can jump over the cusp. To
decide, compare that rise with those for data simulated without exchange: add noise like that of
the data to ``report().model`` of the fit without it, fit with and without, and repeat. The fit
warns if setting a free exchange component to 0 raises chi2 by less than 25 times chi2 per point.

**Intensities.** The transition operator between a group of initial and a group of final zero-field
levels is unknown, so a line a -> b has the intensity p_a sum_c |<b|D_c|a>|^2 = p_a u^+ W u, with
u_ts = <b|t><s|a> the overlaps with the zero-field states and W a positive-semidefinite matrix (sum
over the unresolved channels c). It holds for electric, magnetic and mixed dipoles and any
polarisation. W, a polynomial background and an optional gain per field are found inside each
evaluation (variable projection). For fixed other parameters W solves a convex problem, and the
report gives its duality gap (not with free gains or a nonlinear detector: then W is a stationary
point).

**Selection rules.** With ``Transition(..., rule="electric")`` or ``"magnetic"`` the operator is
D = e.T, with e the field vector of the light in the crystal frame (R^T e on site R; e* for
emission, as a photon e is emitted with the amplitude <b|e*.T|a>) and T a vector operator of
the ion that the site group leaves invariant, U(g) T_a U(g)^+ = sum_b R_ba T_b (R = g, or
det(g) g for a magnetic dipole). The numbers <t|e.T|s> then fill a space of dimension n <= n_t n_s,
taken from the projector on the invariant T. With Q an orthonormal basis of their conjugates,
W = Q w Q^+ with w >= 0 of order n: u is replaced by Q^+ u and the problem stays convex. Several
light vectors span the sum of their spaces, so W may have cross terms that the light does not have:
a superset, which costs precision, not correctness.

The rule is that of the zero-field group of the Hamiltonian; with None or C1 a rule is refused. It
acts on the operator between the zero-field states of the two groups of a transition. A field that
lowers the symmetry mixes zero-field states, so a line that is forbidden at zero field gains
intensity only from the levels that are in those groups. A line forbidden for its own groups is
refused, although a field may show it: add the levels that it borrows from. That is checked at the
start values. Levels are counted by energy, so where two cross during a fit, "level i" changes its
symmetry: chi2 jumps, and a line that is then forbidden has no intensity (the result warns).

**Uncertainties.** The Jacobian is dr/dx at fixed W with every change that W, background and gains
can imitate projected out, W keeping its rank. So (J^T J)^-1 is the block for x of the covariance
of the joint fit of x, W, background and gains, and J^T r is the exact gradient. The numbers of
independent intensities, background coefficients and gains are ``n_offsets`` and reduce the degrees
of freedom. A combination of intensities counts if changing it by the size of W changes chi2 by
more than chi2 per pixel, whatever the scale of the sigmas.

**Correlated pixels.** The errors are right only if ``sigma`` and ``correlation`` of the map
describe its noise. The noise is assumed Gaussian, independent between fields, with correlation
rho^|i-j| between pixels i and j of one spectrum. Each residual is replaced by the part that its
neighbour does not predict, (r_i - rho r_{i-1}) / sqrt(1 - rho^2), or with rho^k if the last valid
pixel is k steps away. This makes N pixels N independent data. A smooth line shape then counts as
if there were only N (1 - rho)/(1 + rho) independent pixels. The fit warns if the remaining
residuals of neighbours are correlated: rho is wrong, or the model is incomplete.

**Limits.** The factor nu of absorption, nu^3 of emission, and stimulated emission are left out.
They are constant over a narrow window at an energy far above k_B T; the fit warns otherwise. W has
N^2 real numbers for N pairs of states. Time reversal leaves N(N + 1)/2 if the light is linearly
polarised or unpolarised and the transition purely electric or purely magnetic dipole. This is not
used: the surplus numbers cost precision, not correctness. There is no dark offset in transmission,
and no gain together with a saturating detector.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import wofz

from ..constants import K_B
from ..field import unit_factor
from ..hamiltonian import Hamiltonian
from ..hyperfine import _NO_LATTICE, Isotope, _open_shell_only, isotope
from ..optical import to_wavenumber
from ..radial import radial_integrals
from ._core import Problem, search
from ._field_states import _TENSOR, _electronuclear, _Ion, _Side, _ZeroField
from .intensity import _by_block, _features, _hermitian_basis, _psd_gap, _solve_psd, _tangent
from .levels import LevelFit
from .result import FitResult, analyse

log = logging.getLogger(__name__)

__all__ = ["FieldMap", "Transition", "GValue", "Gap", "InFieldFit", "MapReport"]

_FIELD_UNITS = {"T": 1.0, "mT": 1e-3, "G": 1e-4, "rad": 1.0, "deg": math.pi / 180}
_ORBITAL = ("k_par", "k_perp")
_NONE = Isotope("no nuclear spin", 0.0, 0.0)
#: Bounds that hold without being asked for.
_LIMITS = {"gauss": (0, np.inf), "lorentz": (0, np.inf), "strain": (0, np.inf), "T": (1e-3, np.inf),
           "pumping": (0, 1), "saturation": (1e-12, np.inf), "abundance": (0, np.inf),
           "weight": (0, np.inf), "r3": (0, np.inf)}
_STEP = 1e-4                    # step of the central differences, see _Problem.jacobian


# ------------------------------------------------------------------------------ input

@dataclass(frozen=True)
class Transition:
    """Lines between two groups of zero-field levels.

    initial, final : (multiplet, levels), e.g. ``("4I15/2", 0)`` or ``("4I13/2", [0, 1])``. Levels
        count from 0 by energy inside the multiplet; several levels share one transition operator,
        which is needed if the field mixes them. A tuple of labels joins multiplets that overlap in
        energy; None instead of a label means all states of the ion.
    intensity : ``"operator"`` (fitted, see the module), ``"md"`` (magnetic dipole with calculated
        relative intensities and one fitted scale) or ``"uniform"`` (equal for all orthogonal pairs
        of zero-field states, one fitted scale). For ``"md"`` a line counts with the fraction of
        its states that lies in the two groups, so include the levels that the field mixes.
    polarization : for ``"md"``, the magnetic-field vectors of the light in the crystal frame,
        whose intensities are added; default x, y and z (unpolarised, isotropic). For emission too
        it is the field of the photon, which matters if it is complex (circular light).
    rule : for ``"operator"`` only, ``"electric"`` or ``"magnetic"`` dipole: the fitted operator
        obeys the selection rule of the site group, that of the Hamiltonian (see the module), which
        must not be None or C1. ``polarization`` then holds the magnetic- or electric-field vectors
        of the light (default x, y and z): those of the photon absorbed or emitted, also if they are
        complex (circular light). A line that the rule forbids on every site at the start values
        raises ValueError in :class:`InFieldFit`. Default None: no rule, as needed for a transition
        that is both electric and magnetic.
    """

    initial: tuple
    final: tuple
    intensity: str = "operator"
    polarization: Sequence | None = None
    rule: str | None = None

    def __post_init__(self):
        if self.intensity not in ("operator", "md", "uniform"):
            raise ValueError("intensity must be 'operator', 'md' or 'uniform'")
        if self.rule not in (None, "electric", "magnetic"):
            raise ValueError("rule must be None, 'electric' or 'magnetic'")
        if self.rule and self.intensity != "operator":
            raise ValueError("a rule needs intensity='operator'")
        for name in ("initial", "final"):
            multiplet, levels = getattr(self, name)
            object.__setattr__(self, name, (multiplet, _indices(levels)))
        vectors = np.atleast_2d(np.eye(3) if self.polarization is None
                                else np.asarray(self.polarization, complex))
        length = np.linalg.norm(vectors, axis=-1, keepdims=True)
        if vectors.shape[1:] != (3,) or not np.all(length > 0):
            raise ValueError("polarization must be non-zero vectors of three components")
        object.__setattr__(self, "polarization", vectors / length)


@dataclass(frozen=True)
class GValue:
    """Measured |g| of a doublet ``level`` = (multiplet, index), for a field along ``direction``."""

    level: tuple
    direction: Sequence[float]
    value: float
    sigma: float


@dataclass(frozen=True)
class Gap:
    """Measured energy difference E_upper - E_lower (cm^-1) of two zero-field levels."""

    lower: tuple
    upper: tuple
    value: float
    sigma: float


_DOUBT = ("the default sigma is unreliable: lines too narrow or strong for it, or a smoothed or "
          "resampled spectrum. Give sigma.")


def _difference_noise(y: np.ndarray, order: int, rho: float) -> float:
    """Noise from the differences of this order along axis 0, for AR(1) noise of correlation rho."""
    d = np.diff(y, n=order, axis=0)
    c = np.array([(-1) ** i * math.comb(order, i) for i in range(order + 1)])
    lag = np.abs(np.subtract.outer(np.arange(order + 1), np.arange(order + 1)))
    spread = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))               # 1.4826 MAD: normal
    largest = np.abs(y[np.isfinite(y)]).max(initial=0)
    if spread <= 1e-12 * largest:      # round-off of exact zeros, as after linear interpolation
        return 0.0
    return float(spread / math.sqrt(c @ rho**lag @ c))


@dataclass(eq=False)
class FieldMap:
    """Intensity against photon energy and field (or field angle).

    Parameters
    ----------
    spectral : n_nu positions in ``unit``: "cm^-1", "GHz", "THz", "meV", "nm" (vacuum), "nm_air".
        Only differences matter unless ``absolute``, so a detuning axis is allowed.
    field : n_B field values in ``field_unit`` "T", "mT" or "G"; for a rotation angles in "rad" or
        "deg".
    intensity : shape (n_nu, n_B); nan for pixels to leave out.
    transitions : one :class:`Transition` or several.
    name : prefix of the parameters of this map.
    scan : ``"field"``, or ``"theta"`` / ``"phi"`` if that polar angle of the field is scanned.
    direction : (theta, phi) in radians, or a 3-vector, of the field in the crystal frame; for a
        rotation the direction at angle zero.
    sites : 3 x 3 rotations R of sites that are symmetry images of the first one: the field acts on
        site R as R^T B does on the first. Default: one site. An improper operation counts as
        its proper part -R, because fields and magnetic moments are axial vectors: an inversion
        image responds like the original. A rotation about any other axis is a
        ``"phi"`` scan with sites=[R], R turning the crystal into the frame of the rotation.
    shared_operator : all sites have the same transition operator, with relative weights
        ``weight1``, ``weight2``... (default 1). Otherwise each site has its own, as polarised light
        requires in general.
    kind : ``"absorption"``, or ``"emission"`` (initial states above final states). The population
        is thermal inside the initial manifold.
    absolute : positions follow from the Hamiltonian, plus ``offset``. Otherwise transition j is at
        the parameter ``nu<j>`` without applied and without exchange field, and only the change
        with these fields is calculated: levels are seldom calculated to within a line width.
    response : ``"linear"`` (absorbance, fluorescence); ``"transmission"``: data
        exp(-A - background); ``"saturating"``: data s [1 - exp(-A - background)] with the
        parameter s = ``saturation``.
    background : degree of a polynomial in the photon energy for each field, or None.
    gains : fit a relative gain for each field (mean 1; linear response only).
    sigma : standard deviation of a pixel, a number or an array like ``intensity``. Default: one
        number from the fifth differences along the spectra (1.4826 MAD), which removes smooth
        structure. It assumes white noise, or the AR(1) form of ``correlation``: for smoothed or
        resampled (interpolated) spectra give sigma, the default can be many times too small.
        Within about 5 % for Gaussian lines of moderate density, of 4 pixels FWHM up to a signal
        to noise of 30, of 8 pixels up to 100. Narrower or stronger lines make it too large, and
        Lorentzian or very crowded lines of 4 pixels can be 10 to 40 % too large at 30. Positive
        correlation that is not given makes it too small: by a quarter for rho = 0.3, by 40 %
        for rho = 0.5. If third and fifth differences disagree, a warning is logged and added to
        those of a fit; this does not find every case.
    correlation : rho of neighbouring pixels of a spectrum, see the module docstring.

    Parameters of a map, in cm^-1, T, K and radians, as ``"<name>.<parameter>"``
    -----------------------------------------------------------------------
    ``gauss``, ``lorentz`` : FWHM of the two parts of a Voigt profile (at least one is needed).
    ``T`` : temperature. ``nu0``, ``nu1``... or ``offset`` : positions, see ``absolute``.
    ``strain`` : relative spread of g. It adds strain * (magnetic part of the photon energy) to the
    Gaussian width in quadrature; without level mixing this part is the shift from the position
    without applied and exchange field. The exchange field counts with the applied one (with
    ``"spin"`` this takes the spread of the spin splitting to be that of g). Its effect starts with
    strain^2, so a fit that starts at 0 is started at 0.05. ``pumping`` : 0 thermal populations, 1
    equal populations of the initial group. ``scale``, ``B0`` : true field = scale (field - B0).
    ``B`` : field of a rotation (T). ``theta``, ``phi`` : direction;
    ``weight<s>``, ``saturation``: see above.
    ``exchange_x<s>``, ``exchange_y<s>``, ``exchange_z<s>`` : exchange field (T) on site s = 0, 1,
    ... in the crystal frame, turned into the site frame like the applied field (axial vector).
    Default 0; see the module docstring. Each site has its own: an image of site 0 that keeps the
    magnetic order needs the matching values (ties). Two antiferromagnetic sublattices are
    ``sites=[1, 1]`` with 1 = np.eye(3) and
    ``ties={"map.exchange_z1": {"map.exchange_z0": -1}}``.
    """

    spectral: np.ndarray
    field: np.ndarray
    intensity: np.ndarray
    transitions: Sequence[Transition]
    name: str = "map"
    unit: str = "cm^-1"
    field_unit: str = "T"
    scan: str = "field"
    direction: Sequence[float] = (0.0, 0.0)
    sites: Sequence | None = None
    shared_operator: bool = False
    kind: str = "absorption"
    absolute: bool = False
    response: str = "linear"
    background: int | None = 0
    gains: bool = False
    sigma: float | np.ndarray | None = None
    correlation: float = 0.0
    nu: np.ndarray = field(init=False, repr=False)
    axis: np.ndarray = field(init=False, repr=False)
    doubtful_sigma: bool = field(init=False, repr=False, default=False)

    def __post_init__(self):
        if isinstance(self.transitions, Transition):
            self.transitions = [self.transitions]
        self.spectral, self.field = (np.asarray(a, float) for a in (self.spectral, self.field))
        self.intensity = np.asarray(self.intensity, float)
        shape = (len(self.spectral), len(self.field))
        if self.intensity.shape != shape:
            raise ValueError(f"intensity must have shape (n_nu, n_B) = {shape}, "
                             f"not {self.intensity.shape}")
        for name, allowed in (("scan", ("field", "theta", "phi")),
                              ("kind", ("absorption", "emission")),
                              ("response", ("linear", "transmission", "saturating"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}")
        if self.field_unit not in (("T", "mT", "G") if self.scan == "field" else ("rad", "deg")):
            raise ValueError(f"field_unit {self.field_unit!r} does not fit scan={self.scan!r}")
        if self.gains and self.response != "linear":
            raise ValueError("gains need response='linear'")
        if not 0 <= self.correlation < 1:
            raise ValueError("correlation must be at least 0 and below 1")
        self.nu = (to_wavenumber(self.spectral, self.unit) if self.unit.startswith("nm")
                   else self.spectral * unit_factor(self.unit, "cm^-1"))
        step = np.diff(self.nu)
        if not (np.all(step > 0) or np.all(step < 0)):
            raise ValueError("the spectral axis must be strictly monotonic")
        self.axis = self.field * _FIELD_UNITS[self.field_unit]
        self.sites = [np.asarray(r, float) for r in ([np.eye(3)] if self.sites is None
                                                     else self.sites)]
        if any(r.shape != (3, 3) or not np.allclose(r @ r.T, np.eye(3), atol=1e-6)
               for r in self.sites):
            raise ValueError("sites must be 3 x 3 rotation matrices")
        self.sites = [r * np.sign(np.linalg.det(r)) for r in self.sites]      # axial vectors
        if self.sigma is None:
            # differences of high order remove the lines and slopes, the median ignores the rest;
            # masked pixels may leave too few complete stencils, then a lower order is used
            enough = np.isfinite(np.diff(self.intensity, axis=0)).sum() / 2
            for order in range(5, 0, -1):
                d = np.diff(self.intensity, n=order, axis=0)
                if np.isfinite(d).sum() >= min(enough, 50):
                    break
            self.sigma = _difference_noise(self.intensity, order, self.correlation)
            if order >= 3:          # for the assumed noise, two orders below give the same
                other = _difference_noise(self.intensity, order - 2, self.correlation)
                low, high = sorted((self.sigma, other))
                if low < (0.9 - 2.5 / math.sqrt(max(np.isfinite(d).sum(), 1))) * high:
                    self.doubtful_sigma = True
                    log.warning("%s: %s", self.name, _DOUBT)
        if not np.all((np.asarray(self.sigma) > 0) & np.isfinite(self.sigma)):
            raise ValueError("sigma must be positive and finite. If it was not given, it could not "
                             "be estimated (noiseless, interpolated or coarsely quantised data, "
                             "or no neighbouring pixels): give it")

    def defaults(self) -> dict[str, float]:
        """Parameters that need not be given."""
        d = np.asarray(self.direction, float)
        if len(d) == 3:
            d = np.array([math.atan2(math.hypot(d[0], d[1]), d[2]), math.atan2(d[1], d[0])])
        out = {"gauss": 0.0, "lorentz": 0.0, "strain": 0.0, "pumping": 0.0, "theta": float(d[0]),
               "phi": float(d[1])}
        if self.scan == "field":
            out |= {"scale": 1.0, "B0": 0.0}
        out |= {f"exchange_{a}{s}": 0.0 for s in range(len(self.sites)) for a in "xyz"}
        if self.absolute:
            out["offset"] = 0.0
        if self.shared_operator:
            out |= {f"weight{s}": 1.0 for s in range(1, len(self.sites))}
        return {f"{self.name}.{n}": v for n, v in out.items()}

    def required(self) -> list[str]:
        """Parameters without a default."""
        out = ["T"]
        out += ["B"] if self.scan != "field" else []
        out += [] if self.absolute else [f"nu{j}" for j in range(len(self.transitions))]
        out += ["saturation"] if self.response == "saturating" else []
        return [f"{self.name}.{n}" for n in out]

    def fields(self, values: Mapping[str, float]) -> np.ndarray:
        """Field vectors in the frame of each site, tesla, shape (n_sites, n_B, 3)."""
        def p(n):
            return values[f"{self.name}.{n}"]

        size = p("scale") * (self.axis - p("B0")) if self.scan == "field" else p("B")
        theta = p("theta") + (self.axis if self.scan == "theta" else 0.0)
        phi = p("phi") + (self.axis if self.scan == "phi" else 0.0)
        n = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
                      + 0 * phi])
        B = np.broadcast_to(size * n.reshape(3, -1), (3, len(self.axis))).T
        return np.array([B @ r for r in self.sites])                          # (R^T B)_a = B_b R_ba

    def _exchange(self, values: Mapping[str, float]) -> np.ndarray:
        """Exchange field on each site in its own frame, tesla, shape (n_sites, 3)."""
        return np.array([np.array([values[f"{self.name}.exchange_{a}{s}"] for a in "xyz"]) @ r
                         for s, r in enumerate(self.sites)])


# ------------------------------------------------------------------------------ line shape

def _profile(x, gauss, lorentz, voigt: bool, slopes: bool = False) -> list[np.ndarray]:
    """Unit-area Voigt profile at x = axis - position; with ``slopes`` also its derivatives with
    respect to position, Gaussian FWHM and (only if ``voigt``) Lorentzian FWHM."""
    to_sigma = 1 / math.sqrt(8 * math.log(2))
    if not voigt:
        sigma = gauss * to_sigma
        t = x / sigma
        square = t * t
        near = square < 72                          # beyond: < 1e-15; skipping it saves time
        square *= -0.5
        p = np.exp(square, out=np.zeros_like(square), where=near)
        p /= sigma * math.sqrt(2 * math.pi)
        return [p, p * t / sigma, p * (-2 * square - 1) / gauss] if slopes else [p]
    floor = 1e-3 * lorentz                          # a much narrower Gaussian changes nothing
    s = math.sqrt(2) * np.maximum(gauss * to_sigma, floor)
    z = (x + 0.5j * lorentz) / s
    w = wofz(z)
    norm = 1 / (s * math.sqrt(math.pi))
    p = w.real * norm
    if not slopes:
        return [p]
    dw = 2j / math.sqrt(math.pi) - 2 * z * w
    by_s = np.where(gauss * to_sigma > floor, math.sqrt(2) * to_sigma, 0.0)
    return [p, -dw.real * norm / s, -(p + (z * dw).real * norm) / s * by_s, -dw.imag * norm / s / 2]


# ------------------------------------------------------------------------------ selection rules

def _allowed(operators: np.ndarray, light: np.ndarray) -> np.ndarray:
    """Orthonormal basis Q (n_bra n_ket, n) of the conjugates of <t|e.T|s>, for all light vectors
    e in ``light`` and all T of ``operators``, from :meth:`PointGroup.vector_operators`."""
    d = np.einsum("ea,mats->emts", light, operators).conj()
    pairs = operators.shape[2] * operators.shape[3]
    u, s, _ = np.linalg.svd(d.reshape(len(light) * len(operators), pairs).T, full_matrices=False)
    return u[:, s > 1e-8]          # unit vectors and states: the others are rounding, about 1e-15


# ------------------------------------------------------------------------------ one map

@dataclass(eq=False)
class _Lines:
    """Lines of a map: position, Gaussian width (n_B, n_l), and features (n_B, n_l, L) whose product
    with the coefficients of W is the area. ``lorentz`` is common to all; ``active`` (n_B, n_l) says
    which lines are strong enough at each field."""

    nu: np.ndarray
    gauss: np.ndarray
    lorentz: float
    features: np.ndarray
    active: np.ndarray

    def each_field(self, nu: np.ndarray, voigt: bool, slopes: bool = False):
        """(index of the field, active lines, their profiles on the axis nu) for every field."""
        for b in range(len(self.active)):
            yield b, *self.at(b, nu, voigt, slopes)

    def at(self, b: int, nu: np.ndarray, voigt: bool, slopes: bool = False):
        use = np.flatnonzero(self.active[b])
        return use, _profile(nu - self.nu[b, use, None], self.gauss[b, use, None],
                             self.lorentz, voigt, slopes)

    def components(self, nu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Spectra (n_B, n, n_nu) and features (n_B, n, L) with n = min(n_l, L): the lines, or if
        there are more of them (hyperfine structure) their sums for each coefficient of W."""
        n_b, n_l, size = self.features.shape
        merge = n_l > size
        out = np.zeros((n_b, min(n_l, size), len(nu)))
        for b, use, (p,) in self.each_field(nu, self.lorentz > 0):
            if merge:
                out[b] = self.features[b, use].T @ p
            else:
                out[b, use] = p
        return out, (np.broadcast_to(np.eye(size), (n_b, size, size)) if merge else self.features)


@dataclass(eq=False)
class _Solution:
    """Best W, background and gains at fixed parameters, and what the Jacobian needs of them.

    ``profiles`` : (n_B, n, n_nu) spectra of ``_Lines.components`` as they enter the residual
    (weighted, whitened, free of background). ``nuisance`` : (n_B, n, K) their amounts for each
    change that W and the gains allow; ``inverse`` : pseudo-inverse of its normal matrix, of rank
    ``rank``. ``n_gains`` : gains that the data determine. ``normal`` : the convex problem that W
    solves, for its duality gap, or None.
    """

    lines: _Lines
    keep: list
    spaces: list
    v: np.ndarray
    gains: np.ndarray
    absorbance: np.ndarray
    residual: np.ndarray
    slope: np.ndarray
    background: np.ndarray
    profiles: np.ndarray
    nuisance: np.ndarray
    inverse: np.ndarray
    rank: int
    n_gains: int
    normal: tuple | None

    @property
    def gap(self) -> float:
        """Bound on chi2 - (minimum over all W >= 0); nan if that problem is not convex."""
        return np.nan if self.normal is None else _psd_gap(*self.normal, self.v)


class _MapModel:
    """Forward model and variable projection of one map. Arrays are (n_B, n_nu)."""

    def __init__(self, ion: _Ion, data: FieldMap, cutoff: float):
        self.ion, self.map, self.cutoff = ion, data, cutoff
        y = data.intensity.T
        self.valid = np.isfinite(y)
        sigma = np.asarray(data.sigma, float)
        self.sigma = np.broadcast_to(sigma.T if sigma.ndim == 2 else sigma, y.shape)
        # whitening: own weight, and weight of the last valid pixel of the same spectrum
        n, i = len(data.nu), np.arange(len(data.nu))
        last = np.maximum.accumulate(np.where(self.valid, i, -1), axis=1)
        last = np.concatenate([np.full((len(y), 1), -1), last[:, :-1]], axis=1)
        rho = np.where(self.valid & (last >= 0), data.correlation ** (i - last), 0.0)
        own = np.where(self.valid, 1 / np.sqrt(1 - rho**2), 0.0)
        self.own, self.last = own / self.sigma, np.maximum(last, 0)
        self.previous = (own * rho / np.take_along_axis(self.sigma, self.last, 1)
                         if data.correlation else None)
        self.straight = bool(np.all(last == np.where(i, i - 1, -1))) and n > 1
        self.raw = np.where(self.valid, y, 0.0)
        self.y = self.white(self.raw)
        t = 2 * (data.nu - data.nu.min()) / max(np.ptp(data.nu), 1e-300) - 1
        degree = -1 if data.background is None else data.background
        self.polynomials = np.polynomial.legendre.legvander(t, degree).T if degree >= 0 else \
            np.zeros((0, len(t)))
        self.blocks: list[tuple[int, int]] = []       # (site or 0, transition) of each operator
        for s in range(1 if data.shared_operator else len(data.sites)):
            self.blocks += [(s, j) for j in range(len(data.transitions))]

    @property
    def n_data(self) -> int:
        return int(self.valid.sum())

    def value(self, values, name):
        return values[f"{self.map.name}.{name}"]

    def white(self, a: np.ndarray, middle: bool = False) -> np.ndarray:
        """Weighted, decorrelated copy of a (n_B, n_nu), or with ``middle`` (n_B, any, n_nu)."""
        own, previous, last = self.own, self.previous, self.last
        if middle:
            own, last = own[:, None], last[:, None]
            previous = None if previous is None else previous[:, None]
        if previous is None:
            return a * own
        out = a * own
        if self.straight:                                                     # no missing pixels
            out[..., 1:] -= previous[..., 1:] * a[..., :-1]
            return out
        return out - previous * np.take_along_axis(a, np.broadcast_to(last, a.shape), -1)

    def coloured(self, e: np.ndarray) -> np.ndarray:
        """Noise of the map, (n_B, n_nu) in units of the data, from independent normal numbers e."""
        rho, out = self.map.correlation, np.array(e, float)
        for spectrum, valid in zip(out, self.valid):
            pixels = np.flatnonzero(valid)
            for i, j in zip(pixels, pixels[1:]) if rho else ():
                known = rho ** int(j - i)
                spectrum[j] = known * spectrum[i] + math.sqrt(1 - known**2) * spectrum[j]
        return out * self.sigma

    # -------------------------------------------------------- lines
    def sides(self, zero: _ZeroField, values) -> dict:
        """The states on both sides of every transition, by (site, manifold, levels, isotope)."""
        out = {}
        for s, (B, exchange) in enumerate(zip(self.map.fields(values),
                                              self.map._exchange(values))):
            if len(zero.operators) == 6:
                B = np.hstack([B, np.broadcast_to(exchange, B.shape)])
            for transition in self.map.transitions:
                for nucleus in self.ion.species:
                    for key, levels in (transition.initial, transition.final):
                        if (s, key, levels, nucleus.name) not in out:
                            out[s, key, levels, nucleus.name] = _electronuclear(
                                self.ion, zero, key, levels, B, nucleus, values,
                                self.value(values, "strain") != 0)
        return out

    def lines(self, zero, sides, values, sizes, spaces,
              keep: list | None = None) -> tuple[_Lines, list]:
        """Positions, widths and features of all lines. ``spaces``: from :meth:`spaces`. ``keep``:
        the pairs of states to use, from another call; default: those that are strong enough and
        near the spectral window."""
        chosen, nu, gauss, features, strong = [], [], [], [], []
        ends = np.cumsum([0, *(n * n for n in sizes)])
        sign = 1 if self.map.kind == "absorption" else -1
        done = iter(keep) if keep is not None else None
        for s, rotation in enumerate(self.map.sites):
            for j, transition in enumerate(self.map.transitions):
                block = self.blocks.index((0 if self.map.shared_operator else s, j))
                weight = self.value(values, f"weight{s}") if self.map.shared_operator and s else 1.0
                for nucleus in self.ion.species:
                    i, f = (sides[(s, *side, nucleus.name)]
                            for side in (transition.initial, transition.final))
                    centre = sign * (f.centre - i.centre)
                    base = (self.value(values, "offset") if self.map.absolute
                            else self.value(values, f"nu{j}") - centre)
                    base += values[f"{nucleus.name}.shift"]
                    population = weight * values[f"{nucleus.name}.abundance"] * self.population(
                        i, values)
                    if done is not None:
                        a, b = next(done)
                    else:
                        a, b = self.select(i, f, population, sign, base, values)
                    chosen.append((a, b))
                    position = base + sign * (f.energies[:, b] - i.energies[:, a])
                    strain = self.value(values, "strain")
                    if strain:
                        strain = strain * (f.magnetic[:, b] - i.magnetic[:, a])
                    width = np.sqrt(self.value(values, "gauss") ** 2 + strain**2
                                    + np.zeros_like(position))
                    if transition.intensity == "md":
                        part = self.magnetic(zero, transition, rotation, i, f, a, b)[..., None]
                    else:
                        u = np.einsum("btml,bsml->blts", f.overlap[..., b].conj(),
                                      i.overlap[..., a], optimize=True)
                        u = u.reshape(*u.shape[:2], u.shape[2] * u.shape[3])
                        if spaces[block] is not None:
                            u = u @ spaces[block].conj()                      # Q^+ u
                        part = (_features(u) if transition.intensity == "operator"
                                else np.sum(np.abs(u) ** 2, axis=-1)[..., None])
                    full = np.zeros((*position.shape, ends[-1]))
                    full[..., ends[block]:ends[block + 1]] = part * population[:, a, None]
                    strong.append(full[..., ends[block]:ends[block] + sizes[block]].sum(axis=-1))
                    nu.append(position)
                    gauss.append(width)
                    features.append(full)
        strong = np.concatenate(strong, axis=1)
        return _Lines(*(np.concatenate(x, axis=1) for x in (nu, gauss)),
                      self.value(values, "lorentz"), np.concatenate(features, axis=1),
                      strong > self.cutoff * strong.max(initial=0.0)), chosen

    def population(self, side: _Side, values) -> np.ndarray:
        """(n_B, n) thermal populations in the manifold, mixed with equal ones in the group."""
        kt, d = K_B * self.value(values, "T"), side.states.shape[2]
        low = np.minimum(side.energies[:, 0], side.rest.min(axis=1, initial=np.inf))[:, None]
        thermal = np.exp((low - side.energies) / kt)
        total = thermal.sum(axis=1) + d * np.exp((low - side.rest) / kt).sum(axis=1)
        pumping = self.value(values, "pumping")
        equal = np.sum(np.abs(side.overlap) ** 2, axis=(1, 2)) / (d * side.overlap.shape[1])
        return (1 - pumping) * thermal / total[:, None] + pumping * equal

    def select(self, i: _Side, f: _Side, population, sign, base, values):
        """Pairs (a, b) that reach ``cutoff`` of the strongest at some field inside the window."""
        n_b, n_f, d, n = f.overlap.shape
        u = (f.overlap.conj().transpose(0, 3, 1, 2).reshape(n_b, n * n_f, d)
             @ i.overlap.transpose(0, 2, 1, 3).reshape(n_b, d, -1))
        strength = np.sum(np.abs(u.reshape(n_b, n, n_f, i.overlap.shape[1], -1)) ** 2, axis=(2, 3))
        strength *= population[:, None, :]
        nu = base + sign * (f.energies[:, :, None] - i.energies[:, None, :])
        strain = self.value(values, "strain")
        if strain:
            strain = strain * (f.magnetic[:, :, None] - i.magnetic[:, None, :])
        reach = 4 * np.hypot(self.value(values, "gauss"), strain) + 50 * self.value(values,
                                                                                    "lorentz")
        inside = (nu > self.map.nu.min() - reach) & (nu < self.map.nu.max() + reach)
        strong = strength > self.cutoff * strength.max()
        # which of several degenerate states carries a line is arbitrary: keep all of them
        for at in np.flatnonzero([np.any(np.diff(e) < 1e-6) or np.any(np.diff(g) < 1e-6)
                                  for e, g in zip(i.energies, f.energies)]):
            lines = np.r_[-np.inf, np.sort(nu[at][strong[at]]), np.inf]
            k = np.searchsorted(lines, nu[at])
            strong[at] |= np.minimum(nu[at] - lines[k - 1], lines[k] - nu[at]) < 1e-6
        b, a = np.nonzero(np.any(inside & strong, axis=0))
        return a, b

    def magnetic(self, zero, transition, rotation, i: _Side, f: _Side, a, b) -> np.ndarray:
        """Sum over polarisations of |<b|e.(k L + g_s S)|a>|^2 times the parts in the groups.

        e becomes e* for emission: a photon is emitted with the conjugate amplitude of its
        absorption."""
        bra, ket = (zero.manifolds[side[0]].vectors for side in (transition.final,
                                                                 transition.initial))
        moments = np.array([bra.conj().T @ (m @ ket) for m in zero.moments])
        light = transition.polarization @ rotation
        total = 0.0
        for e in light if self.map.kind == "absorption" else light.conj():
            image = np.tensordot(np.tensordot(e, moments, 1), i.states[..., a], (1, 1))
            total = total + np.abs(np.einsum("bpml,pbml->bl", f.states[..., b].conj(), image)) ** 2
        share = [np.sum(np.abs(side.overlap[..., index]) ** 2, axis=(1, 2))
                 for side, index in ((i, a), (f, b))]
        return total * share[0] * share[1]

    def spaces(self, zero, strict: bool = False) -> list:
        """For each block the basis Q (pairs, n) of the pairs of states that its selection rule
        allows, or None without a rule. It belongs to the states ``manifold.group`` at ``zero``;
        a change of parameters that keeps the symmetry leaves it valid. A block that the rule
        forbids has Q = 0 (one column) and is dark. ``strict``, for the start values: refuse a line
        that is dark on every site, and sites of a shared operator that allow different operators.
        Elsewhere, e.g. where levels have crossed during a fit, chi2 must stay defined: a shared
        operator then has the sum of the spaces of its sites."""
        out, operators = [], {}
        for s, j in self.blocks:
            t = self.map.transitions[j]
            if t.rule is None:
                out.append(None)
                continue
            if j not in operators:                              # the same for every site
                bra, ket = (zero.manifolds[k].vectors @ zero.manifolds[k].group(i)[0]
                            for k, i in (t.final, t.initial))
                operators[j] = self.ion.hamiltonian.group.vector_operators(
                    self.ion.ion, bra, ket, axial=t.rule == "magnetic")
            light = t.polarization.conj() if self.map.kind == "emission" else t.polarization
            sites = self.map.sites if self.map.shared_operator else [self.map.sites[s]]
            vectors = [light @ r for r in sites]                # R^T e in the frame of each site
            found = [_allowed(operators[j], e) for e in vectors]
            q = found[0]
            first = q @ q.conj().T
            if any(not np.allclose(p @ p.conj().T, first, atol=1e-6) for p in found[1:]):
                if strict:
                    raise ValueError(f"{self.map.name}: with a rule the sites of a shared operator "
                                     "must allow the same operators for this polarization; use "
                                     "shared_operator=False")
                q = _allowed(operators[j], np.vstack(vectors))
            out.append(q if q.shape[1] else np.zeros((len(q), 1)))
        if strict:
            for t in self.forbidden(out):
                raise ValueError(f"{self.map.name}: the {t.rule} dipole line {t.initial} -> "
                                 f"{t.final} is forbidden by {self.ion.hamiltonian.group.name} for "
                                 "this polarization at the start values (levels count from 0 by "
                                 "energy)")
        return out

    def forbidden(self, spaces: list) -> list:
        """Transitions that their rule forbids on every site."""
        return [t for j, t in enumerate(self.map.transitions)
                if all(q is not None and not q.any()
                       for (_, k), q in zip(self.blocks, spaces) if k == j)]

    def sizes(self, zero, spaces) -> list[int]:
        """Order of the matrix W (w with a rule) of each block."""
        out = []
        for (_, j), q in zip(self.blocks, spaces):
            t = self.map.transitions[j]
            groups = [len(zero.manifolds[k].positions(i)) for k, i in (t.initial, t.final)]
            pairs = groups[0] * groups[1] if q is None else q.shape[1]
            out.append(pairs if t.intensity == "operator" else 1)
        return out

    # -------------------------------------------------------- detector
    def response(self, a: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
        """Data and their derivative for the absorbance a (background included)."""
        if self.map.response == "linear":
            return a, np.ones_like(a)
        t = np.exp(-np.clip(a, -50, 50))
        return (t, -t) if self.map.response == "transmission" else (s * (1 - t), s * t)

    def first_absorbance(self, s: float) -> np.ndarray:
        """Absorbance read off the data, with a floor for the transmission of dark pixels."""
        t = self.raw if self.map.response == "transmission" else 1 - self.raw / s
        return -np.log(np.clip(t, 0.02, None))

    def _saturation(self, values) -> float:
        return self.value(values, "saturation") if self.map.response == "saturating" else 1.0

    # -------------------------------------------------------- variable projection
    def solve(self, zero, sides, values) -> _Solution:
        """Best W, background and gains.

        A nonlinear detector is linearised at the last solution (Gauss-Newton with a line search).
        """
        spaces = self.spaces(zero)
        sizes = self.sizes(zero, spaces)
        lines, keep = self.lines(zero, sides, values, sizes, spaces)
        if lines.lorentz <= 0 and np.any(lines.gauss <= 0):
            raise ValueError(f"{self.map.name}: a line needs a width (gauss or lorentz)")
        profile, f = lines.components(self.map.nu)
        linear, s = self.map.response == "linear", self._saturation(values)
        a = np.zeros_like(self.raw) if linear else self.first_absorbance(s)
        cost, v = np.inf, None
        for _ in range(200):
            value, slope = self.response(a, s)
            weighted, target, back = self._without_background(profile, a, value, slope)
            overlaps = weighted @ weighted.transpose(0, 2, 1)                 # (n_B, n, n)
            grams = f.transpose(0, 2, 1) @ (overlaps @ f)                     # (n_B, L, L)
            hs = (f.transpose(0, 2, 1) @ (weighted @ target[..., None]))[..., 0]
            constant = float(np.sum(target**2))
            new, gains = self._intensities(grams, hs, sizes, constant)
            fit = ((gains[:, None] * (f @ new))[:, None] @ profile)[:, 0]
            fit = fit + self._background(slope, fit, a, value)
            if linear:
                a, v = fit, new
                break
            step, old, last = 1.0, a, cost
            while True:                                                       # line search
                a = old + step * (fit - old)
                cost = float(np.sum((self.white(self.response(a, s)[0]) - self.y) ** 2))
                if v is None or cost <= last * (1 + 1e-13) or step < 1e-3:
                    break
                step /= 2
            v = new if v is None else v + step * (new - v)
            if last - cost <= 1e-12 * cost:
                break
        tangent, size = self._freedom(f, v, gains, sizes)
        gram = np.tensordot(tangent, overlaps @ tangent, ((0, 1), (0, 1)))
        residual = self.white(self.response(a, s)[0]) - self.y
        inverse, rank = _pseudo_inverse(gram, size, np.sum(residual**2) / max(self.n_data, 1))
        own = np.diag(gram)[len(v):] * size[len(v):]
        n_gains = int(np.sum(own > 1e-12 * own.max(initial=0.0)))
        convex = linear and not self.map.gains
        return _Solution(lines, keep, spaces, v, gains, a, residual, slope, back, weighted, tangent,
                         inverse, rank, n_gains,
                         (grams.sum(axis=0), hs.sum(axis=0), sizes, constant) if convex else None)

    def _without_background(self, profile, a, value, slope):
        """Weighted profiles and target of the problem linearised at the absorbance a, with the
        background projected out, and an orthonormal basis (n_B, n_nu, degree + 1) of the latter."""
        weighted = self.white(slope[:, None] * profile, True)
        target = self.y - self.white(value - slope * a)
        back = np.linalg.qr(self.white(slope[:, None] * self.polynomials, True)
                            .transpose(0, 2, 1))[0]
        target = target - (back @ (back.transpose(0, 2, 1) @ target[..., None]))[..., 0]
        return weighted - (weighted @ back) @ back.transpose(0, 2, 1), target, back

    def _freedom(self, f, v, gains, sizes):
        """Changes (n_B, n, K) of the line areas that W and the gains allow, and the typical size of
        each of the K coefficients. A gain at its lower limit 0 is held there."""
        tangent = f @ _tangent(v, sizes) * gains[:, None, None]
        size = np.concatenate([np.full(n, np.linalg.norm(part)) for n, part in _by_block(v, sizes)])
        if self.map.gains:
            n = len(gains)
            own = np.zeros((*f.shape[:2], n))
            own[np.arange(n), :, np.arange(n)] = f @ v
            tangent, size = np.concatenate([tangent, own], axis=2), np.r_[size, gains > 0]
        return tangent, size

    def _intensities(self, grams, hs, sizes, constant):
        """Coefficients of W and gains >= 0 of the spectra (mean 1, and 1 for a spectrum without
        lines) for the linear problem; ``grams``, ``hs``: normal equations of each spectrum. W and
        the gains alternate."""
        gains = np.ones(len(grams))
        for _ in range(500):
            v = _solve_psd(np.tensordot(gains**2, grams, 1), gains @ hs, sizes, constant)
            if not self.map.gains:
                break
            square = np.einsum("bkl,k,l->b", grams, v, v)
            used = square > 1e-12 * square.max()
            if not used.any():
                break
            new = np.maximum(hs @ v / np.where(used, square, 1.0), 0.0)
            new = np.where(used, new / new[used].mean(), 1.0)
            last, gains = gains, new
            if np.max(np.abs(gains - last)) < 1e-10:
                break
        return v, gains

    def _background(self, slope, fit, a, value):
        """Background (in absorbance) that goes with the line part ``fit``: linear least squares."""
        if not len(self.polynomials):
            return 0.0
        design = self.white(slope[:, None] * self.polynomials, True).transpose(0, 2, 1)
        rest = self.y - self.white(value + slope * (fit - a))
        return (np.linalg.pinv(design) @ rest[..., None])[..., 0] @ self.polynomials

    def derivative(self, solution: _Solution, changes: list) -> np.ndarray:
        """dr/dx (n_data, n) with W, background and gains refitted (to first order).

        changes : one pair per parameter: the lines at x + h and x - h with the step h, or None;
            and the direct derivative of the data (n_B, n_nu), or None.
        """
        lines, v = solution.lines, solution.v
        voigt = lines.lorentz > 0 or any(pair and pair[0].lorentz != pair[1].lorentz
                                         for pair, _ in changes)
        moving = [k for k, (pair, _) in enumerate(changes) if pair]
        rates = np.zeros((len(changes), *self.raw.shape))
        if moving:
            # degenerate states mix arbitrarily: a line of no strength at x can have some beside it
            lines = replace(lines, active=np.any(
                [lines.active, *(q.active for k in moving for q in changes[k][0][:2])], axis=0))
            area, parts = lines.features @ v, []
            for up, down, h in (changes[k][0] for k in moving):
                parts.append(np.array([(up.features - down.features) @ v, area * (up.nu - down.nu),
                                       area * (up.gauss - down.gauss),
                                       area * (up.lorentz - down.lorentz)]) / (2 * h))
            parts = np.array(parts).transpose(1, 0, 2, 3)                     # (4, n, n_B, n_l)
            for b, use, shapes in lines.each_field(self.map.nu, voigt, slopes=True):
                rates[moving, b] = sum(part[:, b, use] @ p for part, p in zip(parts, shapes))
            for k in moving:
                self._regular_rates(rates[k], lines, v, *changes[k][0], voigt)
            rates *= solution.slope * solution.gains[:, None]
        columns = []
        for rate, (_, direct) in zip(rates, changes):
            total = rate if direct is None else rate + direct
            d = self.white(total)
            q = solution.background
            d = d - (q @ (q.transpose(0, 2, 1) @ d[..., None]))[..., 0]
            on_lines = (solution.profiles @ d[..., None])[..., 0]             # (n_B, n)
            c = solution.inverse @ np.tensordot(solution.nuisance, on_lines, ((0, 1), (0, 1)))
            d = d - ((solution.nuisance @ c)[:, None] @ solution.profiles)[:, 0]
            columns.append(d[self.valid])
        return np.array(columns).T

    def _regular_rates(self, rate, lines, v, up, down, h, voigt) -> None:
        """Replace d(spectrum)/dx where states cross or are degenerate, e.g. at B = 0.

        There the lines, sorted by energy, have no derivative at x: the states that belong to them
        change discontinuously, and |B| has a cusp. Their sum is smooth. Its central difference is
        sum (up - down of the area) x (mean profile) + (mean area) x (up - down of the profile),
        with the profiles at the mean of the positions at x + h and x - h.
        """
        mean = [(p + q) / 2 for p, q in ((up.features, down.features), (up.nu, down.nu),
                                         (up.gauss, down.gauss))]
        area, nu, gauss = mean[0] @ v, mean[1], mean[2]
        here = lines.features @ v
        width = np.min(lines.gauss, initial=np.inf) + lines.lorentz
        jump = ((np.abs(area - here) > 1e-6 * np.abs(here).max(initial=0.0))
                | (np.abs(nu - lines.nu) > 1e-6 * width)) & lines.active
        between = replace(lines, nu=nu, gauss=gauss, lorentz=(up.lorentz + down.lorentz) / 2)
        for b in np.flatnonzero(jump.any(axis=1)):
            use, (p, *slopes) = between.at(b, self.map.nu, voigt, slopes=True)
            rate[b] = ((up.features - down.features)[b, use] @ v) @ p / (2 * h)
            changes = (up.nu - down.nu, up.gauss - down.gauss,
                       np.full_like(nu, up.lorentz - down.lorentz))
            for change, slope in zip(changes, slopes):
                rate[b] += (area * change)[b, use] @ slope / (2 * h)

    def eliminated(self, solution: _Solution) -> int:
        """Number of independent intensities, background coefficients and gains."""
        counts = np.minimum(self.valid.sum(axis=1), len(self.polynomials))
        return solution.rank + int(counts.sum())


def _pseudo_inverse(gram: np.ndarray, size: np.ndarray, noise: float) -> tuple[np.ndarray, int]:
    """Pseudo-inverse and rank of the normal matrix of the nuisance parameters, of typical ``size``.

    A combination that changes chi2 by less than ``noise`` = chi2 per pixel when it changes by its
    full size is left out: the data say nothing about it, and W >= 0 already limits it to about that
    size. For correct sigmas ``noise`` is 1; its actual value makes the choice independent of them.
    """
    e, q = np.linalg.eigh(gram * np.outer(size, size))
    good = e > max(noise, 1e-13 * e[-1])
    q = q[:, good] * size[:, None]
    return (q / e[good]) @ q.T, int(good.sum())


# ------------------------------------------------------------------------------ the fit problem

class _Problem(Problem):
    """Residuals of levels, g values, gaps and maps, in this order."""

    def __init__(self, ion: _Ion, maps, levels, g_values, gaps, names, constant, vary, base,
                 matrix):
        self.ion, self.names, self.constant = ion, names, constant
        self.vary, self.base, self.matrix = vary, base, matrix
        self.maps, self.levels = maps, levels
        self.extras = [*g_values, *gaps]
        self.observed = np.array([d.value for d in self.extras])
        self.spread_ = np.array([d.sigma for d in self.extras])
        self.level_rows = None if levels is None else [vary.index(n) for n in levels.names]
        self.units = np.concatenate([np.zeros(0) if levels is None else levels.units, self.spread_,
                                     *(m.sigma[m.valid] for m in maps)])
        self._cached = (None, None)
        if levels is not None:
            self.offset = levels.offset                     # the result reports it

    @property
    def labels(self) -> list[str]:
        out = [] if self.levels is None else list(self.levels.labels)
        out += [_label(d) for d in self.extras]
        return out + [f"{m.map.name} pixel {i}" for m in self.maps for i in range(m.n_data)]

    # -------------------------------------------------------- parameters
    def values(self, x) -> dict[str, float]:
        """All parameters at x."""
        return self.constant | dict(zip(self.vary, (self.base + self.matrix @ x).tolist()))

    def all_params(self, x):
        out = self.values(x)
        for name, tie in self.ion.hamiltonian._ties.items():
            if any(n in out for n in tie):
                out[name] = float(sum(c * out.get(n, 0.0) for n, c in tie.items()))
        return out

    def _level_x(self, x) -> np.ndarray:
        return (self.base + self.matrix @ x)[self.level_rows]

    def match(self, x):
        return None if self.levels is None else self.levels.match(self._level_x(x))

    def contradiction(self, x, match) -> str:
        return "" if self.levels is None else self.levels.contradiction(self._level_x(x), match)

    # -------------------------------------------------------- residual
    def evaluate(self, x):
        """(values, zero field, [(states, solution) of each map]) at x; the last one is kept."""
        key = np.asarray(x, float).tobytes()
        if self._cached[0] != key:
            values = self.values(x)
            zero = self.ion.solve(values)
            solved = []
            for m in self.maps:
                sides = m.sides(zero, values)
                solved.append((sides, m.solve(zero, sides, values)))
            self._cached = key, (values, zero, solved)
        return self._cached[1]

    def _calculated(self, zero) -> np.ndarray:
        return np.array([zero.g_value(d) if isinstance(d, GValue) else zero.gap(d)
                         for d in self.extras])

    def residual(self, x, match=None):
        _, zero, solved = self.evaluate(x)
        parts = [] if self.levels is None else [self.levels.residual(self._level_x(x), match)]
        if self.extras:
            parts.append((self._calculated(zero) - self.observed) / self.spread_)
        parts += [s.residual[m.valid] for m, (_, s) in zip(self.maps, solved)]
        return np.concatenate(parts)

    def jacobian(self, x, match=None):
        """Analytic in the line shapes; shifts and strengths of the lines by central differences.

        Those are smooth in the parameters and need no zero-field diagonalisation (see
        ``_ZeroField.moved``), so the steps can be small compared with every level distance.
        """
        values, zero, solved = self.evaluate(x)
        rows = []
        if self.levels is not None:
            part = np.zeros((self.levels.n_data, len(self.vary)))
            part[:, self.level_rows] = self.levels.jacobian(self._level_x(x), match)
            rows.append(part)
        extras = np.zeros((len(self.extras), len(self.vary)))
        changes = [[] for _ in self.maps]
        for column, name in enumerate(self.vary):
            shared = self._is_ion(name)
            in_ion = name in self.ion.hamiltonian._known
            h = _STEP if in_ion else _STEP * max(1.0, abs(values[name]))
            moved = [values | {name: values[name] + d} for d in (h, -h)]
            zeros = self._moved_zero(zero, name, (h, -h), moved)
            if self.extras and shared:
                up, down = (self._calculated(z) for z in zeros)
                extras[:, column] = (up - down) / (2 * h) / self.spread_
            for m, (sides, solution), out in zip(self.maps, solved, changes):
                out.append(self._map_change(m, sides, solution, name, h, moved, zeros))
        rows.append(extras)
        rows += [m.derivative(s, c) for m, (_, s), c in zip(self.maps, solved, changes)]
        return np.vstack(rows) @ self.matrix

    def _is_ion(self, name) -> bool:
        return name in self.ion.hamiltonian._known or name in _ORBITAL

    def _moved_zero(self, zero, name, steps, moved) -> list[_ZeroField]:
        if name in self.ion.hamiltonian._known:
            return zero.moved(name, steps)
        return [_ZeroField(self.ion, zero.scheme, v) if name in _ORBITAL else zero for v in moved]

    def _map_change(self, m: _MapModel, sides, solution, name, h, moved, zeros):
        """What :meth:`_MapModel.derivative` needs for one parameter."""
        owner, _, short = name.partition(".")
        nuclear = owner in {n.name for n in self.ion.species}
        if not (self._is_ion(name) or nuclear or owner == m.map.name):
            return None, None
        if short == "saturation":
            up, down = (m.response(solution.absorbance, m._saturation(v))[0] for v in moved)
            return None, (up - down) / (2 * h)
        same = short in ("abundance", "shift") or (
            owner == m.map.name and short not in ("scale", "B0", "B", "theta", "phi")
            and not short.startswith("exchange_"))
        sizes = m.sizes(zeros[0], solution.spaces)
        lines = [m.lines(z, sides if same else m.sides(z, v), v, sizes, solution.spaces,
                         solution.keep)[0] for z, v in zip(zeros, moved)]
        return (*lines, h), None

    # -------------------------------------------------------- other data
    def shifted(self, delta):
        new = object.__new__(_Problem)
        new.__dict__ = dict(self.__dict__, _cached=(None, None))
        start = 0
        if self.levels is not None:
            start = self.levels.n_data
            new.levels = self.levels.shifted(delta[:start])
        stop = start + len(self.extras)
        new.observed = self.observed - self.spread_ * delta[start:stop]
        new.maps = []
        for m in self.maps:
            start, stop = stop, stop + m.n_data
            copy = object.__new__(_MapModel)
            copy.__dict__ = dict(m.__dict__, y=m.y.copy())
            copy.y[m.valid] -= delta[start:stop]
            new.maps.append(copy)
        return new

    def simulated(self, x, match, noise) -> _Problem:
        """The problem with other data: those calculated at x plus ``noise``, independent normal
        numbers. For the maps these become noise of the raw pixels, with its correlation."""
        values, _, solved = self.evaluate(x)
        new = self.shifted(-self.residual(x, match) - noise)
        for at, m, copy, (_, s) in zip(list(self._slices().values())[-len(self.maps):], self.maps,
                                       new.maps, solved):
            e = np.zeros_like(m.raw)
            e[m.valid] = noise[at]
            model = m.response(s.absorbance, m._saturation(values))[0]
            copy.raw = np.where(m.valid, model + m.coloured(e), 0.0)
            copy.y = copy.white(copy.raw)
        return new

    def without(self, i):
        raise ValueError("leave-one-out is not available with maps: neighbouring pixels carry the "
                         "same information. Leave out a whole map or part of the fields instead")

    @property
    def idle(self) -> int:
        return 0 if self.levels is None else self.levels.idle

    @property
    def idle_rows(self) -> list[int]:
        return [] if self.levels is None else self.levels.idle_rows  # the levels come first

    def eliminated(self, x) -> int:
        """Number of parameters fitted inside ``residual``."""
        solved = self.evaluate(x)[2]
        return ((0 if self.levels is None else self.levels.n_offsets)
                + sum(m.eliminated(s) for m, (_, s) in zip(self.maps, solved)))

    # -------------------------------------------------------- reporting
    def _slices(self) -> dict[str, slice]:
        counts = {} if self.levels is None else {"levels": self.levels.n_data}
        counts |= {"g values and gaps": len(self.extras)} if self.extras else {}
        counts |= {m.map.name: m.n_data for m in self.maps}
        ends = np.cumsum([0, *counts.values()])
        return {n: slice(int(a), int(b)) for n, a, b in zip(counts, ends, ends[1:])}

    def sets(self, r):
        return {n: (float(r[s] @ r[s]), s.stop - s.start - (self.idle if n == "levels" else 0))
                for n, s in self._slices().items()}

    def rows(self, x, match=None):
        """One row per level, g value and gap; for a map its rms residual and the duality gap."""
        _, zero, solved = self.evaluate(x)
        out = [] if self.levels is None else self.levels.rows(self._level_x(x), match)
        for d, value in zip(self.extras, self._calculated(zero) if self.extras else ()):
            out.append({"label": _label(d), "observed": d.value, "calculated": float(value),
                        "difference": float(value - d.value), "irrep": None})
        for m, (_, s) in zip(self.maps, solved):
            rest = (m.response(s.absorbance, m._saturation(self.values(x)))[0] - m.raw)[m.valid]
            out.append({"label": f"{m.map.name} (rms of map)", "observed": None, "calculated": None,
                        "difference": float(np.sqrt(np.mean(rest**2))), "irrep": None})
            out.append({"label": f"{m.map.name} (chi2 gap)", "observed": None,
                        "calculated": s.gap, "difference": None, "irrep": None})
        return out

    def warnings(self, x, match=None):
        values, zero, solved = self.evaluate(x)
        out = [] if self.levels is None else self.levels.warnings(self._level_x(x), match)
        options = {"gamma_inf": None, "lattice": None}
        if names := [n.name for n in self.no_lattice
                     if _open_shell_only(zero.scheme, n, options)]:
            out.append(_NO_LATTICE % ", ".join(names) + "give or free the lattice tensor "
                       "(Pxx, Pyy, Pzz, ...) of the isotope.")
        for m, (sides, s) in zip(self.maps, solved):
            name, rho = m.map.name, _neighbour_correlation(s.residual, m.valid)
            if m.map.doubtful_sigma:
                out.append(f"{name}: {_DOUBT}")
            if rho > max(0.05, 5 / math.sqrt(m.n_data)):
                out.append(f"{name}: neighbouring residuals are correlated ({rho:.2f}). The noise "
                           "is correlated (set 'correlation') or the model is incomplete; the "
                           "errors are too small.")
            if rho < -max(0.05, 5 / math.sqrt(m.n_data)):
                out.append(f"{name}: neighbouring residuals are anticorrelated ({rho:.2f}): "
                           "'correlation' is too large.")
            if len(s.lines.nu.T) == 0:
                out.append(f"{name}: no line lies in the window.")
            for t in m.forbidden(s.spaces):
                out.append(f"{name}: at these parameters the {t.rule} dipole line {t.initial} -> "
                           f"{t.final} is forbidden and has no intensity. Levels are counted by "
                           "energy: two have probably crossed since the start.")
            if s.gap == np.inf:
                out.append(f"{name}: no bound was found for the intensities (chi2 gap inf), "
                           "usually because some of them leave the map unchanged. It is then not "
                           "guaranteed that they minimise chi2 for these parameters.")
            elif s.gap > 1e-3 * (1 + np.sum(s.residual**2)):
                out.append(f"{name}: the intensities may not be optimal (chi2 gap {s.gap:.2g}).")
            here = self.values(x)                      # applied and exchange field both mix states
            top = max((np.linalg.norm(B, axis=-1).max() + np.linalg.norm(e)) ** 2
                      for B, e in zip(m.map.fields(here), m.map._exchange(here)))
            used = {k for t in m.map.transitions for k, _ in (t.initial, t.final)}
            if top > 0 and max(zero.manifolds[k].error for k in used) * top > 0.01:
                out.append(f"{name}: the field mixes a manifold strongly with other multiplets; "
                           "name them together as a tuple in the Transition.")
            energy = min(abs(sides[(0, *t.final, n.name)].centre
                             - sides[(0, *t.initial, n.name)].centre)
                         for t in m.map.transitions for n in self.ion.species)
            if np.ptp(m.map.nu) > 0.1 * energy or energy < 5 * K_B * m.value(values, "T"):
                out.append(f"{name}: the window is wide, or k_B T large, compared with the photon "
                           "energy. The factors nu (absorption) and nu^3 (emission) and stimulated "
                           "emission are not in the model and change the intensities.")
        return out + self._small_exchange(x, match)

    def _small_exchange(self, x, match) -> list[str]:
        """Warnings for free exchange fields that chi2 hardly distinguishes from 0."""
        out = []
        for i, name in enumerate(self.names):
            if ".exchange_" not in name:
                continue
            r, without = self.residual(x, match), np.array(x, float)
            without[i] = 0.0
            rise = np.sum(self.residual(without, match) ** 2) - r @ r
            if rise < 25 * (r @ r) / len(r):
                out.append(f"{name}: setting it to 0 raises chi2 by only {rise:.2g}. Neither its "
                           "error bar nor profile() shows whether this field is there: see 'small "
                           "fitted exchange field' in starkfield.fit.infield.")
        return out


def _label(d) -> str:
    def name(level):
        labels = level[0] if isinstance(level[0], tuple) else (level[0] or "all",)
        return f"{'+'.join(labels)}:{','.join(map(str, level[1]))}"

    if isinstance(d, GValue):
        return f"g({','.join(f'{c:g}' for c in d.direction)}) {name(d.level)}"
    return f"gap {name(d.lower)} - {name(d.upper)}"


def _neighbour_correlation(r: np.ndarray, valid: np.ndarray) -> float:
    both = valid[:, 1:] & valid[:, :-1]
    return float(np.sum(r[:, 1:][both] * r[:, :-1][both]) / max(np.sum(r[valid] ** 2), 1e-300))


def _indices(levels) -> tuple | None:
    """Levels as a sorted tuple; None (all) stays."""
    return None if levels is None else tuple(sorted({int(i) for i in np.atleast_1d(levels)}))


# ------------------------------------------------------------------------------ the public class

@dataclass(eq=False)
class MapReport:
    """A fitted map. Arrays have the shape and order of ``FieldMap.intensity``.

    model : calculated intensity. chi2, n_data : of its pixels. r_squared : 1 - (residual sum of
    squares)/(sum of squares about the mean of each field). operators : W of each (site,
    transition) in ``blocks``, up to a unitary change of the zero-field states of the groups; its
    eigenvalues do not depend on that. With a rule it is Q w Q^+, in the full space of pairs.
    n_intensities : independent numbers in them. gap : chi2 is at most this much above the minimum
    over all W >= 0 (all w with a rule); inf if no bound was found, nan with gains or a nonlinear
    detector, where the problem is not convex. correlation : of neighbouring normalised residuals,
    0 for a good fit. gains : per field. n_effective : pixels that count for features wider than
    the noise correlation.
    """

    name: str
    model: np.ndarray
    chi2: float
    n_data: int
    n_effective: float
    r_squared: float
    blocks: list[tuple[int, int]]
    operators: list[np.ndarray]
    n_intensities: int
    gap: float
    gains: np.ndarray
    correlation: float


class InFieldFit:
    """Joint least-squares fit of maps, zero-field levels, g values and level gaps.

    Parameters
    ----------
    hamiltonian : :class:`~starkfield.hamiltonian.Hamiltonian`; its basis must contain both
        multiplets of each transition. With ``truncate`` the free-ion parameters must stay fixed.
    maps : :class:`FieldMap` or several, with different names.
    params : values of all parameters: free-ion and crystal-field parameters (cm^-1), those of the
        maps (see :class:`FieldMap`), ``k_par`` and ``k_perp`` (orbital reduction, default 1) and
        those of the isotopes. For free parameters they are the start values.
    free : names of the parameters to fit.
    ties : linear relations to other parameters, ``{"M2": {"M0": 0.56}, "b.T": {"a.T": 1}}``.
    bounds : name -> (lo, hi) for free parameters. Default: none, except for quantities that cannot
        be negative. Global searches need them for every free parameter.
    levels, sigma, offset : zero-field levels and their zero of energy as for
        :class:`~starkfield.fit.levels.LevelFit`; by default ``offset="auto"``. Their g values go
        into ``g_values``, which know k_par and k_perp.
    g_values, gaps : lists of :class:`GValue` and :class:`Gap`.
        They and ``levels`` are those of H_0: no exchange field acts on them.
    exchange : what the exchange field of the maps acts on, ``"moment"`` (k L + g_s S) or
        ``"spin"`` (g_s S), see the module docstring.
    isotopes : names or :class:`~starkfield.hyperfine.Isotope`. Default: one species without nuclear
        spin. Even isotopes with the same spectrum can be joined in one ``Isotope("even", 0, 0)``.
        Parameters ``"167Er.<name>"``: ``abundance`` (default natural), ``shift`` (cm^-1), and with
        nuclear spin ``r3`` (<r^-3> in a0^-3), ``kappa``, ``R_Q`` as for
        :func:`~starkfield.hyperfine.hyperfine_levels`, and the lattice quadrupole tensor ``Pxx``,
        ``Pyy``, ``Pzz``, ``Pxy``, ``Pxz``, ``Pyz`` in H = I.P.I (GHz).
    r2 : <r^2> in angstrom^2 for the diamagnetic term. Default: the value of
        :mod:`starkfield.radial`, with the source given there. 0 leaves the term out.
    neighbours : the nuclear terms act between the electronic states of the group and of this many
        levels on each side.
    cutoff : lines weaker than this fraction of the strongest one, for equal matrix elements, are
        left out.

    The relative weight of the data sets is set by their sigmas alone. If the model cannot reproduce
    a map within the noise, raise its ``sigma``; otherwise its many pixels overrule the other data.
    """

    def __init__(self, hamiltonian: Hamiltonian, maps, params: Mapping[str, float], *,
                 free: Sequence[str], ties: Mapping[str, Mapping[str, float]] | None = None,
                 bounds: Mapping[str, tuple[float, float]] | None = None, levels=None,
                 sigma: float = 1.0, offset: str | None = "auto",
                 g_values: Sequence[GValue] = (), gaps: Sequence[Gap] = (), isotopes=None,
                 r2: float | None = None, neighbours: int = 1, cutoff: float = 1e-6,
                 exchange: str = "moment"):
        if exchange not in ("moment", "spin"):
            raise ValueError("exchange must be 'moment' or 'spin'")
        maps = [maps] if isinstance(maps, FieldMap) else list(maps)
        species = [isotope(n) if isinstance(n, str) else n for n in (isotopes or [_NONE])]
        owners = [m.name for m in maps] + [n.name for n in species]
        if not maps or len(set(owners)) < len(owners) or any("." in n for n in owners):
            raise ValueError("maps and isotopes need different names without a dot")
        g_values = [replace(d, level=(d.level[0], _indices(d.level[1]))) for d in g_values]
        gaps = [replace(d, lower=(d.lower[0], _indices(d.lower[1])),
                        upper=(d.upper[0], _indices(d.upper[1]))) for d in gaps]
        if any(not d.sigma > 0 for d in (*g_values, *gaps)):
            raise ValueError("g values and gaps need a positive sigma")
        sides = [side for m in maps for t in m.transitions for side in (t.initial, t.final)]
        sides += [d.level for d in g_values] + [s for d in gaps for s in (d.lower, d.upper)]
        if r2 is None:
            try:
                r2 = radial_integrals(hamiltonian.ion.name)[2]
            except (KeyError, ValueError):
                raise ValueError(f"no tabulated <r^2> for {hamiltonian.ion.name}: give r2 in "
                                 "angstrom^2, or 0 to leave out the diamagnetic term") from None
        self.hamiltonian, self.maps = hamiltonian, maps
        names, self._ties = list(free), dict(ties or {})
        given, vary, constant, base, matrix = self._parameters(params, names, self._ties, species)
        self._ion = _Ion(hamiltonian, list(dict.fromkeys(k for k, _ in sides)), r2, species,
                         neighbours, exchange, any(".exchange_" in n for n in vary))
        self._start = {n: given[n] for n in names}
        level_problem = None
        if levels is not None:
            level_problem = self._level_problem(levels, sigma, offset, vary, constant)
        self.problem = _Problem(self._ion, [_MapModel(self._ion, m, cutoff) for m in maps],
                                level_problem, g_values, gaps, names, constant, vary, base, matrix)
        # nuclei whose lattice quadrupole tensor is neither given nor free: it stays 0
        named = {*params, *names, *self._ties}
        self.problem.no_lattice = [n for n in species
                                   if not any(f"{n.name}.{p}" in named for p in _TENSOR)]
        self._set_bounds(dict(bounds or {}))
        self._check_rules()

    # -------------------------------------------------------- set-up
    def _parameters(self, params, free, ties, species):
        """Check the names; every varying parameter as base + matrix @ x (x: the free ones)."""
        h = self.hamiltonian
        defaults = {"k_par": 1.0, "k_perp": 1.0}
        needed = []
        for m in self.maps:
            defaults |= m.defaults()
            needed += m.required()
        optional = []
        for n in species:
            defaults |= {f"{n.name}.abundance": 1.0 if n is _NONE else n.abundance,
                         f"{n.name}.shift": 0.0}
            if n.I:
                defaults |= {f"{n.name}.{p}": 0.0 for p in ("kappa", "R_Q", *_TENSOR)}
                optional.append(f"{n.name}.r3")
        known = h._known | set(defaults) | set(needed) | set(optional)
        if unknown := sorted((set(params) | set(free) | set(ties)) - known):
            raise ValueError(f"unknown parameters: {', '.join(unknown)}")
        if missing := [n for n in needed if n not in params and n not in ties]:
            raise ValueError(f"give a value for {', '.join(missing)}")
        if missing := [n for n in free if n not in params and n not in defaults]:
            raise ValueError(f"give a start value in params for {', '.join(missing)}")
        if not free or len(set(free)) < len(free) or set(free) & set(ties):
            raise ValueError("free must list different parameters that are not tied")
        ion_names = [n for n in (*free, *ties) if n in h._known]
        h._check_names(ion_names)
        if h.truncate is not None and set(ion_names) & h._free_ion:
            raise ValueError("with truncate the free-ion parameters must be fixed: the retained "
                             "basis would change with them")
        ion_values = h.resolve({n: v for n, v in params.items() if n in h._known and n not in ties})
        given = defaults | ion_values | {n: float(v) for n, v in params.items() if n not in ties}
        if not np.all(np.isfinite(list(given.values()))):
            raise ValueError("parameters must be finite")

        def row(name, path=()):
            """(constant part, coefficients of x), following chains of ties."""
            if name in free:
                return 0.0, np.eye(len(free))[free.index(name)]
            if name not in ties:
                if name not in given:
                    raise ValueError(f"a tie refers to {name}, which has no value")
                return given[name], np.zeros(len(free))
            if name in path:
                raise ValueError(f"circular ties: {' -> '.join((*path, name))}")
            parts = [(c, *row(other, (*path, name))) for other, c in ties[name].items()]
            return (sum(c * b for c, b, _ in parts),
                    sum((c * r for c, _, r in parts), np.zeros(len(free))))

        tied = {n: row(n) for n in ties}
        constant = {n: v for n, v in given.items() if n not in free and n not in ties}
        constant |= {n: b for n, (b, r) in tied.items() if not r.any()}
        vary = [*free, *(n for n, (_, r) in tied.items() if r.any())]
        base, matrix = zip(*(row(n) for n in vary))
        return given, vary, constant, np.array(base), np.array(matrix)

    def _level_problem(self, levels, sigma, offset, vary, constant):
        h = self.hamiltonian
        moving = [n for n in vary if n in h._known]
        if not moving:
            raise ValueError("levels need at least one free parameter of the Hamiltonian")
        fit = LevelFit(h.ion, levels, h.group, free=moving, sigma=sigma, offset=offset,
                       fixed={n: v for n, v in constant.items() if n in h._known},
                       truncate=h.truncate)
        if fit.problem.g:
            raise ValueError("give g values in g_values, not with the levels")
        return fit.problem

    def _set_bounds(self, bounds) -> None:
        p = self.problem
        if unknown := set(bounds) - set(p.names):
            raise ValueError(f"bounds for parameters that are not free: {sorted(unknown)}")
        box = []
        for n in p.names:
            short = n.partition(".")[2]
            short = "weight" if short.startswith("weight") else short
            box.append(bounds.get(n, _LIMITS.get(short, (-np.inf, np.inf))))
        p.lo, p.hi = np.array(box, float).T
        if not np.all(p.lo < p.hi):
            raise ValueError("bounds need lo < hi")

    def _check_rules(self) -> None:
        """Refuse a rule that has no effect, or cannot hold at the start values."""
        maps = [m for m in self.problem.maps if any(t.rule for t in m.map.transitions)]
        if not maps:
            return
        group = self.hamiltonian.group
        if group is None or group.order == 1:
            raise ValueError("a rule has no effect without a site group: give the Hamiltonian one, "
                             "e.g. Hamiltonian(ion, 'D2d'), or leave rule=None")
        zero = self._ion.solve(self.problem.values(self._vector(None)))
        for m in maps:
            m.spaces(zero, strict=True)

    # -------------------------------------------------------- use
    def fit(self, method: str = "lm", start: Mapping[str, float] | None = None, seed: int = 0,
            n_starts: int = 20, callback: Callable | None = None, **options) -> FitResult:
        """Fit and return a :class:`~starkfield.fit.result.FitResult`.

        ``"lm"`` is a local fit from ``params`` (or ``start``, which may name some of the free
        parameters, or all as in ``result.params``). It can end in a side minimum if the lines
        start more than a width away from the observed ones. The other methods are those of
        :meth:`starkfield.fit.levels.LevelFit.fit`, without "stages"; each of their trial points
        costs a full evaluation of the maps.
        :func:`~starkfield.fit.uncertainty.profile` and
        :func:`~starkfield.fit.uncertainty.bootstrap` work on the result; leave-one-out does not.
        A free ``strain`` or exchange field that starts at exactly 0 is started at 0.05 or 0.1 T
        instead: chi2 is stationary or has a cusp at 0.
        """
        if method == "stages":
            raise ValueError("method='stages' is for level fits")
        problem = self.problem
        x0 = self._vector(start)
        held = problem.all_params(x0)
        if unknown := sorted(set(start or {}) - set(held)):
            raise ValueError(f"start values for unknown parameters: {', '.join(unknown)}; the free "
                             f"ones are {', '.join(problem.names)}")
        if other := [n for n in start or {} if not np.isclose(start[n], held[n], 1e-6, 1e-6)]:
            raise ValueError("start differs from the value of a fixed or tied parameter: "
                             + ", ".join(f"{n} = {start[n]:g}, here {held[n]:g}" for n in other))
        if np.any((x0 < problem.lo) | (x0 > problem.hi)):
            outside = np.flatnonzero((x0 < problem.lo) | (x0 > problem.hi))
            raise ValueError("start outside the bounds: "
                             + ", ".join(problem.names[i] for i in outside))
        for i, n in enumerate(problem.names):
            short = n.partition(".")[2]
            # leave a stationary point (strain), a cusp (exchange of two opposite sublattices)
            step = 0.05 if short == "strain" else 0.1 if short.startswith("exchange_") else 0.0
            if step and x0[i] == 0:                        # downwards if 0 is the upper bound
                x0[i] = (min(step, problem.hi[i] / 2) if problem.hi[i] > 0
                         else max(-step, problem.lo[i] / 2))
        found = search(problem, method, x0, seed, n_starts, callback, **options)
        done = object.__new__(_Problem)
        done.__dict__ = dict(problem.__dict__)
        done.n_offsets = problem.eliminated(found.best.x)
        return analyse(done, found)

    def _vector(self, params: Mapping[str, float] | None) -> np.ndarray:
        values = self._start | {n: v for n, v in (params or {}).items()}
        return np.array([values[n] for n in self.problem.names], float)

    @property
    def n_offsets(self) -> int:
        """Parameters eliminated inside :meth:`residual`, at the start values."""
        return self.problem.eliminated(self._vector(None))

    def residual(self, params: Mapping[str, float] | None = None) -> np.ndarray:
        """Weighted residuals (calculated - observed)/sigma: levels, g values, gaps, then the pixels
        of each map. Only the free parameters are read; missing ones have their start value."""
        return self.problem.residual(self._vector(params))

    __call__ = residual

    def scheme(self, params: Mapping[str, float] | None = None):
        """Zero-field :class:`~starkfield.levels.LevelScheme`, e.g. of ``result.values``."""
        return self.problem.evaluate(self._vector(params))[1].scheme

    def report(self, fit: FitResult | Mapping[str, float] | None = None) -> list[MapReport]:
        """The maps at a fit result or at given parameters."""
        problem = fit.problem if isinstance(fit, FitResult) else self.problem
        x = fit.x if isinstance(fit, FitResult) else self._vector(fit)
        values, zero, solved = problem.evaluate(x)
        out = []
        for m, (_, s) in zip(problem.maps, solved):
            sizes = m.sizes(zero, s.spaces)
            operators = [np.tensordot(part, _hermitian_basis([n]), 1)
                         for n, (_, part) in zip(sizes, _by_block(s.v, sizes))]
            operators = [w if q is None else q @ w @ q.conj().T
                         for w, q in zip(operators, s.spaces)]
            model = m.response(s.absorbance, m._saturation(values))[0]
            mean = m.raw.sum(axis=1) / np.maximum(m.valid.sum(axis=1), 1)
            total = np.sum((m.raw - mean[:, None])[m.valid] ** 2)
            rho, r = m.map.correlation, s.residual[m.valid]
            out.append(MapReport(
                m.map.name, model.T, float(r @ r), m.n_data, m.n_data * (1 - rho) / (1 + rho),
                float(1 - np.sum((m.raw - model)[m.valid] ** 2) / total), list(m.blocks), operators,
                s.rank - max(s.n_gains - 1, 0), s.gap, s.gains,
                _neighbour_correlation(s.residual, m.valid)))
        return out

    def simulate(self, params: Mapping[str, float] | None = None, noise: float = 0.0,
                 seed: int = 0, operators: Sequence | None = None) -> list[FieldMap]:
        """The maps with calculated intensities, without background, for tests and planning.

        params : values for any parameters, free or not (ties hold). operators : transition
            operators, matrices in the basis of the ion whose intensities are added, e.g. those of
            :func:`starkfield.optical.dipole_operator`; default: the magnetic dipole
            (k L + g_s S)_x,y,z. Used for ``intensity="operator"``; other scales are 1. With a
            ``rule`` they are projected on the allowed space (W -> Q Q^+ W Q Q^+); an
            ``"electric"`` rule needs ``operators``.
        noise : standard deviation in units of the largest value of the map, with the correlation
            of the map. The new maps have the corresponding ``sigma``; without noise 1e-6 of the
            maximum.
        """
        problem = self.problem
        values = problem.values(self._vector({n: v for n, v in (params or {}).items()
                                              if n in problem.names}))
        if unknown := set(params or {}) - set(values):
            raise ValueError(f"unknown parameters: {', '.join(sorted(unknown))}")
        values |= {n: float(v) for n, v in (params or {}).items() if n in problem.constant}

        def tied(name):            # a tie may follow an overridden constant, also through ties
            tie = self._ties.get(name)
            return values[name] if tie is None else sum(c * tied(n) for n, c in tie.items())

        values |= {n: tied(n) for n in self._ties}
        zero, rng = self._ion.solve(values), np.random.default_rng(seed)
        if operators is None and any(t.rule == "electric" for m in problem.maps
                                     for t in m.map.transitions):
            raise ValueError("an electric rule needs operators: the default is the magnetic dipole")
        channels = zero.moments if operators is None else list(operators)
        out = []
        for m in problem.maps:
            spaces = m.spaces(zero)
            sizes = m.sizes(zero, spaces)
            lines, _ = m.lines(zero, m.sides(zero, values), values, sizes, spaces)
            parts = []
            for (_, j), n, q in zip(m.blocks, sizes, spaces):
                w = np.eye(1)
                if m.map.transitions[j].intensity == "operator":
                    w = self._operator(zero, m.map.transitions[j], channels)
                    if q is not None:
                        w = q.conj().T @ w @ q
                flat = _hermitian_basis([n]).reshape(n * n, -1)
                parts.append((flat.conj() @ w.ravel()).real)
            shapes, features = lines.components(m.map.nu)
            absorbance = ((features @ np.concatenate(parts))[:, None] @ shapes)[:, 0]
            y = m.response(absorbance, m._saturation(values))[0]
            size = float(np.abs(y).max())
            e = rng.normal(size=y.shape)
            rho = m.map.correlation
            for k in range(1, e.shape[1] if rho else 0):
                e[:, k] = rho * e[:, k - 1] + math.sqrt(1 - rho**2) * e[:, k]
            out.append(replace(m.map, intensity=(y + noise * size * e).T,
                               sigma=(noise or 1e-6) * size))
        return out

    @staticmethod
    def _operator(zero, transition, channels) -> np.ndarray:
        """W = sum_c d_c d_c^+ of known operators, d = conj <t|D_c|s> (see ``_MapModel.lines``)."""
        (bra_key, bra_levels), (ket_key, ket_levels) = transition.final, transition.initial
        bra, ket = (zero.manifolds[k].vectors @ zero.manifolds[k].group(i)[0]
                    for k, i in ((bra_key, bra_levels), (ket_key, ket_levels)))
        d = np.array([(bra.conj().T @ (c @ ket)).ravel() for c in channels])
        return d.conj().T @ d if len(d) else np.zeros((bra.shape[1] * ket.shape[1],) * 2)
