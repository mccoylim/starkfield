r"""Fits of optical intensity maps against magnetic field or field angle, jointly with levels.

For every field B in the crystal frame the states of the two manifolds of a transition follow from

    H(B) = H_0 + mu_B B.(k L + g_s S) - (e^2 <r^2> / 12 m_e) B^2 sum_i P2(cos(B, r_i)) + H_nuclear

(isotropic diamagnetic shift dropped, k = k_par along z and k_perp along x and y). The Zeeman term
is diagonalised inside a manifold; all other levels act in second order (van Vleck). H_nuclear, see
:mod:`starkfield.hyperfine`, acts between the electronic states of a few neighbouring levels.

**Intensities.** The transition operator between a group of initial and a group of final zero-field
levels is unknown, so a line a -> b has the intensity p_a sum_c |<b|D_c|a>|^2 = p_a u^+ W u, with
u_ts = <b|t><s|a> the overlaps with the zero-field states and W a positive-semidefinite matrix (sum
over the unresolved channels c). It holds for electric, magnetic and mixed dipoles and any
polarisation. W, a polynomial background and an optional gain per field are found inside each
evaluation (variable projection). For fixed other parameters W solves a convex problem, and the
report gives its duality gap (not with free gains or a nonlinear detector: then W is a stationary
point).

**Uncertainties.** The Jacobian is dr/dx at fixed W with every change that W, background and gains
can imitate projected out, W keeping its rank. So (J^T J)^-1 is the block for x of the covariance
of the joint fit of x, W, background and gains, and J^T r is the exact gradient. The numbers of
independent intensities, background coefficients and gains are ``n_offsets`` and reduce the degrees
of freedom. A combination of intensities counts if changing it by the size of W changes chi2 by
more than 1.

**Correlated pixels.** The errors are right only if ``sigma`` and ``correlation`` of the map
describe its noise. The noise is assumed Gaussian, independent between fields, with correlation
rho^|i-j| between pixels i and j of one spectrum. Each residual is replaced by the part that its
neighbour does not predict, (r_i - rho r_{i-1}) / sqrt(1 - rho^2), which makes N pixels N
independent data. A smooth line shape then counts as if there were only N (1 - rho)/(1 + rho)
independent pixels. The fit warns if the remaining residuals of neighbours are correlated: rho is
too small, or the model is incomplete.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import constants as sc
from scipy.linalg import cho_factor, cho_solve
from scipy.special import wofz

from ..constants import C_SI, E_SI, G_S, GHZ, H_SI, K_B, MU_B
from ..field import unit_factor
from ..hamiltonian import Hamiltonian
from ..hyperfine import Isotope, _couplings, isotope
from ..magnetism import g_tensor
from ..optical import to_wavenumber
from ..radial import radial_integrals
from ._core import Problem, search
from .levels import LevelFit
from .result import FitResult, analyse

__all__ = ["FieldMap", "Transition", "GValue", "Gap", "InFieldFit", "MapReport"]

#: e^2 / (12 m_e) in cm^-1 T^-2 angstrom^-2.
_DIAMAGNETIC = E_SI**2 / (12 * sc.m_e) * 1e-20 / (H_SI * C_SI * 100)
_FIELD_UNITS = {"T": 1.0, "mT": 1e-3, "G": 1e-4, "rad": 1.0, "deg": math.pi / 180}
_ORBITAL = ("k_par", "k_perp")
_NONE = Isotope("no nuclear spin", 0.0, 0.0)
_TENSOR = {"Pxx": (0, 0), "Pyy": (1, 1), "Pzz": (2, 2), "Pxy": (0, 1), "Pxz": (0, 2), "Pyz": (1, 2)}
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
        whose intensities are added; default x, y and z (unpolarised, isotropic).
    """

    initial: tuple
    final: tuple
    intensity: str = "operator"
    polarization: Sequence | None = None

    def __post_init__(self):
        if self.intensity not in ("operator", "md", "uniform"):
            raise ValueError("intensity must be 'operator', 'md' or 'uniform'")
        for name in ("initial", "final"):
            multiplet, levels = getattr(self, name)
            object.__setattr__(self, name, (multiplet, _indices(levels)))
        vectors = np.atleast_2d(np.eye(3) if self.polarization is None
                                else np.asarray(self.polarization, complex))
        object.__setattr__(self, "polarization",
                           vectors / np.linalg.norm(vectors, axis=1, keepdims=True))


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
        site R as R^T B does on the first. Default: one site. A rotation about any other axis is a
        ``"phi"`` scan with sites=[R], R turning the crystal into the frame of the rotation.
    shared_operator : all sites have the same transition operator, with relative weights
        ``weight1``, ``weight2``... (default 1). Otherwise each site has its own, as polarised light
        requires in general.
    kind : ``"absorption"``, or ``"emission"`` (initial states above final states). The population
        is thermal inside the initial manifold.
    absolute : positions follow from the Hamiltonian, plus ``offset``. Otherwise transition j is at
        the parameter ``nu<j>`` at zero field and only its field dependence is calculated: levels
        are seldom calculated to within a line width.
    response : ``"linear"`` (absorbance, fluorescence); ``"transmission"``: data
        exp(-A - background); ``"saturating"``: data s [1 - exp(-A - background)] with the
        parameter s = ``saturation``.
    background : degree of a polynomial in the photon energy for each field, or None.
    gains : fit a relative gain for each field (mean 1; linear response only).
    sigma : standard deviation of a pixel, a number or an array like ``intensity``. Default:
        estimated from the differences of neighbours, which assumes lines wider than a pixel.
    correlation : rho of neighbouring pixels of a spectrum, see the module docstring.

    Parameters of a map, in cm^-1, T, K and radians, as ``"<name>.<parameter>"``
    -----------------------------------------------------------------------
    ``gauss``, ``lorentz`` : FWHM of the two parts of a Voigt profile (at least one is needed).
    ``T`` : temperature. ``nu0``, ``nu1``... or ``offset`` : positions, see ``absolute``.
    ``strain`` : adds strain * (shift of the line from its zero-field position) to the Gaussian
    width in quadrature (spread of g). ``pumping`` : 0 thermal populations, 1 equal populations of
    the initial group. ``scale``, ``B0`` : true field = scale (field - B0). ``B`` : field of a
    rotation (T). ``theta``, ``phi`` : direction; ``weight<s>``, ``saturation``: see above.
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
        if self.sigma is None:
            d = np.diff(self.intensity, axis=0)
            spread = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))       # 1.4826 MAD: normal
            self.sigma = float(spread / math.sqrt(2 * (1 - self.correlation)))
        if not np.all((np.asarray(self.sigma) > 0) & np.isfinite(self.sigma)):
            raise ValueError("sigma must be positive and finite (give it for noiseless data)")

    def defaults(self) -> dict[str, float]:
        """Parameters that need not be given."""
        d = np.asarray(self.direction, float)
        if len(d) == 3:
            d = np.array([math.atan2(math.hypot(d[0], d[1]), d[2]), math.atan2(d[1], d[0])])
        out = {"gauss": 0.0, "lorentz": 0.0, "strain": 0.0, "pumping": 0.0, "theta": float(d[0]),
               "phi": float(d[1])}
        if self.scan == "field":
            out |= {"scale": 1.0, "B0": 0.0}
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


# ------------------------------------------------------------------------------ states

@dataclass(eq=False)
class _Manifold:
    """Zero-field states |p> of some multiplets, and H(B) between them (cm^-1).

    H(B) = H0 + sum_a B_a Z_a + sum_ab B_a B_b H2_ab; ``ranks[i]`` are the positions of the states
    of level i. ``error``: size of the couplings that second order leaves out, per T^2.
    """

    vectors: np.ndarray
    H0: np.ndarray
    Z: np.ndarray
    H2: np.ndarray
    ranks: list
    error: float

    def group(self, levels) -> tuple[np.ndarray, float]:
        """Zero-field states of these levels in the basis |p>, and their mean energy.

        The basis inside the group is the one closest to the vectors |p>, so that it changes
        smoothly with the parameters.
        """
        ranks = self.positions(levels)
        e, v = np.linalg.eigh(self.H0)
        u, _, wh = np.linalg.svd(v[np.ix_(ranks, ranks)])
        return v[:, ranks] @ (u @ wh).conj().T, float(e[ranks].mean())

    def positions(self, levels) -> np.ndarray:
        if levels is None:
            return np.arange(len(self.H0))
        if max(levels) >= len(self.ranks):
            raise ValueError(f"level {max(levels)} does not exist: the manifold has only "
                             f"{len(self.ranks)} levels")
        return np.concatenate([self.ranks[i] for i in levels])

    def in_field(self, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(energies (n_B, m), eigenvectors (n_B, m, m)) at the fields (n_B, 3)."""
        m = len(self.H0)
        square = (B[:, :, None] * B[:, None, :]).reshape(len(B), 9)
        h = (B @ self.Z.reshape(3, -1) + square @ self.H2.reshape(9, -1)).reshape(-1, m, m)
        return np.linalg.eigh(self.H0 + h)


class _ZeroField:
    """Zero-field solution of one parameter set, and its manifolds."""

    def __init__(self, model: _Ion, scheme, values: dict):
        self.model, self.scheme = model, scheme
        self.moments = [values["k_par" if a == "z" else "k_perp"] * model.ion.operator("L" + a)
                        + G_S * model.ion.operator("S" + a) for a in "xyz"]      # -mu_a / mu_B
        self.states = scheme.states
        self.manifolds = {key: self._manifold(key) for key in model.keys}

    def _manifold(self, key) -> _Manifold:
        scheme, starts = self.scheme, np.r_[0, np.cumsum(self.scheme.degeneracy)]
        labels = key if isinstance(key, tuple) else (key,)
        levels = (np.arange(len(scheme)) if key is None else
                  np.unique(np.concatenate([scheme.multiplet(n).indices for n in labels])))
        inside = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in levels])
        outside = np.setdiff1d(np.arange(len(self.states)), inside)
        v, rest = scheme.vectors[:, inside], scheme.vectors[:, outside]
        images = np.array([MU_B * (m @ v) for m in self.moments])
        across = rest.conj().T @ images                                       # <q|Z_a|p>
        gap = self.states[inside] - self.states[outside][:, None]
        gap = np.where(np.abs(gap) < 1e-6, np.inf, gap)
        h2 = np.array([[(a / gap).conj().T @ b + a.conj().T @ (b / gap) for b in across]
                       for a in across]) / 2
        r2 = self.model.r2
        if r2:
            h2 = h2 - _DIAMAGNETIC * r2 * np.array(
                [[v.conj().T @ (q @ v) for q in row] for row in self.model.quadrupole])
        error = float(np.max(np.abs(across / gap), initial=0.0)) ** 2
        sizes = np.r_[0, np.cumsum(scheme.degeneracy[levels])]
        ranks = [np.arange(a, b) for a, b in zip(sizes, sizes[1:])]
        return _Manifold(v, np.diag(self.states[inside]), v.conj().T @ images, h2, ranks, error)

    def moved(self, name: str, step: float) -> _ZeroField:
        """The same for parameter ``name`` changed by ``step``, by first-order perturbation theory.

        The states |p> take up their first-order admixtures, H0 its matrix elements between the |p>.
        The error is of second order in the step and cancels in a central difference; the change of
        the small second-order field terms is neglected.
        """
        operator, everything = self.model.hamiltonian.operator(name), self.scheme.vectors
        out = {}
        for key, m in self.manifolds.items():
            elements = everything.conj().T @ (operator @ m.vectors)           # <n|dH/dp|p>
            energies = np.diag(m.H0).real
            gap = energies - self.states[:, None]
            overlap = np.sum(np.abs(everything.conj().T @ m.vectors) ** 2, axis=1) > 0.5
            gap[overlap] = np.inf                                       # n inside the manifold
            v = m.vectors + step * (everything @ (elements / np.where(gap == 0, np.inf, gap)))
            h0 = m.H0 + step * (m.vectors.conj().T @ (operator @ m.vectors))
            z = np.array([MU_B * (v.conj().T @ (o @ v)) for o in self.moments])
            out[key] = replace(m, vectors=v, H0=h0, Z=z)
        new = object.__new__(_ZeroField)
        new.__dict__ = dict(self.__dict__, manifolds=out)
        return new

    def g_value(self, datum: GValue) -> float:
        manifold = self.manifolds[datum.level[0]]
        states, _ = manifold.group(datum.level[1])
        if states.shape[1] != 2:
            raise ValueError(f"g value of {datum.level}: the level is not a doublet")
        return g_tensor(states.conj().T @ (manifold.Z / MU_B) @ states).along(datum.direction)

    def gap(self, datum: Gap) -> float:
        low, high = (self.manifolds[m].group(i)[1] for m, i in (datum.lower, datum.upper))
        return high - low


class _Ion:
    """Everything about the ion that does not depend on the parameters."""

    def __init__(self, hamiltonian: Hamiltonian, keys, r2: float, species, neighbours: int):
        self.hamiltonian, self.ion, self.keys, self.r2 = hamiltonian, hamiltonian.ion, keys, r2
        self.species, self.neighbours = species, neighbours
        self.quadrupole = _cartesian_quadrupole(self.ion)
        self._nuclei: dict = {}

    def solve(self, values: dict) -> _ZeroField:
        known = self.hamiltonian._known
        scheme = self.hamiltonian.solve({n: v for n, v in values.items() if n in known})
        return _ZeroField(self, scheme, values)

    def nuclear(self, nucleus: Isotope, values: dict, scheme):
        """Couplings (GHz) of :mod:`starkfield.hyperfine` for the parameters of this isotope."""
        p = {n.split(".")[1]: v for n, v in values.items() if n.startswith(nucleus.name + ".")}
        key = (nucleus.name, *sorted(i for i in p.items() if i[0] not in ("abundance", "shift")))
        if key not in self._nuclei:
            tensor = np.zeros((3, 3))
            for n, (a, b) in _TENSOR.items():
                tensor[a, b] = tensor[b, a] = p[n]
            if len(self._nuclei) > 20:
                self._nuclei.clear()
            self._nuclei[key] = _couplings(scheme, nucleus, r3=p.get("r3"), kappa=p["kappa"],
                                           R_Q=p["R_Q"], lattice=tensor)
        return self._nuclei[key]


def _cartesian_quadrupole(ion) -> list:
    """[[sum_i (3 r_a r_b - delta_ab)/2]] for unit vectors r_i, from the tensors C^2_q (sparse)."""
    c = {q: ion.C(2, q) for q in range(-2, 3)}
    s = math.sqrt(3 / 8)
    twofold = s * (c[2] + c[-2])                                              # 3 (x^2 - y^2) / 4
    xx, yy = twofold - c[0] / 2, -twofold - c[0] / 2
    xy = -1j * s * (c[2] - c[-2])
    xz, yz = s * (c[-1] - c[1]), 1j * s * (c[1] + c[-1])
    return [[xx, xy, xz], [xy, yy, yz], [xz, yz, c[0]]]


@dataclass(eq=False)
class _Side:
    """States on one side of a transition: energies (n_B, n) (cm^-1), coefficients (n_B, m, d_I, n)
    in the basis |p> x |m_I>, overlaps (n_B, n_group, d_I, n) with the group, mean energy of the
    group, and the electronic energies (n_B, rest) of the manifold that are not among them."""

    energies: np.ndarray
    states: np.ndarray
    overlap: np.ndarray
    centre: float
    rest: np.ndarray


def _electronuclear(ion: _Ion, zero: _ZeroField, key, levels, B, nucleus: Isotope, values) -> _Side:
    """Electronic states in the field, then the nuclear terms between those near the group."""
    manifold = zero.manifolds[key]
    reference, centre = manifold.group(levels)
    e, v = manifold.in_field(B)
    d = round(2 * nucleus.I) + 1
    if d == 1:
        near, states = np.arange(e.shape[1]), v[:, :, None, :]
        energies = e
    else:
        last = len(manifold.ranks) - 1
        lo, hi = (0, last) if levels is None else (max(min(levels) - ion.neighbours, 0),
                                                   min(max(levels) + ion.neighbours, last))
        near = manifold.positions(range(lo, hi + 1))
        c = ion.nuclear(nucleus, values, zero.scheme)
        inner = v[:, :, near]
        n = len(near)
        h = np.zeros((len(B), n, d, n, d), complex)
        for electron, nuclear in c.terms:
            part = manifold.vectors.conj().T @ (electron @ manifold.vectors)
            h += np.multiply.outer(inner.conj().transpose(0, 2, 1) @ part @ inner,
                                   nuclear).transpose(0, 1, 3, 2, 4)
        own = c.nuclear + np.tensordot(B, c.nuclear_zeeman, 1)                # (n_B, d, d)
        i = np.arange(n)
        h[:, i, :, i, :] += own
        h = h.reshape(len(B), n * d, n * d) * GHZ
        i = np.arange(n * d)
        h[:, i, i] += np.repeat(e[:, near], d, axis=1)
        energies, w = np.linalg.eigh(h)
        states = (inner @ w.reshape(len(B), n, -1)).reshape(len(B), -1, d, n * d)
    overlap = np.tensordot(reference.conj(), states, (0, 1)).transpose(1, 0, 2, 3)
    return _Side(energies, states, overlap, centre, np.delete(e, near, axis=1))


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


# ------------------------------------------------------------------------------ intensities

def _hermitian_basis(sizes) -> np.ndarray:
    """Orthonormal basis of the block-diagonal Hermitian matrices, shape (sum n^2, N, N): per block
    the diagonal, then the real, then the imaginary part of each pair (as in :func:`_features`)."""
    total, out = sum(sizes), []
    for n, start in zip(sizes, np.cumsum([0, *sizes])):
        rows, cols = (i + start for i in np.triu_indices(n, 1))
        e = np.zeros((n * n, total, total), complex)
        e[np.arange(n), start + np.arange(n), start + np.arange(n)] = 1
        pairs = np.arange(len(rows))
        for offset, value in ((n, math.sqrt(0.5)), (n + len(rows), 1j * math.sqrt(0.5))):
            e[offset + pairs, rows, cols] = value
            e[offset + pairs, cols, rows] = np.conj(value)
        out.append(e)
    return np.concatenate(out)


def _features(u: np.ndarray) -> np.ndarray:
    """Coefficients of u u^+ in :func:`_hermitian_basis`: u^+ W u = features . coefficients of W."""
    j, k = np.triu_indices(u.shape[-1], 1)
    pair = math.sqrt(2) * u[..., j] * u[..., k].conj()
    return np.concatenate([np.abs(u) ** 2, pair.real, pair.imag], axis=-1)


def _solve_psd(gram: np.ndarray, h: np.ndarray, sizes, size: float):
    """min_W v.G.v - 2 h.v over W = sum v_k E_k >= 0; returns (v, duality gap).

    ``size`` : the constant |b|^2 that makes the cost |A v - b|^2. A primal-dual interior-point
    method (S. Boyd and L. Vandenberghe, *Convex Optimization*, 2004, chapter 11): W Z = mu 1 is
    followed to mu = 0, Z = G v - h being the multiplier of W >= 0. It needs 10-20 steps whatever
    the condition of G, where the first-order method of :func:`~starkfield.fit.intensity.psd_fit`
    can need 1e5, and it ends in the interior of the set of solutions: W has the largest rank that
    they allow.
    The global minimum is at most ``gap`` below: cost(W*) >= cost(W) - 2 tr(W Z).
    """
    basis = _hermitian_basis(sizes)
    n, flat = basis.shape[1], basis.reshape(len(basis), -1)
    scale = np.concatenate([np.full(k, math.sqrt(max(part.mean(), 1e-300)))       # one per block
                            for k, part in _by_block(np.diag(gram), sizes)])
    y = math.sqrt(size) if size > 0 else 1.0
    # the tiny ridge bounds parts of W that no pixel sees
    g, h = gram / np.outer(scale, scale) + 1e-13 * np.eye(len(gram)), h / (scale * y)

    def matrix(v):
        return np.tensordot(v, basis, 1)

    def vector(m):
        return (flat.conj() @ m.ravel()).real

    def room(m, dm):
        """Largest step that keeps m + step dm positive, at most 1."""
        inverse = np.linalg.inv(np.linalg.cholesky(m))
        lowest = np.linalg.eigvalsh(inverse @ dm @ inverse.conj().T)[0]
        return min(1.0, -0.995 / lowest) if lowest < 0 else 1.0

    w = z = np.eye(n, dtype=complex)
    v = vector(w)
    best = v, np.inf
    for _ in range(60):
        dual = g @ v - h - vector(z)
        mu = np.trace(w @ z).real / n
        gap = 2 * n * mu + 2 * np.linalg.norm(dual) * np.linalg.norm(v)
        if gap < best[1]:
            best = v, gap
        if gap < 1e-14 or gap > 1e3 * best[1]:
            break
        try:
            inverse = np.linalg.inv(w)
            k = (flat.conj() @ (z @ basis @ inverse).reshape(len(basis), -1).T).real
            factor = cho_factor(g + (k + k.T) / 2)

            def step(target):
                dv = cho_solve(factor, target - dual)
                return dv, matrix(dv), matrix(g @ dv + dual)

            _, dw, dz = step(-vector(z))                                      # aim at mu = 0
            a = min(room(w, dw), room(z, dz))
            aim = mu * (np.trace((w + a * dw) @ (z + a * dz)).real / (n * mu)) ** 3
            second = dz @ dw @ inverse
            dv, dw, dz = step(vector(aim * inverse - z - (second + second.conj().T) / 2))
            a = min(room(w, dw), room(z, dz))
        except np.linalg.LinAlgError:                                         # rounding: at the end
            break
        v = v + a * dv
        w, z = matrix(v), z + a * dz
        z = (z + z.conj().T) / 2
    return best[0] * y / scale, best[1] * y**2


def _tangent(v: np.ndarray, sizes) -> np.ndarray:
    """Projector (on coefficient vectors) on the changes of W that keep the rank of each block."""
    out = np.eye(len(v))
    for (n, part), end in zip(_by_block(v, sizes), np.cumsum([k * k for k in sizes])):
        basis = _hermitian_basis([math.isqrt(n)])
        e, q = np.linalg.eigh(np.tensordot(part, basis, 1))
        empty = q[:, e <= 1e-6 * max(e[-1], 0.0)]
        outside = empty @ empty.conj().T
        lost = basis.reshape(n, -1).conj() @ (outside @ basis @ outside).reshape(n, -1).T
        out[end - n:end, end - n:end] -= lost.real
    return out


def _by_block(v: np.ndarray, sizes) -> list[tuple[int, np.ndarray]]:
    """(number, coefficients) of each block of order n: n^2 numbers."""
    ends = np.cumsum([0, *(n * n for n in sizes)])
    return [(int(b - a), v[a:b]) for a, b in zip(ends, ends[1:])]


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
        for b, use in enumerate(self.active):
            use = np.flatnonzero(use)
            yield b, use, _profile(nu - self.nu[b, use, None], self.gauss[b, use, None],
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
    ``rank``.
    """

    lines: _Lines
    keep: list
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
    gap: float


class _MapModel:
    """Forward model and variable projection of one map. Arrays are (n_B, n_nu)."""

    def __init__(self, ion: _Ion, data: FieldMap, cutoff: float):
        self.ion, self.map, self.cutoff = ion, data, cutoff
        y = data.intensity.T
        self.valid = np.isfinite(y)
        sigma = np.asarray(data.sigma, float)
        self.sigma = np.broadcast_to(sigma.T if sigma.ndim == 2 else sigma, y.shape)
        # whitening: own weight, and weight of the previous pixel of the same spectrum
        follows = np.zeros_like(self.valid)
        follows[:, 1:] = self.valid[:, 1:] & self.valid[:, :-1]
        rho = np.where(follows, data.correlation, 0.0)
        own = np.where(self.valid, 1 / np.sqrt(1 - rho**2), 0.0)
        self.own = own / self.sigma
        self.previous = (own * rho)[:, 1:] / self.sigma[:, :-1] if data.correlation else None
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
        own, previous = self.own, self.previous
        if middle:
            own = own[:, None]
            previous = None if previous is None else previous[:, None]
        out = a * own
        if previous is not None:
            out[..., 1:] -= previous * a[..., :-1]
        return out

    # -------------------------------------------------------- lines
    def sides(self, zero: _ZeroField, values) -> dict:
        """The states on both sides of every transition, by (site, manifold, levels, isotope)."""
        out = {}
        for s, B in enumerate(self.map.fields(values)):
            for transition in self.map.transitions:
                for nucleus in self.ion.species:
                    for key, levels in (transition.initial, transition.final):
                        if (s, key, levels, nucleus.name) not in out:
                            out[s, key, levels, nucleus.name] = _electronuclear(
                                self.ion, zero, key, levels, B, nucleus, values)
        return out

    def lines(self, zero, sides, values, sizes, keep: list | None = None) -> tuple[_Lines, list]:
        """Positions, widths and features of all lines. ``keep``: the pairs of states to use, from
        another call; default: those that are strong enough and near the spectral window."""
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
                        a, b = self.select(i, f, population, sign, base, base + centre, values)
                    chosen.append((a, b))
                    position = base + sign * (f.energies[:, b] - i.energies[:, a])
                    strain = self.value(values, "strain") * (position - base - centre)
                    width = np.sqrt(self.value(values, "gauss") ** 2 + strain**2)
                    if transition.intensity == "md":
                        part = self.magnetic(zero, transition, rotation, i, f, a, b)[..., None]
                    else:
                        u = np.einsum("btml,bsml->blts", f.overlap[..., b].conj(),
                                      i.overlap[..., a], optimize=True)
                        u = u.reshape(*u.shape[:2], -1)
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

    def select(self, i: _Side, f: _Side, population, sign, base, zero_field, values):
        """Pairs (a, b) that reach ``cutoff`` of the strongest at some field inside the window."""
        n_b, n_f, d, n = f.overlap.shape
        u = (f.overlap.conj().transpose(0, 3, 1, 2).reshape(n_b, n * n_f, d)
             @ i.overlap.transpose(0, 2, 1, 3).reshape(n_b, d, -1))
        strength = np.sum(np.abs(u.reshape(n_b, n, n_f, i.overlap.shape[1], -1)) ** 2, axis=(2, 3))
        strength *= population[:, None, :]
        nu = base + sign * (f.energies[:, :, None] - i.energies[:, None, :])
        reach = (4 * np.hypot(self.value(values, "gauss"),
                              self.value(values, "strain") * (nu - zero_field))
                 + 50 * self.value(values, "lorentz"))
        inside = (nu > self.map.nu.min() - reach) & (nu < self.map.nu.max() + reach)
        strong = strength > self.cutoff * strength.max()
        b, a = np.nonzero(np.any(inside & strong, axis=0))
        return a, b

    def magnetic(self, zero, transition, rotation, i: _Side, f: _Side, a, b) -> np.ndarray:
        """Sum over polarisations of |<b|e.(k L + g_s S)|a>|^2 times the parts in the groups."""
        bra, ket = (zero.manifolds[side[0]].vectors for side in (transition.final,
                                                                 transition.initial))
        moments = np.array([bra.conj().T @ (m @ ket) for m in zero.moments])
        total = 0.0
        for e in transition.polarization @ rotation:
            image = np.tensordot(np.tensordot(e, moments, 1), i.states[..., a], (1, 1))
            total = total + np.abs(np.einsum("bpml,pbml->bl", f.states[..., b].conj(), image)) ** 2
        share = [np.sum(np.abs(side.overlap[..., index]) ** 2, axis=(1, 2))
                 for side, index in ((i, a), (f, b))]
        return total * share[0] * share[1]

    def sizes(self, zero) -> list[int]:
        """Order of the matrix W of each block."""
        out = []
        for _, j in self.blocks:
            t = self.map.transitions[j]
            groups = [len(zero.manifolds[k].positions(i)) for k, i in (t.initial, t.final)]
            out.append(groups[0] * groups[1] if t.intensity == "operator" else 1)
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
        sizes = self.sizes(zero)
        lines, keep = self.lines(zero, sides, values, sizes)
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
            new, gains, gap = self._intensities(grams, hs, sizes, float(np.sum(target**2)))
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
        inverse, rank = _pseudo_inverse(gram, size)
        exact = linear and not self.map.gains
        return _Solution(lines, keep, v, gains, a, self.white(self.response(a, s)[0]) - self.y,
                         slope, back, weighted, tangent, inverse, rank, gap if exact else np.nan)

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
        each of the K coefficients."""
        tangent = f @ _tangent(v, sizes) * gains[:, None, None]
        size = np.concatenate([np.full(n, np.linalg.norm(part)) for n, part in _by_block(v, sizes)])
        if self.map.gains:
            n = len(gains)
            own = np.zeros((*f.shape[:2], n))
            own[np.arange(n), :, np.arange(n)] = f @ v
            tangent, size = np.concatenate([tangent, own], axis=2), np.r_[size, np.ones(n)]
        return tangent, size

    def _intensities(self, grams, hs, sizes, size):
        """Coefficients of W, gains of the spectra (mean 1) and duality gap of the linear problem;
        ``grams``, ``hs``: normal equations of each spectrum. W and the gains alternate."""
        gains = np.ones(len(grams))
        for _ in range(500):
            v, gap = _solve_psd(np.tensordot(gains**2, grams, 1), gains @ hs, sizes, size)
            if not self.map.gains:
                break
            square = np.einsum("bkl,k,l->b", grams, v, v)
            new = np.where(square > 1e-12 * square.max(), hs @ v / np.maximum(square, 1e-300), 1)
            last, gains = gains, new / new.mean()
            if np.max(np.abs(gains - last)) < 1e-10:
                break
        return v, gains, gap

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

    def eliminated(self, solution: _Solution) -> int:
        """Number of independent intensities, background coefficients and gains."""
        counts = np.minimum(self.valid.sum(axis=1), len(self.polynomials))
        return solution.rank + int(counts.sum())


def _pseudo_inverse(gram: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, int]:
    """Pseudo-inverse and rank of the normal matrix of the nuisance parameters, of typical ``size``.

    A combination that changes chi2 by less than 1 when it changes by its full size is left out: the
    data say nothing about it, and W >= 0 already limits it to about that size.
    """
    e, q = np.linalg.eigh(gram * np.outer(size, size))
    good = e > max(1.0, 1e-13 * e[-1])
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
            zeros = [self._moved_zero(zero, name, d, v) for d, v in zip((h, -h), moved)]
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

    def _moved_zero(self, zero, name, step, values):
        if name in self.ion.hamiltonian._known:
            return zero.moved(name, step)
        return _ZeroField(self.ion, zero.scheme, values) if name in _ORBITAL else zero

    def _map_change(self, m: _MapModel, sides, solution, name, h, moved, zeros):
        """What :meth:`_MapModel.derivative` needs for one parameter."""
        owner, _, short = name.partition(".")
        nuclear = owner in {n.name for n in self.ion.species}
        if not (self._is_ion(name) or nuclear or owner == m.map.name):
            return None, None
        if short == "saturation":
            up, down = (m.response(solution.absorbance, m._saturation(v))[0] for v in moved)
            return None, (up - down) / (2 * h)
        same = short in ("abundance", "shift") or (owner == m.map.name and short not in
                                                   ("scale", "B0", "B", "theta", "phi"))
        sizes = m.sizes(zeros[0])
        lines = [m.lines(z, sides if same else m.sides(z, v), v, sizes, solution.keep)[0]
                 for z, v in zip(zeros, moved)]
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

    def without(self, i):
        raise ValueError("leave-one-out is not available with maps: neighbouring pixels carry the "
                         "same information. Leave out a whole map or part of the fields instead")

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
        return {n: (float(r[s] @ r[s]), s.stop - s.start) for n, s in self._slices().items()}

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
        _, zero, solved = self.evaluate(x)
        out = [] if self.levels is None else self.levels.warnings(self._level_x(x), match)
        for m, (_, s) in zip(self.maps, solved):
            name, rho = m.map.name, _neighbour_correlation(s.residual, m.valid)
            if rho > max(0.05, 5 / math.sqrt(m.n_data)):
                out.append(f"{name}: neighbouring residuals are correlated ({rho:.2f}). The noise "
                           "is correlated (set 'correlation') or the model is incomplete; the "
                           "errors are too small.")
            if s.gap > 1e-3 * (1 + np.sum(s.residual**2)):
                out.append(f"{name}: the intensities may not be optimal (chi2 gap {s.gap:.2g}).")
            top = max(np.sum(B**2, axis=-1).max() for B in m.map.fields(self.values(x)))
            used = {k for t in m.map.transitions for k, _ in (t.initial, t.final)}
            if max(zero.manifolds[k].error for k in used) * top > 0.01:
                out.append(f"{name}: the field mixes a manifold strongly with other multiplets; "
                           "name them together as a tuple in the Transition.")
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
    squares)/(sum of squares about the mean of each field). operators : W of each (site, transition)
    in ``blocks``, up to a unitary change of the zero-field states of the groups; its eigenvalues do
    not depend on that. n_intensities : independent numbers in them. gap : chi2 is at most this much
    above the minimum over all W >= 0 (nan with gains or a nonlinear detector, where the problem is
    not convex). correlation : of neighbouring normalised residuals, 0 for a good fit. gains : per
    field. n_effective : pixels that count for features wider than the noise correlation.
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
    levels, sigma, offset : zero-field levels as for :class:`~starkfield.fit.levels.LevelFit`. Their
        g values go into ``g_values``, which know k_par and k_perp.
    g_values, gaps : lists of :class:`GValue` and :class:`Gap`.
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
                 sigma: float = 1.0, offset: str | None = "ground",
                 g_values: Sequence[GValue] = (), gaps: Sequence[Gap] = (), isotopes=None,
                 r2: float | None = None, neighbours: int = 1, cutoff: float = 1e-6):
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
        self._ion = _Ion(hamiltonian, list(dict.fromkeys(k for k, _ in sides)), r2, species,
                         neighbours)
        names = list(free)
        given, vary, constant, base, matrix = self._parameters(params, names, ties or {}, species)
        self._start = {n: given[n] for n in names}
        level_problem = None
        if levels is not None:
            level_problem = self._level_problem(levels, sigma, offset, vary, constant)
        self.problem = _Problem(self._ion, [_MapModel(self._ion, m, cutoff) for m in maps],
                                level_problem, g_values, gaps, names, constant, vary, base, matrix)
        self._set_bounds(dict(bounds or {}))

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

    # -------------------------------------------------------- use
    def fit(self, method: str = "lm", start: Mapping[str, float] | None = None, seed: int = 0,
            n_starts: int = 20, callback: Callable | None = None, **options) -> FitResult:
        """Fit and return a :class:`~starkfield.fit.result.FitResult`.

        ``"lm"`` is a local fit from ``params`` (or ``start``, which may name some of the free
        parameters). It can end in a side minimum if the lines start more than a width away from the
        observed ones. The other methods are those of :meth:`starkfield.fit.levels.LevelFit.fit`,
        without "stages"; each of their trial points costs a full evaluation of the maps.
        :func:`~starkfield.fit.uncertainty.profile` and
        :func:`~starkfield.fit.uncertainty.bootstrap` work on the result; leave-one-out does not.
        """
        if method == "stages":
            raise ValueError("method='stages' is for level fits")
        problem = self.problem
        x0 = self._vector(start)
        if np.any((x0 < problem.lo) | (x0 > problem.hi)):
            outside = np.flatnonzero((x0 < problem.lo) | (x0 > problem.hi))
            raise ValueError("start outside the bounds: "
                             + ", ".join(problem.names[i] for i in outside))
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
            sizes = m.sizes(zero)
            operators = [np.tensordot(part, _hermitian_basis([n]), 1)
                         for n, (_, part) in zip(sizes, _by_block(s.v, sizes))]
            model = m.response(s.absorbance, m._saturation(values))[0]
            mean = m.raw.sum(axis=1) / np.maximum(m.valid.sum(axis=1), 1)
            total = np.sum((m.raw - mean[:, None])[m.valid] ** 2)
            rho, r = m.map.correlation, s.residual[m.valid]
            out.append(MapReport(
                m.map.name, model.T, float(r @ r), m.n_data, m.n_data * (1 - rho) / (1 + rho),
                float(1 - np.sum((m.raw - model)[m.valid] ** 2) / total), list(m.blocks), operators,
                s.rank - (len(s.gains) - 1 if m.map.gains else 0), s.gap, s.gains,
                _neighbour_correlation(s.residual, m.valid)))
        return out

    def simulate(self, params: Mapping[str, float] | None = None, noise: float = 0.0,
                 seed: int = 0, operators: Sequence | None = None) -> list[FieldMap]:
        """The maps with calculated intensities, without background, for tests and planning.

        params : values for any parameters, free or not (ties hold). operators : transition
            operators, matrices in the basis of the ion whose intensities are added, e.g. those of
            :func:`starkfield.optical.dipole_operator`; default: the magnetic dipole
            (k L + g_s S)_x,y,z. Used for ``intensity="operator"``; other scales are 1.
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
        zero, rng = self._ion.solve(values), np.random.default_rng(seed)
        channels = zero.moments if operators is None else list(operators)
        out = []
        for m in problem.maps:
            sizes = m.sizes(zero)
            lines, _ = m.lines(zero, m.sides(zero, values), values, sizes)
            parts = []
            for (_, j), n in zip(m.blocks, sizes):
                w = np.eye(1)
                if m.map.transitions[j].intensity == "operator":
                    w = self._operator(zero, m.map.transitions[j], channels)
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
