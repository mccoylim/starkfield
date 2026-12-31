# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""One-photon optical intensities of l^n - l^n transitions: magnetic and electric dipole.

Line strengths are kept as S_md = |<f|k L + g_s S|i>|^2 (units mu_B^2; k: orbital reduction) and
S_ed = |<f|D|i>|^2 (cm^2,
the dipole moment being -e D). With the vacuum wavenumber v (m^-1), refractive index n and local
field factor L_f, the spontaneous rate and the absorption oscillator strength are, for an initial
level of degeneracy g (B. Henderson and G. F. Imbusch, Optical Spectroscopy of Inorganic Solids,
1989),

    A = 16 pi^3 v^3 / (3 eps0 h g_upper) * (n L_f^2 e^2 S_ed + n^3 mu_B^2 S_md / c^2)
    f = 8 pi^2 m_e c v / (3 h e^2 g_lower) * (L_f^2/n e^2 S_ed + n mu_B^2 S_md / c^2)

L_f = (n^2 + 2)/3 (virtual cavity) or 3 n^2/(2 n^2 + 1) (empty cavity); it acts on the electric
field only.

Free-ion multiplets: :func:`free_ion_states` (squared U^(k), MD strengths, Judd-Ofelt).
Crystal-field states: :class:`Transitions` (polarised amplitudes, ED-MD interference, Zeeman), which
takes a level scheme or plain arrays. No two-photon and no vibronic intensity.

Intensity parameters A^lambda_tp (cm) are those of M. F. Reid and F. S. Richardson, J. Chem. Phys.
79, 5735 (1983), in the form printed by G. W. Burdick et al., Mol. Phys. 101, 909 (2003),
10.1080/0026897021000046744:

    D_q = sum_{lambda t p} A^lambda_tp U^lambda_{p+q} (-1)^q <lambda p+q, 1 -q | t p>,
    lambda = 2, 4, 6;  t = lambda - 1, lambda, lambda + 1;  A_{t,-p} = (-1)^(t+p+1) conj(A_tp).

Names are "A{lambda}{t}{p}" (real part) and the same with "i" (imaginary part), e.g. "A232i".
Other notations (same source): A^lambda_tp = -(2 lambda + 1) (2t + 1)^(-1/2) A_tp Xi(t, lambda) for
the Judd-Ofelt-Axe crystal-field parameters A_tp (odd t only), often collected as B_{lambda t p} =
A_tp Xi(t, lambda); the "vector crystal field" form D_q = sum B^lambda_{lq} U^lambda_l has
B^lambda_{p+q,q} = sum_t A^lambda_tp (-1)^q <lambda p+q, 1 -q | t p>. The multiplet parameters are
Omega_lambda = sum_{tp} |A^lambda_tp|^2 / (2 lambda + 1).

Normalisation. There is no factor 1/(2t + 1) in this sum. It belongs to the other common form: with
the relation above, Omega_lambda = (2 lambda + 1) sum_{tp} |B_{lambda t p}|^2 / (2t + 1). Convert
published B_{lambda t p} or A_tp before using them here.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from numbers import Real

import numpy as np
from scipy import constants as sc
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.special import wofz

from .angular import clebsch_gordan
from .constants import G_S, MU_B, MU_B_SI
from .levels import equal_groups, finite_vector, populations
from .magnetism import zeeman_operators
from .symmetry import PointGroup, _rank_columns, _rref

__all__ = ["local_field", "oscillator_strength", "einstein_a", "integrated_cross_section",
           "quantum_efficiency", "FreeIon", "free_ion_states", "JuddOfeltFit",
           "fit_judd_ofelt", "intensity_basis", "expand_intensity", "check_intensity",
           "dipole_operator", "omega_parameters", "Transitions", "LineList",
           "absorption_spectrum", "emission_spectrum", "mcd_spectrum", "voigt", "lineshape",
           "air_index", "to_wavenumber", "from_wavenumber"]

log = logging.getLogger(__name__)

_R_E = sc.physical_constants["classical electron radius"][0]      # m
_MD_LENGTH_CM = MU_B_SI / (sc.e * sc.c) * 100.0                   # mu_B / (e c) = hbar/(2 m c)
_RANKS = (2, 4, 6)


# ---------------------------------------------------------------- scalar formulas

def local_field(n, kind: str = "virtual"):
    """Electric local-field factor L_f of a host of refractive index n.

    "virtual": (n^2 + 2)/3; "empty": 3 n^2/(2 n^2 + 1); "none": 1.
    """
    n = np.asarray(n, float)
    if kind == "virtual":
        return (n**2 + 2) / 3
    if kind == "empty":
        return 3 * n**2 / (2 * n**2 + 1)
    if kind == "none":
        return np.ones_like(n)
    raise ValueError(f"local field must be 'virtual', 'empty' or 'none', not {kind!r}")


def oscillator_strength(nu, s_ed=0.0, s_md=0.0, g_lower=1, n=1.0, local: str = "virtual"):
    """Absorption oscillator strengths (f_ed, f_md) for isotropic light.

    nu: cm^-1; s_ed: cm^2 and s_md: mu_B^2, summed over all states of both levels; g_lower:
    degeneracy of the initial level (2J + 1 for a multiplet). See the module docstring.
    """
    n = np.asarray(n, float)
    pre = 8 * np.pi**2 * sc.m_e * sc.c * np.asarray(nu, float) * 100 / (3 * sc.h * g_lower)
    f_ed = pre * local_field(n, local) ** 2 / n * np.asarray(s_ed) * 1e-4
    f_md = pre * n * np.asarray(s_md) * (_MD_LENGTH_CM * 1e-2) ** 2
    return f_ed, f_md


def einstein_a(nu, s_ed=0.0, s_md=0.0, g_upper=1, n=1.0, local: str = "virtual"):
    """Spontaneous emission rates (A_ed, A_md) in s^-1; arguments as in oscillator_strength."""
    n = np.asarray(n, float)
    pre = (16 * np.pi**3 * (np.asarray(nu, float) * 100) ** 3 * sc.e**2
           / (3 * sc.epsilon_0 * sc.h * g_upper))
    a_ed = pre * n * local_field(n, local) ** 2 * np.asarray(s_ed) * 1e-4
    a_md = pre * n**3 * np.asarray(s_md) * (_MD_LENGTH_CM * 1e-2) ** 2
    return a_ed, a_md


def integrated_cross_section(f):
    """Integral of the absorption cross section over wavenumber, pi r_e f, in cm^2 cm^-1."""
    return np.pi * _R_E * 100 * np.asarray(f)


def quantum_efficiency(tau_measured: float, tau_radiative: float) -> float:
    """Radiative quantum efficiency tau_measured / tau_radiative (same units)."""
    return tau_measured / tau_radiative


# ---------------------------------------------------------------- spectral axis and line shapes

def air_index(wavelength_vacuum_nm):
    """Refractive index of standard dry air (15 C, 101.325 kPa), for vacuum wavelengths in nm.

    E. R. Peck and K. Reeder, J. Opt. Soc. Am. 62, 958 (1972), 10.1364/JOSA.62.000958; fitted
    for 185-1700 nm.
    """
    s2 = (1000.0 / np.asarray(wavelength_vacuum_nm, float)) ** 2
    return 1 + 8.06051e-5 + 2.480990e-2 / (132.274 - s2) + 1.74557e-4 / (39.32957 - s2)


def to_wavenumber(x, unit: str = "cm^-1"):
    """Vacuum wavenumber (cm^-1) from "cm^-1", "nm" (vacuum), "nm_air" or "THz"."""
    x = np.asarray(x, float)
    if unit == "cm^-1":
        return x
    if unit == "nm":
        return 1e7 / x
    if unit == "nm_air":
        vacuum = x
        for _ in range(3):
            vacuum = x * air_index(vacuum)
        return 1e7 / vacuum
    if unit == "THz":
        return x * 1e12 / (sc.c * 100)
    raise ValueError(f"unit must be 'cm^-1', 'nm', 'nm_air' or 'THz', not {unit!r}")


def from_wavenumber(nu, unit: str = "cm^-1"):
    """Inverse of :func:`to_wavenumber`."""
    nu = np.asarray(nu, float)
    if unit == "cm^-1":
        return nu
    if unit == "nm":
        return 1e7 / nu
    if unit == "THz":
        return nu * sc.c * 100 / 1e12
    if unit == "nm_air":
        return 1e7 / nu / air_index(1e7 / nu)
    raise ValueError(f"unit must be 'cm^-1', 'nm', 'nm_air' or 'THz', not {unit!r}")


def voigt(x, fwhm_gauss: float = 0.0, fwhm_lorentz: float = 0.0):
    """Unit-area Voigt profile centred at zero (either width may be zero), via wofz."""
    if not (0 <= fwhm_gauss < np.inf and 0 <= fwhm_lorentz < np.inf):
        raise ValueError("line widths must be finite and not negative")
    x = np.asarray(x, float)
    half = fwhm_lorentz / 2
    if fwhm_gauss == 0:
        if half == 0:
            raise ValueError("a line needs a Gaussian or a Lorentzian width")
        return half / np.pi / (x**2 + half**2)
    sigma = fwhm_gauss / np.sqrt(8 * np.log(2))
    return wofz((x + 1j * half) / (sigma * np.sqrt(2))).real / (sigma * np.sqrt(2 * np.pi))


def lineshape(x, fwhm, shape="gaussian", eta: float = 0.5):
    """Unit-area line profile at offset x from the line centre.

    shape: "gaussian", "lorentzian", "pseudo-voigt" (eta of Lorentzian and 1 - eta of Gaussian,
    same FWHM), "voigt" (fwhm = (gaussian, lorentzian)) or a callable shape(x).
    """
    if callable(shape):
        return shape(x)
    if shape == "gaussian":
        return voigt(x, fwhm, 0.0)
    if shape == "lorentzian":
        return voigt(x, 0.0, fwhm)
    if shape == "pseudo-voigt":
        return eta * voigt(x, 0.0, fwhm) + (1 - eta) * voigt(x, fwhm, 0.0)
    if shape == "voigt":
        return voigt(x, *fwhm)
    raise ValueError(f"unknown line shape {shape!r}")


# ---------------------------------------------------------------- free-ion multiplets

@dataclass(eq=False)
class FreeIon:
    """Intermediate-coupled free-ion levels of an ion, sorted by energy.

    energies (cm^-1, absolute), J and labels (dominant S L J component) per level; ``vectors`` are
    the coefficients (columns) on ``ion.levels``. Matrices below are indexed [level, level].
    """

    ion: object
    energies: np.ndarray
    J: np.ndarray
    labels: tuple
    vectors: np.ndarray

    def find(self, label: str) -> int:
        """Index of the level labelled ``label``. A name without the repeat number of the term
        ("5D0" for "5D(1)0", "5D(2)0" ...) gives the lowest level of that name."""
        plain = label.replace(" ", "")
        for names in (self.labels, [re.sub(r"\(\d+\)", "", name) for name in self.labels]):
            if plain in names:                  # levels are sorted by energy
                return names.index(plain)
        raise ValueError(f"no level {label!r} in this basis")

    def _reduced(self, matrix: np.ndarray) -> np.ndarray:
        pick = [lev.index for lev in self.ion.levels]
        return (self.vectors.T @ matrix[np.ix_(pick, pick)] @ self.vectors) ** 2

    @cached_property
    def u2(self) -> np.ndarray:
        """|<J||U^(lambda)||J'>|^2, shape (3, nlevel, nlevel) for lambda = 2, 4, 6.

        Ranks above 2l (lambda = 6 of a d shell) are zero.
        """
        zero = np.zeros((len(self.J),) * 2)
        return np.array([self._reduced(self.ion.configuration.reduced("U", k))
                         if k <= 2 * self.ion.l else zero for k in _RANKS])

    @cached_property
    def s_md(self) -> np.ndarray:
        """MD line strength |<J||L + g_s S||J'>|^2 (mu_B^2), summed over M, M' and components.

        Of the free ion, i.e. without orbital reduction (k = 1), as are :meth:`radiative` and the
        Judd-Ofelt analysis; :class:`Transitions` takes k.
        """
        table = self.ion.configuration
        return self._reduced(table.reduced("L") + G_S * table.reduced("S"))

    def s_ed(self, omega) -> np.ndarray:
        """Judd-Ofelt ED line strength sum_lambda Omega_lambda U^2 (cm^2), Omega in cm^2.

        B. R. Judd, Phys. Rev. 127, 750 (1962); G. S. Ofelt, J. Chem. Phys. 37, 511 (1962).
        """
        return np.tensordot(np.asarray(omega, float), self.u2, 1)

    def states(self, levels) -> tuple[np.ndarray, np.ndarray]:
        """(energies, vectors in the ion basis) of all M states of the listed levels."""
        ion = self.ion
        energies, columns = [], []
        for i in np.atleast_1d(levels):
            members = np.flatnonzero(np.array([lev.J for lev in ion.levels]) == self.J[i])
            for m in np.arange(round(2 * self.J[i]) + 1) - self.J[i]:
                column = np.zeros(ion.dim)
                for k in members:
                    column[(ion.level_index == k) & (ion.M == m)] = self.vectors[k, i]
                columns.append(column)
                energies.append(self.energies[i])
        return np.array(energies), np.array(columns).T

    def radiative(self, upper, omega=(0, 0, 0), n=1.0, local: str = "virtual") -> dict:
        """Judd-Ofelt emission from one level to all lower ones.

        upper: level index or label; omega: (Omega_2, Omega_4, Omega_6) in cm^2; n: refractive
        index (number, or one per lower level). Returns arrays "lower", "nu" (cm^-1), "A_ed",
        "A_md" (s^-1), "branching", and the radiative "lifetime" (s). For the ground level the
        arrays are empty and the lifetime is infinite.
        """
        u = self.find(upper) if isinstance(upper, str) else int(upper)
        group = equal_groups(self.energies)
        lower = np.flatnonzero(group < group[u])
        nu = self.energies[u] - self.energies[lower]
        a_ed, a_md = einstein_a(nu, self.s_ed(omega)[u, lower], self.s_md[u, lower],
                                2 * self.J[u] + 1, n, local)
        total = a_ed + a_md
        rate = float(total.sum())
        return {"lower": lower, "nu": nu, "A_ed": a_ed, "A_md": a_md,
                "branching": total / rate if rate else total,
                "lifetime": 1 / rate if rate else float("inf")}


def free_ion_states(ion, params: Mapping[str, float]) -> FreeIon:
    """Diagonalise the free-ion Hamiltonian in the levels of ``ion`` (crystal-field names ignored).

    >>> from starkfield import Ion, free_ion
    >>> er = free_ion_states(Ion("Er3+"), free_ion("Er3+"))
    >>> er.labels[1], round(float(er.u2[2, 0, 1]), 2)
    ('4I13/2', 1.43)
    """
    table = ion.configuration
    pick = [lev.index for lev in ion.levels]
    h = np.zeros((len(pick), len(pick)))
    for name, value in params.items():
        if name in table.scalar_names:
            h += value * table.scalar(name)[np.ix_(pick, pick)]
        elif not re.fullmatch(r"B\d\di?", name):
            raise ValueError(f"unknown free-ion parameter {name!r}")
    js = np.array([lev.J for lev in ion.levels])
    energies, vectors, labels, j_out = [], [], [], []
    for j in np.unique(js):
        members = np.flatnonzero(js == j)
        e, c = np.linalg.eigh(h[np.ix_(members, members)])
        rows, cols = linear_sum_assignment(c**2, maximize=True)      # one label per state
        for r, col in zip(rows, cols):
            full = np.zeros(len(js))
            full[members] = c[:, col]
            energies.append(e[col])
            vectors.append(full)
            labels.append(ion.levels[members[r]].label)
            j_out.append(j)
    order = np.argsort(energies)
    return FreeIon(ion, np.array(energies)[order], np.array(j_out)[order],
                   tuple(labels[i] for i in order), np.array(vectors).T[:, order])


# ---------------------------------------------------------------- Judd-Ofelt fit

@dataclass(eq=False)
class JuddOfeltFit:
    """Result of :func:`fit_judd_ofelt`. omega and its covariance are in cm^2 and cm^4.

    ``condition`` is the condition number of the weighted design matrix with its columns scaled to
    unit length: relative errors of f_exp or U^2 may reach Omega multiplied by up to this factor.
    """

    omega: np.ndarray
    covariance: np.ndarray
    rms: float                 #: sqrt(sum (f_exp - f_calc)^2 / (bands - 3))
    f_calc: np.ndarray         #: ED + MD
    f_md: np.ndarray
    condition: float

    @property
    def errors(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance))


def fit_judd_ofelt(nu, f_exp, u2, g_lower, n=1.0, s_md=0.0, sigma=None,
                   local: str = "virtual") -> JuddOfeltFit:
    """Least-squares Omega_2,4,6 from measured absorption oscillator strengths.

    Parameters
    ----------
    nu : band barycentres, cm^-1.          f_exp : measured oscillator strengths.
    u2 : (bands, 3) squared U^(2,4,6); sum the rows of overlapping multiplets of one band.
    g_lower : 2J + 1 of the initial level. n : refractive index, number or per band.
    s_md : MD line strength per band (mu_B^2); its f is subtracted before the fit.
    sigma : standard errors of f_exp. With them the covariance is absolute, otherwise it is
        scaled by the residual variance.

    The problem is linear, so the solution is the global minimum. Nothing forces Omega >= 0. A
    warning is logged if ``condition`` exceeds 1000: tables give U^2 to three or four digits, so the
    bands then hardly determine the three parameters separately.
    """
    f_exp = np.asarray(f_exp, float)
    u2 = np.asarray(u2, float)
    f_md = np.broadcast_to(oscillator_strength(nu, 0.0, s_md, g_lower, n, local)[1], f_exp.shape)
    unit = oscillator_strength(nu, 1e-20, 0.0, g_lower, n, local)[0]   # f per 1e-20 cm^2
    design = np.broadcast_to(unit, f_exp.shape)[:, None] * u2
    weights = 1 / np.broadcast_to(1.0 if sigma is None else sigma, f_exp.shape)
    x = design * weights[:, None]
    y = (f_exp - f_md) * weights
    if np.linalg.matrix_rank(x) < 3:
        raise ValueError("these bands do not determine three Omega parameters")
    length = np.linalg.norm(x, axis=0)
    u, s, vt = np.linalg.svd(x / length, full_matrices=False)
    condition = float(s[0] / s[-1])
    if condition > 1000:
        log.warning("Judd-Ofelt fit: badly conditioned bands (condition number %.1e), the Omega "
                    "parameters are strongly correlated", condition)
    inverse = vt.T / s / length[:, None]              # x^+ = inverse u^T
    solution = inverse @ (u.T @ y)
    cov = inverse @ inverse.T                         # a Gram matrix: no negative variances
    dof = len(f_exp) - 3
    if sigma is None:
        cov = cov * (np.sum((y - x @ solution) ** 2) / dof if dof > 0 else np.nan)
    f_calc = design @ solution + f_md
    rms = float(np.sqrt(np.sum((f_exp - f_calc) ** 2) / dof)) if dof > 0 else float("nan")
    return JuddOfeltFit(solution * 1e-20, cov * 1e-40, rms, f_calc, np.array(f_md),
                        condition)


# ---------------------------------------------------------------- intensity parameters

# groups with two axis settings that allow different A^lambda_tp: (the default, how to say the other)
_SETTINGS = {
    "D2d": ('x is taken along a two-fold axis ("-42m")',
            'If x lies in a mirror plane in your axes, give "-4m2".'),
    "D3h": ('the two-fold axis is taken along x ("-62m")',
            'If it is along y in your axes, give "-6m2".'),
    "D3": ('the two-fold axis is taken along y ("312")',
           'If it is along x in your axes, give "321" (the setting "x").'),
    "C3v": ('the mirror normal is taken along y ("31m")',
            'If it is along x in your axes, give "3m1" (the setting "x").'),
    "D3d": ('the mirror normal is taken along y ("-31m")',
            'If it is along x in your axes, give "-3m1" (the setting "x").'),
}


def _site(group) -> PointGroup:
    """The point group; says once per group object which axis setting was taken, if not stated."""
    group = PointGroup(group) if isinstance(group, str) else group
    if (group.name in _SETTINGS and not getattr(group, "setting_stated", True)
            and not getattr(group, "_setting_said", False)):
        group._setting_said = True
        log.warning("Site group %s without its axis setting: %s. %s Levels and g values are the "
                    "same either way; polarised intensities and directions in the xy plane are "
                    "not.", group.name, *_SETTINGS[group.name])
    return group


def intensity_basis(group, l: int = 3) -> dict[str, dict[str, float]]:
    """Independent A^lambda_tp allowed by a point group: {free name: {name: coefficient}}.

    group: a :class:`~starkfield.symmetry.PointGroup` or its name. D_eff must be a polar vector of
    the site, so A^lambda_tp is invariant like a rank-t field with an extra det(g)^(t+1); for even
    t it is i times such a real-structured field (hermiticity).

    The allowed set of D2d, D3h, D3, C3v and D3d depends on the axis setting. If the name does not
    state it, a warning says which one is taken: D2d means "-42m" (x along a two-fold axis), and
    "-4m2" puts x in a mirror plane.

    >>> sorted(intensity_basis("D2d"))
    ['A222i', 'A232i', 'A432i', 'A442i', 'A452i', 'A652i', 'A662i', 'A666i', 'A672i', 'A676i']
    """
    group = _site(group)
    out: dict[str, dict[str, float]] = {}
    for lam in range(2, min(2 * l, 6) + 1, 2):
        for t in (lam - 1, lam, lam + 1):
            projector = sum(np.linalg.det(g) ** (t + 1) * group._field_action(t, g)
                            for g in group.operations) / group.order
            u, s, _ = np.linalg.svd(projector)
            rows, pivots = _rref(u[:, s > 0.5].T)
            names = []
            for p, imag in _rank_columns(t):
                if t % 2:
                    names.append((f"A{lam}{t}{p}{'i' if imag else ''}", 1.0))
                else:                       # A = i a: Re A = -Im a, Im A = Re a
                    names.append((f"A{lam}{t}{p}{'' if imag else 'i'}", -1.0 if imag else 1.0))
            for row, pivot in zip(rows, pivots):
                name, sign = names[pivot]
                out[name] = {names[j][0]: float(names[j][1] * row[j] / sign)
                             for j in np.flatnonzero(row)}
    return out


def expand_intensity(free: Mapping[str, float], group, l: int = 3) -> dict[str, float]:
    """All A^lambda_tp that follow from the independent ones (see :func:`intensity_basis`)."""
    _check_values(free)
    basis = intensity_basis(_site(group), l)
    unknown = sorted(set(free) - set(basis))
    if unknown:
        raise ValueError(f"{unknown} are not independent parameters of this group; "
                         f"use {sorted(basis)}")
    out: dict[str, float] = {}
    for name, value in free.items():
        for other, coefficient in basis[name].items():
            out[other] = out.get(other, 0.0) + coefficient * value
    return out


def check_intensity(A: Mapping[str, float], group, l: int = 3) -> None:
    """Raise ValueError unless all names exist, all values are finite and real, and the parameters
    are invariant under the site group."""
    _check_values(A)
    for name in A:
        _parse_intensity(name, l)
    group = _site(group)                                       # one object: one warning
    basis = intensity_basis(group, l)
    allowed = expand_intensity({name: A.get(name, 0.0) for name in basis}, group, l)
    scale = max((abs(v) for v in A.values()), default=0.0)
    bad = sorted(name for name in set(A) | set(allowed)
                 if abs(A.get(name, 0.0) - allowed.get(name, 0.0)) > 1e-8 * scale)
    if bad:
        raise ValueError(f"A^lambda_tp {bad} break the site symmetry; independent: {sorted(basis)}")


def _check_values(A: Mapping[str, float]) -> None:
    for name, value in A.items():
        if np.iscomplexobj(value):
            raise ValueError(f"{name} is complex; give its imaginary part as a separate real number "
                             'with the name ending in "i", e.g. "A232i"')
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")


def _parse_intensity(name: str, l: int) -> tuple[int, int, int, bool]:
    match = re.fullmatch(r"A(\d)(\d)(\d)(i?)", name)
    if match:
        lam, t, p, imag = int(match[1]), int(match[2]), int(match[3]), match[4] == "i"
        hermitian_zero = p == 0 and imag == bool(t % 2)      # A_t0 is real (t odd) or imaginary
        if lam in _RANKS and lam <= 2 * l and abs(t - lam) <= 1 and p <= t and not hermitian_zero:
            return lam, t, p, imag
    raise ValueError(f"no such intensity parameter: {name!r}")


def omega_parameters(A: Mapping[str, float], l: int = 3) -> np.ndarray:
    """(Omega_2, Omega_4, Omega_6) = sum_{t,p} |A^lambda_tp|^2 / (2 lambda + 1), in cm^2."""
    _check_values(A)
    out = np.zeros(3)
    for name, value in A.items():
        lam, _, p, _ = _parse_intensity(name, l)
        out[lam // 2 - 1] += (1 + (p > 0)) * value**2 / (2 * lam + 1)
    return out


def dipole_operator(ion, A: Mapping[str, float], group=None) -> np.ndarray:
    """Cartesian D_eff (cm) in the ion basis, shape (3, dim, dim); the dipole moment is -e D.

    A: {name: value in cm}, all non-zero components with p >= 0 (:func:`expand_intensity`).
    With ``group`` the parameters are checked against the site symmetry.
    """
    _check_values(A)
    if group is not None:
        check_intensity(A, group, ion.l)
    values: dict[tuple[int, int, int], complex] = {}
    for name, value in A.items():
        lam, t, p, imag = _parse_intensity(name, ion.l)
        values[lam, t, p] = values.get((lam, t, p), 0) + value * (1j if imag else 1)
    for (lam, t, p), value in list(values.items()):
        if p:
            values[lam, t, -p] = (-1) ** (t + p + 1) * np.conj(value)
    spherical = {q: sparse.csr_matrix((ion.dim, ion.dim), dtype=complex) for q in (-1, 0, 1)}
    for (lam, t, p), value in values.items():
        for q in (-1, 0, 1):
            if abs(p + q) <= lam:
                cg = clebsch_gordan(lam, p + q, 1, -q, t, p)
                if cg:
                    spherical[q] = spherical[q] + (-1) ** q * cg * value * ion.U(lam, p + q)
    plus, zero, minus = (spherical[q].toarray() for q in (1, 0, -1))
    return np.array([(minus - plus) / np.sqrt(2), 1j * (minus + plus) / np.sqrt(2), zero])


# ---------------------------------------------------------------- transitions between states

def _orbital_reduction(obj, k) -> float:
    """The orbital reduction factor: ``k``, by default that of the scheme ``obj``, else 1."""
    own = getattr(obj, "k", None)                    # a LevelScheme has one, an Ion none
    if k is None:
        return 1.0 if own is None else own
    if not isinstance(k, Real) or not 0 < k < np.inf:
        raise ValueError("k is the orbital reduction factor of L (not a wave vector), a positive "
                         f"number, not {k!r}")
    if own is not None and k != own and np.any(obj.B):
        raise ValueError(f"the states were solved in a field with k = {own:g}, not {k:g}: give the "
                         "same k to solve")
    return float(k)


def _unpack(obj, energies, vectors, k=None):
    """(ion, energies per state, vectors, orbital reduction) from a level scheme or from plain
    arrays."""
    ion = obj
    if vectors is None and energies is None:
        ion, energies, vectors = obj.ion, obj.energies, obj.vectors
    if energies is None or vectors is None:
        raise ValueError("give both energies and vectors, or a level scheme with eigenvectors")
    energies, vectors = np.asarray(energies, float), np.asarray(vectors)
    if len(energies) != vectors.shape[1]:          # one energy per level of a LevelScheme
        energies = np.repeat(energies, obj.degeneracy)
    return ion, energies, vectors, _orbital_reduction(obj, k)


def _select(energies: np.ndarray, which) -> np.ndarray:
    """State indices from None, a slice, an index or mask array, or a (low, high) energy window
    (tuple, cm^-1 above the ground state)."""
    index = np.arange(len(energies))
    if which is None:
        return index
    if isinstance(which, tuple):
        e = energies - energies.min()
        return index[(e >= which[0]) & (e <= which[1])]
    return np.atleast_1d(index[which])


def _geometry(pol, k):
    """(E unit vector, k unit vector) for a named or explicit polarisation; None if isotropic."""
    x, y, z = np.eye(3)
    if k is not None:
        k = finite_vector(k, "k", nonzero=True)
        k = k / np.linalg.norm(k)
    if isinstance(pol, str):
        if pol == "isotropic":
            return None
        named = {"pi": (z, x), "sigma": (y, x), "alpha": (x, z)}
        if pol in named:
            if k is not None:
                raise ValueError(f"{pol!r} fixes k; give E as a vector for another geometry")
            return named[pol]
        if pol not in ("+", "-"):
            raise ValueError("pol: 'isotropic', 'pi', 'sigma', 'alpha', '+', '-' or a vector")
        k = z if k is None else k
        e1 = np.cross(y if abs(k[1]) < 0.9 else z, k)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(k, e1)
        e = -(e1 + 1j * e2) / np.sqrt(2) if pol == "+" else (e1 - 1j * e2) / np.sqrt(2)
        return e, k
    e = np.asarray(pol, complex)
    if e.shape != (3,) or not np.isfinite(e).all() or not e.any():
        raise ValueError("E must be a non-zero vector of three finite numbers")
    e = e / np.linalg.norm(e)
    if k is None:
        return e, None
    if abs(k @ e) > 1e-8:
        raise ValueError("E must be perpendicular to k")
    return e, k


@dataclass(eq=False)
class LineList:
    """Lines between (degenerate) levels.

    Per line: energy (cm^-1, between the mean energies of the two levels), initial and final (first
    chosen state of each level), e_initial (cm^-1 above the ground state), g_initial (number of
    chosen states in the initial level), and strength = sum over final states, average over those
    initial states of f (absorption) or of the rate in s^-1 (emission; per steradian if polarised).
    ``ensemble`` holds the energies (cm^-1, as computed) of the states that share the population and
    ``by_state`` (lines, states of the ensemble), sparse, the strength from each of them.
    """

    kind: str
    energy: np.ndarray
    initial: np.ndarray
    final: np.ndarray
    e_initial: np.ndarray
    g_initial: np.ndarray
    strength: np.ndarray
    ensemble: np.ndarray
    by_state: sparse.csr_matrix

    def __len__(self) -> int:
        return len(self.energy)

    def weighted(self, T: float) -> np.ndarray:
        """Per line, the sum over initial states of population times strength.

        Each state has its own Boltzmann population, also inside a level, so the result does not
        depend on the ``tol`` that grouped the states.
        """
        if not len(self):
            return self.strength
        return self.by_state @ populations(self.ensemble, T)


class Transitions:
    """Dipole matrix elements between the states of an ion.

    Parameters
    ----------
    scheme : a level scheme (with .ion, .energies, .vectors), or the ion if ``energies`` (n,) in
        cm^-1 and ``vectors`` (ion.dim, n) are given.
    A : intensity parameters A^lambda_tp in cm (all components, p >= 0); None for MD only.
    group : site group to check ``A`` against.
    k : orbital reduction factor of L in the magnetic dipole, by default that of the scheme, 1 with
        energies and vectors. In :meth:`intensity` and :meth:`lines`, k is the wave vector of light.

    ``md[:, f, i]`` = <f|mu|i>/mu_B = -<f|k L + g_s S|i> and ``ed[:, f, i]`` = -<f|D|i> (cm), both
    Cartesian. The sign of the ED-MD interference follows the sign convention of ``A``.

    >>> from starkfield import Ion
    >>> yb = Ion("Yb3+")
    >>> t = Transitions(yb, np.zeros(yb.dim), np.eye(yb.dim))
    >>> round(float(t.line_strength(yb.states_of("2F7/2"), yb.states_of("2F5/2"))[1]), 2)
    3.44
    """

    def __init__(self, scheme, energies=None, vectors=None, *, A=None, group=None, k=None):
        ion, self.energies, v, k = _unpack(scheme, energies, vectors, k)
        self.ion = ion
        vh = v.conj().T
        self.md = np.array([-(vh @ (op @ v)) for op in zeeman_operators(ion, k)])
        if A:
            self.ed = np.array([-(vh @ d @ v) for d in dipole_operator(ion, A, group)])
        else:
            self.ed = np.zeros_like(self.md)

    def zeeman(self, B) -> Transitions:
        """The same states in a magnetic field B (tesla, crystal frame).

        H = diag(E) + mu_B B.(k L + g_s S) is diagonalised inside the states held here: exact if
        they
        span the ion basis, otherwise mixing with the missing states is neglected.
        """
        field = finite_vector(B, "B (tesla)")
        h = np.diag(self.energies) - MU_B * np.tensordot(field, self.md, 1)
        energies, w = np.linalg.eigh(h)
        out = object.__new__(Transitions)
        out.ion, out.energies = self.ion, energies
        out.md = w.conj().T @ self.md @ w
        out.ed = w.conj().T @ self.ed @ w
        return out

    def line_strength(self, initial, final) -> tuple[float, float]:
        """(S_ed in cm^2, S_md in mu_B^2) summed over the chosen states and all components."""
        i, f = _select(self.energies, initial), _select(self.energies, final)
        block = np.ix_(range(3), f, i)
        return (float(np.sum(np.abs(self.ed[block]) ** 2)),
                float(np.sum(np.abs(self.md[block]) ** 2)))

    def intensity(self, pol="isotropic", k=None, n: float = 1.0,
                  local: str = "virtual") -> np.ndarray:
        """|L_f E.d + n mu.(k x E)/c|^2 / e^2 (cm^2) between all states, indexed [final, initial].

        pol: "isotropic" (orientation average: a third of the sum, no interference); "pi"
        (E || z, k || x), "sigma" (E || y, k || x), "alpha" (E || x, k || z) for a uniaxial crystal
        with c = z. "alpha" is linearly polarised along x. It equals unpolarised axial light only if
        x and y are equivalent for the lines in question; else average E || x and E || y. "+" or "-"
        (helicity about k, default z; "+" absorbs Delta M = +1); or a complex E vector with its
        wavevector k. n: refractive index.
        """
        every = np.arange(len(self.energies))
        return self._intensity(every, every, pol, k, n, local)

    def _intensity(self, final, initial, pol, k, n, local) -> np.ndarray:
        """The block of :meth:`intensity` for these final and initial states."""
        ed, md = (m[:, final[:, None], initial] for m in (self.ed, self.md))
        f_local = float(local_field(n, local))
        geometry = _geometry(pol, k)
        if geometry is None:
            return (f_local**2 * np.sum(np.abs(ed) ** 2, axis=0)
                    + (n * _MD_LENGTH_CM) ** 2 * np.sum(np.abs(md) ** 2, axis=0)) / 3
        e, direction = geometry
        amplitude = f_local * np.tensordot(e, ed, 1)
        if direction is None:
            if np.abs(self.md).max(initial=0) > 1e-12:
                raise ValueError("give k: the magnetic-dipole amplitude depends on it")
        else:
            amplitude = amplitude + n * _MD_LENGTH_CM * np.tensordot(np.cross(direction, e), md, 1)
        return np.abs(amplitude) ** 2

    def rates(self, n: float = 1.0, local: str = "virtual") -> np.ndarray:
        """Spontaneous rates A[upper, lower] (s^-1), all directions and polarisations."""
        nu = np.clip(self.energies[:, None] - self.energies[None, :], 0, None)
        s_ed = np.sum(np.abs(self.ed) ** 2, axis=0).T
        s_md = np.sum(np.abs(self.md) ** 2, axis=0).T
        a_ed, a_md = einstein_a(nu, s_ed, s_md, 1, n, local)
        return a_ed + a_md

    def lines(self, kind: str = "absorption", pol="isotropic", k=None, n: float = 1.0,
              local: str = "virtual", initial=None, final=None, tol: float = 1e-6,
              cutoff: float = 0.0) -> LineList:
        """Line list; states closer than ``tol`` (cm^-1) form one level, for the listing only.

        Transitions inside a level are left out.

        kind "absorption": initial below final, population shared by all states. "emission":
        initial above final, population shared by the ``initial`` states (give the emitting
        manifold for photoluminescence; all states means thermal emission). Emission strengths are
        rates A (s^-1), or dA/dOmega (s^-1 sr^-1) into direction k with polarisation E.
        initial, final: None, slice, indices, mask or (low, high) window in cm^-1 above the ground
        state. If only a part of a level is chosen, the line has the average over the chosen initial
        states, ``g_initial`` is their number, and only they contribute to ``weighted``. Lines with
        strength <= cutoff are dropped.
        """
        if kind not in ("absorption", "emission"):
            raise ValueError("kind must be 'absorption' or 'emission'")
        order = np.argsort(self.energies, kind="stable")
        energies = self.energies[order]
        level = np.r_[0, np.cumsum(np.diff(energies) > tol)]
        i, f = (np.flatnonzero(np.isin(order, _select(self.energies, s))) for s in (initial, final))
        # s[initial, final]. _intensity() is [absorbing final, absorbing initial]; emission of a
        # photon with (k, E) has the conjugate amplitude of its absorption, so no transpose there.
        if kind == "absorption":
            sign, s = 1, self._intensity(order[f], order[i], pol, k, n, local).T
        else:
            sign, s = -1, self._intensity(order[i], order[f], pol, k, n, local)
        nu = np.clip(sign * (energies[f] - energies[i][:, None]), 0, None)
        if kind == "absorption":
            s = 8 * np.pi**2 * sc.m_e * sc.c * nu * 100 / (sc.h * n) * s * 1e-4
        else:
            pre = 2 * np.pi**2 * (nu * 100) ** 3 * n * sc.e**2 / (sc.epsilon_0 * sc.h)
            if isinstance(pol, str) and pol == "isotropic":      # 4 pi sr, two polarisations
                pre = pre * 8 * np.pi
            s = pre * s * 1e-4

        # merge the chosen states of each level: sum over final, average over initial states
        level_i, start_i, g = np.unique(level[i], return_index=True, return_counts=True)
        level_f, start_f, g_f = np.unique(level[f], return_index=True, return_counts=True)
        s = np.add.reduceat(s, start_f, axis=1)
        strength = np.add.reduceat(s, start_i, axis=0) / g[:, None]
        e_i = np.add.reduceat(energies[i] - energies[0], start_i) / g
        e_f = np.add.reduceat(energies[f] - energies[0], start_f) / g_f
        a, b = np.nonzero((sign * (level_f - level_i[:, None]) > 0) & (strength > cutoff))

        # the chosen initial states of every line, one after the other
        line = np.repeat(np.arange(len(a)), g[a])
        state = np.arange(len(line)) + (start_i[a] - np.r_[0, np.cumsum(g[a])][:-1])[line]
        ensemble, member = (energies, i) if kind == "absorption" else (energies[i],
                                                                       np.arange(len(i)))
        by_state = sparse.csr_matrix((s[state, b[line]], (line, member[state])),
                                     shape=(len(a), len(ensemble)))
        return LineList(kind, sign * (e_f[b] - e_i[a]), order[i[start_i]][a], order[f[start_f]][b],
                        e_i[a], g[a], strength[a, b], ensemble, by_state)


def _line_list(lines, kind: str, options: dict) -> LineList:
    """The LineList of a spectrum function, which gets a Transitions or a finished list."""
    if isinstance(lines, Transitions):
        return lines.lines(kind, **options)
    if options:
        raise ValueError(f"{', '.join(options)}: these options belong to the calculation of the "
                         "lines, and a LineList is already calculated; give them to "
                         "Transitions.lines(), or give the Transitions here")
    return lines


def _broaden(lines: LineList, weights, x, fwhm, shape, eta, unit) -> np.ndarray:
    nu = to_wavenumber(x, unit)
    out = np.zeros(np.shape(nu))
    for energy, weight in zip(lines.energy, weights):
        if weight:
            out = out + weight * lineshape(nu - energy, fwhm, shape, eta)
    return out


def absorption_spectrum(lines, x, T: float, fwhm=1.0, shape="gaussian", eta: float = 0.5,
                        unit: str = "cm^-1", **line_options) -> np.ndarray:
    """Absorption cross section per ion (cm^2) on the axis x (cm^-1, nm, nm_air or THz).

    lines: a LineList, or a :class:`Transitions` (then ``line_options`` go to its ``lines``).
    fwhm in cm^-1 and shape as in :func:`lineshape`. Stimulated emission is not subtracted.
    """
    lines = _line_list(lines, "absorption", line_options)
    if lines.kind != "absorption":
        raise ValueError("these are emission lines")
    weights = integrated_cross_section(lines.weighted(T))
    return _broaden(lines, weights, x, fwhm, shape, eta, unit)


def emission_spectrum(lines, x, T: float, fwhm=1.0, shape="gaussian", eta: float = 0.5,
                      unit: str = "cm^-1", per: str = "cm^-1", **line_options) -> np.ndarray:
    """Spontaneous photon rate per ion and per cm^-1 (s^-1 cm; also per sr if polarised).

    Arguments as in :func:`absorption_spectrum`. The density stays per cm^-1 whatever the unit of
    the axis, so its integral over a nm axis is not the rate. ``per="axis"`` gives the density per
    unit of the axis, multiplied by |d nu/dx| (nu^2/1e7 for nm). Multiply by h c nu for power.
    """
    if per not in ("cm^-1", "axis"):
        raise ValueError("per must be 'cm^-1' or 'axis'")
    lines = _line_list(lines, "emission", line_options)
    if lines.kind != "emission":
        raise ValueError("these are absorption lines")
    out = _broaden(lines, lines.weighted(T), x, fwhm, shape, eta, unit)
    if per == "axis":
        x = np.asarray(x, float)
        step = 1e-5 * np.abs(x).max()
        ends = to_wavenumber(x + step, unit), to_wavenumber(x - step, unit)
        out = out * np.abs(ends[0] - ends[1]) / (2 * step)
    return out


def mcd_spectrum(transitions: Transitions, x, T: float, k=None, fwhm=1.0, shape="gaussian",
                 eta: float = 0.5, unit: str = "cm^-1", **line_options) -> np.ndarray:
    """sigma("+") - sigma("-") (cm^2) for light along k (default z), helicity as in ``intensity``.

    Apply the field first: ``mcd_spectrum(t.zeeman((0, 0, 5)), x, T)``.
    """
    plus, minus = (absorption_spectrum(transitions, x, T, fwhm, shape, eta, unit, pol=p, k=k,
                                       **line_options) for p in "+-")
    return plus - minus
