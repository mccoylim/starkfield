# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Algebra of a quantum memory in a rare-earth crystal: optical depth, atomic frequency comb,
Purcell factor, cooperativity. Formulas with their sources, no simulation.

Each function takes numbers or arrays. The efficiencies and the Purcell enhancement are what ideal
conditions allow, so read them as upper limits: every tooth alike, no loss beyond what is in the
arguments, the dipole where you say it is.

Sources (arXiv): Afzelius, Simon, de Riedmatten and Gisin, 0805.4164 (comb, Eqs. 3-5 and A13-A21);
Jobez et al., 1512.02936 (square teeth, Eq. 2; linewidth, Eq. 15); Bonarota et al., 0911.4359
(square teeth, Eqs. 3-5); Sabooni et al., 1301.0636 (background); Zhong et al., 1803.07520
(oscillator strength, Purcell factor); Dibos et al., 1711.10368 (lifetime in a cavity).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from .constants import GHZ
from .optical import integrated_cross_section, lineshape, local_field

__all__ = ["optical_depth", "afc_efficiency", "afc_best_finesse", "purcell_factor",
           "purcell_lifetime", "cooperativity"]

#: Mean depth of a comb of Gaussian teeth of finesse 1, in units of the peak depth.
_GAUSS_DEPTH = np.sqrt(np.pi / (4 * np.log(2)))
#: Efficiency factor exp(-_GAUSS_DEPHASING / F^2) of Gaussian teeth.
_GAUSS_DEPHASING = np.pi**2 / (2 * np.log(2))


def optical_depth(f, density, length, width, shape: str = "gaussian", n: float = 1.0,
                  local: str = "virtual"):
    """Peak optical depth alpha L (of the intensity) of one absorption line: exact for the numbers
    given, so only as good as they are.

    alpha L = pi r_e c f (L_f^2 / n) N g(0) L, the relation of Zhong et al., Eq. (1), solved for
    the absorption.

    Parameters
    ----------
    f : oscillator strength for the light used. Give with it the n and local-field model that its
        source divided out (Zhong et al. print f = 3.7e-5 with n = 2.1785, local="empty", for
        102 GHz/cm). Leave n = 1 only if f still holds the host factor L_f^2 / n, as an f from
        alpha without that correction, or from
        :func:`~starkfield.optical.oscillator_strength` called with n and local. Called as by
        default (n = 1) it gives f without the host: give n and local here (electric dipole).
    density : ions that absorb this line, per cm^3. For a class prepared by hole burning, the ions
        of that class in the level read, with the width of the prepared peak: its alpha L.
    length : cm (1 gives alpha in cm^-1).
    width : full width at half maximum of the line, GHz.
    shape : "gaussian" or "lorentzian".
    n, local : refractive index and local-field model of
        :func:`~starkfield.optical.local_field`.

    >>> d = optical_depth(3.7e-5, 1.24e17, 0.1, 2.0, n=2.1785, local="empty")   # Nd:YVO4, 1 mm
    >>> round(float(d), 1)
    4.8
    """
    f = _value(f, "the oscillator strength is a number, 0 or more")
    density = _value(density, "the density is a number of ions per cm^3, 0 or more")
    length = _value(length, "the length is a number of cm, 0 or more")
    width = _value(width, "the width is a positive number of GHz", above=0)
    n = _value(n, "the refractive index is 1 or more", low=1)
    if shape not in ("gaussian", "lorentzian"):
        raise ValueError(f"shape is 'gaussian' or 'lorentzian', not {shape!r}")
    area = integrated_cross_section(f * local_field(n, local) ** 2 / n)         # cm^2 cm^-1
    peak = lineshape(0.0, 1.0, shape) / (width * GHZ)                           # per cm^-1
    return (area * density * length * peak)[()]


def afc_efficiency(d, finesse, *, direction: str = "forward", teeth: str = "gaussian", d0=0.0,
                   storage_time=None, T2=None):
    """Efficiency of the first echo of an atomic frequency comb (storage and recall): an upper
    limit, of a comb with every tooth as given.

    With the mean depth of the teeth t = d/F x sqrt(pi / 4 ln 2) (Gaussian, Afzelius Eq. 4) or
    d/F (square, Jobez Eq. 2), and the dephasing D = exp(-pi^2 / (2 ln 2 F^2)) (Gaussian,
    Afzelius Eq. 5) or sinc^2(pi/F) (square, Jobez Eq. 2; Bonarota Eq. 3):

    * forward:  t^2 exp(-t) D exp(-d0) (Afzelius Eq. A19; d0 as Sabooni prints it). Never above
      4/e^2 = 54 %.
    * backward: (t/(t + d0))^2 (1 - exp(-(t + d0)))^2 D. For d0 = 0 this is Afzelius Eq. A20; the
      background follows from Eq. A18 with d0 added to the absorption and not to the source.

    With ``storage_time`` and ``T2`` it is multiplied by exp(-4 storage_time / T2), what a
    homogeneous linewidth costs at least (Jobez Eq. 15, the limit of weak pumping). The control
    pulses and the spin storage of a memory read on demand are not included.

    Parameters
    ----------
    d : peak optical depth of the teeth above the background (alpha L).
    finesse : tooth spacing / full width of a tooth, 1 or more.
    direction : "forward" or "backward".
    teeth : "gaussian" or "square".
    d0 : optical depth of a flat background between the teeth.
    storage_time : time of the echo, 1 / (tooth spacing in Hz), in s.
    T2 : optical coherence time in s.

    >>> round(float(afc_efficiency(40, 10, direction="backward")), 2)
    0.91
    """
    d = _value(d, "the optical depth d is 0 or more")
    finesse = _value(finesse, "the finesse, tooth spacing / tooth width, is 1 or more", low=1)
    d0 = _value(d0, "the background depth d0 is 0 or more")
    _check_kind(direction, teeth)
    if (storage_time is None) != (T2 is None):
        raise ValueError("storage_time and T2 go together: give both or neither")
    decay = 1.0
    if T2 is not None:
        storage_time = _value(storage_time, "the storage time is 0 or more seconds")
        T2 = _value(T2, "T2 is a positive number of seconds", above=0)
        decay = np.exp(-4 * storage_time / T2)
    return (_echo(d, finesse, d0, direction, teeth) * decay)[()]


def afc_best_finesse(d, *, direction: str = "forward", teeth: str = "gaussian", d0=0.0):
    """The finesse that makes :func:`afc_efficiency` largest for a peak depth d.

    Forward it does not depend on d0: square teeth pi / arctan(2 pi / d) (Jobez; Bonarota Eq. 4),
    Gaussian teeth (a d + sqrt(a^2 d^2 + 16 c)) / 4 with t = a d/F and D = exp(-c/F^2) above.
    Backward it is found numerically (the logarithm of the efficiency is concave in 1/F).

    >>> round(float(afc_best_finesse(4.0, teeth="square")), 3)
    3.129
    """
    d = _value(d, "the optical depth d is positive", above=0)
    d0 = _value(d0, "the background depth d0 is 0 or more")
    _check_kind(direction, teeth)
    if direction == "forward":
        if teeth == "square":
            return (np.pi / np.arctan(2 * np.pi / d) + 0 * d0)[()]
        a = _GAUSS_DEPTH * d
        best = (a + np.sqrt(a**2 + 16 * _GAUSS_DEPHASING)) / 4
        return (best + 0 * d0)[()]                  # the shape of d and d0 together

    def best(depth, background):
        def loss(u):
            return -np.log(_echo(depth, 1 / u, background, direction, teeth))
        return 1 / minimize_scalar(loss, bounds=(1e-9, 1 - 1e-9), method="bounded",
                                   options={"xatol": 1e-12}).x
    return np.vectorize(best, otypes=[float])(d, d0)[()]


def purcell_factor(q, volume):
    """Purcell factor F_P = 3 Q / (4 pi^2 V) of an emitter on resonance, at the field maximum,
    dipole along the field, so an upper limit. V: mode volume in units of (wavelength / n)^3.

    Zhong et al. print F = 189 for Q = 3900, V = 0.056 um^3 (880 nm, n = 2.1785): this formula
    divided by the square of their local-field factor 3 n^2 / (2 n^2 + 1), which they put in the
    free-space rate and not in the coupling to the cavity.

    >>> round(float(purcell_factor(3900, 0.850)))
    349
    """
    q = _value(q, "the quality factor is positive", above=0)
    volume = _value(volume, "the mode volume in (wavelength/n)^3 is positive", above=0)
    return (3 * q / (4 * np.pi**2 * volume))[()]


def purcell_lifetime(lifetime, purcell, branching=1.0, projection=1.0):
    """Lifetime of an ion in a cavity: lifetime / (1 + branching x projection^2 x purcell).

    The cavity adds purcell x projection^2 times the free rate of the one transition it is tuned
    to; the decay without the cavity stays as it was (Dibos et al.: P = Gamma/Gamma_0 - 1). Zhong
    et al., Eq. (6), take the free decay of that transition away, which differs by ``branching``
    in the bracket.

    Parameters
    ----------
    lifetime : without the cavity, any time unit; the result has it too.
    purcell : :func:`purcell_factor`, or 4 g^2 / (kappa x free rate of the transition).
    branching : fraction of the decay that goes to the transition of the cavity. 1 if ``purcell``
        already holds it, as when g follows from the dipole of the transition and the whole
        lifetime stands for the free rate.
    projection : |cos| of the angle between dipole and cavity field, times the field at the ion
        over its maximum.

    >>> round(float(purcell_lifetime(90e-6, 189, 0.38)) * 1e6, 2)           # seconds -> us
    1.24
    """
    lifetime = _value(lifetime, "the lifetime is positive", above=0)
    purcell = _value(purcell, "the Purcell factor is 0 or more")
    branching = _value(branching, "a branching ratio is between 0 and 1", high=1)
    projection = _value(projection, "the projection of the dipole is between 0 and 1", high=1)
    return (lifetime / (1 + branching * projection**2 * purcell))[()]


def cooperativity(g, kappa, gamma):
    """C = 4 g^2 / (kappa gamma).

    Definition used: g is the coupling in H = g (a s+ + a+ s), half the vacuum Rabi splitting;
    kappa is the full width of the cavity (decay rate of its energy); gamma is the full width of
    the transition (1 / lifetime for a line that only its decay broadens). All three in one unit:
    all as rad/s, or all as that divided by 2 pi (Hz). With gamma the free decay rate C is the
    Purcell factor (Dibos et al.). Other definitions differ by factors of 2 and 4.

    With gamma the total decay rate 1/T1, C already holds the branching ratio (g is that of one
    transition): give :func:`purcell_lifetime` branching = 1. The example is Dibos' fit at its
    maximum, P = 320 +- 12; their measured lifetime of 45 us corresponds to 252.

    >>> round(float(cooperativity(2.08e6, 3.85e9, 14.0)))      # Er:Y2SiO5 at a silicon cavity
    321
    """
    g = _value(g, "the coupling g is 0 or more")
    kappa = _value(kappa, "the cavity width kappa is positive", above=0)
    gamma = _value(gamma, "the linewidth gamma is positive", above=0)
    return (4 * g**2 / (kappa * gamma))[()]


def _echo(d, finesse, d0, direction, teeth):
    if teeth == "gaussian":
        t, dephasing = _GAUSS_DEPTH * d / finesse, np.exp(-_GAUSS_DEPHASING / finesse**2)
    else:
        t, dephasing = d / finesse, np.sinc(1 / finesse) ** 2
    total = t + d0
    if direction == "forward":
        return t**2 * np.exp(-total) * dephasing
    share = np.divide(t, total, out=np.zeros_like(total), where=total > 0)
    return (share * np.expm1(-total)) ** 2 * dephasing


def _check_kind(direction, teeth):
    if direction not in ("forward", "backward"):
        raise ValueError(f"direction is 'forward' or 'backward', not {direction!r}")
    if teeth not in ("gaussian", "square"):
        raise ValueError(f"teeth are 'gaussian' or 'square', not {teeth!r}")


def _value(value, sentence, low=0.0, high=np.inf, above=None):
    """``value`` as floats; refused with ``sentence`` outside [low, high] or not above ``above``."""
    try:
        x = np.asarray(value, float)
    except (TypeError, ValueError):
        raise ValueError(f"{sentence}, not {value!r}") from None
    good = np.isfinite(x) & ((x > above) if above is not None else (x >= low)) & (x <= high)
    if not np.all(good):
        raise ValueError(f"{sentence}, but one value is {np.extract(~good, x)[0]:g}")
    return x
