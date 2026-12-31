# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Algebra of a quantum memory in a rare-earth crystal: optical depth, atomic frequency comb,
Purcell factor, cooperativity. Formulas with their sources, no simulation.

Each function takes numbers or arrays. The efficiencies and the Purcell enhancement are what ideal
conditions allow, so read them as upper limits: every tooth alike, no loss beyond what is in the
arguments, the dipole where you say it is.

Sources (arXiv): Afzelius, Simon, de Riedmatten and Gisin, 0805.4164 (comb, Eqs. 3-5 and A13-A21);
Chaneliere et al., 0902.2048 (echo from the spectrum, Eq. 1);
Jobez et al., 1512.02936 (square teeth, Eq. 2; linewidth, Eq. 15); Bonarota et al., 0911.4359
(square teeth, Eqs. 3-5); Sabooni et al., 1301.0636 (background); Afzelius and Simon, 1004.2469
(comb in a cavity); Zhong et al., 1803.07520 (oscillator strength, Purcell factor); Dibos et al.,
1711.10368 (lifetime in a cavity).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from .constants import GHZ
from .optical import integrated_cross_section, lineshape, local_field

__all__ = ["optical_depth", "afc_efficiency", "afc_best_finesse", "Comb", "comb", "purcell_factor",
           "purcell_lifetime", "cooperativity"]

#: Mean depth of a comb of Gaussian teeth of finesse 1, in units of the peak depth.
_GAUSS_DEPTH = np.sqrt(np.pi / (4 * np.log(2)))
#: Efficiency factor exp(-_GAUSS_DEPHASING / F^2) of Gaussian teeth.
_GAUSS_DEPHASING = np.pi**2 / (2 * np.log(2))


class Comb(NamedTuple):
    """An atomic frequency comb as :func:`comb` reads it from a spectrum."""

    spacing: float        # of the teeth, GHz
    d: float              # peak optical depth of the teeth above the background
    d0: float             # optical depth of the background
    finesse: float        # spacing / full width of a tooth
    teeth: str            # "gaussian" or "square"
    efficiency: float     # of the first echo, forward, from the spectrum itself
    misfit: float         # rms of the spectrum beside the fitted comb, in units of d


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
                   storage_time=None, T2=None, R2=1.0):
    """Efficiency of the first echo of an atomic frequency comb (storage and recall): an upper
    limit, of a comb with every tooth as given.

    With the mean depth of the teeth t = d/F x sqrt(pi / 4 ln 2) (Gaussian, Afzelius Eq. 4) or
    d/F (square, Jobez Eq. 2), and the dephasing D = exp(-pi^2 / (2 ln 2 F^2)) (Gaussian,
    Afzelius Eq. 5) or sinc^2(pi/F) (square, Jobez Eq. 2; Bonarota Eq. 3):

    * forward:  t^2 exp(-t) D exp(-d0) (Afzelius Eq. A19; d0 as Sabooni prints it). Never above
      4/e^2 = 54 %.
    * backward: (t/(t + d0))^2 (1 - exp(-(t + d0)))^2 D. For d0 = 0 this is Afzelius Eq. A20; the
      background follows from Eq. A18 with d0 added to the absorption and not to the source.
    * cavity: in a one-sided cavity whose input mirror is matched to what is inside,
      R1 = R2 exp(-2 (t + d0)): (t / sinh(t + d0 - ln(R2) / 2))^2 D (Afzelius and Simon,
      arXiv:1004.2469, Eq. 14 at that R1; they print D = exp(-7 / F^2), and d0 is added here as
      above). The light must be narrow against the width of the cavity.

    With ``storage_time`` and ``T2`` it is multiplied by exp(-4 storage_time / T2), what a
    homogeneous linewidth costs at least (Jobez Eq. 15, the limit of weak pumping). The control
    pulses and the spin storage of a memory read on demand are not included.

    Parameters
    ----------
    d : peak optical depth of the teeth above the background (alpha L).
    finesse : tooth spacing / full width of a tooth, 1 or more.
    direction : "forward", "backward" or "cavity".
    teeth : "gaussian" or "square".
    d0 : optical depth of a flat background between the teeth.
    storage_time : time of the echo, 1 / (tooth spacing in Hz), in s.
    T2 : optical coherence time in s.
    R2 : reflectivity of the back mirror of the cavity, with all other losses of a round trip
        in it; for direction="cavity" only.

    >>> round(float(afc_efficiency(40, 10, direction="backward")), 2)
    0.91
    >>> round(float(afc_efficiency(1, 10, direction="cavity", R2=0.999)), 2)
    0.92
    """
    d = _value(d, "the optical depth d is 0 or more")
    finesse = _value(finesse, "the finesse, tooth spacing / tooth width, is 1 or more", low=1)
    d0 = _value(d0, "the background depth d0 is 0 or more")
    _check_kind(direction, teeth, ("forward", "backward", "cavity"))
    R2 = _value(R2, "the reflectivity R2 is above 0 and at most 1", high=1, above=0)
    if direction != "cavity" and np.any(R2 != 1):
        raise ValueError("R2 is a mirror of the cavity: give it with direction='cavity' only")
    if (storage_time is None) != (T2 is None):
        raise ValueError("storage_time and T2 go together: give both or neither")
    decay = 1.0
    if T2 is not None:
        storage_time = _value(storage_time, "the storage time is 0 or more seconds")
        T2 = _value(T2, "T2 is a positive number of seconds", above=0)
        decay = np.exp(-4 * storage_time / T2)
    return (_echo(d, finesse, d0, direction, teeth, R2) * decay)[()]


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


def _repeats(values, floor):
    """The smallest lag, in samples, at which ``values`` come back to themselves, among the lags
    up to 1/1.9 of their number. The strongest Fourier peak would not do: sharp teeth have
    harmonics as strong as the fundamental. ``floor``: the mean squared difference that the noise
    alone makes, taken off before the dip is judged."""
    count = len(values)
    v = values - values.mean()
    squares = np.r_[0.0, np.cumsum(v * v)]
    lag = np.arange(count)
    overlap = np.fft.irfft(np.abs(np.fft.rfft(v, 2 * count)) ** 2)[:count]
    # mean squared difference between the values and the values moved by the lag
    apart = (squares[count - lag] + squares[count] - squares[lag] - 2 * overlap) / (count - lag)
    apart = apart[:int(count / 1.9) + 1]
    rise = apart.max() - floor
    away = int(np.argmax(apart > floor + 0.5 * rise))       # the first lag well away from 0
    low, high = apart[away:].min(), apart.max()
    if not (rise > 0 and low - floor < 0.25 * rise):
        raise ValueError("the stretch does not repeat itself: it holds fewer than two periods "
                         "or no teeth. Give a longer stretch, or the spacing")
    at = away + int(np.argmax(apart[away:] <= low + 0.2 * (high - low)))
    at += int(np.argmin(apart[at:int(1.4 * at) + 2]))      # its bottom: noise bumps on the way
    if at + 1 < len(apart):                                      # between the samples
        left, mid, right = apart[at - 1:at + 2]
        if left - 2 * mid + right > 0:
            return at + 0.5 * (left - right) / (left - 2 * mid + right)
    return float(at)


def _noise(y):
    """What white noise adds to the square of a difference of two samples, 2 sigma^2, from the
    median of the first differences; from that of the second ones where it is less than half,
    because a slope of the spectrum then makes up most of the first."""
    first = np.median(np.diff(y) ** 2) / 0.4549             # 0.4549: the median of chi^2, 1 d.o.f.
    second = np.median(np.diff(y, 2) ** 2) / (3 * 0.4549)   # a second difference: 6 sigma^2
    return second if second < first / 2 else first


def _integral(x, y, t):
    """The integral of the spectrum, straight between its samples, from x[0] to each t."""
    whole = np.r_[0.0, np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(x))]
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
    u = t - x[i]
    return whole[i] + y[i] * u + (y[i + 1] - y[i]) / (x[i + 1] - x[i]) * u**2 / 2


def _fourier(x, y, spacing, periods):
    """(mean, Fourier coefficients 1 to 6) over ``periods`` whole periods from x[0], exact for the
    spectrum taken straight between its samples. From the last sample inside to the end of the
    last period it runs to the first sample, which comes round again there."""
    length = periods * spacing
    inside = x - x[0] < length * (1 - 1e-12)
    t = np.r_[x[inside] - x[0], length]
    f = np.r_[y[inside], y[0]]
    mean = np.sum((f[1:] + f[:-1]) * np.diff(t)) / (2 * length)
    # by parts: the integral of f exp(-ikt) is that of the slope, the ends coming to nothing
    k = 2 * np.pi / spacing * np.arange(1, 7)
    steps = np.diff(np.exp(-1j * np.outer(k, t)), axis=1)
    return mean, steps @ (np.diff(f) / np.diff(t)) / (k**2 * length)


def _at_a_peak(x, y, spacing):
    """Whether the fundamental of the spacing is, to 0.7, the strongest of the frequencies within
    15 % of it. A spacing that a fit has drifted to lies beside the peak."""
    half = int(0.6 * (x[-1] - x[0]) / spacing) + 15            # steps under 1/4 of a line width
    values = y - y.mean()
    found = [abs(np.exp(-2j * np.pi * f * (x - x[0]) / spacing) @ values)
             for f in 1 + 0.15 * np.arange(-half, half + 1) / half]
    return found[half] >= 0.7 * max(found)


def _alternates(x, y, spacing, teeth, fit, noise):
    """Whether every second tooth differs from the others, so that the period is double. ``fit``:
    (d0, d, finesse, centre of a tooth) of the ``teeth`` of one shape. Two things are compared,
    each by its second differences, so that a slope or an envelope does not count, and each must
    also stand out by 4 sigma of its noise and scatter:

    * the height of every tooth, the fitted shape laid on the samples that are there, where it
      fits best within a quarter width of its place (of a square tooth only the samples more than
      one inside an edge): more than 0.05 of d;
    * the area of every period, for teeth of one height and two widths: more than 0.08 of its mean
      over d0, and more than a sample more or less in a tooth makes."""
    base, d, finesse, centre = fit
    step = np.median(np.diff(x))
    first = np.ceil((x[0] - step / 2 - centre) / spacing + 0.5)
    last = np.floor((x[-1] + step / 2 - centre) / spacing - 0.5)
    if last - first < 3:                                                  # fewer than 4 periods
        return False
    j = np.floor((x - centre) / spacing + 0.5)                            # period of a sample
    inside = (j >= first) & (j <= last)
    index = (j[inside] - first).astype(int)
    count = np.bincount(index, minlength=int(last - first) + 1)
    if not count.all():                                                  # a gap in the samples
        return False

    def differ(values, variance, limit, sampling=0.0):
        bend = (values[1:-1] - (values[:-2] + values[2:]) / 2) * (-1) ** np.arange(len(values) - 2)
        # teeth that scatter at random by s move the mean of the bends by 2 s / sqrt(n), and their
        # bends scatter by sqrt(1.5) s
        sigma = max(np.sqrt(8 / 3) * np.std(bend), 2 * np.sqrt(np.mean(variance))) / np.sqrt(len(bend))
        return abs(bend.mean()) > max(limit, sampling + 4 * sigma)

    u = (x[inside] - centre) / spacing - j[inside]                        # from the tooth, periods
    r = y[inside] - base
    if teeth == "gaussian":                                               # less the other teeth
        r -= d * sum(np.exp(-4 * np.log(2) * ((u - m) * finesse) ** 2) for m in (-2, -1, 1, 2))
    # every tooth where it fits best within a quarter width of its place: one that is a little
    # off is then not taken for a low one
    best, heights, weight = np.full(len(count), -1.0), np.zeros(len(count)), np.ones(len(count))
    for shift in np.linspace(-0.25, 0.25, 11) / finesse:
        if teeth == "gaussian":
            shape = np.exp(-4 * np.log(2) * ((u - shift) * finesse) ** 2)
        else:
            shape = (np.abs(u - shift) < 0.5 / finesse - step / spacing).astype(float)
        w = np.bincount(index, shape**2, len(count))
        p = np.bincount(index, shape * r, len(count))
        gain = np.where(w > 0.1, p**2 / np.maximum(w, 0.1), -1.0)
        better = gain > best
        best[better], weight[better], heights[better] = gain[better], w[better], p[better] / w[better]
    if best.min() >= 0:                                                   # every tooth is seen
        if differ(heights, noise / 2 / weight, 0.05 * d):
            return True
    edges = centre + (np.arange(first, last + 2) - 0.5) * spacing
    areas = np.diff(_integral(np.r_[x[0] - step / 2, x, x[-1] + step / 2],
                              np.r_[y[0], y, y[-1]], edges)) / spacing
    return differ(areas, noise / 2 * step / spacing, 0.08 * (areas.mean() - base),
                  sampling=1.02 * d * step / spacing)


def _check_fundamental(harmonics, spacing):
    """Refuses a spacing found from the spectrum if a harmonic of it is far stronger."""
    if np.abs(harmonics[1:]).max() > 1.5 * abs(harmonics[0]):
        raise ValueError(f"a harmonic of the spacing found, {spacing:g} GHz, is stronger than its "
                         "fundamental, so it is not that of the teeth: give the spacing")


def comb(frequencies, depths, spacing: float | None = None) -> Comb:
    """Reads an atomic frequency comb off an absorption spectrum: the echo it gives, and what
    :func:`afc_efficiency` takes.

    Parameters
    ----------
    frequencies : GHz, increasing. A stretch that holds teeth only: walls of a pit would count as
        teeth (half a period of wall at each side of ten periods reads 0.7 of the efficiency).
        Sample finely against a tooth: the spectrum is taken straight between the samples, and 10
        points per period read the efficiency about 5 % low, 50 about 1 %. Whole periods from the
        first frequency on are used; where the last one ends behind the last sample, the spectrum
        runs from there to the first sample.
    depths : optical depth alpha L at these frequencies, from
        :meth:`~starkfield.holes.Burnt.absorption` or measured, taken as they are: a baseline
        that is off shifts c0, and the efficiency with it. Depths that reach further below zero
        than above it are refused: a change of the absorption, not an optical depth.
    spacing : of the teeth, GHz. None: taken from the spectrum, as the smallest shift that brings
        it onto itself again; the stretch must then hold two periods or more. Such a spacing is
        refused if one of its harmonics 2 to 6 is more than 1.5 times as strong as the
        fundamental, if a stronger period lies within 15 % of it, if the fundamental does not
        stand 4 sigma above the noise, or if every second tooth of four or more differs. What
        was tried of the last, 20 to 40 points per period, finesse 2 to 6 and white noise up to
        1 % of the depth: second teeth 7 % or more lower were always refused, 3 % lower ones
        passed as one comb. With noise of 0.2 of the depth (100 to 400 points per period) teeth
        10 % lower passed in 10 of 32 spectra and 20 % lower in 3 of 32. The noise is estimated
        from neighbouring samples and taken to be white: smoothed noise is taken for part of the
        spectrum. A spacing
        that you give is taken as it is, and a wrong one lowers ``efficiency`` without a word (1 %
        off on 20 periods: by a tenth): compare with None.

    ``efficiency`` is read off the spectrum as it is: |c1|^2 exp(-c0), c0 the mean depth and c1
    its first Fourier coefficient, D = c0 + 2 Re[c1 exp(2 pi i nu / spacing)] + ... (Bonarota et
    al., Eq. 3; Chaneliere et al., arXiv:0902.2048, Eq. 1). This is the first echo, forward, of a
    periodic absorption in linear response: the dispersion that causality ties to it is included
    (the field leaves as exp(-H/2) with H = c0 + 2 c1 exp(2 pi i nu / spacing) + ..., so the
    first echo is -c1 exp(-c0/2), whatever the higher terms). It takes the light pulse as flat
    over the stretch and much wider than the spacing. Decoherence counts only as far as the
    spectrum shows it. Noise of standard deviation sigma on N samples adds about
    sigma^2 exp(-c0) / N to it: nothing for a usual comb, much for a very weak one.

    d, d0, finesse : of periodic Gaussian or square teeth fitted by least squares, ``teeth`` the
    shape that fits better, ``misfit`` the rms of what is left over in units of d. For such teeth
    :func:`afc_efficiency` gives the same number; where the two differ, ``efficiency`` is right
    and ``misfit`` says how far the teeth are from the shape.

    >>> x = (np.arange(4000) + 0.5) / 4000 * 5e-3                    # five periods of 1 MHz
    >>> teeth = 4.0 * (np.abs((x / 1e-3) % 1 - 0.5) < 0.5 / 3.2) + 0.1
    >>> found = comb(x, teeth)
    >>> found.teeth, round(found.finesse, 2), round(found.spacing * 1e3, 4)
    ('square', 3.2, 1.0)
    >>> round(found.efficiency, 3), round(float(afc_efficiency(4, 3.2, teeth="square", d0=0.1)), 3)
    (0.291, 0.291)
    """
    x = _value(frequencies, "the frequencies are numbers in GHz", low=-np.inf)
    y = _value(depths, "the optical depths are numbers", low=-np.inf)
    if not (x.ndim == 1 and x.shape == y.shape and len(x) >= 8 and np.all(np.diff(x) > 0)):
        raise ValueError("frequencies and depths are two lists of one length, 8 or more, the "
                         "frequencies increasing")
    if not np.ptp(y) > 1e-9:
        raise ValueError("the depth is the same everywhere: there are no teeth")
    noise = _noise(y)
    if y.max() < -y.min():
        raise ValueError(f"the depths are negative for the most part, down to {y.min():.3g}: they "
                         "are not optical depths. Burnt.spectrum is the change of the "
                         "absorption (give Burnt.absorption(x)[1]); a measured spectrum needs "
                         "its baseline at zero")
    step = np.median(np.diff(x))
    span = x[-1] - x[0] + step
    free = spacing is None
    if free:
        count = len(x)
        grid = x[0] + np.arange(count) * span / count
        spacing = _repeats(np.interp(grid, x, y), noise) * span / count
    spacing = float(_value(spacing, "the spacing is a positive number of GHz", above=0))
    # whole periods: half a sample may be missing at the end, or what a fitted spacing is off by
    def whole(spacing):
        return int((span + max(step / 2, 2e-3 * spacing * free)) / spacing + 1e-9)

    periods = whole(spacing)
    if (free and int(span / spacing + 0.01) < 2) or periods < 1:
        raise ValueError(f"the stretch of {span:g} GHz holds no whole periods of "
                         f"{spacing:g} GHz to read" + (": give the spacing" if free else ""))
    if free:
        # Where the samples fit onto each other only after m periods, the lag is m spacings and
        # harmonic m is all there is, but for what a sample more or less in a tooth makes.
        harmonics = _fourier(x, y, spacing, periods)[1]
        m = 1 + int(np.argmax(np.abs(harmonics)))
        sample = max(np.ptp(y) - 3 * np.sqrt(noise), 0.0) * step / spacing
        strong = abs(harmonics[m - 1])
        if m > 1 and abs(harmonics[0]) <= 0.02 * strong + sample and strong > 2 * sample:
            spacing /= m
            periods = whole(spacing)
            harmonics = _fourier(x, y, spacing, periods)[1]
        _check_fundamental(harmonics, spacing)

    used = x < x[0] + periods * spacing - step / 2
    at, value = x[used] - x[used].mean(), y[used]
    cell = np.gradient(x)[used]
    first = np.mean(value * np.exp(-2j * np.pi * at / spacing))
    low, high = value.min(), value.max()
    share = np.mean(value > (low + high) / 2)
    begin = [max(low, 0.0), high - low, np.clip(1 / share, 1.01, 1e5),
             -np.angle(first) / (2 * np.pi) * spacing]
    bounds = [[0, 0, 1, -np.inf], [np.inf, np.inf, 1e6, np.inf]]
    scale = [high - low, high - low, 1.0, 0.1 * spacing]
    if free:
        begin, scale = begin + [spacing], scale + [0.01 * spacing]
        bounds = [bounds[0] + [0.9 * spacing], bounds[1] + [1.1 * spacing]]

    def left(p, teeth):
        d0, d, finesse, centre = p[:4]
        period = p[4] if free else spacing
        u = (at - centre) / period
        u = u - np.round(u)
        m = np.arange(-2, 3)[:, None]
        if teeth == "gaussian":
            tooth = np.exp(-4 * np.log(2) * ((u - m) * finesse) ** 2).sum(axis=0)
        else:                                    # the share of each sample's cell in a tooth
            half, wide = 0.5 / finesse, cell / period
            tooth = np.clip(np.minimum(u + wide / 2, m + half)
                            - np.maximum(u - wide / 2, m - half), 0, None).sum(axis=0) / wide
        return d0 + d * tooth - value

    fits = {teeth: least_squares(left, begin, bounds=bounds, x_scale=scale, args=(teeth,))
            for teeth in ("gaussian", "square")}
    teeth = min(fits, key=lambda t: fits[t].cost)
    d0, d, finesse, centre = (float(v) for v in fits[teeth].x[:4])
    centre += x[used].mean()
    if free:
        spacing = float(fits[teeth].x[4])
        periods = max(whole(spacing), 1)

    c0, harmonics = _fourier(x, y, spacing, periods)
    c1 = harmonics[0]
    if free:                                     # a spacing that was guessed is checked
        _check_fundamental(harmonics, spacing)
        if not _at_a_peak(x, y, spacing):
            raise ValueError(f"the spectrum has a stronger period next to the spacing found, "
                             f"{spacing:g} GHz: the teeth are not one comb. Give the spacing")
        if not abs(c1) ** 2 > 16 * noise / 2 / len(value):     # 4 sigma of pure noise
            raise ValueError(f"no teeth of spacing {spacing:g} GHz stand out of the noise: "
                             "give the spacing")
        if _alternates(x, y, spacing, teeth, (d0, d, finesse, centre), noise):
            raise ValueError(f"every second tooth differs: is the spacing {spacing:g} GHz or "
                             "twice that? Give the spacing")
    misfit = np.sqrt(2 * fits[teeth].cost / len(value)) / d if d > 1e-6 * np.ptp(y) else np.inf
    return Comb(spacing, d, d0, finesse, teeth, float(np.abs(c1) ** 2 * np.exp(-c0)), float(misfit))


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


def _echo(d, finesse, d0, direction, teeth, R2=1.0):
    if teeth == "gaussian":
        t, dephasing = _GAUSS_DEPTH * d / finesse, np.exp(-_GAUSS_DEPHASING / finesse**2)
    else:
        t, dephasing = d / finesse, np.sinc(1 / finesse) ** 2
    total = t + d0
    if direction == "forward":
        return t**2 * np.exp(-total) * dephasing
    if direction == "cavity":
        x = total - np.log(R2) / 2                             # t / sinh(x), which may not overflow
        share = np.divide(2 * t * np.exp(-x), -np.expm1(-2 * x), out=np.zeros_like(x), where=x > 0)
        return share**2 * dephasing
    share = np.divide(t, total, out=np.zeros_like(total), where=total > 0)
    return (share * np.expm1(-total)) ** 2 * dephasing


def _check_kind(direction, teeth, known=("forward", "backward")):
    if direction not in known:
        names = ", ".join(map(repr, known[:-1])) + f" or {known[-1]!r}"
        raise ValueError(f"direction is {names}, not {direction!r}")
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
