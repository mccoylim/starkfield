# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Magnetic neutron scattering from the levels of one ion, dipole approximation.

For unpolarised neutrons and an energy transfer E (meV) from incident energy Ei,

    d2sigma / dOmega dE = (gamma r0 / 2)^2 (k'/k) exp(-Q^2 <u^2>)
                          sum_{n m} p_n |<m|M_perp(Q)|n>|^2 P(E - (E_m - E_n)),
    M(Q) = <j0(Q)> (k L + g_s S) + <j2(Q)> k L,

in mb sr^-1 meV^-1 per ion, with M_perp the part of M normal to Q, k'/k = sqrt((Ei - E)/Ei) the
ratio of the wave numbers, k in M(Q) the orbital reduction factor of the ion (1 for a free ion), <u^2>
the mean square displacement along Q and P a unit-area line shape (G. L. Squires, Introduction to
the Theory of Thermal Neutron Scattering, 1978, ch. 7 and 8; S. W. Lovesey, Theory of Neutron
Scattering from Condensed Matter, vol. 2, 1984). (gamma r0 / 2)^2 =
72.65 mb. The powder average is |M_perp|^2 = (2/3) |M|^2. Summed over all lines at one Q the
intensity of one multiplet is (2/3) g_J^2 J(J+1) (gamma r0 / 2)^2 f^2.

Form factor. For g_s = 2, M(Q) is g_J J [<j0> + (2 - g_J)/g_J <j2>] inside an L S J multiplet, the
usual form factor f, but (L + g_s S)(<j0> - <j2>) between multiplets of different J, because
<J'|L|J> = -<J'|S|J>. No single f(Q) describes both.

This is the dipole approximation, the leading term for small Q. The magnetic octupole and all higher
terms are left out. They grow as Q^2 relative to the dipole and contain <j2>, <j4> and <j6>, so the
result is good while <j2> is small against <j0>. <j2>/<j0> passes 0.1 at Q = 2.2 1/angstrom for Nd3+
and 2.9 for Yb3+, and 0.5 at 4.7 and 6.4. Beyond that, and for transitions between multiplets in
particular, where <j0> - <j2> gets small, the terms left out can be as large as the ones kept.

The line shape is symmetric: a broad quasi-elastic line does not carry the detailed-balance factor.
"""
from __future__ import annotations

import numpy as np
from scipy import constants as sc

from .constants import G_S, MEV
from .formfactor import radial_bessel
from .levels import finite_vector, populations
from .magnetism import zeeman_operators
from .optical import _unpack, voigt

__all__ = ["SIGMA_0", "Neutron"]

#: (gamma_n r_e / 2)^2 in mb.
SIGMA_0 = (sc.physical_constants["neutron mag. mom. to nuclear magneton ratio"][0]
           * sc.physical_constants["classical electron radius"][0] / 2) ** 2 / 1e-31


class Neutron:
    """Neutron cross-sections of an ion.

    Parameters
    ----------
    scheme : a level scheme (with .ion, .energies, .vectors), or the ion if ``energies`` (n,) in
        cm^-1 and ``vectors`` (ion.dim, n) are given. Zeeman-split states work as they are.
    form : "L+S" uses M = k L + g_s S (any basis, includes transitions between multiplets);
        "multiplet" uses g_J J of ``level`` (default: the ground level). All states must then lie in
        that L S J multiplet; ``ValueError`` otherwise. With k, g_J is the Lande factor of
        k L + g_s S, as in the g tensor.
    k : orbital reduction factor of L in the moment (not a wave number), by default that of the
        scheme, 1 with energies and vectors. The form factors are unchanged.

    ``moments`` and ``orbital`` hold <m|k L + g_s S|n> and <m|k L|n>, shape (3, n, n).

    >>> from starkfield import Ion
    >>> yb = Ion("Yb3+", basis="multiplet")
    >>> n = Neutron(yb, np.zeros(8), np.eye(8))
    >>> round(float(n.transitions(T=10)[1].sum() / SIGMA_0), 3)    # (2/3) g_J^2 J(J+1)
    13.722
    """

    def __init__(self, scheme, energies=None, vectors=None, *, form: str = "L+S", level=None,
                 k=None):
        ion, e, v, k = _unpack(scheme, energies, vectors, k)
        self.energies = e / MEV                                        # meV
        if form == "L+S":
            moment, orbital = _moment_and_orbital(ion, k)
        elif form == "multiplet":
            if level is None and ion.basis != "multiplet":
                level = ion.ground
            _check_multiplet(ion, level, v)
            g_j = ion.lande_g(level)
            # L + S = J and L + g_s S = g_J J inside the multiplet, so L = in_l J there
            in_l = (G_S - g_j) / (G_S - 1)
            orbital = [k * in_l * ion.operator("J" + a) for a in "xyz"]
            moment = [(g_j + (k - 1) * in_l) * ion.operator("J" + a) for a in "xyz"]
        else:
            raise ValueError("form must be 'L+S' or 'multiplet'")
        self.moments = np.array([v.conj().T @ (op @ v) for op in moment])
        self.orbital = np.array([v.conj().T @ (op @ v) for op in orbital])

    def strengths(self, direction=None) -> np.ndarray:
        """|<m|M_perp|n>|^2 (mu_B^2) at Q -> 0, indexed [n, m].

        direction: the direction of Q in the crystal frame (any length); None is the powder average.
        """
        return _transverse(self.moments, self.moments, direction)

    def _strength_terms(self, direction) -> np.ndarray:
        """Coefficients of <j0>^2, <j0><j2> and <j2>^2 in |<m|M_perp(Q)|n>|^2, shape (3, n, m)."""
        return np.array([_transverse(self.moments, self.moments, direction),
                         2 * _transverse(self.moments, self.orbital, direction),
                         _transverse(self.orbital, self.orbital, direction)])

    def transitions(self, T: float, direction=None) -> tuple[np.ndarray, np.ndarray]:
        """(energy transfer in meV, cross-section in mb/sr/ion) of every pair of states.

        The cross-section is (gamma r0/2)^2 p_n |<m|M_perp|n>|^2, at form factor 1 and k'/k = 1;
        elastic pairs are included.
        """
        return self._transfers(), self._cross_sections(T, self.strengths(direction)).ravel()

    def _transfers(self) -> np.ndarray:
        """E_m - E_n in meV, flattened from [n, m]."""
        return (self.energies[None, :] - self.energies[:, None]).ravel()

    def _cross_sections(self, T: float, strengths: np.ndarray) -> np.ndarray:
        return SIGMA_0 * populations(self.energies * MEV, T)[:, None] * strengths

    def spectrum(self, E, T: float, Ei: float | None, resolution, gamma: float = 0.0, *,
                 Q: float = 0.0, direction=None, form_factor=None, msd: float = 0.0,
                 gamma_elastic: float | None = None, elastic: bool = True, lineshape=None,
                 normalised: bool = False, elastic_tol: float = 1e-4) -> np.ndarray:
        """d2sigma/dOmega dE in mb/sr/meV/ion at the energy transfers E (meV).

        Parameters
        ----------
        T : K.            Ei : incident energy, meV, positive (not needed if ``normalised``).
        resolution : Gaussian FWHM in meV, a number or a function of the transition energy.
        gamma : Lorentzian FWHM in meV (both widths give a Voigt profile).
        Q : |Q| in 1/angstrom, for the form factor and the Debye-Waller factor.
        form_factor : name of an ion with tabulated <j0> and <j2>, e.g. "Yb3+": the matrix elements
            of M(Q) as in the module text, with its range of validity. Or a callable f(Q), one
            amplitude for all transitions: right inside one multiplet, wrong between multiplets.
            None: 1.
        msd : <u^2> in angstrom^2 for the factor exp(-Q^2 msd): the mean square displacement along
            Q alone, B_iso/(8 pi^2), which is one third of <|u|^2> for isotropic motion.
        direction : direction of Q; None is the powder average.
        gamma_elastic : Lorentzian FWHM of the elastic and quasi-elastic lines (|transfer| <
            ``elastic_tol``); default ``gamma``. ``elastic=False`` leaves them out.
        lineshape : function (E, E0) -> unit-area profile that replaces the Voigt.
        normalised : leave out k'/k.
        """
        E = np.asarray(E, float)
        if not normalised and (Ei is None or not (np.isfinite(Ei) and Ei > 0)):
            raise ValueError("give a positive incident energy Ei, or normalised=True")
        weights = self._weights(Q, form_factor, msd)
        terms = self._strength_terms(direction)[:len(weights)]
        sigma = self._cross_sections(T, terms).reshape(len(weights), -1)
        energy = self._transfers()
        quasi = np.abs(energy) < elastic_tol
        keep = np.abs(sigma).max(axis=0) > 1e-12 * SIGMA_0
        if not elastic:
            keep &= ~quasi
        out = np.zeros((len(weights), *E.shape))
        for e0, s, is_quasi in zip(energy[keep], sigma[:, keep].T, quasi[keep]):
            if lineshape is not None:
                line = lineshape(E, e0)
            else:
                width = resolution(e0) if callable(resolution) else resolution
                lorentz = gamma_elastic if is_quasi and gamma_elastic is not None else gamma
                line = voigt(E - e0, width, lorentz)
            out += np.multiply.outer(s, line)
        out = np.tensordot(weights.T, out, 1)
        return out if normalised else out * np.sqrt(np.clip(Ei - E, 0, None) / Ei)

    @staticmethod
    def _weights(Q, form_factor, msd: float) -> np.ndarray:
        """Factors of the terms of ``_strength_terms`` with the Debye-Waller factor, (terms, *Q)."""
        Q = np.asarray(Q, float)
        if not np.isfinite(Q).all():
            raise ValueError("Q must be finite")
        if isinstance(form_factor, str):
            j0, j2 = radial_bessel(form_factor, Q, 0), radial_bessel(form_factor, Q, 2)
            factors = [j0**2, j0 * j2, j2**2]
        else:
            factors = [np.broadcast_to(1.0 if form_factor is None else form_factor(Q), Q.shape)**2]
        return np.array(factors) * np.exp(-(Q**2) * msd)

    def sqw(self, Q, E, T: float, Ei: float | None, resolution, gamma: float = 0.0, *,
            form_factor=None, msd: float = 0.0, **options) -> np.ndarray:
        """Cross-section map of shape (len(E), len(Q)): :meth:`spectrum` at each Q.

        This is d2sigma/dOmega dE in mb/sr/meV/ion, not the bare scattering function S(Q, E): it
        contains (gamma r0/2)^2, k'/k (unless ``normalised=True``), the form factor and the
        Debye-Waller factor. Kinematically forbidden points are not masked. Arguments as in
        :meth:`spectrum`.
        """
        Q = np.atleast_1d(np.asarray(Q, float))
        return self.spectrum(E, T, Ei, resolution, gamma, Q=Q, form_factor=form_factor, msd=msd,
                             **options).T


def _moment_and_orbital(ion, k: float) -> tuple[list, list]:
    """(k L + g_s S, k L), the two operators of M(Q), for x, y, z in the basis of the ion."""
    return zeeman_operators(ion, k), [k * ion.operator("L" + a) for a in "xyz"]


def _transverse(a: np.ndarray, b: np.ndarray, direction) -> np.ndarray:
    """Re sum_i <m|a_i|n>* <m|b_i|n> over the components normal to ``direction``, indexed [n, m];
    2/3 of the full sum for a powder."""
    total = np.sum(a.conj() * b, axis=0).real
    if direction is None:
        return (2 / 3 * total).T
    q = finite_vector(direction, "direction", nonzero=True)
    q = q / np.linalg.norm(q)
    return (total - (np.tensordot(q, a, 1).conj() * np.tensordot(q, b, 1)).real).T


def _check_multiplet(ion, level, vectors: np.ndarray) -> None:
    """``ValueError`` unless every state lies in the multiplet and that has a moment."""
    rows = ion.states_of(level)
    if rows.stop - rows.start == 1:
        raise ValueError('a multiplet with J = 0 has no moment g_J J; use form="L+S"')
    outside = np.sum(np.abs(vectors) ** 2, axis=0) - np.sum(np.abs(vectors[rows]) ** 2, axis=0)
    if outside.max(initial=0.0) > 1e-10:
        raise ValueError(f'form="multiplet" is for states of one multiplet, but some have up to '
                         f'{outside.max():.2g} of their weight outside it; use form="L+S", or an '
                         'Ion with basis="multiplet"')
