"""Magnetic neutron scattering from the levels of one ion, dipole approximation.

For unpolarised neutrons and an energy transfer E (meV) from incident energy Ei,

    d2sigma / dOmega dE = (gamma r0 / 2)^2 (k'/k) f(Q)^2 exp(-Q^2 <u^2>)
                          sum_{n m} p_n |<m|M_perp|n>|^2 L(E - (E_m - E_n)),

in mb sr^-1 meV^-1 per ion, with M = L + g_s S (the magnetic moment in mu_B; g_J J inside one J
multiplet), M_perp its part normal to Q, k'/k = sqrt((Ei - E)/Ei) and L a unit-area line shape
(G. L. Squires, Introduction to the Theory of Thermal Neutron Scattering, 1978, ch. 7 and 8; S. W.
Lovesey, Theory of Neutron Scattering from Condensed Matter, vol. 2, 1984). (gamma r0 / 2)^2 =
72.65 mb. The powder average is |M_perp|^2 = (2/3) |M|^2. Summed over all lines at one Q the
intensity of one multiplet is (2/3) g_J^2 J(J+1) (gamma r0 / 2)^2 f^2.

The full Q dependence of the matrix elements (beyond the form factor) is not included, and the line
shape is symmetric: a broad quasi-elastic line does not carry the detailed-balance factor.
"""
from __future__ import annotations

import numpy as np
from scipy import constants as sc

from .constants import G_S, MEV
from .optical import _unpack, boltzmann, voigt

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
    form : "L+S" uses M = L + g_s S (any basis, includes transitions between multiplets);
        "multiplet" uses g_J J of ``level`` (default: the ground level), for states of one J.

    >>> from starkfield import Ion
    >>> yb = Ion("Yb3+", basis="multiplet")
    >>> n = Neutron(yb, np.zeros(8), np.eye(8))
    >>> round(float(n.transitions(T=10)[1].sum() / SIGMA_0), 3)    # (2/3) g_J^2 J(J+1)
    13.722
    """

    def __init__(self, scheme, energies=None, vectors=None, *, form: str = "L+S", level=None):
        ion, e, v = _unpack(scheme, energies, vectors)
        self.energies = e / MEV                                        # meV
        if form == "L+S":
            operators = [ion.operator("L" + a) + G_S * ion.operator("S" + a) for a in "xyz"]
        elif form == "multiplet":
            if level is None and ion.basis != "multiplet":
                level = ion.ground
            g_j = ion.lande_g(level)
            operators = [g_j * ion.operator("J" + a) for a in "xyz"]
        else:
            raise ValueError("form must be 'L+S' or 'multiplet'")
        self.moments = np.array([v.conj().T @ (op @ v) for op in operators])     # <m|M|n>

    def strengths(self, direction=None) -> np.ndarray:
        """|<m|M_perp|n>|^2 (mu_B^2), indexed [n, m].

        direction: the direction of Q in the crystal frame (any length); None is the powder average.
        """
        total = np.sum(np.abs(self.moments) ** 2, axis=0)
        if direction is None:
            return (2 / 3 * total).T
        q = np.asarray(direction, float) / np.linalg.norm(direction)
        return (total - np.abs(np.tensordot(q, self.moments, 1)) ** 2).T

    def transitions(self, T: float, direction=None) -> tuple[np.ndarray, np.ndarray]:
        """(energy transfer in meV, cross-section in mb/sr/ion) of every pair of states.

        The cross-section is (gamma r0/2)^2 p_n |<m|M_perp|n>|^2, at form factor 1 and k'/k = 1;
        elastic pairs are included.
        """
        p = boltzmann(self.energies * MEV, T)
        energy = self.energies[None, :] - self.energies[:, None]
        sigma = SIGMA_0 * p[:, None] * self.strengths(direction)
        return energy.ravel(), sigma.ravel()

    def spectrum(self, E, T: float, Ei: float | None, resolution, gamma: float = 0.0, *,
                 Q: float = 0.0, direction=None, form_factor=None, msd: float = 0.0,
                 gamma_elastic: float | None = None, elastic: bool = True, lineshape=None,
                 normalised: bool = False, elastic_tol: float = 1e-4) -> np.ndarray:
        """d2sigma/dOmega dE in mb/sr/meV/ion at the energy transfers E (meV).

        Parameters
        ----------
        T : K.            Ei : incident energy, meV (not needed if ``normalised``).
        resolution : Gaussian FWHM in meV, a number or a function of the transition energy.
        gamma : Lorentzian FWHM in meV (both widths give a Voigt profile).
        Q : |Q| in 1/angstrom for ``form_factor`` (a callable f(Q)) and for the Debye-Waller
            factor exp(-Q^2 msd), msd = <u^2> along Q in angstrom^2.
        direction : direction of Q; None is the powder average.
        gamma_elastic : Lorentzian FWHM of the elastic and quasi-elastic lines (|transfer| <
            ``elastic_tol``); default ``gamma``. ``elastic=False`` leaves them out.
        lineshape : function (E, E0) -> unit-area profile that replaces the Voigt.
        normalised : leave out k'/k.
        """
        E = np.asarray(E, float)
        energy, sigma = self.transitions(T, direction)
        quasi = np.abs(energy) < elastic_tol
        keep = sigma > 1e-12 * SIGMA_0
        if not elastic:
            keep &= ~quasi
        out = np.zeros(E.shape)
        for e0, s, is_quasi in zip(energy[keep], sigma[keep], quasi[keep]):
            if lineshape is not None:
                out += s * lineshape(E, e0)
                continue
            width = resolution(e0) if callable(resolution) else resolution
            lorentz = gamma_elastic if is_quasi and gamma_elastic is not None else gamma
            out += s * voigt(E - e0, width, lorentz)
        if not normalised:
            if Ei is None:
                raise ValueError("give the incident energy Ei, or normalised=True")
            out *= np.sqrt(np.clip(Ei - E, 0, None) / Ei)
        f = 1.0 if form_factor is None else form_factor(Q)
        return out * f**2 * np.exp(-(Q**2) * msd)

    def sqw(self, Q, E, T: float, Ei: float | None, resolution, gamma: float = 0.0, *,
            form_factor=None, msd: float = 0.0, **options) -> np.ndarray:
        """Intensity map of shape (len(E), len(Q)): spectrum times f(Q)^2 exp(-Q^2 msd).

        Arguments as in :meth:`spectrum`. Kinematically forbidden points are not masked.
        """
        Q = np.asarray(Q, float)
        line = self.spectrum(E, T, Ei, resolution, gamma, **options)
        f = 1.0 if form_factor is None else form_factor(Q)
        return np.outer(line, np.broadcast_to(f**2 * np.exp(-(Q**2) * msd), Q.shape))
