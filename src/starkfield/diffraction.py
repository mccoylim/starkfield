# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Nuclear neutron diffraction from a crystal structure: structure factors and multiple scattering.

    F(G) = sum_j occ_j b_j exp(-G^2 U_j / 2) exp(-2 pi i (h x_j + k y_j + l z_j)),   G = kf - ki,

summed over the atoms of one unit cell: the Born amplitude for the scattering of a wave exp(i ki.r)
into exp(i kf.r). Everywhere in this module G is the wavevector that the neutron gains. Bound
coherent scattering lengths b are given by the user, for example in fm; F has the same unit.

With these signs an absorbing nucleus has b = b' - i b'', b'' > 0, as in the tables of V. F. Sears,
Neutron News 3(3), 26 (1992), 10.1080/10448639208218770. Crystallographers often use
exp(+2 pi i h.x) and b' + i b'': that gives the complex conjugate F and the same |F|^2. Mixing the
two exchanges |F(hkl)|^2 and |F(-h-k-l)|^2 in an absorbing crystal without inversion.
"""
from __future__ import annotations

from collections.abc import Mapping
from math import pi, sqrt
from typing import NamedTuple

import numpy as np
from scipy import constants as sc

from .cif import Crystal, Site

__all__ = ["reciprocal_lattice", "structure_factor", "multiple_scattering", "TwoStep"]

#: Neutron wavevector in 1/angstrom at 1 meV: k = K_1MEV sqrt(E).
K_1MEV = sqrt(2 * sc.m_n * 1e-3 * sc.e) / sc.hbar * 1e-10


def reciprocal_lattice(crystal: Crystal) -> np.ndarray:
    """Rows a*, b*, c* in 1/angstrom, with a.a* = 2 pi, in the Cartesian frame of the crystal."""
    return 2 * pi * np.linalg.inv(crystal.lattice).T


def _of_site(values: Mapping[str, complex], site: Site, what: str):
    """Value given for the label of a site or, failing that, for its element."""
    for key in (site.label, site.element):
        if key in values:
            if not np.isfinite(values[key]):
                raise ValueError(f"the {what} of {key} must be a finite number, not {values[key]}")
            return values[key]
    raise ValueError(f"no {what} for {site.label} ({site.element})")


def _real(values, what: str) -> np.ndarray:
    """``values`` as an array of real, finite numbers."""
    out = np.asarray(values)
    if out.dtype.kind not in "iuf" or not np.isfinite(out).all():
        raise ValueError(f"{what} must be real, finite numbers, not {values!r}")
    return out


def structure_factor(crystal: Crystal, hkl, lengths: Mapping[str, complex],
                     u_iso: Mapping[str, float] | None = None) -> np.ndarray:
    """Nuclear structure factor F(G = kf - ki) per unit cell, complex, in the unit of ``lengths``.

    A measured Bragg intensity is |F|^2 times factors that are not included: the Lorentz factor, the
    multiplicity (powders), absorption and extinction. Displacements are isotropic, and magnetic
    scattering is left out.

    Parameters
    ----------
    crystal : :class:`~starkfield.cif.Crystal`; its occupancies are used.
    hkl : integers, shape (3,) or (..., 3).
    lengths : {site label or element: bound coherent scattering length}; a label takes precedence.
        Absorbing nuclei have complex lengths b' - i b'' with b'' > 0 (see the module docstring).
    u_iso : {site label or element: mean-square displacement along G, angstrom^2} (B = 8 pi^2 U).
        None: atoms at rest.

    >>> from starkfield.cif import Crystal, Site, parse_symop
    >>> sites = [Site(x, x, np.full(3, at), np.zeros(3)) for x, at in (("Cs", 0.0), ("Cl", 0.5))]
    >>> cscl = Crystal((4.12, 4.12, 4.12, 90, 90, 90), sites, [parse_symop("x,y,z")])
    >>> f = structure_factor(cscl, [[1, 0, 0], [1, 1, 0]], {"Cs": 5.0, "Cl": 9.0})
    >>> f.real.round(6).tolist()
    [-4.0, 14.0]
    """
    hkl = _real(hkl, "hkl")
    if hkl.shape[-1:] != (3,) or not np.array_equal(hkl, np.rint(hkl)):
        raise ValueError("hkl must be integers, shape (3,) or (..., 3)")
    g2 = np.sum((hkl @ reciprocal_lattice(crystal)) ** 2, axis=-1)
    total = np.zeros(hkl.shape[:-1], complex)
    for site in crystal.sites:
        b = site.occupancy * _of_site(lengths, site, "scattering length")
        if u_iso is not None:
            b = b * np.exp(-g2 * _of_site(u_iso, site, "displacement") / 2)
        total += b * np.exp(-2j * pi * (hkl @ crystal.orbit(site.label).T)).sum(axis=-1)
    return total


class TwoStep(NamedTuple):
    """Scattering by ``first`` and then by ``second``, with first + second = the observed hkl."""

    first: tuple[int, int, int]
    second: tuple[int, int, int]
    mismatch: float            #: |ki + G1| - k in 1/angstrom, 0 on the Ewald sphere
    strength: float            #: |F1|^2 |F2|^2, in the fourth power of the unit of the lengths


def multiple_scattering(crystal: Crystal, hkl, energy: float, plane, lengths: Mapping[str, complex],
                        tolerance: float = 0.05,
                        u_iso: Mapping[str, float] | None = None) -> list[TwoStep]:
    """Two-step Bragg processes that put intensity at ``hkl`` (Renninger effect).

    The crystal is set to reflect G = (hkl) with ki and kf = ki + G in the scattering plane:
    ki = -G/2 + sqrt(k^2 - G^2/4) e, where e is the unit vector of the plane normal to G. Every
    other reciprocal-lattice point G1 with |ki + G1| = k then reflects too, and G2 = G - G1 brings
    the beam to kf. The opposite choice -e gives the same processes with the two steps exchanged.
    M. Renninger, Z. Phys. 106, 141 (1937), 10.1007/BF01340315.

    Parameters
    ----------
    hkl : the observed reflection, for instance a forbidden one.
    energy : neutron energy, meV.
    plane : two reciprocal vectors (hkl) that span the scattering plane; it must contain ``hkl``.
    lengths, u_iso : as in :func:`structure_factor`.
    tolerance : largest | |ki + G1| - k |, 1/angstrom. It stands for the divergence of the beam, its
        energy width and the mosaic spread.

    Returns the processes with non-zero strength, the smallest mismatch first. The strength ranks
    them only roughly: Lorentz factors, resolution, absorption and extinction are left out.
    Processes of three and more steps, and the intensity that ``hkl`` itself loses to other strong
    reflections, are not treated. The crystal has the one azimuth given by ``plane``;
    for a scan about G call the function with a series of planes.
    """
    target = _real(hkl, "hkl")
    if target.shape != (3,) or not np.array_equal(target, np.rint(target)) or not target.any():
        raise ValueError("hkl must be three integers, not all zero")
    if not 0 <= tolerance < np.inf:
        raise ValueError(f"the tolerance must be finite and not negative, got {tolerance!r}")
    if not 0 < energy < np.inf:
        raise ValueError(f"the neutron energy must be positive and finite (meV), got {energy!r}")
    plane = _real(plane, "the vectors of the plane")
    if plane.shape != (2, 3):
        raise ValueError(f"give the plane as two vectors (hkl), not an array of shape "
                         f"{plane.shape}")
    target = target.astype(int)
    basis, k = reciprocal_lattice(crystal), K_1MEV * sqrt(energy)
    ki = _incident(target @ basis, plane @ basis, k)
    first = _near_sphere(crystal, basis, ki, k, tolerance)
    first = first[first.any(axis=1) & (first != target).any(axis=1)]
    second = target - first
    strength = np.prod([np.abs(structure_factor(crystal, g, lengths, u_iso)) ** 2
                        for g in (first, second)], axis=0)
    mismatch = np.linalg.norm(ki + first @ basis, axis=1) - k
    largest = abs(structure_factor(crystal, np.zeros(3), {
        s.label: abs(_of_site(lengths, s, "scattering length")) for s in crystal.sites}))
    keep = np.flatnonzero(strength > 1e-20 * largest ** 4)
    order = keep[np.lexsort((-strength[keep], np.round(np.abs(mismatch[keep]), 9)))]
    return [TwoStep(tuple(first[i].tolist()), tuple(second[i].tolist()), float(mismatch[i]),
                    float(strength[i])) for i in order]


def _incident(g: np.ndarray, plane: np.ndarray, k: float) -> np.ndarray:
    """ki in the scattering plane with |ki| = |ki + g| = k."""
    normal = np.cross(*plane)
    size = np.linalg.norm(normal)
    if size < 1e-9 * np.prod(np.linalg.norm(plane, axis=1)) or size == 0:
        raise ValueError("the two vectors of the scattering plane are parallel")
    length = np.linalg.norm(g)
    if abs(g @ normal) > 1e-6 * length * size:
        raise ValueError("the reflection does not lie in the scattering plane")
    if length > 2 * k:
        lowest = (length / 2 / K_1MEV) ** 2
        raise ValueError(f"the reflection needs k >= G/2: energy >= {lowest:.4g} meV")
    return -g / 2 + sqrt(k * k - length ** 2 / 4) * np.cross(normal, g) / (size * length)


def _near_sphere(crystal: Crystal, basis: np.ndarray, ki: np.ndarray, k: float,
                 tolerance: float) -> np.ndarray:
    """All hkl with | |ki + G| - k | <= tolerance."""
    # |h| = |G.a| / 2 pi <= |G| |a| / 2 pi, and |G| <= 2 k + tolerance
    limit = np.floor((2 * k + tolerance) * np.array(crystal.cell[:3]) / (2 * pi)).astype(int)
    ranges = [np.arange(-n, n + 1) for n in limit]
    found = []
    for h in ranges[0]:                                      # one layer at a time saves memory
        layer = np.stack(np.meshgrid([h], *ranges[1:], indexing="ij"), axis=-1).reshape(-1, 3)
        mismatch = np.linalg.norm(ki + layer @ basis, axis=1) - k
        found.append(layer[np.abs(mismatch) <= tolerance])
    return np.concatenate(found)
