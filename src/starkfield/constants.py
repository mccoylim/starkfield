# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Physical constants in the units used by starkfield (cm^-1, tesla, kelvin).

Values come from ``scipy.constants`` (CODATA); the electron g factor is fixed to the value in
DESIGN.md so that results do not change with the scipy version.
"""
from __future__ import annotations

from scipy import constants as _c

__all__ = ["G_S", "MU_B", "MU_N", "K_B", "H_PLANCK", "MEV", "GHZ", "ALPHA_FS",
           "MU_B_SI", "K_B_SI", "H_SI", "C_SI", "E_SI", "N_A", "MU_0", "A0_ANGSTROM"]

#: Free-electron spin g factor (positive).
G_S = 2.00231930436

MU_B_SI = _c.physical_constants["Bohr magneton"][0]      #: J/T
K_B_SI = _c.k                                            #: J/K
H_SI = _c.h                                              #: J s
C_SI = _c.c                                              #: m/s
E_SI = _c.e                                              #: C
N_A = _c.N_A                                             #: 1/mol
MU_0 = _c.mu_0                                           #: N/A^2
ALPHA_FS = _c.alpha                                      #: fine-structure constant
A0_ANGSTROM = _c.physical_constants["Bohr radius"][0] * 1e10  #: Bohr radius in angstrom

_J_PER_CM = _c.h * _c.c * 100.0                          # energy of 1 cm^-1 in joule

#: Bohr magneton, cm^-1/T.
MU_B = MU_B_SI / _J_PER_CM
#: Nuclear magneton, cm^-1/T.
MU_N = _c.physical_constants["nuclear magneton"][0] / _J_PER_CM
#: Boltzmann constant, cm^-1/K.
K_B = _c.k / _J_PER_CM
#: Planck constant, cm^-1 s (so that energy = H_PLANCK * frequency in Hz).
H_PLANCK = _c.h / _J_PER_CM
#: 1 meV in cm^-1.
MEV = 1e-3 * _c.e / _J_PER_CM
#: 1 GHz in cm^-1.
GHZ = 1e9 * _c.h / _J_PER_CM

#: fields are given in tesla: above FIELD_USUAL only pulsed magnets reach, and a larger number is
#: asked about; above FIELD_MOST no laboratory magnet that keeps its sample does, and it is refused
#: (gauss or oersted, as a rule)
FIELD_USUAL = 100.0
FIELD_MOST = 1000.0
