from dataclasses import replace
import numpy as np
from starkfield import Hamiltonian, Ion, free_ion, library
from starkfield.freeion import crystal_field
from starkfield.hyperfine import hyperfine_levels, spin_hamiltonian

# 167Er3+ in CaWO4 with the terms fitted by arXiv:2611.38235v2 (a preprint), at zero field
h = library.load("er167-cawo4-z1-mair2026").spin_hamiltonian()
for name, tensors in (("with", h), ("without", replace(h, octupole=None, hexadecapole=None))):
    levels = 1e3 * tensors.system().levels()                                        # MHz
    print(f"{name:7} ranks 3 and 4: two pairs split by {levels[4] - levels[3]:.2f} "
          f"and {levels[12] - levels[11]:.2f} MHz")

# calculated from a crystal field: exact at zero field, not at a field
scheme = Hamiltonian(Ion("Er3+"), "C2v").solve({**free_ion("Er3+"), **crystal_field("Er3+")})
doublet = spin_hamiltonian(scheme, 0, "167Er")
for field in (0.0, 1e-3):                                                          # tesla
    second = hyperfine_levels(scheme, "167Er", B=[0, 0, field]).energies
    off = np.abs(np.diff(doublet.system().levels([0, 0, field])) - np.diff(second)).max()
    print(f"tensors against second order at {1e3 * field:g} mT: {1e3 * off:.4f} MHz")
