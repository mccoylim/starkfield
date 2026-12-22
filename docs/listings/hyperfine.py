import numpy as np
from starkfield import Hamiltonian, Ion, free_ion
from starkfield.freeion import crystal_field
from starkfield.hyperfine import hyperfine_levels, spin_hamiltonian

scheme = Hamiltonian(Ion("Er3+"), "C2v").solve({**free_ion("Er3+"), **crystal_field("Er3+")})
doublet = spin_hamiltonian(scheme, 0, "167Er")
print("g:", np.diag(doublet.g).round(2), " A (GHz):", np.diag(doublet.A).round(3))
print("Q (GHz):", np.diag(doublet.Q).round(4))

B = [0, 0, 0.1]                                           # tesla
second = hyperfine_levels(scheme, "167Er", B=B).energies
truncated = hyperfine_levels(scheme, "167Er", B=B, method="truncated", extra=12)
tensors = doublet.system().levels(B)
print("16 levels, width (GHz):", round(np.ptp(second), 3))
print(f"tensors against second order:   {np.abs(np.diff(tensors) - np.diff(second)).max():.1e} GHz")
print(f"truncated against second order: "
      f"{np.abs(np.diff(truncated.energies) - np.diff(second)).max():.1e} GHz")
print(f"effect of the levels left out:  {truncated.remainder:.1e} GHz")
