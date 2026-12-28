import numpy as np
from starkfield import Hamiltonian, Ion, library
from starkfield.hyperfine import find_zefoz

# A spin Hamiltonian: the tensors of a paper, in GHz and GHz/T, without typing them
record = library.load("eu151-y2sio5-1-7f0-ma2017")
ground = record.spin_hamiltonian().image(record.axis("C2"))      # the subsite of the printed field
field = 1.261 * np.array([-0.5914, 0.5239, 0.6130])              # tesla, printed on p. 12
point = min(find_zefoz(ground.system(), 2, 3, b_max=1.5),
            key=lambda p: np.linalg.norm(p.B - field))
print(f"{record.cite()}")
print(f"no first-order shift at {np.linalg.norm(point.B):.4f} T, {1e3 * point.frequency:.3f} MHz")

# A crystal field: the parameters in cm^-1, ready to solve
record = library.load("er-y2sio5-1-cf-jobbitt2022")
levels = Hamiltonian(Ion(record.ion), record.point_group).solve(record.parameters()).energies
print("Z1 to Z8 above Z1 (cm^-1):", " ".join(f"{e:.0f}" for e in levels[:8] - levels[0]))
