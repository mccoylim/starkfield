from pathlib import Path

import numpy as np
from starkfield.cif import read_cif
from starkfield.coherence import nuclear_echo
from starkfield.hyperfine import SpinHamiltonian
from starkfield.nuclei import host_nuclei

# natural silicon (4.7 % 29Si, cube edge 5.431 angstrom, CODATA), written as P1 with its 8 atoms,
# and an electron spin with g = 2 on one of them
fcc = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
atoms = [f"Si{k} {x + s} {y + s} {z + s}"
         for k, (s, (x, y, z)) in enumerate((s, p) for s in (0, .25) for p in fcc)]
Path("si.cif").write_text("\n".join([
    "data_Si", *[f"_cell_length_{a} 5.431" for a in "abc"],
    *[f"_cell_angle_{a} 90" for a in ("alpha", "beta", "gamma")],
    "loop_", "_atom_site_label", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
    *atoms]))
bath = host_nuclei(read_cif("si.cif"), "Si0", 50.0, "crystal")

spin = SpinHamiltonian.from_tensors(g=2 * np.eye(3), I=0).system()
B = 3.0 * np.array([1, 1, 1]) / np.sqrt(3)                  # tesla, along [111]
echo = nuclear_echo(spin, 0, 1, B, bath, np.linspace(0, 3e-3, 61),     # 2 tau up to 3 ms
                    order=2, r_pair=11.0, occupations=8)
print(echo)
