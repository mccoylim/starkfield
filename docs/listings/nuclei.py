from pathlib import Path

import numpy as np
from starkfield.cif import read_cif
from starkfield.hyperfine import SpinHamiltonian
from starkfield.nuclei import EchoModulation, HostNucleus, host_nuclei


def tensor(xx, yy, zz, xy, xz, yz):
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


# Er3+:Y2SiO5 site 1, axes (D1, D2, b): g of the ground (arXiv:1201.4610) and of the excited
# state (quoted in arXiv:1809.01058); one of the yttrium neighbours (arXiv:2006.04602)
pair = [SpinHamiltonian.from_tensors(g=g, I=0).system()
        for g in (tensor(2.92, 8.19, 5.52, -3.08, -3.68, 5.96),
                  tensor(1.95, 4.23, 7.89, -2.21, -3.58, 4.99))]
B = -0.040 * np.array([1, 1, 0]) / np.sqrt(2)             # tesla, 225 degrees from D1
echo = EchoModulation(pair, 0, 0, B, [HostNucleus("89Y", (1.79, -2.15, 2.45))])
row = echo.frequencies[0]
print(f"splittings {1e6 * row.a[0]:.0f} and {1e6 * row.b[0]:.0f} kHz, contrast {row.contrast:.2f}")
print("two-pulse at 0, 1, 2, 3 us:", echo.two_pulse(1e-6 * np.arange(4)).round(3))
print(f"the frozen ion gets a splitting wrong by up to {1e9 * echo.second_order:.1f} Hz")

# every nucleus with spin near an ion on the calcium site of CaWO4, from a CIF file. Structure:
# Hazen, Finger and Mariathasan, J. Phys. Chem. Solids 46, 253 (1985), ambient pressure (COD 9009627)
OPERATIONS = """x,y,z 1/2+x,1/2+y,1/2+z 3/4+y,1/4-x,1/4-z 1/4+y,3/4-x,3/4-z 3/4-y,1/4+x,1/4+z
1/4-y,3/4+x,3/4+z 1/2+x,y,1/2-z x,1/2+y,-z 1/2-x,-y,1/2+z -x,1/2-y,z 3/4-y,3/4+x,3/4-z
1/4-y,1/4+x,1/4-z 3/4+y,3/4-x,3/4+z 1/4+y,1/4-x,1/4+z -x,-y,-z 1/2-x,1/2-y,1/2-z""".split()
Path("cawo4.cif").write_text("\n".join([
    "data_CaWO4", "_cell_length_a 5.2429", "_cell_length_b 5.2429", "_cell_length_c 11.3737",
    "_cell_angle_alpha 90", "_cell_angle_beta 90", "_cell_angle_gamma 90",
    "loop_", "_symmetry_equiv_pos_as_xyz", *OPERATIONS,
    "loop_", "_atom_site_label", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
    "Ca 0 0.25 0.625", "W 0 0.25 0.125", "O 0.1488 0.0038 0.2159"]))
around = host_nuclei(read_cif("cawo4.cif"), "Ca", 4.0, "crystal")
print(len(around), "nuclei within 4 angstrom:")
for name in ("17O", "43Ca", "183W"):
    some = [n for n in around if n.isotope.name == name]
    print(f"  {len(some)} x {name}, nearest at {some[0].distance:.3f} angstrom, "
          f"abundance {some[0].abundance:.5f}")
