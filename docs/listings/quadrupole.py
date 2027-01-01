from starkfield import Hamiltonian, Ion, free_ion
from starkfield.field import convert
from starkfield.hyperfine import spin_hamiltonian

# 167Er3+ in CaWO4; field of E. G. Bernal, J. Chem. Phys. 55, 2538 (1971), as quoted in
# arXiv:0911.4818 (p. 1): A_n^m <r^n> in cm^-1
field = convert({"A20": 231.0, "A40": -90.0, "A44": 852.0, "A60": -0.6, "A64": 396.0, "A6-4": 75.0},
                "ar", "starkfield")
scheme = Hamiltonian(Ion("Er3+"), "S4").solve(free_ion("Er3+") | field)
for gamma_inf in (None, -80.0):                 # -80: an assumed antishielding, not a measurement
    Q = spin_hamiltonian(scheme, 0, "167Er", gamma_inf=gamma_inf)
    print(f"gamma_inf {gamma_inf}: Q_zz = {1e3 * Q.Q[2, 2]:+.1f} MHz, open shell only: {Q.open_shell_only}")
