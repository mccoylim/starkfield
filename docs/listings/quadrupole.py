import json
from starkfield import Hamiltonian, Ion, free_ion
from starkfield.hyperfine import spin_hamiltonian

# 167Er3+ in CaWO4; field of J. G. Gualtieri and G. P. de Lhery, J. Chem. Phys. 55, 1541 (1971)
paper = json.load(open("examples/literature/er_cawo4_gualtieri1971.json", encoding="utf-8"))
scheme = Hamiltonian(Ion("Er3+"), "S4").solve(free_ion("Er3+") | paper["parameters"]["values"])
for gamma_inf in (None, -80.0):                 # -80: an assumed antishielding, not a measurement
    Q = spin_hamiltonian(scheme, 0, "167Er", gamma_inf=gamma_inf)
    print(f"gamma_inf {gamma_inf}: Q_zz = {1e3 * Q.Q[2, 2]:+.1f} MHz, open shell only: {Q.open_shell_only}")
