# continues lines.py
import numpy as np
from starkfield import HyperfineLines
from starkfield.hyperfine import SpinHamiltonian

# 1. From two published g tensors: Nd3+:YVO4, M. Afzelius et al., arXiv:1002.2917, p. 3.
# The paper takes all g values negative (signs_known). In D2d, light polarised along c then keeps
# the label of the effective spin: ed_z = 1
ground = SpinHamiltonian.from_tensors(0, g=np.diag([-2.361, -2.361, -0.915]), signs_known=True)
excited = SpinHamiltonian.from_tensors(0, g=np.diag([-0.28, -0.28, -1.13]), signs_known=True)
ed = np.zeros((3, 2, 2))
ed[2] = np.eye(2)
nd = HyperfineLines.from_tensors(ground, excited, ed=ed)
for theta in (45, 51):
    t = np.radians(theta)
    at = nd.at(0.31 * np.array([np.sin(t), 0, np.cos(t)]))
    print(f"Nd, field {theta} deg from c: R = {at.lambda_ratio(0, 1, 0, 'pi'):.3f}")

# 2. From the crystal field and the intensity parameters of lines.py: Er3+:CaF2
A_cm = {name: value * 1e-12 for name, value in A.items()}
upper = int(scheme.multiplet("4I13/2").indices[0])
even = HyperfineLines(scheme, None, 0, upper, A=A_cm, group="31m")    # even isotope
print(even.at((0.1, 0.0, 0.1)).table("pi", "sigma"))
print("field from c   cyclicity   R(sigma)")
for theta in (10, 30, 60, 80):
    t = np.radians(theta)
    at = even.at(0.1 * np.array([np.sin(t), 0, np.cos(t)]))
    print(f"{theta:8} deg {at.cyclicity(0, 0):11.2f} {at.lambda_ratio(0, 1, 0, 'sigma'):10.3f}")

er = HyperfineLines(scheme, "167Er", 0, upper, A=A_cm, group="31m")
at = er.at((0.1, 0.0, 0.1))
print(at)
i = int(at.strength("sigma")[0].argmax())
print(f"upper state 0: strongest sigma line to lower state {i}, cyclicity {at.cyclicity(0, i):.2f}")
