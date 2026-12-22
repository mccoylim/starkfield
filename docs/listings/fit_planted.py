import numpy as np
from starkfield import Hamiltonian, Ion, LevelFit

names = ["B20", "B40", "B44", "B60", "B64"]
truth = {"zeta": 2900.0, "B20": -200.0, "B40": 350.0, "B44": 900.0, "B60": -550.0, "B64": -60.0}
levels = Hamiltonian(Ion("Yb3+"), "D2d").solve(truth).relative

print("noise  certified  chi2 best  truth  ", *(f"{name:>5}" for name in names))
for seed in (1, 2, 3, 4):
    data = (levels + np.random.default_rng(seed).normal(0, 1, 7)).round(1)       # +-1 cm^-1
    fit = LevelFit("Yb3+", {"2F7/2": data[:4], "2F5/2": data[4:]}, "D2d", free=names,
                   fixed={"F2": 1.0, "zeta": 2900.0}, offset="common")
    best = fit.certify(fit.fit())
    chi2_truth = np.sum(fit(truth) ** 2)
    print(f"{seed:5}  {best.certified!s:9} {best.chi2:10.2f} {chi2_truth:6.2f}  ",
          *(f"{best.values[name]:5.0f}" for name in names))
print("true field" + " " * 24, *(f"{truth[name]:5.0f}" for name in names))
