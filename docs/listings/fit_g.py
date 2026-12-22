# continues fit_nd.py
with_g = {name: list(energies) for name, energies in observed.items()}
with_g["4I9/2"][0] = {"energy": 0, "g": {"z": 2.034, "x": 2.535}, "g_sigma": 0.02}
joint = LevelFit("Nd3+", with_g, "D2d", free=result.free, fixed=free_ion("Nd3+"),
                 offset="multiplet", sigma=4.0).fit(method="lm", start=result.values)
print({name: round(value) for name, value in joint.values.items()})
print({name: (round(chi2, 1), n) for name, (chi2, n) in joint.sets.items()})
g = joint.scheme().g_tensor(0)
print("g:", round(g.along([0, 0, 1]), 3), round(g.along([1, 0, 0]), 3))
