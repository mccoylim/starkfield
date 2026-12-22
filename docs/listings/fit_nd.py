from starkfield import LevelFit, free_ion

# Nd3+ in CaWO4: Gualtieri and de Lhery 1971, Table I. None: seen in no spectrum.
observed = {"4I9/2": [0, 125, 159, 229, 469],
            "4I11/2": [1972, None, 2015, 2061, 2196, 2230],
            "4I13/2": [3928, 3954, 3972, 4004, 4159, 4198, 4200],
            "4I15/2": [5846, 5895, 5926, 6004, 6264, 6296, None, 6372]}
fit = LevelFit("Nd3+", observed, "D2d", free=["B20", "B40", "B44", "B60", "B64"],
               fixed=free_ion("Nd3+"), offset="multiplet", sigma=4.0)
result = fit.fit(n_starts=20)
print(result.summary())
