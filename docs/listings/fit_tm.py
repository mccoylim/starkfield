from starkfield import LevelFit

# Tm2+ in CaF2, Z. J. Kiss, Phys. Rev. 127, 718 (1962): three lines, with their representations
observed = {"2F7/2": [{"energy": 0, "irrep": "E5/2u"}, {"energy": 555.8, "irrep": "F3/2u"}],
            "2F5/2": [{"energy": 8966.2, "irrep": "E5/2u"}, {"energy": 9376.6, "irrep": "F3/2u"}]}
fit = LevelFit("Tm2+", observed, "Oh", free=["zeta", "B40", "B60"],
               bounds={"zeta": (2000, 3000)}, fixed={"F2": 1.0}, sigma=0.5)
result = fit.certify(fit.fit(), near=0.0)
print(result.summary())
print("regions with an equally good fit:", len(result.certificate.regions))
