from starkfield import CrystalField, Ion
from starkfield.field import convert

stevens = {"B20": 1.135, "B40": -0.0615, "B43": 0.315,          # meV, Gaudet 2015, Table I
           "B60": 0.0011, "B63": 0.037, "B66": 0.005}
yb = Ion("Yb3+", basis="multiplet")
print({k: round(1 / theta, 2) for k, theta in yb.stevens_factors().items()})

params = convert(stevens, "stevens", "starkfield", ion=yb, unit_from="meV")
field = CrystalField(params, group="D3d", source="Gaudet et al. 2015")
print(field.to_text())
print({name: round(value, 1) for name, value in field.strength().items()})
print({name: round(value, 1) for name, value in field.to("carnall").params.items()})
