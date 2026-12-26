from starkfield import PointGroup
from starkfield.optical import intensity_basis

for symbol in ("-42m", "-4m2", "312", "321"):
    group = PointGroup(symbol)
    print(f"{symbol:5} {group.name}, setting {group.setting}: {' '.join(intensity_basis(symbol))}")
