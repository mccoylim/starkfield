from starkfield import PointGroup

for name in ("Oh", "D3d", "D2d", "S4", "C2v", "C1"):
    group = PointGroup(name)
    print(f"{name:4} J=15/2: {group.stark_count(7.5)} levels  J=8: {group.stark_count(8):2} levels "
          f"  {len(group.free_parameters()):2} free parameters")

print(PointGroup("D2d").allowed_parameters())
print(PointGroup("Oh").constraints())
print(PointGroup("D2d").level_irreps(7.5, parity=-1))     # -1: odd number of f electrons
