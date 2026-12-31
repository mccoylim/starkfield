from starkfield import library
from starkfield.export import write_easyspin

ion = library.load("yb171-y2sio5-1-z1-tiranov2018").spin_hamiltonian()
write_easyspin(ion, "yb.m")
print(open("yb.m").read())
