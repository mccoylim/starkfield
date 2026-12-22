from starkfield import Hamiltonian, Ion
from starkfield.io import parse_problem, load_result, load_problem, save_problem, save_result

problem = parse_problem("""
ion       Yb3+
basis     multiplet
group     Oh
citation  invented, to show the format
[parameters]
B40  -1200  free  -4000 4000
B60    300  free
[levels]
2F7/2: 0@E5/2u 555.8+-0.5@F3/2u 610+-2@E1/2u
""")
save_problem(problem, "example.json")
result = load_problem("example.json").level_fit().fit()
save_result(result, "result.json")
print({name: round(value, 1) for name, value in result.values.items()})
print(sorted(load_result("result.json"))[:7], "...")
print(result.to_latex())

model = problem.hamiltonian
model.export("yb.npz")
print(model.symbolic(0, 0).text)
