"""How often the warning on the error model of a set without errors speaks, and how often rightly.

    python benchmarks/weights.py [--sets 50] [--workers 3]

Made data of Ce3+ in D2d (full basis), fitted from the true values: the two excited levels of the
ground multiplet (errors given) and one bulk set whose errors are not given, with noise of one
size or proportional to the value. chi and M: B20, B40, B44 free. Cp depends on the energies
alone: two levels fix two parameters, B20 is held. One seed per set. Prints the table of
docs/data_fit_checks.md.
"""
from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starkfield import check, Hamiltonian, Ion, PointGroup, free_ion  # noqa: E402
from starkfield.fit import datasets as ds  # noqa: E402
from starkfield.fit.data import DataFit  # noqa: E402
from starkfield.magnetism import heat_capacity, powder_magnetization, susceptibility  # noqa: E402

TRUE = {"B20": -480.0, "B40": -900.0, "B44": 500.0}
T_CHI = np.array([2, 4, 6, 10, 15, 20, 30, 40, 50, 65, 80, 100, 120, 140, 160, 180, 200, 225, 250,
                  275, 300], float)
FIELDS = np.linspace(0.5, 14.0, 12)
T_M = (2.0, 20.0, 100.0)
T_CP = np.linspace(20.0, 300.0, 40)
# parameters that vary, and the given error of the two level energies (cm^-1)
FITTED = {"chi": (("B20", "B40", "B44"), 2.0), "M": (("B20", "B40", "B44"), 2.0),
          "Cp": (("B40", "B44"), 3.0)}
# (noise of one size, in the unit of the data; noise as a part of the value)
NOISE = {"chi": (1e-4, 0.004), "M": (3e-3, 0.005), "Cp": (0.01, 0.005)}


def model():
    ion = Ion("Ce3+")
    h = Hamiltonian(ion, PointGroup("D2d"))
    fixed = free_ion("Ce3+", "LaF3") | {"B60": 0.0, "B64": 0.0}
    return h, fixed | TRUE


def clean(kind: str, h, params) -> np.ndarray:
    if kind == "chi":
        return np.trace(susceptibility(h, params, T_CHI), axis1=1, axis2=2) / 3
    if kind == "M":
        return np.array([powder_magnetization(h, params, T, B) for T in T_M for B in FIELDS])
    return heat_capacity(h.solve(params), T_CP)


def bulk(kind: str, y: np.ndarray):
    if kind == "chi":
        return ds.Susceptibility(T_CHI, y, name="chi")
    if kind == "M":
        B = np.tile(FIELDS, len(T_M))
        return ds.Magnetization(B, y, np.repeat(T_M, len(FIELDS)), name="M")
    return ds.HeatCapacity(T_CP, y, name="Cp")


def one(task) -> dict:
    logging.disable(logging.WARNING)
    kind, proportional, seed = task
    h, params = model()
    rng = np.random.default_rng([seed, proportional, list(NOISE).index(kind)])
    y = clean(kind, h, params)
    constant, part = NOISE[kind]
    y = y + (part * np.abs(y) if proportional else constant) * rng.normal(size=len(y))
    levels = h.solve(params).energies
    excited = [e - levels[0] for e in levels[1:3]]
    free, sigma = FITTED[kind]
    sets = [ds.Levels([0.0, *(e + sigma * rng.normal() for e in excited)], sigma=sigma,
                      name="levels"), bulk(kind, y)]
    fit = DataFit(h, sets, params, free=list(free))
    result = fit.fit(method="lm", start={n: TRUE[n] for n in free})
    errors = dict(zip(result.free, np.sqrt(np.diag(result.covariance))))

    def off(name) -> float:                 # errors between the fit and the truth
        return abs(abs(result.values[name]) - abs(TRUE[name])) / errors[name]

    spoke = [w for w in result.warnings if "one size for all of them" in w]
    out = {"kind": kind, "proportional": proportional,
           "outside": max(off(name) for name in free) > 2, "spoke": bool(spoke),
           "named_outside": False, "compared": False, "right_model": None, "moved": False}
    if spoke:
        out["named_outside"] = off(spoke[0].split(" would ")[0].split()[-1]) > 2
    # the likelihood of every set, also of those whose parameters move little
    check._MOVED = 0.0
    found = list(check._proportional_fits(result.problem, result))
    check._MOVED = 2.0
    if found:
        _, j, shift, score = found[0]
        out["compared"] = True
        out["moved"] = abs(shift) > 2 * np.sqrt(result.covariance[j, j])
        if abs(score) > check._DECIDES:
            out["right_model"] = (score > 0) == proportional
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sets", type=int, default=50)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    tasks = [(kind, noise, seed) for kind in NOISE for noise in (False, True)
             for seed in range(args.sets)]
    with ProcessPoolExecutor(args.workers) as pool:
        found = list(pool.map(one, tasks, chunksize=5))
    print("| set | noise | truth outside 2 errors | moved by 2 errors | spoke | of these, the "
          "named parameter outside 2 errors | likelihood: right / wrong / undecided |")
    print("|---|---|---|---|---|---|---|")
    for kind in NOISE:
        for noise in (False, True):
            rows = [r for r in found if r["kind"] == kind and r["proportional"] == noise]
            spoke = [r for r in rows if r["spoke"]]
            compared = [r["right_model"] for r in rows if r["compared"]]
            print(f"| {kind} | {'proportional' if noise else 'one size'} | "
                  f"{sum(r['outside'] for r in rows)} | {sum(r['moved'] for r in rows)} | "
                  f"{len(spoke)} | {sum(r['named_outside'] for r in spoke)} | "
                  f"{compared.count(True)} / {compared.count(False)} / {compared.count(None)}"
                  + (f" ({len(rows) - len(compared)} not compared)"
                     if len(compared) < len(rows) else "") + " |")
    for noise in (False, True):
        rows = [r for r in found if r["proportional"] == noise]
        print(f"noise {'proportional' if noise else 'one size'}: "
              f"{sum(r['outside'] and r['spoke'] for r in rows)} of "
              f"{sum(r['outside'] for r in rows)} fits with the truth outside 2 errors were warned")


if __name__ == "__main__":
    main()
