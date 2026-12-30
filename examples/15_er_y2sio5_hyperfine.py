"""167Er3+:Y2SiO5, site 1 (C1): levels, spin-Hamiltonian tensors and hyperfine lines in one fit.

Paper: S. P. Horvath et al., Phys. Rev. Lett. 123, 057401 (2019), read as arXiv:1809.01058v2 with its
supplement. They fit 27 crystal-field parameters, zeta, F2, F4, F6 and the mean energy, and two
hyperfine couplings to 95 data and state deviations of 13.8 cm^-1 (certain levels), 51.2 MHz
(zero-field levels of Z1, Table IV) and 5.3 MHz (13 Raman-heterodyne lines, Table V).

First the printed parameters as they stand, in two bases.

* The paper calculates the hyperfine structure in the states of 4I15/2 and 4I13/2 alone (supplement,
  PDF p. 8). In that basis the printed field gives its g of Z1 (14.11, 1.71, 0.14) with no number
  fitted. The hyperfine numbers do not follow from the printed ones alone. With three of them fitted
  to the 13 lines that the paper calculates (r3, R_Q and kappa; gamma_inf = 1 switches the lattice
  off) these follow to 0.4 MHz and its zero-field levels to 0.3 MHz, but r3 is then 10.50 a0^-3 and
  not the 10.69 of its printed coupling; with 10.69 held, the lines follow to 4.3 MHz. Only Z1 and
  Y1 together fix the three: fitted to the Z1 lines alone they miss those of Y1 by 54 MHz. They are no
  accident of these lines: scaled with the printed couplings they give the tensors of the later
  paper arXiv:2206.09080 (docs/literature.md). So the authors' operator differs from ours in a fixed
  way, which the papers do not print. The paper also gives 224 states for this basis; the two
  multiplets have 30 x 8 = 240, and we do not know why.
* With all 364 states the same field gives g = 13.75, 2.06, 0.16, and lines that miss the measured
  ones by 28 MHz (r3 = 10.69 a0^-3, which is their coupling 0.005466 cm^-1, and R_Q fitted) or 26 MHz
  (r3, R_Q and kappa fitted). The other multiplets move the lines by more than the paper's error,
  and its parameters have taken up part of what they do. The Z levels come out to 0.5 cm^-1.

With --full, the joint fit in the whole basis from the printed parameters, r3 and gamma_inf free, for
two weights of the levels: the paper does not print its weights. With the levels to 3 cm^-1 the fit
gets below all three deviations of the paper (7 cm^-1, 43 MHz, 0.9 MHz), at a field that shares
little with the printed one (B40 = 805 against 1131). It misses the measured A tensor of Z1 by far
more than its error (76 MHz rms), and starkfield gives no error bars: these data do not determine
the 27 parameters. With the levels to 14 cm^-1 it ends where Z2 is 0.36 cm^-1 above Z1 (42 measured).
Second order does not hold there, as the result says, so that field is no result.

The paper prints A > 0 for a nucleus with a negative moment. In starkfield the sign follows from the
moment, so A and Q are reversed here and level n of the paper (from 1) is level 16 - n (from 0).

    python examples/15_er_y2sio5_hyperfine.py            # a few seconds
    python examples/15_er_y2sio5_hyperfine.py --full     # and the joint fits, some minutes
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from starkfield import Hamiltonian, Ion, library
from starkfield.fit.data import DataFit
from starkfield.fit.datasets import Levels
from starkfield.fit.hyperfine_sets import HyperfineTransitions, Nucleus, SpinTensors
from starkfield.fit.levels import Level
from starkfield.hyperfine import SpinHamiltonian, hyperfine_levels, isotope

DATA = json.loads((Path(__file__).parent / "literature" / "er_y2sio5_horvath2018.json")
                  .read_text(encoding="utf-8"))
FREE_ION = ["zeta", "F2", "F4", "F6"]
Y1 = 8                                                      # Z1 is level 0, Y1 the ninth doublet
WEIGHTS = {"as measured": {"levels": 3.0, "g": 0.1, "A": 20.0, "Q": 5.0, "lines": 2.0},
           "soft levels": {"levels": 14.0, "g": 0.1, "A": 20.0, "Q": 5.0, "lines": 2.0}}


def tensors(level):
    """The measured tensors of the paper, A and Q reversed (see above)."""
    nuclear = DATA["hyperfine"]

    def matrix(numbers, factor=1.0):
        xx, yy, zz, xy, xz, yz = factor * np.array(numbers)
        return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])

    A, Q = (matrix(nuclear.get(f"{level}_{n}_MHz", [0.0] * 6), -1e-3) for n in "AQ")
    return SpinHamiltonian.from_tensors(3.5, g=matrix(DATA["g_values"][level]), A=A, Q=Q,
                                        g_n=isotope("167Er").g_n)


def data_sets(nucleus, weights):
    levels = [Level(None if e in DATA["uncertain"] else e, multiplet=label)
              for label, rows in DATA["levels"].items() for e, *_ in rows]
    out = [Levels(levels, sigma=weights["levels"], offset="common"),
           SpinTensors(tensors("Z1"), nucleus, {k: weights[k] for k in "gAQ"}, name="Z1 tensors"),
           SpinTensors(tensors("Y1"), nucleus, {"g": weights["g"]}, level=Y1, name="Y1 g")]
    for name, level in (("Z1", 0), ("Y1", Y1)):
        lower, upper, _, f, field = np.array(DATA["hyperfine"]["lines"][name]).T
        out.append(HyperfineTransitions(f, 16 - upper, 16 - lower, nucleus, sigma=weights["lines"],
                                        B=np.outer(field, [0, 1, 0]), level=level,
                                        name=f"{name} lines"))
    return out


def deviations(problem, x):
    """The three deviations of the paper (standard deviations) and those of the tensors (rms)."""
    scheme = problem.model(x).scheme
    measured = np.array([None if e in DATA["uncertain"] else e
                         for rows in DATA["levels"].values() for e, *_ in rows], float)
    certain = np.isfinite(measured)
    off = scheme.energies[:len(measured)] - measured
    r3, last = x[-2:]
    name = problem.names[-1].split(".")[1]
    e = hyperfine_levels(scheme, "167Er", (0,), r3=r3, **{"gamma_inf": 1.0, name: last}).energies
    ladder = e[-1] - e[::-1]
    out = {"levels": np.std(off[certain])}
    for key, column in DATA["hyperfine"]["Z1_zero_field_GHz"].items():
        out[f"zero field, {key}"] = 1e3 * np.std(ladder - column)
    sets = {s.name: problem.calculated(x, s) - s.to_data(s.y) for s in problem.data[1:]}
    out["lines"] = np.std(np.concatenate([sets["Z1 lines"], sets["Y1 lines"]]))
    out["Z1 g"], out["Z1 A"] = (np.sqrt(np.mean(sets["Z1 tensors"][s] ** 2))
                                for s in (slice(0, 9), slice(9, 18)))
    out["Y1 g"] = np.sqrt(np.mean(sets["Y1 g"] ** 2))
    return {key: float(value) for key, value in out.items()}


def in_their_basis(printed):
    """The printed field in the states of 4I15/2 and 4I13/2 alone, with r3, R_Q and kappa fitted to
    the lines that the paper calculates: standard deviations, MHz."""
    scheme = Hamiltonian(Ion("Er3+"), truncate=9000).solve(printed)
    rows = [(level, *row) for name, level in (("Z1", 0), ("Y1", Y1))
            for row in DATA["hyperfine"]["lines"][name]]

    def states(level, q, field=0.0):
        constants = dict(zip(("r3", "R_Q", "kappa"), q), gamma_inf=1.0)
        return 1e3 * hyperfine_levels(scheme, "167Er", (level,), [0, field, 0],
                                      **constants).energies

    def lines(q):
        e = {key: states(*key[:1], q, key[1]) for key in {(r[0], r[5]) for r in rows}}
        return np.array([e[r[0], r[5]][16 - int(r[1])] - e[r[0], r[5]][16 - int(r[2])]
                         for r in rows])

    theirs, measured = np.array(rows)[:, 3:5].T
    log = logging.getLogger("starkfield.hyperfine")      # says at each call what is left out here
    level = log.level
    log.setLevel(logging.ERROR)
    q = least_squares(lambda q: lines(q) - theirs, [10.7, 1.0, 0.0], x_scale=[0.1, 1.0, 0.1]).x
    z1, final = states(0, q), lines(q)
    log.setLevel(level)
    zero = {f"zero field, {key}": np.std((z1[-1] - z1[::-1]) - 1e3 * np.array(column))
            for key, column in DATA["hyperfine"]["Z1_zero_field_GHz"].items()}
    g = scheme.g_tensor(0).values
    out = {"their lines": np.std(final - theirs), "lines": np.std(final - measured), **zero,
           "largest g": max(g), "r3": q[0], "R_Q": q[1], "kappa": q[2]}
    return {key: float(value) for key, value in out.items()}


def main(full=False):
    h = Hamiltonian(Ion("Er3+"))
    # odd q reversed: the paper's tensors belong to its field turned by 180 degrees about b
    printed = {n: -v if n[0] == "B" and int(n[2]) % 2 else v for n, v in
               library.load("er-y2sio5-1-cf-horvath2018").parameters().items() if n != "E0"}
    free = [n for n in printed if n[0] == "B"] + FREE_ION
    shell = Nucleus("167Er", r3=10.69, gamma_inf=1.0, R_Q=0.0,
                    free={"r3": (5, 16), "R_Q": (-5, 5)})
    ours = Nucleus("167Er", r3=10.69, gamma_inf=-60.0,
                   free={"r3": (5, 16), "gamma_inf": (-400, 100)})
    columns = [(c, m[0]) for label, rows in DATA["levels"].items()
               for c, m in zip(DATA["published_fit"]["levels"][label], rows)]
    out = {"paper": {                                       # from its printed columns
        "levels": np.std([c - m for c, m in columns if m not in DATA["uncertain"]]),
        "zero field, spin Hamiltonian":
            1e3 * np.std(np.subtract(*DATA["hyperfine"]["Z1_zero_field_GHz"].values())),
        "lines": np.std([row[2] - row[3] for rows in DATA["hyperfine"]["lines"].values()
                         for row in rows])}}
    out["printed, basis of the paper"] = in_their_basis(printed)
    start = {}
    for label, nucleus, held in (("printed, their nucleus", shell, 1), ("printed", ours, 0)):
        problem = DataFit(h, data_sets(nucleus, WEIGHTS["as measured"]), printed,
                          free=free).problem
        x = np.array([printed[n] for n in problem.ham_names]
                     + [v[0] for v in nucleus.parameters.values()])
        rows = np.r_[tuple(problem.slices()[f"{n} lines"] for n in ("Z1", "Y1"))]

        def misfit(q, x=x, k=len(x) - 2 + held, rows=rows, problem=problem):
            return problem.residual(np.r_[x[:k], q])[rows]

        x[len(x) - 2 + held:] = least_squares(misfit, x[len(x) - 2 + held:],
                                              x_scale=[0.1, 10.0][held:]).x
        out[label] = deviations(problem, x) | dict(zip(problem.names[-2:], map(float, x[-2:])))
        start = dict(zip(problem.names, x))
    if full:
        for label, weights in WEIGHTS.items():
            result = DataFit(h, data_sets(ours, weights), printed, free=free).fit("lm", start=start)
            out[label] = deviations(result.problem, result.x) | {
                n: result.values[n] for n in result.problem.names[-2:]} | {
                "chi2": result.chi2, "dof": result.dof, "state": result.state,
                "close levels": [w for w in result.warnings if "close levels" in w],
                "sets": result.sets, "values": result.values}
    for label, numbers in out.items():
        print(f"\n{label}")
        for key, value in numbers.items():
            print(f"  {key:30}", f"{value:.4g}" if isinstance(value, float) else value)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="the joint fits, some minutes")
    main(**vars(parser.parse_args()))
