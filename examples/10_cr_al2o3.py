"""Cr3+ in Al2O3 (ruby): does one crystal field give the optical levels and the ground state?

Levels: Fairbank, Klauminzer and Schawlow, Phys. Rev. B 11, 60 (1975), as tabulated by Ogasawara
et al., ECS J. Solid State Sci. Technol. 9, 016011 (2020), 10.1149/2.0152001JSS. Parameters: Gen
et al., Phys. Rev. Research 2, 033257 (2020), 10.1103/PhysRevResearch.2.033257.

The site has symmetry C3. A d electron only feels k = 2 and 4, where the one extra parameter of
C3 (the imaginary part of B43) is a turn about the axis, so C3v gives the same field.

Conversion (trigonal axis z, one d electron). The cubic field splits the orbitals into t2 (at
-4Dq) and e (+6Dq). The trigonal field has, between the orbitals x+ (in t2) and u+ (in e) of the
same symmetry, K = <x+|V|x+> and K' = -<x+|V|u+>/sqrt(2); the third t2 orbital is at -2K. The
phase of u+ is fixed by the paper's orbital reduction k': -<x+|lz|u+>/sqrt(2) = k' = 1 for the
bare ion (and -<x+|lz|x+> = k = 1). Then
    B20 = -3 K + 4 K'
    B40 = -1.4 (10Dq) - 4 (K + K')
    B43 = sqrt(14/5) (10Dq - K - K')          (its sign is a turn by 60 degrees)
and F2 = 49 B + 7 C, F4 = 63 C / 5 (Racah B, C).

The paper also reduces the t2-e elements of spin-orbit coupling and of L by 0.86. That is a
one-electron operator, added here through ``extra=``.

The trigonal field splits the orbital triplets 4T2 and 4T1 into E and A. They are told apart by
symmetry (A is unchanged by a threefold turn of the orbital part), not by their order, which the
fits can reverse.

We fit 10Dq, B, C, K, K', zeta, without and with the Trees correction alpha L(L+1), to 13 data,
compare the published set and the fits with what was not fitted (ground splitting, g values) and say
how much the ground splitting moves with each parameter. The published K, K', zeta and k were chosen
to reproduce R2 - R1 and the R-line g values. The 13 data are R1, R2 - R1 (known to 0.4 cm^-1, sigma 1 cm^-1) and 11 other positions
(tabulated with 0.01 eV, sigma 40 cm^-1 for all, R1 too).

    python examples/10_cr_al2o3.py
"""
import json
from functools import lru_cache
from math import sqrt
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion
from starkfield.angular import clebsch_gordan, wigner3j
from starkfield.constants import G_S
from starkfield.field import unit_factor
from starkfield.fit.general import fit
from starkfield.freeion import racah_to_slater
from starkfield.magnetism import g_tensor

DATA = Path(__file__).parent / "literature" / "cr_al2o3_fairbank1975.json"
NAMES = ["10Dq", "B", "C", "K", "Kp", "zeta"]
BOX = {"10Dq": (15000, 22000), "B": (400, 900), "C": (2500, 4500), "K": (-1500, 1500),
       "Kp": (-1500, 1500), "zeta": (0, 500), "alpha": (-300, 500)}
EV = 1000 * unit_factor("meV", "cm^-1")
GHZ = unit_factor("GHz", "cm^-1")
M = np.arange(-2, 3)


def trigonal_field(ten_dq, K, Kp):
    """B^k_q (cm^-1) of a trigonally distorted octahedron; formulas in the module docstring."""
    return {"B20": -3 * K + 4 * Kp, "B40": -1.4 * ten_dq - 4 * (K + Kp),
            "B43": sqrt(14 / 5) * (ten_dq - K - Kp)}


def unit_matrix(k, q):
    """<2 m'|u^k_q|2 m> of one d electron, reduced element 1."""
    return np.array([[(-1) ** (2 - a) * wigner3j(2, k, 2, -a, q, b) for b in M] for a in M])


def one_electron_l():
    """lx, ly, lz of one d electron, basis m = -2 ... 2."""
    up = np.diag(np.sqrt(6 - M[:-1] * (M[:-1] + 1.0)), -1)
    return [(up + up.T) / 2, (up - up.T) / 2j, np.diag(M).astype(float)]


def t2_e_part(matrices):
    """The elements of each one-electron matrix that join t2 and e of the cubic field."""
    a, b = sqrt(2 / 3), sqrt(1 / 3)
    ket = np.eye(5)                                        # rows m = -2 ... 2
    t = np.array([ket[2], a * ket[0] - b * ket[3], a * ket[4] + b * ket[1]])      # sign of B43
    t2 = t.T @ t
    e = np.eye(5) - t2
    return [t2 @ m @ e + e @ m @ t2 for m in matrices]


def coefficients(a):
    """Expansion of a one-electron 5 x 5 matrix in the unit tensors u^k_q."""
    for k in range(5):
        for q in range(-k, k + 1):
            x = (2 * k + 1) * np.sum(unit_matrix(k, q) * a)
            if abs(x) > 1e-12:
                yield k, q, x


def orbital_operator(ion, a):
    """sum over electrons of the one-electron matrix a (orbital only), in the basis of the ion."""
    return sum(x * ion.U(k, q).astype(complex) for k, q, x in coefficients(a))


def spin_orbit_operator(ion, matrices):
    """sum over electrons of s . a, with a = (ax, ay, az) one-electron matrices."""
    ax, ay, az = matrices
    spherical = {1: -(ax + 1j * ay) / sqrt(2), 0: az, -1: (ax - 1j * ay) / sqrt(2)}
    total = 0
    for mu in (-1, 0, 1):                                  # s . a = sum (-1)^mu s_mu a_-mu
        for k, q, x in coefficients(spherical[-mu]):
            for K in range(abs(k - 1), k + 2):
                cg = clebsch_gordan(1, mu, k, q, K, mu + q) if abs(mu + q) <= K else 0.0
                if cg:
                    part = (-1) ** mu * x * cg / sqrt(2 * (2 * k + 1))
                    total = total + part * ion.W(1, k, K, mu + q).astype(complex)
    return total


@lru_cache(maxsize=None)
def model():
    """Ion, Hamiltonian with the t2-e part of spin-orbit coupling as extra parameter, dL, and the
    projector on the orbital states that a threefold turn leaves unchanged (M_L = 0 mod 3)."""
    ion = Ion("Cr3+")
    dl = t2_e_part(one_electron_l())
    h = Hamiltonian(ion, "C3v", extra={"dzeta": spin_orbit_operator(ion, dl)})
    ml, states = np.linalg.eigh(ion.operator("Lz").toarray())
    states = states[:, np.round(ml).astype(int) % 3 == 0]
    return ion, h, [orbital_operator(ion, a) for a in dl], states @ states.conj().T


def parameters(p, zeta_ratio):
    """starkfield parameters from {10Dq, B, C, K, Kp, zeta} and, if given, alpha (cm^-1)."""
    return {**racah_to_slater({"B": p["B"], "C": p["C"]}), "zeta": p["zeta"],
            "alpha": p.get("alpha", 0.0), "dzeta": (zeta_ratio - 1) * p["zeta"],
            **trigonal_field(p["10Dq"], p["K"], p["Kp"])}


def expectation(scheme, i, operator):
    """Mean of the operator over the states of level i."""
    v = scheme.states_of(i)
    return np.trace(v.conj().T @ (operator @ v)).real / v.shape[1]


def analyse(p, zeta_ratio):
    """The scheme, the quartet and doublet level indices, and the 13 positions (cm^-1 above the
    mean of the ground pair, keys as in the data file)."""
    ion, h, _, a_states = model()
    scheme = h.solve(parameters(p, zeta_ratio))
    s2 = sum(ion.operator("S" + x) @ ion.operator("S" + x) for x in "xyz")
    spin = np.array([expectation(scheme, i, s2) for i in range(len(scheme))])
    quartet, doublet = np.flatnonzero(spin > 2), np.flatnonzero(spin < 2)
    energies = scheme.energies - scheme.energies[quartet[:2]].mean()
    out = {"2E": energies[doublet[:2]], "2T1": energies[doublet[2:5]],
           "2T2": energies[doublet[5:8]], "4T1b": [energies[quartet[14:20]].mean()]}
    for name, levels in (("4T2", quartet[2:8]), ("4T1a", quartet[8:14])):
        # weights, so that the positions stay continuous when E and A cross or mix
        w = np.array([expectation(scheme, i, a_states) for i in levels])
        out[name + " sigma"] = [np.average(energies[levels], weights=1 - w)]      # E
        out[name + " pi"] = [np.average(energies[levels], weights=w)]             # A
    order = ["2E", "2T1", "4T2 sigma", "4T2 pi", "2T2", "4T1a sigma", "4T1a pi", "4T1b"]
    return scheme, quartet, doublet, {name: out[name] for name in order}


def vector(positions):
    return np.concatenate([np.asarray(v, float) for v in positions.values()])


def ground_and_g(p, zeta_ratio, k, k_ratio):
    """Ground splitting (GHz, positive when the lower pair is |+-3/2>) and g values."""
    ion, _, dl, _ = model()
    scheme, quartet, doublet, _ = analyse(p, zeta_ratio)
    zeeman = [k * (ion.operator("L" + a) + (k_ratio - 1) * dl[i]) + G_S * ion.operator("S" + a)
              for i, a in enumerate("xyz")]

    def g(i):
        v = scheme.states_of(i)
        t = g_tensor([v.conj().T @ (z @ v) for z in zeeman])
        return t.along([0, 0, 1]), t.along([1, 0, 0])

    low, high = quartet[:2]
    sz = ion.operator("Sz")
    three_halves = expectation(scheme, low, sz @ sz) > 1.25
    split = (scheme.energies[high] - scheme.energies[low]) / GHZ
    par, perp = g(high if three_halves else low)           # |+-1/2>: g_par = g, g_perp = 2 g
    return {"split_GHz": split if three_halves else -split, "g_par": par, "g_perp": perp / 2,
            "R1": g(doublet[0]), "R2": g(doublet[1])}


def fit_data(positions):
    """The 13 numbers that are fitted: the positions, with R2 replaced by R2 - R1."""
    v = vector(positions)
    v[1] -= v[0]
    return v


SIGMA = np.r_[40.0, 1.0, np.full(11, 40.0)]


def best_fit(observed, zeta_ratio, start, names):
    def residual(p):
        return (fit_data(analyse(p, zeta_ratio)[3]) - fit_data(observed)) / SIGMA

    return fit(residual, names, {n: start[n] for n in names}, method="multistart",
               n_starts=30, seed=0, bounds={n: BOX[n] for n in names})


def split(p, zeta_ratio):
    return ground_and_g(p, zeta_ratio, 1.0, 1.0)["split_GHz"]


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    published = {n: EV * v for n, v in data["parameters"]["values"].items()}
    ratio, k, k_ratio = (data["parameters"][key] for key in ("zeta_ratio", "k", "k_ratio"))
    observed = {name: np.array([row[0] for row in rows], float)
                for name, rows in data["levels"].items()}
    start = {**published, "alpha": 50.0}

    # column name -> parameters, zeta'/zeta, k, k'/k
    sets = {"published": (published, ratio, k, k_ratio)}
    fits = {}
    for name, names, r in (("no alpha", NAMES, ratio), ("alpha", NAMES + ["alpha"], ratio),
                           ("alpha, iso", NAMES + ["alpha"], 1.0)):
        result = fits[name] = best_fit(observed, r, start, names)
        sets[name] = (result.values, r, k if r != 1 else 1.0, k_ratio if r != 1 else 1.0)
    out = {"parameters": {name: s[0] for name, s in sets.items()}}
    out["fits"] = {name: {"chi2": f.chi2, "n": f.n_data, "dof": f.dof, "errors": f.scaled_errors}
                   for name, f in fits.items()}

    columns = ["10Dq", "B", "C", "K", "Kp", "zeta", "alpha"]
    print("Parameters (cm^-1); errors are scaled by sqrt(chi2/dof)")
    print(f"{'':14}" + "".join(f"{n:>8}" for n in columns))
    for name, (p, *_) in sets.items():
        print(f"{name:14}" + "".join(f"{p.get(n, 0.0):8.0f}" for n in columns))
        if name in fits:
            print(f"{'  errors':14}"
                  + "".join(f"{fits[name].scaled_errors.get(n, 0.0):8.0f}" for n in columns))
    print("\nIn starkfield's parameters:")
    for name, (p, r, *_) in sets.items():
        full = parameters(p, r)
        print(f"{name:14}" + "  ".join(f"{n} {full[n]:.0f}" for n in
                                      ("F2", "F4", "alpha", "zeta", "B20", "B40", "B43")))

    calc = {name: analyse(p, r)[3] for name, (p, r, *_) in sets.items()}
    print(f"\n{'line or band':12}{'observed':>10}" + "".join(f"{n:>12}" for n in sets))
    for key in observed:
        for i, value in enumerate(observed[key]):
            print(f"{key:12}{value:10.0f}" + "".join(f"{calc[n][key][i]:12.0f}" for n in sets))
    out["rms"] = {n: sqrt(np.mean((vector(calc[n]) - vector(observed)) ** 2)) for n in sets}
    print(f"{'rms':22}" + "".join(f"{out['rms'][n]:12.0f}" for n in sets))
    for name, f in fits.items():
        print(f"Fit '{name}': chi2 {f.chi2:.1f}, {f.n_data} data, {len(f.values)} parameters, "
              f"{f.dof} degrees of freedom")

    ground, seen = data["ground_state"], data["excited_g_magnitudes"]
    out["ground"] = {name: ground_and_g(*s) for name, s in sets.items()}
    table = {name: [g["split_GHz"], g["g_par"], g["g_perp"], *g["R1"], *g["R2"]]
             for name, g in out["ground"].items()}
    table = {"observed": [ground["splitting_GHz"], ground["g_par"], ground["g_perp"],
                          *(v for level in ("R1 (E bar)", "R2 (2A bar)")
                            for v in seen[level].values())], **table}
    labels = ["splitting, GHz", "g_par ground", "g_perp ground", "|g_par| R1", "|g_perp| R1",
              "|g_par| R2", "|g_perp| R2"]
    print(f"\n{'Not fitted':14}" + "".join(f"{n:>12}" for n in table))
    for i, label in enumerate(labels):
        print(f"{label:14}" + "".join(f"{table[n][i]:12.4f}" for n in table))

    best = fits["alpha"]
    gradient = []
    for n, value in best.values.items():
        step = 1e-3 * max(abs(value), 100.0)
        low, high = (ground_and_g({**best.values, n: value + d}, ratio, k, k_ratio)["split_GHz"]
                     for d in (-step, step))
        gradient.append((high - low) / (2 * step))
    gradient = np.array(gradient)
    out["split_error"] = error = sqrt(gradient @ best.covariance @ gradient
                                      * best.chi2 / best.dof)
    print(f"\nFit 'alpha' predicts a ground splitting of "
          f"{out['ground']['alpha']['split_GHz']:.1f} +- {error:.1f} GHz (linear, from the "
          f"covariance);\nmeasured: {ground['splitting_GHz']} GHz. GHz per +1 % (alpha: per "
          "cm^-1):")
    print("  " + "  ".join(f"{n} {s * (1.0 if n == 'alpha' else 0.01 * best.values[n]):+.3f}"
                           for n, s in zip(best.free, gradient)))
    out["other_minima"] = []
    for minimum in best.minima[1:4]:
        value = ground_and_g(minimum.params, ratio, k, k_ratio)["split_GHz"]
        out["other_minima"].append((minimum.chi2, value))
        print(f"other minimum, chi2 {minimum.chi2:6.1f}: {value:6.1f} GHz")
    return out


if __name__ == "__main__":
    main()
