"""Nd3+ in NdGaO3: does a published crystal field give the optical lines in a field?

Data: Hiraishi et al., Phys. Rev. B 113, 094450 (2026), 10.1103/v44b-jszm, open data
10.5281/zenodo.17584847 (CC-BY 4.0): transmission of Z1 (4I9/2) -> R1 (4F3/2) below 40 mK, narrow
lines 250 GHz above the main ones (ions next to defects, after the paper; the main lines are
saturated). Crystal field: Novak et al. (2013), from first principles, not fitted to optical data.

* Selection rules. The Nd site has one mirror, normal to c (Cs). Light polarised along b (sigma)
  lies in the mirror and along c (pi) across it: Transition(rule="electric", polarization=...).
* NdGaO3 is an antiferromagnet below 0.97 K. For B || c below 0.85 T: two sublattices, constant
  exchange fields +-b along c, thermal populations. For B || b above 2 T the sublattices are
  equivalent, and a field along b is part of the line position.
* One map: its own line position nu0 and a "scale", a factor on the field, i.e. the slope over the
  calculated one.
* Sigma and pi along c together: one nu0, which assumes that they have one position without
  exchange. Their offset at B = 0 is then the splitting of R1. Half the splitting of Z1 is part of
  nu0, so the maps do not measure the exchange field on Z1; they only require that the two Zeeman
  states of one sublattice do not cross.

    python examples/12_nd_ndgao3_fieldmap.py          (--full: every field and spectral window)
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion
from starkfield.constants import G_S, K_B, MU_B
from starkfield.fit.infield import FieldMap, InFieldFit, Transition
from starkfield.freeion import free_ion

FOLDER = Path(__file__).parent / "literature"
META = json.loads((FOLDER / "nd_ndgao3_hiraishi2026.json").read_text(encoding="utf-8"))
MEV, GHZ_PER_CM = 8.065543937, 29.9792458
SLOPE = MU_B * GHZ_PER_CM                               # GHz/T: slope = SLOPE (g_low +- g_up) / 2
LIGHT = {"sigma": (0, 1, 0), "pi": (0, 0, 1)}           # electric field of the light
JOINT = ("sigma_c", "pi_c")
# name: field ranges (T) and frequency windows (GHz); the first of each is the one used
C_FIELDS = [(0, 0.5), (0, 0.3), (0.2, 0.6), (0.3, 0.85), (0.4, 0.85)]
MAPS = {
    "sigma_c": (C_FIELDS, [(232, 286), (228, 290), (240, 284)]),
    "pi_c": (C_FIELDS, [(228, 280), (224, 286), (232, 276)]),
    "pi_b": ([(2.0, 3.0), (1.8, 3.0), (2.4, 3.0), (2.0, 2.6)], [(240, 290), (232, 296), (245, 285)]),
}
# a position read off each map: (field in T, frequency in GHz)
READ = {"sigma_c": (0.0, 265.0), "pi_c": (0.0, 253.0), "pi_b": (2.4, 263.0)}
# exchange constants J/k_B (K) of Hiraishi et al., arXiv:2511.07747, Fig. 4 (after Luis et al. 1998)
J_IN_PLANE, J_OUT_OF_PLANE = -0.65, 0.07


def parameters() -> dict:
    cf = {name: value * MEV for name, value in META["parameters"]["values_meV"].items()}
    return {**free_ion("Nd3+", "LaF3"), **cf}


def site() -> Hamiltonian:
    return Hamiltonian(Ion("Nd3+"), "Cs")


def prediction(scheme) -> dict:
    """g of Z1 and R1 along a, b, c, and the calculated slope (GHz/T) of each map."""
    levels = [int(scheme.multiplet(m).indices[0]) for m in ("4I9/2", "4F3/2")]
    g = {name: [scheme.g_tensor(i).along(d) for d in np.eye(3)]
         for name, i in zip(("Z1", "R1"), levels)}
    ground = scheme.multiplet("4I9/2").energies
    (low_b, low_c), (up_b, up_c) = g["Z1"][1:], g["R1"][1:]
    return {"g": g, "g45": scheme.g_tensor(levels[0]).along([1, 1, 0]),
            "energies_meV": (ground - ground[0]) / MEV,
            # B || b breaks the mirror; the line between the two lower Zeeman states is the strong one
            "slopes": {"sigma_c": SLOPE * (low_c + up_c) / 2, "pi_c": SLOPE * (low_c - up_c) / 2,
                       "pi_b": SLOPE * (low_b - up_b) / 2}}


def splitting_g(scheme, exchange: str) -> dict:
    """g of the splitting g mu_B b of Z1 and R1 by an exchange field b along c that acts on the
    moment L + g_s S, or (``exchange="spin"``) on g_s S alone."""
    ion, out = Ion("Nd3+"), {}
    X = G_S * ion.operator("Sz") + (ion.operator("Lz") if exchange == "moment" else 0)
    for name, multiplet in (("Z1", "4I9/2"), ("R1", "4F3/2")):
        start = int(scheme.degeneracy[:scheme.multiplet(multiplet).indices[0]].sum())
        pair = scheme.vectors[:, start:start + 2]
        out[name] = float(np.ptp(np.linalg.eigvalsh(pair.conj().T @ (X @ pair))))
    return out


def literature_exchange(scheme) -> dict:
    """What the printed exchange constants give: the splitting of Z1 (GHz) by four antiparallel
    neighbours in the ab plane and two parallel ones along c (eq. 7 of Hiraishi et al.), the field
    b (T) that does this, and the splitting of R1 (GHz) by the same field."""
    ground = (2 * J_OUT_OF_PLANE - 4 * J_IN_PLANE) * K_B * GHZ_PER_CM
    out = {}
    for form in ("moment", "spin"):
        g = splitting_g(scheme, form)
        out[form] = {"Z1": ground, "R1": ground * g["R1"] / g["Z1"], "b": ground / (g["Z1"] * SLOPE)}
    return out


def nonlinear(hamiltonian, slope: float, B: float) -> float:
    """Shift (GHz) of the upper sigma line at B (T, along c) from its straight line: the Zeeman term
    in the whole 4f3 basis (364 states), so with all mixing of levels and multiplets."""
    zero, field = (hamiltonian.solve(parameters(), B=(0, 0, b)) for b in (0, B))
    low, up = (int(zero.degeneracy[:zero.multiplet(m).indices[0]].sum()) for m in ("4I9/2", "4F3/2"))
    change = field.states - zero.states
    return float(change[up + 1] - change[low]) * GHZ_PER_CM - slope * B


def noise(f: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Noise of each frequency row. It rises with frequency in the maps along c, so: fifth
    differences along the spectra (variance 252 sigma^2 for white noise; blind to lines of many
    pixels) in six blocks of rows, and a straight line in f through the six values."""
    blocks = np.array_split(np.arange(len(f)), 6)
    level = [1.4826 * np.median(np.abs(np.diff(T[b], 5, axis=0))) / np.sqrt(252) for b in blocks]
    return np.polyval(np.polyfit([f[b].mean() for b in blocks], level, 1), f)


def field_map(name: str, fields: tuple, window=None, light=None) -> FieldMap:
    """One map cropped from the data. ``light``: "sigma" or "pi" for the selection rule of another
    polarisation than that of the map, "free" for no rule."""
    pol, axis = name.split("_")
    data = np.load(FOLDER / META["data_file"])
    B, f = data[f"B_{axis}"], data[f"f_{axis}"]
    T = data[f"T_{name}"].astype(float)
    low, high = window or MAPS[name][1][0]
    rows, keep = (f > low) & (f < high), (B > fields[0] - 1e-6) & (B < fields[1] + 1e-6)
    sigma = np.tile(noise(f, T)[rows, None], keep.sum())
    rule = {} if light == "free" else {"rule": "electric", "polarization": [LIGHT[light or pol]]}
    # two sublattices: the same ions with the same transition operator
    sites = {"sites": [np.eye(3)] * 2, "shared_operator": True} if axis == "c" else {}
    return FieldMap(f[rows], B[keep], T[np.ix_(rows, keep)],
                    Transition(("4I9/2", 0), ("4F3/2", 0), **rule), name=name, unit="GHz",
                    direction=(0, 0, 1) if axis == "c" else (0, 1, 0), response="transmission",
                    background=2, sigma=sigma, **sites)


def fit_maps(maps: list, b: float, exchange="moment", free_b=False, free_scale=True,
             start_scale=1.0, pumping=0.0, free_pumping=False, any_field=False):
    """Fit maps with one position nu0 and, for those along c, one exchange field b (T), +b on one
    sublattice and -b on the other. ``any_field``: every component of the field of each sublattice
    is free instead. Returns the FitResult and the InFieldFit."""
    scheme = site().solve(parameters())
    g, slopes = splitting_g(scheme, exchange), prediction(scheme)["slopes"]
    first = maps[0].name
    values, free, ties = {}, [f"{first}.nu0"] + [f"{first}.pumping"] * free_pumping, {}
    for data in maps:
        name = data.name
        field, position = READ[name]
        # zero field: sigma at nu0 + (Z1 + R1 splitting) / 2, pi at nu0 + (Z1 - R1) / 2
        at = {"sigma_c": g["Z1"] + g["R1"], "pi_c": g["Z1"] - g["R1"], "pi_b": 0.0}[name]
        values |= {f"{name}.nu0": (position - slopes[name] * field - SLOPE * at / 2 * b) / GHZ_PER_CM,
                   f"{name}.gauss": 5 / GHZ_PER_CM, f"{name}.scale": start_scale, f"{name}.T": 0.04,
                   f"{name}.pumping": pumping}
        free += [f"{name}.gauss"] + [f"{name}.scale"] * free_scale
        if name != first:
            ties |= {f"{name}.{p}": {f"{first}.{p}": 1} for p in ("nu0", "pumping")}
    for data in maps:
        if len(data.sites) < 2:
            continue
        # off 0, where chi2 is stationary in the components across the field
        start = {"x0": 0.3, "y0": 0.3, "z0": b, "x1": -0.3, "y1": -0.3, "z1": -b}
        for part in start if any_field else ["z0", "z1"]:
            key, source = f"{data.name}.exchange_{part}", f"{first}.exchange_{part}"
            if data.name != first:
                ties[key] = {source: 1}
            elif part == "z1" and not any_field:
                ties[key] = {f"{first}.exchange_z0": -1}
            else:
                values[key] = start[part]
                free += [key] * (free_b or any_field)
    fit = InFieldFit(site(), maps, parameters() | values, free=free, ties=ties, exchange=exchange,
                     bounds={n: (1 / GHZ_PER_CM, 20 / GHZ_PER_CM) for n in free if "gauss" in n})
    return fit.fit(method="lm"), fit


def fit_map(name: str, fields=None, window=None, light=None, b=1.0, **options):
    """One map with its own position. b then only shifts that position (up to a second-order effect
    of 0.01 GHz), so it is held at any value above the largest applied field. Returns FitResult."""
    data = field_map(name, fields or MAPS[name][0][0], window, light)
    return fit_maps([data], b if name.endswith("_c") else 0.0, **options)[0]


def fit_exchange(fields=(0, 0.5), windows=(None, None), exchange="moment", **options):
    """Sigma and pi along c with one position and one exchange field. Returns FitResult, fit."""
    maps = [field_map(name, fields, window) for name, window in zip(JOINT, windows)]
    # start from the offset of about 12 GHz between the two maps at B = 0
    offset = READ["sigma_c"][1] - READ["pi_c"][1]
    b = offset / (splitting_g(site().solve(parameters()), exchange)["R1"] * SLOPE)
    return fit_maps(maps, b, exchange, free_b=True, **options)


def calibrate(n: int, seed: int = 0, any_field: bool = False) -> tuple[float, np.ndarray]:
    """How far chi2 falls with a freer exchange field: on the data, and on ``n`` maps simulated
    without what is being tested (the advice of starkfield.fit.infield for small exchange fields).
    About 20 minutes for 100 maps of either kind; main() does not call it.

    Without ``any_field``: are sigma and pi offset at B = 0? The freer model has the exchange field,
    the other one position and none, with both ground states filled (pumping) so that both branches
    remain. The fall shows an offset, not its cause: two free positions fit as well as the field.
    With it: is there more than +-b along c? The simulated maps have +-b only.
    """
    pairs = [field_map(name, (0, 0.5)) for name in JOINT]

    def restricted(maps):
        if any_field:
            return fit_maps(maps, 1.15, free_b=True)
        return fit_maps(maps, 0.0, pumping=1.0)

    def freer(maps):
        if any_field:
            return fit_maps(maps, 1.15, any_field=True)[0].chi2
        return min(fit_maps(maps, b, free_b=True, pumping=p, free_pumping=True)[0].chi2
                   for b, p in ((0.0, 1.0), (1.15, 0.0)))

    result, fit = restricted(pairs)
    models = [report.model for report in fit.report(result)]
    on_data, rng, falls = result.chi2 - freer(pairs), np.random.default_rng(seed), []
    for _ in range(n):
        maps = [replace(m, intensity=model + m.sigma * rng.standard_normal(model.shape))
                for m, model in zip(pairs, models)]
        falls.append(restricted(maps)[0].chi2 - freer(maps))
    return on_data, np.array(falls)


def map_fits(name: str, full: bool) -> dict:
    """(window, field range) -> (slope over calculated, its statistical error, rms residual over
    noise)."""
    fields, windows = MAPS[name]
    out = {}
    for window in windows if full else windows[:1]:
        for part in fields:
            r = fit_map(name, part, window)
            scale = f"{name}.scale"
            out[window, part] = (abs(r.values[scale]), r.errors[scale], np.sqrt(r.chi2 / r.n_data))
    return out


def exchange_fits(exchange: str, fields: list, full: bool) -> dict:
    """(window index, field range) -> numbers of the joint fit."""
    out = {}
    for i in range(3 if full else 1):
        for part in fields:
            r = fit_exchange(part, [MAPS[name][1][i] for name in JOINT], exchange)[0]
            out[i, part] = {"b": abs(r.values["sigma_c.exchange_z0"]), "chi2": r.chi2, "dof": r.dof,
                            "sigma_c": r.values["sigma_c.scale"], "pi_c": r.values["pi_c.scale"]}
    return out


def data_g(ratios: dict, slopes: dict) -> dict:
    """g along c of Z1 and R1 from the two measured slopes along c, window by window."""
    s, p = (np.array(ratios[name]) * slopes[name] / SLOPE for name in JOINT)
    return {"Z1": s + p, "R1": s - p}


def main(full: bool = False):
    hamiltonian = site()
    scheme = hamiltonian.solve(parameters())
    predicted = prediction(scheme)
    z1, printed = predicted["g"]["Z1"], META["g_values"]
    print(f"g of Z1 along a, b, c, 45 deg: {np.round(z1, 3)} {predicted['g45']:.3f}; printed: "
          f"{printed['Z1_calculated_a_b_c']} {printed['Z1_calculated_45deg_in_ab']}")

    over = "field ranges and windows" if full else "field ranges"
    print(f"one map, its own position: measured / calculated slope, over {over}\n"
          "map      calculated (GHz/T)  first range  lowest - highest  largest error  rms/noise")
    ratios, rms = {}, {}
    for name in MAPS:
        fits = map_fits(name, full).values()
        ratios[name], errors, rms[name] = (list(column) for column in zip(*fits))
        print(f"{name:8} {predicted['slopes'][name]:18.2f} {ratios[name][0]:12.2f} "
              f"{min(ratios[name]):9.2f} - {max(ratios[name]):.2f} {max(errors):14.3f}  "
              f"{min(rms[name]):.1f} - {max(rms[name]):.1f}")
    g_data = data_g(ratios, predicted["slopes"])
    print("g along c from the data (branches meet at B = 0): " + ", ".join(
        f"{n} {v[0]:.2f} ({v.min():.2f} - {v.max():.2f}), calculated {predicted['g'][n][2]:.2f}"
        for n, v in g_data.items()))

    print("selection rules, at the calculated slope: chi2 with the rule of the other polarisation")
    rules = {}
    for name in MAPS:
        right, wrong = (fit_map(name, free_scale=False, light=light).chi2
                        for light in (None, "pi" if name.startswith("sigma") else "sigma"))
        rules[name] = wrong / right
        print(f"  {name}: {rules[name]:.2f} times chi2 with its own rule")

    ranges = [(0, 0.5), (0, 0.85)]
    moment = exchange_fits("moment", C_FIELDS + [(0, 0.85)] if full else ranges, full)
    spin = exchange_fits("spin", [(0, 0.3)] * full + ranges, full)
    g = {form: splitting_g(scheme, form) for form in ("moment", "spin")}
    split = g["moment"]["R1"] * SLOPE * moment[0, (0, 0.5)]["b"]
    print("sigma and pi along c with one position, which assumes that they have one without "
          "exchange:")
    for (window, fields), v in moment.items():
        print(f"  window {window}, {fields[0]}-{fields[1]} T: R1 split by "
              f"{g['moment']['R1'] * SLOPE * v['b']:.1f} GHz at B = 0 ({v['b']:.2f} T on the "
              f"moment), slopes {v['sigma_c']:.2f} (sigma) {v['pi_c']:.2f} (pi), reduced chi2 "
              f"{v['chi2'] / v['dof']:.1f}")
    apart = {part: sum(fit_map(name, part, b=0.0, pumping=1.0).chi2 for name in JOINT)
             for part in ranges}
    for part, chi2 in apart.items():
        print(f"  0-{part[1]} T: two positions and no exchange, chi2 {chi2:.0f}; one position and "
              f"the field, {moment[0, part]['chi2']:.0f}")
    print("one field for both multiplets, on the moment or on the spin:")
    for (window, fields), v in spin.items():
        if (window, fields) in moment:
            m = moment[window, fields]
            print(f"  window {window}, {fields[0]}-{fields[1]} T: chi2 (spin) - chi2 (moment) "
                  f"{round(v['chi2'] - m['chi2'])}; Z1 split by "
                  f"{g['moment']['Z1'] * SLOPE * m['b']:.0f} (moment), "
                  f"{g['spin']['Z1'] * SLOPE * v['b']:.0f} GHz (spin)")
    literature = literature_exchange(scheme)
    b_R1 = {form: split / (g[form]["R1"] * SLOPE) for form in g}
    print(f"printed exchange constants: Z1 split by {literature['moment']['Z1']:.1f} GHz")
    for form, v in literature.items():
        print(f"  on the {form}: g = {g[form]['Z1']:.2f} (Z1), {g[form]['R1']:.2f} (R1); field "
              f"{v['b']:.2f} T, R1 split by {v['R1']:.1f} GHz. The measured {split:.1f} GHz is a "
              f"field of {b_R1[form]:.2f} T on R1")
    curved = {B: nonlinear(hamiltonian, predicted["slopes"]["sigma_c"], B) for B in (0.8, 2.4)}
    gaps = [np.subtract(*scheme.multiplet(m).energies[[1, 0]]) for m in ("4I9/2", "4F3/2")]
    print(f"next level above Z1 {gaps[0]:.0f} cm^-1, above R1 {gaps[1]:.0f} cm^-1; nonlinear Zeeman "
          f"shift of the upper sigma line {curved[0.8]:+.2f} GHz at 0.8 T, {curved[2.4]:+.2f} at "
          "2.4 T")
    out = {"nonlinear": curved, "prediction": predicted, "ratios": ratios, "rms": rms,
           "g": g_data, "rules": rules, "moment": moment, "spin": spin, "apart": apart,
           "literature": literature, "g_splitting": g["moment"], "b_R1": b_R1}

    if full:
        out["any_field"] = {}
        for part in ranges:
            anything = fit_maps([field_map(name, part) for name in JOINT], 1.15, any_field=True)[0]
            numbers = {"drop": moment[0, part]["chi2"] - anything.chi2,
                       "reduced": anything.chi2 / anything.dof,
                       "pi_c": abs(anything.values["pi_c.scale"])}
            out["any_field"][part] = numbers
            print(f"any constant field on each sublattice, 0-{part[1]} T: chi2 {numbers['drop']:.0f}"
                  f" lower, reduced chi2 {numbers['reduced']:.1f}, pi slope {numbers['pi_c']:.1f}")
    print("Verdict: the rules of the mirror site fit. Sigma and pi along c are offset at B = 0; if "
          "they have one\nposition without exchange, R1 is split by "
          f"{split:.0f} GHz ({b_R1['moment']:.2f} T on the moment, {b_R1['spin']:.2f} T on the "
          "spin). Two free\npositions fit as well, so the maps alone do not show an exchange field. "
          "Nor do they tell moment from\nspin: they need a ground doublet that does not cross below "
          "0.85 T (split above about 33 GHz, see\ntests/test_examples.py), which one field for both "
          "multiplets does not give on the spin.\nSlopes: pi with B || b agrees "
          f"({min(ratios['pi_b']):.2f}-{max(ratios['pi_b']):.2f}), pi with B || c does not "
          f"({min(ratios['pi_c']):.2f}-{max(ratios['pi_c']):.2f}).\n"
          "The upper sigma branch along c bends down: not the nonlinear Zeeman effect and not a "
          "constant\nexchange field, which can only bend it up. Not explained.")
    return out


if __name__ == "__main__":
    main("--full" in sys.argv[1:])
