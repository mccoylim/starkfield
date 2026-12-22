"""Time and peak memory of starkfield, dieke and PyCrystalField on the same tasks.

    python benchmarks/run.py                               # starkfield and, if installed, dieke
    python benchmarks/run.py --pcf-python OTHER/python     # PyCrystalField lives elsewhere
    python benchmarks/run.py --update                      # rewrite the tables in README.md

Every program runs in processes of its own, on one thread. Levels and their derivatives are compared
first: a case in which they do not agree is not timed. All programs fit the same data (levels made
by starkfield) from the same point, 2 % off the parameters that made them, and a fit that does not
return to them is marked. Times are medians; see ``benchmarks/README.md``.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))        # time the checkout, not an installed copy

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
BUILD_REPEATS, REPEATS, FIT_REPEATS = 3, 7, 3
START_OFF = 0.02                  # relative distance of the start of a fit from the answer
FIT_TOLERANCE = 0.1               # cm^-1: a fit this close to the answer has found it
F_FIELD = ("B20", "B40", "B44", "B60", "B64")       # D2d, f electrons
D_FIELD = ("B20", "B40", "B44")
# (basis, ion, programs, parameters fitted, levels used as data: None = all)
CASES = [
    ("full", "Yb3+", ("starkfield", "starkfield-C1", "dieke"), F_FIELD, None),
    ("full", "Nd3+", ("starkfield", "starkfield-C1", "dieke"), F_FIELD, 30),
    ("full", "Er3+", ("starkfield", "starkfield-C1", "dieke"), F_FIELD, 30),
    ("full", "Cr3+", ("starkfield", "starkfield-C1"), D_FIELD, 30),
    ("multiplet", "Yb3+", ("starkfield", "pcf"), ("B20", "B40"), None),
    ("multiplet", "Nd3+", ("starkfield", "pcf"), ("B20", "B40", "B60"), None),
    ("multiplet", "Er3+", ("starkfield", "pcf"), F_FIELD, None),
    ("term", "Cr3+", ("starkfield", "pcf"), D_FIELD, None),
]
# Cr3+: illustrative values, not those of a particular crystal
D_PARAMS = {"F2": 55300.0, "F4": 37800.0, "zeta": 240.0}
D_CRYSTAL = {"B20": 1500.0, "B40": 34000.0, "B44": 20000.0}
# The free-ion matrices that dieke's constructor makes for f^3 and f^11, by starkfield's names
# (M and P are the Crosswhite tables); for f^13 it makes zeta only. starkfield builds the same ones.
DIEKE_MATRICES = ("F2", "F4", "F6", "zeta", "alpha", "beta", "gamma", "T2", "T3", "T4", "T6", "T7",
                  "T8", "M0_cw", "M2_cw", "M4_cw", "P2_cw", "P4_cw", "P6_cw")
# allowed difference of a level derivative; dieke's tables hold only a few digits
SLOPE_ALLOWED = {"dieke": 1e-3, "starkfield-C1": 1e-6, "pcf": 1e-6}


# ------------------------------------------------------------------------------ measuring

def peak_mb() -> float:
    """Peak resident memory of this process in MB (peak working set on Windows)."""
    if os.name != "nt":
        import resource
        scale = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 2**20
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "now", "q1", "q2", "q3", "q4", "pagefile", "peak_pagefile")]

    counters = Counters(cb=ctypes.sizeof(Counters))
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return counters.peak / 2**20


def once(function):
    """(result, wall s, CPU s) of one call."""
    wall, cpu = time.perf_counter(), time.process_time()
    out = function()
    return out, time.perf_counter() - wall, time.process_time() - cpu


def timed(function, repeats=REPEATS, at_least=0.25) -> dict:
    """Seconds per call: median, extremes and CPU median of ``repeats`` batches.

    A batch is long enough (``at_least`` s) for the CPU clock, which ticks in 16 ms on Windows.
    """
    _, first, _ = once(function)
    calls = max(1, math.ceil(at_least / max(first, 1e-7)))

    def batch():
        for _ in range(calls):
            function()                  # results are dropped, or they would fill the memory

    wall, cpu = [], []
    for _ in range(repeats):
        _, w, c = once(batch)
        wall.append(w / calls)
        cpu.append(c / calls)
    return {"wall": float(np.median(wall)), "min": min(wall), "max": max(wall),
            "cpu": float(np.median(cpu))}


# ------------------------------------------------------------------------------ the programs

class Starkfield:
    def __init__(self, spec, group="D2d"):
        import scipy.linalg  # noqa: F401  (load the libraries before anything is timed)
        import scipy.optimize  # noqa: F401

        from starkfield import Hamiltonian, Ion, LevelFit
        self.classes = Hamiltonian, Ion, LevelFit
        self.basis, self.ion_name, self.group = spec["basis"], spec["ion"], group
        self.names, self.free, crystal = spec["names"], spec["free"], spec["crystal"]
        self.matrices = spec["matrices"]                # further ones, to build what dieke builds
        self.fixed = self.free | {n: v for n, v in crystal.items() if n not in self.names}
        self.truth = np.array([crystal[n] for n in self.names])

    def params(self, x):
        return self.fixed | dict(zip(self.names, x))

    def construct(self):
        self.ion = self.classes[1](self.ion_name, basis=self.basis)

    def build(self):
        """The operator matrices: free ion, every C^k_q, L and S."""
        ion = self.ion
        for name in dict.fromkeys([*self.free, *self.matrices]):
            ion.operator(name)
        for k in range(2, 2 * ion.l + 1, 2):
            for q in range(-k, k + 1):
                ion.C(k, q)
        for name in ("Lx", "Ly", "Lz", "Sx", "Sy", "Sz"):
            ion.operator(name)

    def prepare(self):
        self.h = self.classes[0](self.ion, self.group)

    def solve(self, x):
        return self.h.solve(self.params(x))

    def states(self, x):
        return self.h.solve(self.params(x), vectors=False).states

    def jacobian(self, x):
        return self.h.jacobian(self.params(x), self.names)

    def per_state(self, x, jacobian):
        return np.repeat(jacobian, self.h.solve(self.params(x), vectors=False).degeneracy, axis=0)

    def own_fit(self, data, x0):
        fit = self.classes[2](self.ion, list(data), self.group, free=list(self.names),
                              fixed=self.fixed, offset="ground")
        result = fit.fit(method="lm", start=dict(zip(self.names, x0)))
        return np.array([result.values[n] for n in self.names])


class Differences:
    """A program without derivatives: central differences, two diagonalisations per parameter."""

    def jacobian(self, x, step=1e-2):
        columns = [(self.states(x + d) - self.states(x - d)) / (2 * step)
                   for d in step * np.eye(len(x))]
        return np.array(columns).T

    def per_state(self, x, jacobian):
        return jacobian

    def build(self):
        pass                                        # the constructor has made all of them

    def prepare(self):
        pass


class Dieke(Differences):
    own_fit = None

    def __init__(self, spec):
        import dieke
        import scipy.linalg  # noqa: F401
        import scipy.optimize  # noqa: F401
        np.seterr(all="warn", under="ignore")       # importing dieke turns warnings into errors
        self.dieke, self.names, self.crystal = dieke, spec["names"], spec["crystal"]
        self.n = {"Nd3+": 3, "Er3+": 11, "Yb3+": 13}[spec["ion"]]
        self.free = spec["free"]
        self.truth = np.array([self.crystal[n] for n in self.names])

    def construct(self):
        self.ion = self.dieke.RareEarthIon(self.n)          # computes all its matrices

    def dense(self):
        """The matrices used, as dense arrays, real where they are, so that sums cost little."""
        ion = self.ion

        def dense(matrix):
            m = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
            return m.real if np.iscomplexobj(m) and not m.imag.any() else m

        def tensor(name):
            k, q = int(name[1]), int(name[2])
            matrix = ion.Cmatrix(k, q)
            return dense(matrix + (-1) ** q * ion.Cmatrix(k, -q) if q else matrix)

        self.constant = sum(v * dense(ion.FreeIonMatrix[n.removesuffix("_cw").upper()])
                            for n, v in self.free.items())
        self.constant = self.constant + sum(v * tensor(n) for n, v in self.crystal.items()
                                            if n not in self.names)
        self.operators = np.array([tensor(n) for n in self.names])

    def matrix(self, x):
        return self.constant + np.tensordot(x, self.operators, 1)

    def solve(self, x):
        return np.linalg.eigh(self.matrix(x))

    def states(self, x):
        return np.linalg.eigvalsh(self.matrix(x))


class PyCrystalFieldModel(Differences):
    """CFLevels (one multiplet) or LS_CFLevels (one term, spin-orbit lambda L.S)."""

    def __init__(self, spec):
        import PyCrystalField.PyCrystalField as cef
        import scipy.linalg  # noqa: F401
        import scipy.optimize  # noqa: F401
        self.cef, self.basis, self.ion = cef, spec["basis"], spec["ion"]
        names, crystal, factor = spec["names"], spec["crystal"], spec["factors"]
        self.names, self.zeta = names, spec["free"].get("zeta", 0.0)
        ranks = (2, 4) if self.ion == "Cr3+" else (2, 4, 6)
        self.labels = [f"B{k}{q}" for k in ranks for q in range(-k, k + 1)]
        self.fixed = np.zeros(len(self.labels))
        for n, v in crystal.items():
            if n not in names:
                self.fixed[self.labels.index(n)] = factor[n] * v
        self.place = [self.labels.index(n) for n in names]
        self.factor = np.array([factor[n] for n in names])
        self.truth = np.array([crystal[n] for n in names])

    def term_object(self, labels):
        """One d^3 term 4F with spin-orbit lambda = zeta / 2S."""
        return self.cef.LS_CFLevels.Bdict(dict.fromkeys(labels, 0.0), L=3, S=1.5,
                                          SpinOrbitCoupling=self.zeta / 3)

    def construct(self):
        self.model = (self.term_object(self.labels) if self.basis == "term" else
                      self.cef.CFLevels.Bdict(self.ion, dict.fromkeys(self.labels, 0.0)))

    def coefficients(self, x):
        out = self.fixed.copy()
        out[self.place] = self.factor * x
        return out

    def solve(self, x):
        self.model.newCoeff(self.coefficients(x))
        return self.model.eigenvaluesNoNorm

    states = solve

    def own_fit(self, data, x0):
        """Its own fitdata (Powell). It is given starkfield's B^k_q, which are evenly scaled.

        ``LS_CFLevels.fitdata`` wants one coefficient per operator of the object, so the term case
        builds an object with the fitted operators only (the others are zero there).
        """
        term = self.basis == "term"
        assert not (term and self.fixed.any())
        fitted = self.term_object([self.labels[i] for i in self.place]) if term else self.model

        def chi2(CFLevelsObject, coeff):
            x = np.asarray(coeff)
            CFLevelsObject.newCoeff(self.factor * x if term else self.coefficients(x))
            e = CFLevelsObject.eigenvaluesNoNorm[::2][:len(data)]
            return float(np.sum((e - e[0] - data) ** 2))

        with contextlib.redirect_stdout(io.StringIO()):
            result = fitted.fitdata(chi2, ["coeff"], coeff=list(x0))
        return np.asarray(result["coeff"])


# ------------------------------------------------------------------------------ the problem

def parameters(basis: str, ion: str) -> tuple[dict, dict]:
    """(free-ion, crystal-field) parameters in cm^-1: the sets of starkfield.freeion for 4f."""
    from starkfield.freeion import crystal_field, free_ion
    if ion == "Cr3+":
        free = D_PARAMS if basis == "full" else {"zeta": D_PARAMS["zeta"]}
        return dict(free), dict(D_CRYSTAL)
    # LaF3 free ion: its operators are the Crosswhite tables that dieke has
    free = free_ion(ion, "LaF3") if basis == "full" else {}
    free.pop("T7", None)        # dieke's f^3 and f^11 tables have a wrong entry: left out for all
    return free, crystal_field(ion, "LiYF4")


def stevens_factors(basis, ion, names) -> dict[str, float]:
    """B_n^m (Stevens) = factor x B^k_q (starkfield) in the multiplet, or in the 4F term."""
    from starkfield import Ion
    from starkfield.field import convert
    if basis == "multiplet":
        ref = Ion(ion, basis="multiplet")
        return {n: convert({n: 1.0}, "starkfield", "stevens", ref)[n] for n in names}
    # The q dependence of C^k_q / O_k^q is the same in every J multiplet; the factor of the term
    # follows from the stretched state M_L = L = 3, M_S = 3/2 of 4F9/2.
    term, ref = Ion(ion, basis="term"), Ion("Pr3+", basis="multiplet")
    top = term.states_of("4F9/2")
    out = {}
    for n in names:
        k = int(n[1])
        stretched = term.C(k, 0).toarray()[top, top][-1, -1].real
        o_k0 = {2: 3 * 3**2 - 12, 4: 35 * 81 - (30 * 12 - 25) * 9 - 6 * 12 + 3 * 144}[k]
        theta_term = stretched * {2: 2, 4: 8}[k] / o_k0
        out[n] = (convert({n: 1.0}, "starkfield", "stevens", ref)[n]
                  / ref.stevens_factors()[k] * theta_term)
    return out


def specification(program, case, task, data=None) -> dict:
    """What a worker needs. Made here, so that no other program's process imports starkfield."""
    basis, ion, programs, names, _ = case
    free, crystal = parameters(basis, ion)
    split = "dieke" in programs
    spec = {"program": program, "basis": basis, "ion": ion, "names": list(names),
            "task": task, "data": data, "free": free, "crystal": crystal, "split": split,
            "matrices": list(("zeta",) if ion == "Yb3+" else DIEKE_MATRICES) if split else []}
    if program == "pcf":
        spec["factors"] = stevens_factors(basis, ion, sorted(crystal))
    return spec


# ------------------------------------------------------------------------------ one process

def make(spec):
    program = spec["program"]
    if program == "dieke":
        return Dieke(spec)
    if program == "pcf":
        return PyCrystalFieldModel(spec)
    return Starkfield(spec, None if program.endswith("C1") else "D2d")


def environment(program) -> dict:
    import scipy
    info = {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__}
    try:
        from threadpoolctl import threadpool_info
        info["blas"] = ", ".join(sorted({f"{i['internal_api']} {i['version']}".strip()
                                         for i in threadpool_info() if i["user_api"] == "blas"}))
    except ImportError:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        info["blas"] = f"{blas['name']} {blas['version']}"
    if program == "dieke":
        info["dieke"] = sys.modules["dieke"].__version__
    if program == "pcf":
        from importlib.metadata import version
        info["PyCrystalField"] = version("PyCrystalField")
    return info


def worker(spec) -> dict:
    program, names, task = (spec[k] for k in ("program", "names", "task"))
    model, wall, cpu = once(lambda: make(spec))
    out = {"import": {"wall": wall, "cpu": cpu}, "peak": {"import": peak_mb()}}
    _, wall, cpu = once(model.construct)
    _, more_wall, more_cpu = once(model.build)
    out["build"] = {"wall": wall + more_wall, "cpu": cpu + more_cpu}
    if spec["split"]:                               # a case with dieke: say what takes the time
        out["construct"] = {"wall": wall, "cpu": cpu}
    if hasattr(model, "dense"):
        _, wall, cpu = once(model.dense)
        out["dense"] = {"wall": wall, "cpu": cpu}
    out["peak"]["build"] = peak_mb()
    x = model.truth
    _, wall, cpu = once(lambda: (model.prepare(), model.solve(x)))
    out["first"] = {"wall": wall, "cpu": cpu}
    if task == "build":
        return out
    states = np.asarray(model.states(x))
    if task == "check":
        return {"states": states.tolist(),
                "jacobian": np.asarray(model.per_state(x, model.jacobian(x))).tolist()}
    out["environment"] = environment(program)
    out["diag"] = timed(lambda: model.solve(x))
    out["jac"] = timed(lambda: model.jacobian(x))
    out["peak"]["levels"] = peak_mb()               # before the fits, which not all can do alike

    data = np.array(spec["data"])                   # the same levels for every program
    x0 = x * (1 + START_OFF * np.random.default_rng(0).uniform(-1, 1, len(x)))

    def common_fit():
        """The same scipy least_squares call for every program, differences and all."""
        from scipy.optimize import least_squares

        def residual(y):
            e = model.states(y)[::2][:len(data)]
            return (e - e[0] - data)[1:]

        return least_squares(residual, x0).x

    fits = [("fit", common_fit)]
    if model.own_fit is not None:
        fits.append(("own", lambda: model.own_fit(data, x0)))
    for key, fit in fits:
        found = fit()
        out[key] = timed(fit, FIT_REPEATS)
        # D2d: B44 and B64 may both change sign without changing any level
        flip = np.array([-1.0 if n in ("B44", "B64") else 1.0 for n in names])
        out[key]["error"] = float(min(np.abs(found - x).max(), np.abs(found * flip - x).max()))
    out["peak"]["end"] = peak_mb()
    out["n_data"], out["n_states"] = len(data), len(states)
    return out


# ------------------------------------------------------------------------------ all of it

def machine() -> str:
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return f"{cpu}, {os.cpu_count()} logical processors, {platform.system()} {platform.release()}"


def run(python, program, case, task, data=None) -> dict:
    """One process. task: "build" times the construction only, "check" returns levels and
    derivatives, "all" times everything, fitting ``data``."""
    basis, ion = case[:2]
    spec = json.dumps(specification(program, case, task, data))
    env = os.environ | dict.fromkeys(THREADS, "1") | {"PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([python, "-s", str(Path(__file__).resolve()), "--worker", spec],
                          capture_output=True, text=True, env=env)
    if done.returncode:
        raise RuntimeError(f"{program} {basis} {ion}:\n{done.stderr[-3000:]}")
    return json.loads(done.stdout.rsplit("RESULT ", 1)[1])


def measure(python, program, case, data) -> dict:
    """Build in BUILD_REPEATS fresh processes; the last one also does the other tasks."""
    runs = [run(python, program, case, "build") for _ in range(BUILD_REPEATS - 1)]
    runs.append(run(python, program, case, "all", data))
    out = runs[-1]
    for key in [k for k in ("import", "construct", "build", "dense", "first") if k in out]:
        wall = [r[key]["wall"] for r in runs]
        out[key] = {"wall": float(np.median(wall)), "min": min(wall), "max": max(wall),
                    "cpu": float(np.median([r[key]["cpu"] for r in runs]))}
    return out


def agreement(program, ours, theirs) -> tuple[float, float, float]:
    """(largest level difference, allowed difference, largest derivative difference)."""
    a, b = np.array(ours["states"]), np.array(theirs["states"])
    level = float(np.abs((a - a.mean()) - (b - b.mean())).max())
    # dieke's tables are printed to about 5 digits; the others must agree to rounding
    allowed = 3e-3 if program == "dieke" else 1e-9 * float(np.abs(a).max() + 1e3)
    slope = float(np.abs(np.array(ours["jacobian"]) - np.array(theirs["jacobian"])).max())
    return level, allowed, slope


def compare(python, case, programs) -> tuple[dict, list]:
    """Levels and derivatives of all programs, before anything is timed.

    Returns the differences from starkfield, the first program, and the data of the fits.
    """
    basis, ion, n_data = case[0], case[1], case[4]
    ours = run(python, programs[0], case, "check")
    found = {}
    for program in programs[1:]:
        level, allowed, slope = agreement(program, ours, run(python, program, case, "check"))
        if not (level <= allowed and slope <= SLOPE_ALLOWED[program]):
            raise RuntimeError(f"{ion} {basis} {program}: levels differ by {level:.2g}, "
                               f"derivatives by {slope:.2g}")
        found[program] = level, allowed, slope
    distinct = np.array(ours["states"])[::2][:n_data]           # every case has Kramers doublets
    return found, (distinct - distinct[0]).tolist()


def seconds(entry, single=False) -> str:
    """``single``: one call per process, too short below 0.1 s for the 16 ms CPU clock."""
    if entry is None:
        return "-"
    scale, unit = next((s, u) for s, u in ((1, "s"), (1e-3, "ms"), (1e-6, "us"))
                       if entry["wall"] >= s or u == "us")
    w, low, high, cpu = (entry[k] / scale for k in ("wall", "min", "max", "cpu"))
    text = f"{w:.3g} {unit} [{low:.3g}-{high:.3g}]"
    if not (single and entry["wall"] < 0.1):
        text += f", CPU {cpu:.3g}"
    if entry.get("error", 0.0) > FIT_TOLERANCE:
        text += " (**wrong minimum**)"
    return text


NAMES = {"starkfield": "starkfield (D2d blocks)", "starkfield-C1": "starkfield (no symmetry)",
         "dieke": "dieke", "pcf": "PyCrystalField"}
ROWS = [("import", "import"), ("build", "build operators"),
        ("construct", "... of which the constructor"), ("dense", "dense copies for numpy"),
        ("first", "first levels after that"),
        ("diag", "one diagonalisation"), ("jac", "one Jacobian"),
        ("fit", "fit, same driver"), ("own", "fit, own routine")]


def report(results, environments) -> str:
    lines = [f"Machine: {machine()}. One thread per process. "
             f"Date of the run: {time.strftime('%Y-%m-%d')}.", ""]
    lines += [f"- {name}: " + ", ".join(f"{k} {v}" for k, v in env.items())
              for name, env in environments.items()]
    lines += ["", "Times: median [smallest-largest] wall time, then the median CPU time in the "
              "same unit (left out for single calls below 0.1 s, since the CPU clock ticks in "
              f"16 ms). Import, build and first levels: {BUILD_REPEATS} fresh processes. The "
              f"rest: {REPEATS} batches (fits {FIT_REPEATS})."]
    for (basis, ion, programs, names, _), found in results:
        first = found["starkfield"]
        lines += ["", f"### {ion}, {basis} basis: {first['n_states']} states; fit of "
                      f"{len(names)} parameters to {first['n_data']} levels", ""]
        shown = [p for p in programs if p in found]
        lines += ["| task | " + " | ".join(NAMES[p] for p in shown) + " |",
                  "|---|" + "---|" * len(shown)]
        single = ("import", "construct", "build", "dense", "first")     # one call per process
        lines += [f"| {title} | " + " | ".join(
            seconds(found[p].get(key), key in single) for p in shown) + " |"
            for key, title in ROWS if any(key in found[p] for p in shown)]
        lines.append("| peak memory after import / build / Jacobian / fits, MB | " + " | ".join(
            "{import:.0f} / {build:.0f} / {levels:.0f} / {end:.0f}".format(**found[p]["peak"])
            for p in shown) + " |")
        for p in shown[1:]:
            level, allowed, slope = found[p]["agreement"]
            lines += ["", f"{NAMES[p]} against starkfield (D2d blocks): levels differ by at most "
                          f"{level:.1e} cm^-1 (allowed {allowed:.1e}), derivatives by "
                          f"{slope:.1e}."]
        errors = [f"{NAMES[p]} {kind} {found[p][key]['error']:.1e}"
                  for p in shown for key, kind in (("fit", "same driver"), ("own", "own routine"))
                  if key in found[p]]
        lines += ["", "Largest error of a fitted parameter, cm^-1: " + "; ".join(errors) + "."]
    return "\n".join(lines)


def update_readme(text: str) -> None:
    path = HERE / "README.md"
    head, rest = path.read_text(encoding="utf-8").split("<!-- results -->", 1)
    tail = rest.split("<!-- end of results -->", 1)[1]
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(f"{head}<!-- results -->\n{text}\n<!-- end of results -->{tail}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pcf-python", default=sys.executable,
                        help="interpreter with PyCrystalField (default: this one)")
    parser.add_argument("--update", action="store_true", help="write into benchmarks/README.md")
    parser.add_argument("--only", metavar="ION", help="run the cases of one ion")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        print("RESULT " + json.dumps(worker(json.loads(args.worker))))
        return

    def has(python, module):
        check = f"import importlib.util as u; raise SystemExit(not u.find_spec('{module}'))"
        return subprocess.run([python, "-s", "-c", check]).returncode == 0

    with_dieke = has(sys.executable, "dieke")
    with_pcf = has(args.pcf_python, "PyCrystalField")
    started, results, environments = time.time(), [], {}
    for case in CASES:
        basis, ion, programs = case[:3]
        if args.only and ion != args.only:
            continue
        python = sys.executable if basis == "full" else args.pcf_python
        present = [p for p in programs
                   if not (p == "dieke" and not with_dieke or p == "pcf" and not with_pcf)]
        differences, data = compare(python, case, present)
        found = {}
        for program in present:
            found[program] = measure(python, program, case, data)
            where = "full basis" if basis == "full" else "multiplet and term basis"
            label = NAMES[program].split(" (")[0]
            environments[f"{label}, {where} runs"] = found[program]["environment"]
            if program in differences:
                found[program]["agreement"] = differences[program]
            print(f"{ion} {basis} {program}: done at {time.time() - started:.0f} s",
                  file=sys.stderr, flush=True)
        results.append((case, found))
    text = report(results, environments)
    text += f"\n\nThe whole run took {time.time() - started:.0f} s."
    print(text)
    for module, present in (("dieke", with_dieke), ("PyCrystalField", with_pcf)):
        if not present:
            print(f"{module} is not installed; its columns are missing.", file=sys.stderr)
    if args.update:
        update_readme(text)


if __name__ == "__main__":
    main()
