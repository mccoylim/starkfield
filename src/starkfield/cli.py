"""Command line: ``starkfield levels|fit|symmetry|convert|spectrum|charges|template``.

    starkfield template --out yb.txt            # an example problem file, to be edited
    starkfield levels yb.txt --unit meV
    starkfield fit yb.txt --out fit.json --json --max-seconds 60 --workers 4
    starkfield symmetry D2d --J 7/2 5/2
    starkfield convert A20=50 A44=-900 --from ar
    starkfield spectrum yb.txt --range 0 60 --fwhm 1 --temperature 10 --Ei 80
    starkfield charges yb2ti2o7.cif --n 8

``python -m starkfield`` does the same as ``starkfield``. Results go to the standard output, or to
``--out FILE``; an existing file is kept unless ``--overwrite`` is given. ``--json`` gives JSON
instead of text; ``fit --json`` writes a result file for :func:`starkfield.io.load_result`, with
the problem beside the result. Problem files are described in :mod:`starkfield.io`. Exit codes:
0 success, 1 a problem with the input or the calculation (one line on the standard error), 2 wrong
use of the command line.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from fractions import Fraction

import numpy as np

from . import __version__
from . import io as files

__all__ = ["main"]

METHODS = ("multistart", "lm", "de", "basinhopping", "annealing", "stages")


def _json(content) -> str:
    return json.dumps(files._plain(content), indent=2, ensure_ascii=False)


# ---------------------------------------------------------------- commands: arguments -> text

def _levels(args) -> str:
    if args.json and (args.eigenvectors or args.latex):
        args.usage_error("--json has its own form: leave out --eigenvectors and --latex")
    problem = files.load_problem(args.problem)
    scheme = problem.solve(**({} if args.field is None else {"B": args.field}))
    options = {"unit": args.unit, "zero": "absolute" if args.absolute else "ground"}
    if args.json:
        rows = scheme._rows(options["unit"], options["zero"], args.components)
        names = ("level", "energy", "degeneracy", "irrep", "multiplet", "composition")
        return _json({"ion": problem.ion, "group": problem.group, "field": scheme.B,
                      **options, "params": scheme.params, "params_unit": "cm^-1",
                      "levels": [dict(zip(names, row)) for row in rows]})
    if args.eigenvectors:
        return scheme.eigenvector_table(components=args.components, latex=args.latex, **options)
    table = scheme.to_latex if args.latex else scheme.to_table
    return table(components=args.components, **options)


def _fit(args) -> str:
    problem = files.load_problem(args.problem)
    try:
        fit = problem.level_fit()
    except ModuleNotFoundError as error:
        raise ValueError(f"level fits are not available in this installation ({error})") from None
    options = {"n_starts": args.starts, "max_seconds": args.max_seconds, "workers": args.workers}
    options = {n: v for n, v in options.items() if v is not None}
    result = fit.fit(method=args.method, start=problem.start() or None, seed=args.seed, **options)
    if args.certify:
        result = fit.certify(result, **{n: v for n, v in options.items() if n == "max_seconds"})
    if args.json:
        return files._result_text(result.to_dict(), problem=problem.to_dict()).rstrip("\n")
    return result.summary()


def _symmetry(args) -> str:
    from .symmetry import PointGroup
    group = PointGroup(args.group, args.setting)
    ties = group.constraints(args.kmax)
    content = {
        "group": group.name, "hermann_mauguin": group.hm, "order": group.order,
        "free": group.free_parameters(args.kmax), "ties": ties,
        "levels": {str(j): group.level_irreps(float(j), args.parity) for j in args.J}}
    if args.json:
        return _json(content)
    lines = [f"{group.name} ({group.hm}), {group.order} operations",
             f"free parameters up to k = {args.kmax}: {' '.join(content['free']) or 'none'}"]
    lines += [f"  {name} = {' + '.join(f'{c:.10g} {n}' for n, c in tie.items())}"
              for name, tie in ties.items()]
    for j, irreps in content["levels"].items():
        parts = ", ".join(f"{n} {label} (g = {d})" for label, n, d in irreps)
        lines.append(f"J = {j}: {sum(n for _, n, _ in irreps)} levels: {parts}")
    return "\n".join(lines)


def _convert(args) -> str:
    from .field import CrystalField, convert, unit_factor
    from .ion import Ion
    params = {}
    for item in args.parameters:
        name, _, value = item.partition("=")
        if name in params:
            raise ValueError(f"{name} is given twice")
        try:
            params[name] = _finite(value)
        except ValueError:
            raise ValueError(f"cannot read {item!r}; write B20=400") from None
    ion = Ion(args.ion) if args.ion else None
    if args.level and not ion:
        raise ValueError("--level needs --ion")
    if args.group:                                        # checks, and fills in tied parameters
        params = CrystalField(params, group=args.group, convention=args.source).params
    factor = unit_factor(args.unit_from, args.unit_to)
    out = {n: v * factor for n, v in convert(params, args.source, args.to, ion, rk=args.rk,
                                             level=args.level).items() if v}
    if args.json:
        return _json({"convention": args.to, "unit": args.unit_to, "params": out})
    return "\n".join([f"# convention {args.to}, unit {args.unit_to}"]
                     + [f"{n:<6s} {v:.8g}" for n, v in out.items()])


def _spectrum(args) -> str:
    problem = files.load_problem(args.problem)
    temperature = args.temperature if args.temperature is not None else problem.temperature
    if temperature is None:
        raise ValueError("give --temperature, or 'temperature' in the problem file")
    low, high = args.range
    if not low < high or args.points < 2:
        raise ValueError("--range needs low < high, and --points at least 2")
    x = np.linspace(low, high, args.points)
    scheme = problem.solve()
    if args.kind == "neutron":
        from .neutron import Neutron
        y = Neutron(scheme).spectrum(x, temperature, args.Ei, args.fwhm, args.lorentz,
                                     normalised=args.Ei is None)
        head = ["energy transfer (meV)", "cross-section (mb/sr/meV/ion)"]
        note = "powder average, form factor 1" + (", k'/k left out" if args.Ei is None else "")
    else:
        from .optical import Transitions, absorption_spectrum, emission_spectrum
        if args.lorentz:
            raise ValueError("--lorentz is for neutron spectra")
        run = absorption_spectrum if args.kind == "absorption" else emission_spectrum
        y = run(Transitions(scheme), x, temperature, args.fwhm)
        head = ["wavenumber (cm^-1)", "cross-section (cm^2)" if args.kind == "absorption"
                else "photon rate (s^-1 cm)"]
        note = "magnetic-dipole transitions only, orientation average, refractive index 1"
    if args.json:
        return _json({"kind": args.kind, "temperature": temperature, "note": note,
                      "x": x, "y": y, "x_label": head[0], "y_label": head[1]})
    return "\n".join([f"# {problem.ion}, T = {temperature:g} K; {note}", f"# {head[0]}  {head[1]}"]
                     + [f"{a:.6f} {b:.6e}" for a, b in zip(x, y)])


def _charges(args) -> str:
    from .cif import read_cif
    from .ligand_field import point_charge_field
    from .radial import ions
    crystal = read_cif(args.cif)
    site = args.site
    if site is None:
        known = set(ions())
        found = [s.label for s in crystal.sites
                 if s.oxidation and f"{s.element}{round(s.oxidation)}+" in known]
        if len(found) != 1:
            choices = ", ".join(found or [s.label for s in crystal.sites])
            raise ValueError(f"choose the ion with --site ({choices})")
        site = found[0]
    if args.n is None and args.rmax is None:
        raise ValueError("say which ligands to use: --n NUMBER or --rmax ANGSTROM")
    env = crystal.environment(site, n=args.n, rmax=args.rmax, ion=args.ion)
    direction = {k: crystal.cartesian(v) for k, v in (("z", args.z), ("y", args.y)) if v}
    env = env.choose_axes(args.axes, **direction)
    params = {n: v for n, v in point_charge_field(env, shielding=not args.bare).items() if v}
    content = {"ion": env.ion, "site": site, "site_symmetry": crystal.site_symmetry(site),
               "ligand_symmetry": env.find_symmetry()[1], "axes": env.axes, "unit": "cm^-1",
               "convention": "starkfield", "params": params,
               "ligands": [{"label": label, "charge": q, "distance": d, "vector": v}
                           for label, q, d, v in zip(
                               env.labels, env.charges, env.distances, env.vectors)]}
    if args.json:
        return _json(content)
    lines = [f"# {env.ion} at {site}: site symmetry {content['site_symmetry']}, ligands "
             f"{content['ligand_symmetry']}",
             "# point-charge estimate, cm^-1, starkfield convention",
             "# reliable for signs and orders of magnitude only"]
    lines += [f"# {axis} axis (x || a, b in the xy plane): " + " ".join(f"{c:.4f}" for c in row)
              for axis, row in zip("xyz", env.axes)]
    lines += [f"# ligand {label} charge {q:g} at {d:.4f} angstrom"
              for label, q, d in zip(env.labels, env.charges, env.distances)]
    return "\n".join(lines + [f"{n:<6s} {v:.4f}" for n, v in params.items()])


def _template(args) -> str:
    return files.template("json" if args.json else "text").rstrip("\n")


# ---------------------------------------------------------------- parser

def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError
    return value


_finite.__name__ = "finite number"


def _j(text: str) -> Fraction:
    try:
        value = Fraction(text)
    except ZeroDivisionError:
        raise ValueError from None
    if value < 0 or value.denominator not in (1, 2):
        raise ValueError
    return value


_j.__name__ = "J"                                           # argparse prints "invalid J value"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="starkfield", description="Crystal-field levels, spectra and fits.",
        epilog="'starkfield template' prints an example problem file; "
               "'starkfield COMMAND -h' helps.")
    parser.add_argument("--version", action="version", version=f"starkfield {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name, run, text):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(run=run, usage_error=sub.error)
        sub.add_argument("--json", action="store_true", help="JSON instead of text")
        sub.add_argument("--out", metavar="FILE", help="write there, not to the standard output")
        sub.add_argument("--overwrite", action="store_true", help="replace an existing FILE")
        return sub

    sub = command("levels", _levels, "Energy levels of a problem file.")
    sub.add_argument("problem")
    sub.add_argument("--unit", default="cm^-1", help="cm^-1 (default), meV, K, GHz, THz")
    sub.add_argument("--absolute", action="store_true", help="do not subtract the lowest level")
    sub.add_argument("--field", type=_finite, nargs=3, metavar=("BX", "BY", "BZ"), help="tesla")
    sub.add_argument("--components", type=int, default=2, help="of each state (default 2)")
    sub.add_argument("--eigenvectors", action="store_true", help="amplitudes of every state")
    sub.add_argument("--latex", action="store_true", help="LaTeX tabular")

    sub = command("fit", _fit, "Fit the free parameters of a problem file to its levels.")
    sub.add_argument("problem")
    sub.add_argument("--method", choices=METHODS, default="multistart")
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--starts", type=int, help="number of starting points")
    sub.add_argument("--max-seconds", type=float, metavar="S",
                     help="no new start after this time (multistart and stages); also the limit of "
                          "--certify, which has 60 s by default")
    sub.add_argument("--workers", type=int, metavar="N",
                     help="processes that share the starts (multistart and stages)")
    sub.add_argument("--certify", action="store_true",
                     help="look for a proof of the global minimum")

    sub = command("symmetry", _symmetry, "Allowed parameters and level counts of a point group.")
    sub.add_argument("group", help="Schoenflies or Hermann-Mauguin, e.g. D2d; a name that starts "
                     "with a minus goes last, after '--': symmetry --J 7/2 -- -42m")
    sub.add_argument("--setting", help="axis setting, see starkfield.symmetry")
    sub.add_argument("--J", type=_j, nargs="+", default=[], help="e.g. 7/2 4")
    sub.add_argument("--kmax", type=int, default=6, help="6 for f (default), 4 for d electrons")
    sub.add_argument("--parity", type=int, choices=(1, -1), default=1,
                     help="of the states; -1 for odd numbers of f electrons (irrep labels only)")

    sub = command("convert", _convert, "Convert crystal-field parameters.")
    sub.add_argument("parameters", nargs="+", metavar="NAME=VALUE")
    sub.add_argument("--from", dest="source", default="starkfield", help="starkfield (default), "
                     "carnall, stevens, ar, a")
    sub.add_argument("--to", default="starkfield")
    sub.add_argument("--unit-from", default="cm^-1")
    sub.add_argument("--unit-to", default="cm^-1")
    sub.add_argument("--ion", help="for stevens: the ion, e.g. Er3+")
    sub.add_argument("--level", help="for stevens: the multiplet (default: ground), e.g. 4I13/2")
    sub.add_argument("--rk", type=_finite, nargs=3, metavar=("R2", "R4", "R6"),
                     help="for the bare A_n^m: <r^2> <r^4> <r^6>")
    sub.add_argument("--group", help="check the parameters and fill in those it ties")

    sub = command("spectrum", _spectrum, "Neutron or magnetic-dipole optical spectrum.")
    sub.add_argument("problem")
    sub.add_argument("--kind", choices=("neutron", "absorption", "emission"), default="neutron")
    sub.add_argument("--range", type=_finite, nargs=2, required=True, metavar=("LOW", "HIGH"),
                     help="meV for neutrons, cm^-1 for light")
    sub.add_argument("--points", type=int, default=501)
    sub.add_argument("--temperature", type=_finite, help="kelvin")
    sub.add_argument("--fwhm", type=_finite, required=True,
                     help="Gaussian width, unit of --range")
    sub.add_argument("--lorentz", type=_finite, default=0.0,
                     help="Lorentzian width (neutrons), meV")
    sub.add_argument("--Ei", type=_finite,
                     help="incident neutron energy, meV; default: no k'/k factor")

    sub = command("charges", _charges, "Point-charge parameters of a site in a CIF file.")
    sub.add_argument("cif")
    sub.add_argument("--site", help="label of the ion; not needed if there is only one candidate")
    sub.add_argument("--ion", help="replace it by another ion, e.g. Er3+")
    near = sub.add_mutually_exclusive_group()
    near.add_argument("--n", type=int, help="number of nearest ligands")
    near.add_argument("--rmax", type=_finite, help="all ligands within this distance (angstrom)")
    sub.add_argument("--axes", choices=("symmetry", "inertia", "shape"), default="symmetry")
    sub.add_argument("--z", type=_finite, nargs=3, metavar=("U", "V", "W"),
                     help="lattice direction")
    sub.add_argument("--y", type=_finite, nargs=3, metavar=("U", "V", "W"),
                     help="lattice direction")
    sub.add_argument("--bare", action="store_true", help="no shielding of <r^k>")

    command("template", _template, "Print an example problem file.")
    return parser


def main(argv=None) -> int:
    """Run a command and return its exit code (0, 1; argparse exits with 2)."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="starkfield: %(message)s")
    try:
        text = args.run(args) + "\n"
        if args.out:
            files.write_text(text, args.out, args.overwrite)
        else:
            sys.stdout.write(text)
    except FileExistsError as error:
        return _fail(f"{error.filename} exists; use --overwrite to replace it")
    except OSError as error:
        return _fail(f"{error.filename}: {error.strerror}" if error.filename else str(error))
    except (ValueError, KeyError, RuntimeError, ImportError) as error:
        return _fail(error.args[0] if isinstance(error, KeyError) and error.args else str(error))
    return 0


def _fail(message) -> int:
    sys.stderr.write(f"starkfield: error: {message}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
