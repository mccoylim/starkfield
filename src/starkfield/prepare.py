# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""How a project starts: from a crystal structure, a published parameter set or observed levels.

Each function returns :class:`Prepared`: an :class:`~starkfield.io.Problem`, ready for
:func:`~starkfield.io.save_problem`, and notes that say what was taken for the user. Read them.

>>> start = from_parameters("Er3+", {"B20": -216.0, "B40": 196.0, "B44": 908.0, "B60": -682.0,
...                                  "B64": 37.0}, convention="starkfield", unit="cm^-1")
>>> start.problem.group, start.problem.free_ion
('D4h', 'LaF3')
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np

from . import radial
from ._rotations import rotation_matrix
from ._question import Question, offer
from .cif import CIFError, Crystal, _charge_question, read_cif
from .field import CrystalField, _convention, _GroupForm, _parse, rotate, unit_factor
from .freeion import ions as free_ion_sets
from .io import Problem, _scaled_level, _translator
from .ion import SUPPORTED_IONS, Ion, electron_configuration, ion_name
from .ligand_field import point_charge_field
from .symmetry import _ORIENTED, HERMANN_MAUGUIN, PointGroup, _name_key, parse_param

__all__ = ["Prepared", "from_cif", "from_parameters", "from_levels", "candidate_sites"]

log = logging.getLogger(__name__)

SET = "LaF3"                    # the free-ion set that is taken where the user gives none
_WIDEST_RADIUS = 30.0           # angstrom; a larger ligand sphere is a slip of the keyboard


@dataclass
class Prepared:
    """A new project (cm^-1, package convention) and what was assumed in making it."""

    problem: Problem
    notes: list[str]


def _ion(name) -> str:
    if not isinstance(name, str) or (known := ion_name(name)) not in SUPPORTED_IONS:
        raise ValueError(f"unknown ion {name!r}: write the element and its charge, as in Er3+ or "
                         "Cr3+")
    return known


def _kmax(ion: str) -> int:
    return 2 * electron_configuration(ion)[1]


@lru_cache(maxsize=None)
def _variants(name: str) -> tuple[PointGroup, ...]:
    """A point group in each of its axis settings, the default one first."""
    out = []
    for setting in (None, "y", "x", "mirror", "111"):
        try:
            out.append(PointGroup(name, setting))
        except ValueError:                              # the group has no such setting
            pass
    return tuple(out)


def _asked(group) -> tuple[PointGroup, ...]:
    """The settings that a group as the user wrote it can mean."""
    try:
        first = PointGroup(group)
    except (ValueError, AttributeError):
        raise ValueError(f"unknown point group {group!r}: write it like D2d or -42m") from None
    if _name_key(group) in _ORIENTED:                    # "-4m2" says where x is
        return (first,)
    return _variants(first.name)


def _free_ion(ion: str, basis: str, given: dict) -> tuple[str | None, str]:
    """(literature set or None, note) beside the free-ion values ``given`` by the user."""
    if basis == "multiplet":
        return None, ""
    _, l, n = electron_configuration(ion)
    repulsion = [] if n in (1, 4 * l + 1) else [f"F{k}" for k in range(2, 2 * l + 1, 2)]
    missing = [name for name in [*repulsion, "zeta"] if name not in given]
    if not missing:
        return None, f"Free-ion parameters: those given ({', '.join(given)}), held fixed."
    if ion not in free_ion_sets(SET):
        if given:
            raise ValueError(f"the free-ion parameters are incomplete: {', '.join(missing)} are "
                             f"missing, and there is no literature set for {ion}")
        return None, (f"There is no literature set of free-ion parameters for {ion}: add "
                      f"{', '.join(missing)} (cm^-1) to the parameters before levels can be "
                      "calculated.")
    if clash := [name for name in given if name[0] in "MP" and "_" not in name]:
        raise ValueError(f"{', '.join(clash)} cannot be combined with the {SET} set, which uses "
                         f"other operators (M0_cw ...): give the whole set, with {', '.join(missing)}")
    note = f"Free-ion parameters: the {SET} set (Carnall et al. 1989), held fixed"
    return SET, note + (f", except {', '.join(given)} as given." if given else ".")


def _kept(group: str | None, chosen: PointGroup) -> str:
    """The name of the group for the project. A symbol such as "-42m" or "312" states the default
    setting, which has no value of ``setting``, so it is kept as written."""
    if chosen.setting is None and group is not None and _name_key(group) in _ORIENTED:
        return group.replace(" ", "")
    return chosen.name


# ---------------------------------------------------------------- from a crystal structure

def candidate_sites(crystal: Crystal) -> list[str]:
    """Labels of the sites whose own ion has a point-charge model (tabulated <r^k>)."""
    known = set(radial.ions())
    return [s.label for s in crystal.sites
            if s.oxidation and f"{s.element}{round(s.oxidation)}+" in known]


def _charge(atom, charges: dict) -> float | None:
    return charges.get(atom.label, charges.get(atom.element, atom.oxidation))


def _ligands(crystal: Crystal, site: str, charges: dict, rmax: float | None):
    """(largest ligand distance, ligand atoms, atoms inside it left out, the next distance).

    Ligands are the atoms of negative charge; in a structure that has none, all atoms. Without
    ``rmax`` they are cut at the widest gap of their distances below 1.4 times the nearest one.
    """
    negative = any((_charge(s, charges) or 0) < 0 for s in crystal.sites)

    def candidate(a):
        q = _charge(a, charges)
        return not negative or q is None or q < 0

    if rmax is None:
        reach = 4.0
        while not (found := [a for a in crystal.neighbours(site, rmax=reach) if candidate(a)]):
            if reach >= _WIDEST_RADIUS:
                raise ValueError(f"there is no ligand within {reach:g} angstrom of {site}")
            reach = min(2 * reach, _WIDEST_RADIUS)
        nearest = found[0].distance
        near = crystal.neighbours(site, rmax=2 * nearest)
        d = [a.distance for a in near if candidate(a)] + [2 * nearest]
        cut = max((i for i in range(len(d) - 1) if d[i] <= 1.4 * nearest),
                  key=lambda i: d[i + 1] / d[i])
        rmax = (d[cut] + d[cut + 1]) / 2
    elif not (isinstance(rmax, Real) and 0 < rmax <= _WIDEST_RADIUS):
        raise ValueError(f"the largest ligand distance (rmax) must be between 0 and "
                         f"{_WIDEST_RADIUS:g} angstrom, not {rmax!r}")
    around = crystal.neighbours(site, rmax=rmax + 4.0)          # for the next distance
    inside = crystal.neighbours(site, rmax=rmax)
    if unknown := sorted({a.label for a in inside if _charge(a, charges) is None}):
        missing = [s.label for s in crystal.sites if _charge(s, charges) is None]
        raise _charge_question(
            crystal, missing,
            f"the file gives no charge (oxidation state) for {', '.join(unknown)}, within "
            f"{rmax:.2f} angstrom of {site}: give one for each of {', '.join(missing)}, as sites "
            "or elements, in units of e (for example O = -2)")
    found = [a for a in inside if candidate(a)]
    if not found:
        first = next((f"; the nearest is at {a.distance:.3f}" for a in around if candidate(a)), "")
        raise ValueError(f"no ligand within {rmax:g} angstrom of {site}{first}")
    following = next((a.distance for a in around if candidate(a) and a.distance > rmax), None)
    return rmax, found, [a for a in inside if not candidate(a)], following


def _site_axes(env, operations: list, name: str):
    """``env`` turned into the axes of the site group (crystal axes where symmetry fixes none)."""
    z = env._z_from_symmetry(operations, name)
    return env if z is None else env.choose_axes(z=z, y=env._y_from_symmetry(z, operations, name))


def _setting_of(name: str, operations: list, axes: np.ndarray) -> PointGroup:
    """The setting of ``name`` whose operations are those of the site in ``axes``."""
    turned = [axes @ g @ axes.T for g in operations]
    for group in _variants(name):
        if len(turned) == group.order and all(
                np.abs(group.operations - g).max(axis=(1, 2)).min() < 0.02 for g in turned):
            return group
    raise ValueError(f"the site operations do not fit the axes of {name} as this package has them; "
                     "the cell of the file may be distorted: start from published parameters or "
                     "levels instead")


def _direction(crystal: Crystal, vector: np.ndarray) -> str:
    """A Cartesian vector as a lattice direction [u v w]."""
    u = vector @ np.linalg.inv(crystal.lattice)
    u = u / np.abs(u).max()
    for scale in range(1, 7):
        if np.abs(scale * u - np.round(scale * u)).max() < 0.01:
            whole = [int(x) for x in np.round(scale * u)]
            name = {(1, 0, 0): " (a)", (0, 1, 0): " (b)", (0, 0, 1): " (c)"}.get(tuple(whole), "")
            return f"[{' '.join(map(str, whole))}]{name}"
    return "[" + " ".join(f"{x:.3f}" for x in u + 0.0) + "]"


def _turning(group: PointGroup, kmax: int) -> list[str]:
    """The free parameters that only fix axes which symmetry leaves open."""
    fixed = group.free_parameters(kmax, fix_axes=True)
    return [n for n in group.free_parameters(kmax) if n not in fixed]


def _orientations(crystal: Crystal, operations: list) -> int:
    """How many differently turned axes the equivalent sites have, inversion aside: the rotations
    of the space group counted up to those of the site (``operations``)."""
    of_site = np.array([sign * g for g in operations for sign in (1, -1)])
    found = []
    for g in crystal.rotations():
        if not any(np.abs(of_site - r.T @ g).max(axis=(1, 2)).min() < 0.02 for r in found):
            found.append(g)
    return len(found)


def _charge_notes(crystal: Crystal, charges: dict, ligands: list) -> list[str]:
    """A note for each charge that looks like a slip: one given by hand, or that of a ligand that
    is not negative (unless the file gives a structure of positive ligands and nothing by hand)."""
    near = {a.label for a in ligands}
    out = []
    for s in crystal.sites:
        by_hand = charges.get(s.label, charges.get(s.element)) is not None
        q, ligand = _charge(s, charges), s.label in near
        why = []
        if by_hand and s.oxidation and q * s.oxidation < 0:
            why.append(f"the file has {s.oxidation:+g}")
        if q == 0 and (by_hand or ligand):
            why.append("an atom without charge adds nothing to the field")
        if ligand and q >= 0 and (q == 0 or charges):
            why.append("with no charge here negative every atom is counted as a ligand, and a "
                       "ligand is usually negative")
        if by_hand and ligand and abs(q) > 4:
            why.append("a ligand charge larger in size than 4 is unusual")
        if why:
            said = "was given" if by_hand else "in the file"
            out.append(f"Check the charge of {s.label}: {q:+g} e {said}; {'; '.join(why)}.")
    return out


def from_cif(path: str | Path, site: str | None, ion: str | None, *,
             charges: Mapping[str, float] | None = None, rmax: float | None = None,
             block: str | None = None) -> Prepared:
    """A project from a crystal structure: site symmetry, axes and a point-charge start.

    path : CIF file; ``block``: its data block. site : label of the site the ion sits on (None: the
    only site that can hold a magnetic ion). ion : e.g. "Er3+" (None: the ion of the site).
    charges : {site label or element: charge in e}, before those of the file. rmax : largest
    ligand distance in angstrom (default: the first shell).

    The crystal-field values are an estimate. All that the site group allows are free.
    """
    name = Path(path).name
    try:
        crystal = read_cif(path, block)
    except CIFError as error:
        raise ValueError(f"cannot read {name} as a CIF file: {error}") from None
    except KeyError:
        raise ValueError(f"there is no data block {block!r} in {name}: it is the word after "
                         "'data_' in the file") from None
    listed = ", ".join(f"{s.label} ({s.element})" for s in crystal.sites)
    if site is None:
        found = candidate_sites(crystal)
        if len(found) != 1:
            raise Question(f"say on which site of {name} the ion sits: "
                           f"{', '.join(found) or listed}", offer(
                               "site", {label: "a site of the CIF" for label in
                                        found or [s.label for s in crystal.sites]},
                               "--site VALUE"))
        site = found[0]
    if site not in [s.label for s in crystal.sites]:
        raise ValueError(f"there is no site {site!r} in {name}; its sites are {listed}")
    centre = crystal.site(site)
    own = None
    if centre.oxidation and centre.oxidation > 0:
        own = f"{centre.element}{round(centre.oxidation)}+"
    if ion is None and own is None:
        raise Question(f"say which ion sits on {site}: the file gives it no positive charge",
                       offer("ion", {None: "the ion, e.g. Er3+"}, "--ion VALUE"))
    ion = _ion(own if ion is None else ion)
    if ion not in radial.ions():
        raise ValueError(f"there are no radial integrals <r^k> for {ion}, so no point-charge start "
                         "can be made: start from published parameters or from levels")
    charges = dict(charges or {})
    known = {s.label for s in crystal.sites} | {s.element for s in crystal.sites}
    if wrong := [key for key in charges if key not in known]:
        raise ValueError(f"a charge is given for {', '.join(map(repr, wrong))}, but {name} has no "
                         f"such site or element; its sites are {listed}")
    for key, q in charges.items():
        if not (isinstance(q, Real) and math.isfinite(q)):
            raise ValueError(f"the charge of {key} must be a number in units of e, such as -2, "
                             f"not {q!r}")

    radius, atoms, left, following = _ligands(crystal, site, charges, rmax)
    env = crystal._environment_of(site, atoms, charges, ion)         # those atoms and no others
    site_group = crystal.site_symmetry(site)
    operations = crystal.site_rotations(site)
    env = _site_axes(env, operations, site_group)
    group = _setting_of(site_group, operations, env.axes)
    kmax = _kmax(ion)
    params = point_charge_field(env)
    free = group.free_parameters(kmax)

    # one imaginary part of a cyclic group only turns x and y about z: zero it in the start
    turning = _turning(group, kmax)
    if len(turning) == 1:
        k, q, _ = parse_param(turning[0])
        value = complex(params.get(f"B{k}{q}", 0.0), params.get(turning[0], 0.0))
        env = env.rotated(rotation_matrix((0, 0, 1), np.angle(value) / q))
        params = point_charge_field(env)
    if broken := _GroupForm(group, kmax).problem(params):
        raise ValueError(f"the point charges within {radius:.2f} angstrom do not have the symmetry "
                         f"of the site ({broken}): choose another largest ligand distance (rmax)")

    setting = {None: "", "mirror": ", setting 'mirror' (x in a mirror plane)"}.get(
        group.setting, f", setting {group.setting!r}")
    notes = [f"Site {site} of {name}: point group {group.name} ({group.hm}){setting}."]
    if centre.disordered:
        notes.append(f"Site {site} is disordered (occupancy {centre.occupancy:g}): the ion may "
                     "have several surroundings, and this start is for the average one only.")
    if ion[:-2] != centre.element:
        notes.append(f"{ion} is put on the site of {centre.element} ({site}), as in a doped "
                     "crystal; the ligands stay where the host has them (no relaxation).")
    if centre.oxidation and round(centre.oxidation) != int(ion[-2]):
        notes.append(f"The site has charge {centre.oxidation:+g} and {ion} has +{ion[-2]}: the "
                     "difference must be compensated nearby, which can lower the symmetry. That "
                     "is not in this start.")
    notes += _charge_notes(crystal, charges, atoms)
    of = {a.label: _charge(a, charges) for a in atoms}
    text = (f"Ligands: {len(atoms)} atoms ({', '.join(f'{n} {q:+g} e' for n, q in of.items())}) "
            f"at {atoms[0].distance:.3f} to {atoms[-1].distance:.3f} angstrom")
    if following is not None:
        text += f"; the next one is at {following:.3f}"
    notes.append(text + ". Another largest distance (rmax) changes the estimate.")
    if left:
        of = Counter((a.label, _charge(a, charges)) for a in left)
        kind = "cations" if all(q > 0 for _, q in of) else "cations and neutral atoms"
        listing = ", ".join(f"{n} {label} ({q:+g} e)" for (label, q), n in of.items())
        notes.append(f"Left out within {radius:.2f} angstrom: {len(left)} {kind} ({listing}). "
                     "A point charge is taken for the ligands only.")
    if (few := len(env.charges)) < 4:
        notes.append(f"Only {few} ligand{'s are' if few > 1 else ' is'} in the sum: so small a "
                     "shell seldom describes the surroundings; choose a larger largest distance "
                     "(rmax).")
    if any(a.occupancy < 1 - 1e-6 or a.disorder_group for a in atoms):
        notes.append("Some ligand positions are partly occupied or disordered: their charges are "
                     "multiplied by the occupancy, an average surrounding.")
    words = ", ".join(f"{axis} along {_direction(crystal, row)}"
                      for axis, row in zip("xyz", env.axes))
    matrix = "; ".join(" ".join(f"{c:.4f}" for c in row + 0.0) for row in np.round(env.axes, 4))
    at = ", ".join(f"{c:.4g}" for c in centre.frac)
    notes.append(f"Axes of the ion at ({at}), as directions of the cell: {words}. As rows x, y, z "
                 f"in Cartesian axes (X along a, Y in the ab plane): [{matrix}]. Fields and "
                 "polarisations of data are in these axes.")
    turned = _orientations(crystal, operations)
    if turned > 1:
        notes.append(f"The equivalent sites of this crystal are turned against one another: "
                     f"{turned} different orientations. Single-crystal data with a field or a "
                     "polarisation in one laboratory direction see each of them differently; this "
                     f"project describes one of them, the one at ({at}).")
    notes.append("The crystal-field values are a point-charge estimate, good for signs and orders "
                 "of magnitude at best: a start, not a result. Nothing is fixed by it; free are "
                 f"{', '.join(free)}.")
    if len(turning) == 1:
        notes.append(f"x was turned about z so that {turning[0]} is 0 in the start. Levels and "
                     "powder data cannot tell it from a turn of x and y: fix it at 0 (in a "
                     "problem file: take it out of 'free') unless data have a field or "
                     "polarisation in a known direction across z.")
    source, note = _free_ion(ion, "full", {})
    problem = Problem(ion=ion, group=group.name, setting=group.setting, free_ion=source,
                      point_charges=list(free),
                      parameters={n: float(params.get(n, 0.0)) for n in free}, free=list(free),
                      citation=f"start: point charges of {name}, site {site}; axes {words}; as "
                               "rows x, y, z in Cartesian axes (X along a, Y in the ab plane): "
                               f"[{matrix}]" + (f"; one of {turned} orientations" if turned > 1
                                                else ""))
    return Prepared(problem, [*notes, *([note] if note else [])])


# ---------------------------------------------------------------- from published parameters

def _signature(group: PointGroup, kmax: int) -> tuple:
    """What a group allows: groups with the same value have the same crystal fields."""
    ties = group.constraints(kmax)
    return (tuple(group.allowed_parameters(kmax)),
            tuple((n, tuple((m, round(c, 8)) for m, c in t.items())) for n, t in ties.items()))


def _groups(above: int = 0):
    """Every point group in every setting, of an order above ``above``."""
    return (g for name in HERMANN_MAUGUIN for g in _variants(name) if g.order > above)


def _allows(group: PointGroup, field: dict, kmax: int) -> bool:
    return not _GroupForm(group, kmax).problem(field)


def _highest(field: dict, kmax: int) -> tuple[PointGroup, list[str]]:
    """(the group of highest order that allows ``field``, the others that allow the same)."""
    fits = [group for group in _groups() if _allows(group, field, kmax)]
    best = max(fits, key=lambda g: (g.order, g.setting is None))
    same = _signature(best, kmax)
    others = dict.fromkeys(g.name for g in fits
                           if g.name != best.name and _signature(g, kmax) == same)
    return best, list(others)


def _turns(field: dict) -> list[float]:
    """Angles (degrees, -90 to 90, the smallest first) by which x and y can be turned about z so
    that the first imaginary part is zero (without one: the first term with q > 0 stays real)."""
    terms: dict = {}
    for name, value in field.items():
        k, q, imag = parse_param(name)
        if q and value:
            terms[k, q] = terms.get((k, q), 0) + (1j * value if imag else value)
    if not terms:
        return []
    first = min((key for key, value in terms.items() if value.imag), default=min(terms))
    q = first[1]
    start = -math.degrees(np.angle(terms[first])) / q
    angles = [(start + n * 180 / q + 90) % 180 - 90 for n in range(q)]
    return sorted((a for a in angles if abs(a) > 0.05), key=abs)


def _turned(field: dict, angle: float) -> dict:
    """``field`` in axes turned about z by ``angle`` degrees, from x towards y. An imaginary part
    below 1 % of its term is taken as the rounding of the source."""
    out = rotate(field, rotation_matrix((0, 0, 1), -math.radians(angle)))
    for name, value in out.items():
        if name.endswith("i") and abs(value) <= 0.01 * abs(complex(out.get(name[:-1], 0), value)):
            out[name] = 0.0
    return out


def _turn_words(angle: float) -> str:
    return f"x and y are turned about z by {angle:.1f} degrees (positive from x towards y)"


def _near(group: PointGroup, field: dict, kmax: int) -> bool:
    """Whether ``field`` misses nothing of ``group`` but its ties, each by less than 1 %."""
    allowed = group.allowed_parameters(kmax)
    if any(v and n not in allowed for n, v in field.items()):
        return False
    tied = _GroupForm(group, kmax).tied_values(field)
    return all(abs(field.get(n, 0.0) - e) <= 0.01 * max(abs(field.get(n, 0.0)), abs(e))
               for n, e in tied.items())


def _rounding(group: PointGroup, names: dict, kmax: int) -> str:
    """What to say of values that are within 1 % of the ties of ``group``."""
    near = f"within 1 % of the ties of {group.name}"
    if group.setting:       # "111" of a cubic group: values left out would not be filled in here
        return (f"{near} with z along a three-fold axis; this command cannot take that setting "
                "for values this far from its ties")
    ties = group.constraints(kmax)
    own = ", ".join(given for name, given in names.items() if name not in ties)
    return (f"{near}: if the difference is only the rounding of printed digits, give the "
            f"independent values ({own}) with that group and the tied ones are filled in")


def from_parameters(ion: str, params: Mapping[str, float], *, convention: str, unit: str,
                    group: str | None = None, basis: str = "full") -> Prepared:
    """A project from a published parameter set.

    params : {name: value} in ``convention`` (see :func:`starkfield.field.convert`; "stevens" means
    the B_n^m of the ground multiplet) and ``unit`` (cm^-1, meV, K, GHz, THz); free-ion parameters
    (F2, zeta ...) may be among them. group : point group of the site; without it the highest one
    that allows the set, which need not be the true one (see the notes). basis : "full", "term" or
    "multiplet".

    The set is the start of a fit: all crystal-field parameters of the group are free.
    """
    ion = _ion(ion)
    states = Ion(ion, basis)
    kind, scale = _convention(str(convention)), unit_factor(unit, "cm^-1")
    if not isinstance(params, Mapping) or not params:
        raise ValueError("give the parameters as names with values, for example B20 = -216")
    translate = _translator(str(convention), ion, "multiplet", None)     # ground multiplet
    scalars, kmax = set(states.configuration.scalar_names), _kmax(ion)
    free_values, field, given_as = {}, {}, {}
    for name, value in params.items():
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"the value of {name} must be a finite number, not {value!r}")
        if name in scalars:
            free_values[name] = float(value) * scale
            continue
        try:
            new, factor = translate(name)
            k = parse_param(new)[0]
        except (ValueError, StopIteration) as error:
            if "theta_" in str(error):
                raise ValueError(
                    f"{name} cannot be read: the Stevens factor of rank {_parse(name, kind)[0]} is "
                    f"zero in the ground multiplet {states.ground.label} of {ion}, so a Stevens "
                    "parameter of that rank says nothing. Give the set in another convention, for "
                    "example starkfield or carnall") from None
            raise ValueError(f"cannot read the parameter {name!r} as one of the {kind} convention "
                             f"({error})") from None
        if k % 2 or k > kmax:
            raise ValueError(f"{name} has rank {k}; the levels of {ion} depend on the ranks "
                             f"{', '.join(map(str, range(2, kmax + 1, 2)))} only")
        field[new], given_as[new] = float(value) * factor * scale, name
    size = max((abs(v) for v in field.values()), default=0.0)
    if not size:
        raise ValueError("there is no crystal-field parameter with a value other than zero")

    notes = [f"Read in the {kind} convention, {unit}; the project holds cm^-1 and the starkfield "
             "convention, in the axes of the source."]
    if kind == "stevens":
        notes.append(f"Stevens parameters were taken as those of the ground multiplet of {ion} "
                     f"({states.ground.label}).")
    if group is None:
        chosen, others = _highest(field, kmax)
        text = f"Point group {chosen.name}: the highest one that allows these parameters."
        if others:
            text += (f" {', '.join(others)} allow the same ones and give the same levels, so the "
                     "parameters cannot say which is the site's group.")
        # even ranks do not change under inversion: the highest group always holds it
        notes.append(f"{text} {chosen.name} has an inversion centre, where electric-dipole lines "
                     "are forbidden: if the site has none, give its group.")
        oh = PointGroup("Oh").allowed_parameters(kmax)
        if (not any(v and parse_param(n)[1] for n, v in field.items())
                and all(n in oh for n, v in field.items() if v)):
            notes.append("No term with q > 0 is given, so the field is taken as axial. If these "
                         "are B40 and B60 of a cubic crystal, the tied B44 and B64 are missing: "
                         "did you mean the group Oh?")
        better = [(g, angle) for angle in _turns(field) for g in _groups(chosen.order)
                  if _allows(g, _turned(field, angle), kmax)]
        if better:
            g, angle = max(better, key=lambda p: (p[0].order, p[0].setting is None, -abs(p[1])))
            notes.append(f"If {_turn_words(angle)}, the set is allowed by {g.name}, of higher "
                         "symmetry. The values were not turned: if the axes of the source are not "
                         "the symmetry axes of the site, turn them there.")
        if near := [g for g in _groups(chosen.order) if _near(g, field, kmax)]:
            g = max(near, key=lambda g: (g.order, g.setting is None))
            notes.append(f"The values are {_rounding(g, given_as, kmax)}.")
    else:
        candidates, chosen = _asked(group), None
        for candidate in candidates:
            try:
                filled = CrystalField(field, group=candidate).params
            except ValueError:
                continue
            chosen = candidate
            break
        if chosen is None:
            near = next((c for c in candidates if _near(c, field, kmax)), None)
            first = near or candidates[0]
            forbidden = [given_as[n] for n, v in field.items()
                         if abs(v) > 1e-9 * size and n not in first.allowed_parameters(kmax)]
            why = (f"{', '.join(forbidden)} not allowed by the point group {first.name}"
                   if forbidden else f"the values break a relation of the point group "
                   f"({_GroupForm(first, kmax).problem(field)}, cm^-1, starkfield convention)")
            angle = None if near else next((a for a in _turns(field) for c in candidates
                                           if _allows(c, _turned(field, a), kmax)), None)
            if angle is not None:
                why += (f"; the set does fit {first.name} if {_turn_words(angle)}: give the values "
                        "in the axes of the group")
            elif near:
                why += f"; they are {_rounding(near, given_as, kmax)}"
            raise ValueError(f"{why}. Check the group and the axes of the source, or leave the "
                             "group out to find the highest one that allows the set")
        if added := [n for n in filled if n not in field]:
            notes.append(f"{', '.join(added)} are tied by {chosen.name} and were filled in.")
        field = filled
        if chosen.setting:
            notes.append(f"{chosen.name} in the setting {chosen.setting!r}: the values fit these "
                         "axes (see starkfield.symmetry).")

    free = chosen.free_parameters(kmax)
    notes.append(f"The published values are the start of a fit: free are {', '.join(free)}. To "
                 "hold a value, fix that parameter (in a problem file: take its name out of "
                 "'free').")
    if zero := [n for n in free if not field.get(n)]:
        notes.append(f"{', '.join(zero)} {'starts' if len(zero) == 1 else 'start'} at 0: no "
                     "other value was given.")
    if turning := _turning(chosen, kmax):
        notes.append(f"Some free values ({', '.join(turning)}) only fix axes that symmetry "
                     "leaves open: levels and powder data cannot determine all the free values.")
    source, note = _free_ion(ion, basis, free_values)
    problem = Problem(ion=ion, basis=basis, group=_kept(group, chosen), setting=chosen.setting,
                      free_ion=source, free=list(free),
                      parameters={**free_values, **{n: float(field.get(n, 0.0)) for n in free}})
    return Prepared(problem, [*notes, *([note] if note else [])])


# ---------------------------------------------------------------- from observed levels

def _entry(level, where: str):
    """A level as a number, None or a dict, as problem files hold it."""
    from .fit.levels import Level
    if isinstance(level, Level):
        level = {k: v for k, v in asdict(level).items() if v is not None}
    if isinstance(level, Mapping):
        out = dict(level)
        for key in ("energy", "sigma"):
            if out.get(key) is not None:
                out[key] = _entry(out[key], where)
        return out
    if level is None or isinstance(level, Real) and math.isnan(level):
        return None
    if not isinstance(level, Real) or isinstance(level, bool) or math.isinf(level):
        raise ValueError(f"cannot read the level {level!r}{where}: give a number, or null for one "
                         "that was not observed")
    return float(level)


def _multiplet(states: Ion, label: str):
    """The free-ion level that a label means: "2H11/2" is the lowest 2H(n)11/2."""
    plain = str(label).replace(" ", "")
    exact = [v for v in states.configuration.levels if v.label == plain]
    short = [v for v in states.configuration.levels
             if v.label.split("(")[0] + v.label.split(")")[-1] == plain]
    if not exact and not short:
        near = [v.label for v in states.configuration.levels if v.label[:2] == plain[:2]]
        raise ValueError(f"{states.name} has no multiplet {label!r}"
                         + (f"; with this S and L there are {', '.join(near)}" if near else
                            ": name the free-ion multiplet, not a state in the crystal field "
                            f"(the ground one is {states.ground.label})"))
    level = (exact or short)[0]
    if level not in states.levels:
        held = ", ".join(v.label for v in states.levels)
        raise ValueError(f"{level.label} is not in the {states.basis} basis of {states.name}, which "
                         f"holds {held} only: give the levels of these, or use the full basis")
    return level


def _count_check(ion: str, label: str, level, energies: list, group: PointGroup | None) -> int:
    """Refuse more levels than the multiplet splits into; return the number it splits into."""
    j = level.J
    kramers = round(2 * j) % 2 == 1
    most = round(j + 0.5) if kramers else round(2 * j + 1)          # without any symmetry
    here = group.stark_count(j) if group else most
    if len(energies) <= here:
        return here
    text = (f"{len(energies)} levels are given for {label} of {ion}, but it splits into at most "
            f"{here}" + (f" in {group.name}" if group else " at zero field"))
    if len(energies) <= most:
        allow = [g for name in HERMANN_MAUGUIN if (g := _variants(name)[0]).stark_count(j)
                 >= len(energies)]
        allow.sort(key=lambda g: -g.order)
        raise ValueError(f"{text}; {len(energies)} need a lower symmetry, for example "
                         f"{', '.join(g.name for g in allow[:4])}")
    text += f"; no point group gives more than {most}"
    if kramers and len(set(energies)) < len(energies):
        text += ". Some energies appear twice: is a doublet listed as two levels?"
    else:
        text += ". Is a line of another site, a phonon sideband or another multiplet among them?"
    raise ValueError(text)


def _as_fit_would(problem: Problem) -> None:
    """Build the fit that ``starkfield fit`` would run, for its checks; nothing is fitted."""
    scalars = Ion(problem.ion, problem.basis).configuration.scalar_names
    trial = problem
    if problem.basis != "multiplet" and not problem.free_ion and "zeta" not in problem.parameters:
        # no literature set: any free-ion values give the same multiplets to check against
        guess = {"F2": 60000.0, "F4": 45000.0, "F6": 30000.0, "zeta": 500.0}
        trial = replace(problem, parameters=problem.parameters
                        | {n: v for n, v in guess.items() if n in scalars})
    try:
        trial.data_fit()
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"starkfield fit would refuse these levels: {error}") from None


def _add_levels(problem: Problem, levels, unit: str) -> tuple[int, list[str]]:
    """Put observed levels into ``problem`` and return (number of energies, notes). Levels that
    ``starkfield fit`` would refuse are refused here."""
    scale = unit_factor(unit, "cm^-1")
    states = Ion(problem.ion, problem.basis)
    group = problem.hamiltonian.group
    named = isinstance(levels, Mapping)
    out, seen, energies_at_zero, count, has_g, complete = {}, set(), [], 0, False, 0
    for label, entries in levels.items() if named else [(None, levels)]:
        where = f" of {label}" if named else ""
        if isinstance(entries, (str, Real, Mapping)) or not hasattr(entries, "__iter__"):
            raise ValueError(f"the levels{where} must be a list of energies, not {entries!r}")
        out[label] = [_scaled_level(_entry(x, where), scale) for x in entries]
        has_g |= any(isinstance(x, dict) and x.get("g") is not None for x in out[label])
        energies = [x["energy"] if isinstance(x, dict) else x for x in out[label]]
        energies = [e for e in energies if e is not None]
        count += len(energies)
        if 0.0 in energies:
            energies_at_zero.append(label)
        level = _multiplet(states, label) if named else None
        if level is None and problem.basis == "multiplet":
            level = states.levels[0]                                # there is no other one
        if level is not None:
            if level.label in seen:
                raise ValueError(f"the multiplet {level.label} is given twice")
            seen.add(level.label)
            most = _count_check(problem.ion, level.label, level, energies, group)
            if level.label == states.ground.label and len(energies) == most:
                complete = most
    if not count:
        raise ValueError("no observed level is given")
    if len(energies_at_zero) > 1:
        raise ValueError("Several multiplets have a level at 0, and a fit counts all energies from "
                         "one zero. Give them from the lowest level of the ion, with only that one "
                         "as 0. If each is counted from its own lowest level, write the project "
                         "without these levels and add them there with 'offset' set to "
                         "'multiplet'.")
    if complete and not energies_at_zero:
        raise ValueError(f"all {complete} levels of the ground multiplet are given and none of "
                         "them is 0: a fit counts energies from the lowest level. Give them above "
                         "that level, with it as 0.")
    if count == 1 and energies_at_zero and not has_g:
        raise ValueError("a single level at 0 only sets the zero: give at least one more level, or "
                         "a g value")
    problem.levels = out if named else out[None]
    _as_fit_would(problem)
    notes = [f"{count} level energies read in {unit}."]
    if not named:
        notes.append("No multiplet is named, so the number of levels was not checked: write them "
                     "as multiplet: energies, for example '4I15/2: 0 38 41'.")
    if len(seen) > 1:
        notes.append("Levels of several multiplets: their centres depend on the free-ion "
                     "parameters; add F2, F4, F6 and zeta to 'free' if the centres do not fit.")
    return count, notes


def from_levels(ion: str, levels, *, group: str | None = None, unit: str,
                basis: str = "full") -> Prepared:
    """A project from observed levels.

    levels : {"4I15/2": [0, 38, 41, None], ...} or a list of energies; an entry may be a dict with
    energy, sigma, irrep, g, g_sigma. group : point group of the site; it limits the number of
    levels of each multiplet. unit : cm^-1, meV, K, GHz or THz. basis : "full", "term" or
    "multiplet" (the levels of the ground multiplet alone).

    All crystal-field parameters of the group are free, without start values.
    """
    ion = _ion(ion)
    chosen = _asked(group)[0] if group is not None else None
    free = (chosen or PointGroup("C1")).free_parameters(_kmax(ion))
    Ion(ion, basis)                                                 # says if there is no such
    source, note = _free_ion(ion, basis, {})
    problem = Problem(ion=ion, basis=basis, group=chosen and _kept(group, chosen),
                      setting=chosen and chosen.setting,
                      free_ion=source, parameters=dict.fromkeys(free), free=list(free))
    count, notes = _add_levels(problem, levels, unit)
    if chosen is None:
        notes.append(f"No point group is given: all {len(free)} crystal-field parameters are free, "
                     "which levels alone rarely determine. Give the group of the site.")
    else:
        notes.append(f"Point group {chosen.name}: free are {', '.join(free)}, without start "
                     "values.")
    if count <= len(free):
        notes.append(f"{count} energies, one of which only sets the zero, cannot determine "
                     f"{len(free)} parameters.")
    return Prepared(problem, [*notes, *([note] if note else [])])
