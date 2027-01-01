# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The words the window and the report show for names of the code. Only the display: what is stored
in a
project, typed in a file or given on a command line keeps the name of the code."""
from __future__ import annotations

import re

#: recipe steps
STEPS = {
    "crop": "Keep a range", "mask": "Leave out a range",
    "drop_missing": "Leave out rows without a value", "scale": "Multiply a column",
    "shift": "Shift a column", "rebin": "Rebin", "average_repeats": "Average repeated points",
    "subtract": "Subtract a measured file", "baseline": "Subtract a fitted baseline",
    "air_to_vacuum": "Wavelength from air to vacuum", "molar": "Convert to molar units",
    "susceptibility": "Moment to susceptibility", "diamagnetic": "Remove a diamagnetic term",
    "demagnetise": "Correct for demagnetisation",
    "two_theta_to_q": "Scattering angle to |Q|",
}
#: options of steps, and the arguments that a column of a file supplies
ARGUMENTS = {
    "column": "Column", "columns": "Columns", "low": "From", "high": "To", "ranges": "Ranges",
    "rows": "Rows", "factor": "Factor", "offset": "Offset", "unit": "Unit", "error": "Error column",
    "x": "x", "y": "y", "width": "Bin width", "start": "Start", "by": "Separately for",
    "tolerance": "Tolerance", "file": "File", "degree": "Degree", "points": "Points",
    "medium": "Measured in", "ions": "Ions per formula unit", "mass": "Mass",
    "mass_unit": "Unit of the mass", "molar_mass": "Molar mass (g/mol)", "field": "Field",
    "field_unit": "Unit of the field", "chi0": "chi0", "chi0_unit": "Unit of chi0",
    "N": "Demagnetising factor", "system": "Unit system", "correct": "Correct",
    "molar_volume": "Molar volume", "angle": "Angle", "energy": "Energy", "Ei": "Incident energy",
    "Ef": "Final energy", "B": "Field B", "T": "Temperature T", "M": "Moment M",
    "chi": "Susceptibility", "C": "Heat capacity", "sigma": "Sigma", "intensity": "Intensity",
    "signal": "Signal", "Q": "|Q|", "levels": "Levels", "assignment": "Assignment",
    "directions": "Direction of B", "fields": "Field", "nx": "Direction x", "ny": "Direction y",
    "nz": "Direction z",
}
#: kinds of data
KINDS = {
    "levels": "Level energies", "optical-spectrum": "Optical spectrum",
    "neutron-spectrum": "Neutron spectrum", "magnetization": "Magnetisation",
    "susceptibility": "Susceptibility", "heat-capacity": "Heat capacity", "g-values": "g values",
    "resonance-fields": "EPR line fields", "lines": "Line positions", "epr-spectrum": "EPR spectrum",
}
#: the space of states of the ion
BASES = {"full": "all states", "term": "one LS term", "multiplet": "one J multiplet"}
#: methods of the fit
METHODS = (("Multiple starts", "multistart"), ("Local fit from the start values",
           "lm"), ("Differential evolution", "de"), ("Basin hopping", "basinhopping"),
           ("Annealing", "annealing"))
#: parameters of a data set: "<set>.<key>"
_OWN = {"fwhm": "line width", "gamma": "Lorentzian width", "strain": "strain width",
        "elastic_shift": "elastic line shift", "width": "line width", "shift": "line shift"}
_GREEK = {"zeta": "\u03b6", "alpha": "\u03b1", "beta": "\u03b2", "gamma": "\u03b3"}


def step(name: str) -> str:
    return STEPS.get(name, name.replace("_", " "))


def argument(key: str) -> str:
    return ARGUMENTS.get(key, key.replace("_", " "))


def parameter(name: str) -> str:
    """"neutron.fwhm" as "line width (neutron)", "zeta" as its letter; other names as they are."""
    owner, dot, key = name.rpartition(".")
    if not dot:
        return _GREEK.get(name, name)
    if key.startswith("exchange_"):
        key = f"exchange field {key[-2]}, site {key[-1]}"
    return f"{_OWN.get(key, key)} ({owner})"


MINUS = "\u2212"


def minus(text: str) -> str:
    """Negative numbers with the sign U+2212, for display."""
    return re.sub(r"(?<![^\s(\[=])-(?=\s?\.?\d)", MINUS, text)


def sentence(text: str) -> str:
    """The first letter as a capital, unless the text starts with a name: "mh: ...", "a_b ..."."""
    return re.sub(r"^[a-z]+(?=[ ,])", lambda found: found[0].capitalize(), text)


_SYMBOLS = (("cm^-1", "cm\u207b\u00b9"), ("mu_B", "\u03bcB"), ("1/angstrom", "\u00c5\u207b\u00b9"),
            ("angstrom^2", "\u00c5\u00b2"), ("angstrom^-1", "\u00c5\u207b\u00b9"))
#: words of the code in messages, where they are not part of a file name
_WORDS = ((r"\bchi2\b(?![._/\\\\])", "\u03c7\u00b2"),
          (r"\bdof\b(?![._/\\\\])", "degrees of freedom"))


def symbols(text: str) -> str:
    """Units, chi2 and names of the code written as words and symbols, for display only: files and
    keys keep ASCII."""
    for label, code in METHODS:
        text = text.replace(f"method '{code}'", f"method \"{label}\"")
    text = re.sub(r"\b\w+\.(?:fwhm|gamma|strain|width|shift)\b", lambda m: parameter(m[0]), text)
    for typed, shown in _SYMBOLS:
        text = text.replace(typed, shown)
    for typed, shown in _WORDS:
        text = re.sub(typed, shown, text)
    return text


def from_one(text: str) -> str:
    """Solutions of a prediction counted from 1, as on the result page: predict counts from 0."""
    return re.sub(r"\b([Ss]olution) (\d+)\b", lambda m: f"{m[1]} {int(m[2]) + 1}", text)


def curve_styles(columns: int, solutions: int, colours: int,
                 dashes: int) -> dict[tuple[int, int], tuple[int, int]]:
    """{(solution, column): (colour, line style)} of the curves of one table: the colour tells the
    columns apart (the solutions where there is one column), the line style the solutions. No two
    curves look alike while there are enough pairs of the two."""
    out: dict[tuple[int, int], tuple[int, int]] = {}
    used: set[tuple[int, int]] = set()
    for s in range(solutions):
        for j in range(columns):
            colour = (s if columns == 1 else j) % colours
            dash = (s % colours + s // colours if columns == 1
                    else s + solutions * (j // colours)) % dashes
            pairs = ((c, (dash + d) % dashes) for c in (colour, *range(colours))
                     for d in range(dashes))                 # the meant one first
            out[s, j] = next((p for p in pairs if p not in used), (colour, dash))
            used.add(out[s, j])
    return out


def unnamed_note(styles: dict) -> str:
    """The line under a figure that has too many curves for a legend."""
    alike = (" Some curves share colour and line style."
             if len(set(styles.values())) < len(styles) else "")
    return "Too many curves for a legend: the numbers are in the CSV export." + alike


#: words of the package that name an argument or a method -> what the window says
_PLAIN = (("a larger max_seconds", "a longer time limit"), ("larger max_seconds", "longer time limit"),
          ("without chi0=True", "without a constant term"),
          ("max_seconds", "the time limit"), (" (--draws)", ""), ("Numbers: to_csv.",
          "All numbers are in the CSV export."), ("(to_csv has all)", "(the CSV export has all)"),
          ("; it is in .text, not in .columns", ""),                     # where Python keeps it
          ("; the result is for the file as it is now", ""),             # of the set, not a fit
          ("1 other minimum/minima lie ", "1 other minimum lies "),
          ("other minimum/minima", "other minima"))


def plain(note: str) -> str:
    """A message of the package without its pointers to Python attributes ("see .minima")."""
    out = re.sub(r"[;,:] see (\.\w+|meta\[[^\]]*\])", "", note)
    out = re.sub(r"max_seconds=(\d+(?:\.\d+)?)", r"a time limit of \1 s", out)
    out = re.sub(r"(max_seconds, at least \d+)", r"\1 s", out)
    for code, words in _PLAIN:
        out = out.replace(code, words)
    return out


#: quantities of starkfield.predict
QUANTITIES = {
    "levels": "Energy levels and g values", "magnetization": "Magnetisation against field",
    "chi": "Susceptibility against temperature", "chiT": "\u03c7T against temperature",
    "inverse_chi": "Inverse susceptibility against temperature",
    "heat_capacity": "Heat capacity against temperature", "neutron": "Neutron spectrum",
    "absorption": "Absorption spectrum", "emission": "Emission spectrum",
    "lines": "Line positions against field", "epr": "EPR resonance fields",
}
#: polarisations of light in a predicted spectrum
POLARISATIONS = (("isotropic", "isotropic"), ("\u03c0: E along c, k along a", "pi"),
                 ("\u03c3: E across c, k along a", "sigma"),
                 ("\u03b1: E along x, k along c", "alpha"), ("circular +, along z", "+"),
                 ("circular \u2212, along z", "-"))
#: the value axis of a predicted table, by the quantity of predict
AXIS_WORDS = {"magnetization": "magnetisation", "chi": "susceptibility \u03c7", "chiT": "\u03c7T",
              "inverse_chi": "1/\u03c7", "heat_capacity": "heat capacity", "neutron": "intensity",
              "absorption": "cross section", "emission": "emission rate", "lines": "line position",
              "epr": "resonance field"}
