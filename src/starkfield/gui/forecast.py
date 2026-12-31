# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""What the prediction page asks for, without any drawing: no Qt here.

Which conditions each quantity of :func:`starkfield.predict.predict` takes, their start values,
and the reading of what the user typed into the arguments of that function. Nothing is predicted
here; a condition that is wrong or missing is left to ``predict``, whose sentence the page shows.
"""
from __future__ import annotations

from collections.abc import Mapping

from ..cli import _values
from ..field import unit_factor

__all__ = ["USES", "LABELS", "CHOICES", "UNIT_CHOICES", "entries", "arguments", "start_values",
           "unit_of"]

_THERMAL = ("chi", "chiT", "inverse_chi", "heat_capacity")

#: quantity -> the conditions that it uses, in the order of the entries. That of predict: a
#: condition that no quantity asked for uses is refused there
USES = {
    "levels": ("unit",),
    "magnetization": ("B", "T", "direction"),
    **dict.fromkeys(_THERMAL, ("T", "field", "direction")),
    "neutron": ("T", "resolution", "window", "gamma", "Ei", "Q", "direction", "unit"),
    "absorption": ("T", "window", "resolution", "gamma", "intensity", "pol", "unit"),
    "emission": ("upper", "T", "window", "resolution", "gamma", "intensity", "pol", "unit"),
    "lines": ("B", "direction", "window", "unit"),
    "epr": ("frequency", "T", "plane", "angles", "direction", "b_max"),
}

#: condition -> (label, what to type); "{unit}" is the unit of the energies
LABELS = {
    "T": ("Temperature (K)", "One or several, as 2, 10, 20 or 2:300:2 (from, to, step)"),
    "B": ("Field values (T)", "In tesla, as 0, 1, 5 or 0:7:0.1 (from, to, step)"),
    "field": ("Applied field (T)", "One field in tesla; empty: zero field"),
    "direction": ("Direction of the field", "x, y or z, or three numbers as 1,1,0; several "
                  "separated by ';'. Empty: a powder, where the quantity has one"),
    "window": ("Energy window ({unit})", "Lowest and highest energy, as 100, 900"),
    "resolution": ("Resolution, FWHM ({unit})", "Gaussian full width at half maximum"),
    "gamma": ("Lorentzian width ({unit})", "Full width at half maximum; empty: none"),
    "Ei": ("Incident energy Ei ({unit})", "Empty: not restricted by an incident energy"),
    "Q": ("|Q| (1/angstrom)", "One value, or lowest and highest as 0, 3; empty: 0"),
    "upper": ("Emitting multiplet", "The multiplet that emits, as 2F5/2"),
    "intensity": ("Intensity parameters (cm)", "As A2_0 = 1e-9; A4_2 = 2e-10. Needed unless the "
                  "site has inversion symmetry: line strengths do not follow from the levels"),
    "pol": ("Polarisation", "Of the light"),
    "frequency": ("Frequency (GHz)", "The microwave frequency"),
    "plane": ("Plane of rotation", "Two axes of the crystal, as z, x; or leave empty and give "
              "directions"),
    "angles": ("Angles (degrees)", "From the first axis of the plane; empty: 0 to 180 in steps "
               "of 10"),
    "b_max": ("Largest field (T)", "Fields above this are not searched"),
    "unit": ("Unit of the energies", "Of the energies typed here and shown"),
}
#: conditions that are chosen from a list
CHOICES = ("pol", "unit", "upper")
UNIT_CHOICES = ("cm^-1", "meV", "GHz", "THz", "K")

_WINDOW_MARGIN = 50.0       # cm^-1 around the lines of a proposed window
_RESOLUTION = {"neutron": ("meV", 1.0), "absorption": ("cm^-1", 2.0), "emission": ("cm^-1", 2.0)}


def unit_of(quantity: str, typed: Mapping) -> str:
    """The unit of the energies of a quantity: as chosen, else that of predict."""
    return typed.get("unit") or ("meV" if quantity == "neutron" else "cm^-1")


def entries(quantity: str, typed: Mapping) -> list[tuple[str, str, str]]:
    """[(condition, label, tip)] of the entries that the quantity uses."""
    unit = unit_of(quantity, typed)
    out = []
    for key in USES[quantity]:
        label, tip = LABELS[key]
        if key == "T" and quantity in _THERMAL:
            label = "Temperatures (K), the axis"
        if key == "T" and quantity == "epr":
            tip = "One temperature"
        if key == "direction" and quantity == "neutron":      # that of Q, not of a field
            label, tip = "Direction of Q", ("x, y or z, or three numbers as 1,1,0, in the "
                                            "crystal axes; several separated by ';'. Empty: a "
                                            "powder")
        out.append((key, label.format(unit=unit), tip))
    return out


def _round(x: float) -> str:
    return f"{x:.6g}"


#: conditions whose numbers are in the unit of the energies
IN_UNIT = ("window", "resolution", "gamma", "Ei")


def converted(typed: Mapping, old: str, new: str) -> dict:
    """The typed conditions after a change of the unit of the energies from ``old`` to ``new``:
    their numbers are converted, so that they mean the same. An entry that cannot be read stays
    as typed (predict refuses it)."""
    out = dict(typed)
    for key in IN_UNIT:
        if key in out:
            try:
                numbers = [float(part) for part in str(out[key]).split(",")]
            except ValueError:
                continue
            out[key] = ", ".join(_round(x * unit_factor(old, new)) for x in numbers)
    return out


def start_values(quantity: str, typed: Mapping, temperature: float | None,
                 multiplets: list[tuple[str, float, float]]) -> dict[str, str]:
    """{condition: text} that an entry holds before the user types. ``temperature``: that of the
    project. ``multiplets``: (label, lowest, highest energy in cm^-1) of the calculated levels,
    the ground multiplet first; [] where they cannot be calculated."""
    out: dict[str, str] = {}
    uses = USES[quantity]
    unit = unit_of(quantity, typed)
    factor = unit_factor("cm^-1", unit)
    if "T" in uses:
        if quantity in _THERMAL:
            out["T"] = "2:300:2"
        elif temperature is not None:
            out["T"] = _round(temperature)
        else:
            out["T"] = {"magnetization": "2", "epr": "5"}.get(quantity, "5")
    if quantity == "magnetization":
        out["B"] = "0:7:0.1"
    if quantity == "lines":
        out |= {"B": "0:7:0.25", "direction": "z"}
    if quantity == "epr":
        out |= {"frequency": "9.5", "b_max": "2"}
        if not typed.get("direction", "").strip():
            out["plane"] = "z, x"
    if quantity in _RESOLUTION:
        of, value = _RESOLUTION[quantity]
        out["resolution"] = _round(float(f"{value * unit_factor(of, unit):.2g}"))
    if quantity in ("absorption", "emission") and len(multiplets) > 1:
        (_, low0, high0), *others = multiplets
        upper = typed.get("upper") or others[0][0]
        found = next((m for m in multiplets if m[0] == upper), None)
        if quantity == "emission":
            out["upper"] = upper
        else:
            found = others[0]
        if found is not None and found[0] != multiplets[0][0]:
            _, low, high = found
            out["window"] = (f"{(low - high0 - _WINDOW_MARGIN) * factor:.0f}, "
                             f"{(high - low0 + _WINDOW_MARGIN) * factor:.0f}")
    return out


def _items(text: str) -> list[str]:
    """Directions or axes, separated by ";"; "x, z" is two of them."""
    out: list[str] = []
    for part in text.split(";"):
        words = [w.strip() for w in part.split(",")]
        if len(words) > 1 and all(w.lower() in ("x", "y", "z") for w in words):
            out += [w.lower() for w in words]
        elif part.strip():
            out.append(part.strip().lower() if part.strip().lower() in "xyz" else part.strip())
    return out


def arguments(quantity: str, texts: Mapping, named) -> dict:
    """The arguments of predict from the texts of the entries; those left empty are left out.
    ``named``: the reader of "name = value" lines. ValueError says what cannot be read."""
    out: dict = {}
    for key in USES[quantity]:
        text = str(texts.get(key) or "").strip()
        if not text:
            continue
        label = LABELS[key][0].format(unit=unit_of(quantity, texts))
        if key in ("unit", "upper"):
            out[key] = text
        elif key == "pol":
            if text != "isotropic":
                out[key] = text
        elif key == "direction":
            out[key] = _items(text)
        elif key == "plane":
            out[key] = tuple(_items(text))
        elif key == "intensity":
            out[key] = named(text.replace(";", "\n"), label, "A2_0 = 1e-9")
        else:
            out[key] = _values(text, label)
    return out
