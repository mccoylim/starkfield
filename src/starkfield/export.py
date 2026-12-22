"""Hamiltonians as plain data: matrices for other programs, and single elements as formulas.

``Hamiltonian.export(path)`` writes the matrices of H = sum_p p O_p, one sparse matrix O_p per
independent parameter, those of L and S for the Zeeman term, the basis and the conventions. The
suffix of the path selects the format:

``.npz``  numpy arrays ``<name>.row``, ``<name>.col``, ``<name>.value`` for every matrix,
          ``basis.level``, ``basis.S``, ``basis.L``, ``basis.J``, ``basis.M`` for the states, and
          the JSON text ``info`` with all the rest. No pickled objects.
``.h5``   HDF5 with the same names and arrays, if h5py is installed (``pip install
          starkfield[hdf5]``).
``.json`` one object with the keys of ``info`` and, besides them, ``basis`` and ``matrices``:
          ``{"B20": {"row": [...], "col": [...], "re": [...]}, ...}``, plus ``"im"`` if the
          matrix is complex. Any JSON reader opens it, such as Import in Mathematica,
          jsondecode in Matlab and the package JSON in Julia.

An existing file is kept, and ``FileExistsError`` raised, unless ``overwrite=True``.

All non-zero elements are stored, both triangles. Row and column numbers start at 0: add 1 in
Mathematica, Matlab and Julia. For example in Mathematica, with d = Import["er.json", "RawJSON"]:

    m = d["matrices", "B20"]; SparseArray[Transpose[{m["row"], m["col"]} + 1] -> m["re"], d["dim"]]

Sizes with all parameters: Er3+ (364 states) 1 MB as npz, 8 MB as json; Tb3+ (3003 states) 44 MB and
340 MB. An :class:`~starkfield.ion.Ion` with ``basis="term"`` or ``"multiplet"``, or ``params``,
makes the file smaller. ``Hamiltonian(truncate=...)`` does not: the truncation is a step of the
solver that depends on the parameters, so the file holds the matrices of the whole basis, and says
so.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from contextlib import contextmanager
from fractions import Fraction
from math import isqrt
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .constants import G_S, MU_B
from .symmetry import parse_param

log = logging.getLogger(__name__)

__all__ = ["MatrixElement", "exact_root", "write_matrices", "matrix_element", "replacing"]

_ANGULAR = ("Lx", "Ly", "Lz", "Sx", "Sy", "Sz")
CONVENTIONS = {
    "hamiltonian": "H = sum_p p O_p + mu_B B.(k L + g_s S); O_p = matrices[p] for p in names, p in "
                   "cm^-1; L and S are the matrices in angular_momentum, B in tesla; k is the "
                   "orbital reduction factor, 1 unless chosen otherwise",
    "alternatives": "names holds every operator the package knows, not one set to be used "
                    "together: M0 = M0_soo + M0_ss (spin-other-orbit and spin-spin), also for M2 "
                    "and M4; M0_cw ... P6_cw are the older tables with known errors, to be used "
                    "instead of M0 ... P6 with parameters fitted with them; T2 = T2p + (n-2) "
                    "e3/(70 sqrt 2) up to a constant, use one of the two; T11 ... T19 complete the "
                    "orthogonal three-body operators and are absent from most published fits",
    "more_than_half_full": "for n > 2l+1 the matrices already contain the sign changes of the "
                           "conjugate shell: enter the parameters of the ion as published",
    "repeated_terms": "terms of equal S L are numbered 1, 2, ... by rising seniority, then (W), "
                      "then (U), listed in terms; pairs with equal (W)(U) are separated by U^5, a "
                      "choice of this package",
    "truncate": "a truncation energy (cm^-1) set in the Hamiltonian is not applied to the matrices",
    "crystal_field": "sum_k sum_{q=-k..k} B^k_q C^k_q, B^k_-q = (-1)^q conj(B^k_q), C^k_q = "
                     "sqrt(4 pi/(2k+1)) Y_kq; Bkq is the real and Bkqi the imaginary part of B^k_q",
    "states": "|alpha S L J M> with L S coupled in the order S, L -> J; Condon-Shortley phases; "
              "M ascending within a level",
    "ties": "parameters fixed by the point group; their operators are already included in the "
            "matrices of the independent parameters",
}


def _independent(h) -> list[str]:
    """Independent parameters in a fixed order: free ion, B^k_q, then the extra operators."""
    field = sorted((n for n in h._allowed if n not in h._ties and n not in h._extra),
                   key=parse_param)
    return [*h.ion.configuration.scalar_names, *field, *h._extra]


@contextmanager
def replacing(path: str | Path, overwrite: bool = False):
    """Yield a temporary path that takes the place of ``path`` if the block succeeds.

    An existing file raises ``FileExistsError`` unless ``overwrite``. A failure leaves it as it was.
    Every file of :meth:`~starkfield.hamiltonian.Hamiltonian.export` and :mod:`starkfield.io` is
    written through this.
    """
    path = Path(path)
    if not overwrite:
        open(path, "xb").close()                # claims the name, also against other processes
    try:
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".tmp-",
                                         ignore_cleanup_errors=True) as folder:
            part = Path(folder) / path.name     # the same suffix: numpy would add one
            yield part
            os.replace(part, path)
        if os.path.exists(folder):
            log.warning("could not remove the temporary folder %s", folder)
    except BaseException as error:
        if not overwrite and path.exists() and not path.stat().st_size:
            path.unlink()                       # still the empty file from above
        if isinstance(error, OSError) and error.errno:  # name the file, not the temporary one
            raise OSError(error.errno, error.strerror, str(path)) from None
        raise


def write_matrices(h, path: str | Path, params=None, overwrite: bool = False) -> None:
    """See :meth:`starkfield.hamiltonian.Hamiltonian.export`."""
    path = Path(path)
    if path.suffix not in _WRITERS:
        raise ValueError(f"the file name must end in .npz, .h5 or .json, not {path.name!r}")
    values = None if params is None else h.resolve(params)
    ion = h.ion
    names = _independent(h) if values is None else [n for n in _independent(h) if n in values]
    operators = {n: h.operator(n) for n in names} | {n: ion.operator(n) for n in _ANGULAR}
    terms = {v.term.label: {"seniority": v.term.seniority, "W": v.term.W, "U": v.term.U}
             for v in ion.levels}
    info = {"format": "starkfield matrices 1", "ion": ion.name, "l": int(ion.l), "n": int(ion.n),
            "basis_set": ion.basis, "group": h.group.name if h.group else None, "dim": ion.dim,
            "index_base": 0, "unit": "cm^-1", "mu_B": MU_B, "g_s": G_S, "conventions": CONVENTIONS,
            "terms": terms,
            "truncate": None if h.truncate is None else float(h.truncate), "ties": h._ties,
            "names": names,
            "angular_momentum": _ANGULAR, "values": values}
    levels = [ion.levels[i] for i in ion.level_index]
    basis = {"level": ion.labels, "S": [v.S for v in levels], "L": [v.L for v in levels],
             "J": ion.J.tolist(), "M": ion.M.tolist()}
    with replacing(path, overwrite) as part:
        _WRITERS[path.suffix](part, info, basis, operators)


def _arrays(info: dict, basis: dict, operators: dict) -> dict[str, np.ndarray]:
    arrays = {"info": np.array(json.dumps(info))}
    arrays |= {f"basis.{key}": np.array(column) for key, column in basis.items()}
    for name, op in operators.items():
        op = op.tocoo()
        arrays |= {f"{name}.row": op.row, f"{name}.col": op.col, f"{name}.value": op.data}
    return arrays


def _write_npz(path: Path, *content) -> None:
    np.savez_compressed(path, **_arrays(*content))


def _write_h5(path: Path, *content) -> None:
    try:
        import h5py
    except ImportError as error:
        raise ImportError("a .h5 file needs the package h5py; .npz and .json need none") from error
    with h5py.File(path, "w") as out:
        for name, array in _arrays(*content).items():
            if array.dtype.kind == "U":
                array = array.astype(h5py.string_dtype())
            out.create_dataset(name, data=array, compression="gzip" if array.ndim else None)


def _write_json(path: Path, info: dict, basis: dict, operators: dict) -> None:
    """Matrix by matrix, so that the text of a large shell is never held in memory at once."""
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(info)[:-1] + ',\n"basis": ' + json.dumps(basis) + ',\n"matrices": {')
        for i, (name, op) in enumerate(operators.items()):
            op = op.tocoo()
            entry = {"row": op.row.tolist(), "col": op.col.tolist(), "re": op.data.real.tolist()}
            if np.iscomplexobj(op.data):
                entry["im"] = op.data.imag.tolist()
            out.write((",\n" if i else "\n") + json.dumps(name) + ": " + json.dumps(entry))
        out.write("\n}}\n")


_WRITERS = {".npz": _write_npz, ".h5": _write_h5, ".json": _write_json}


class MatrixElement(NamedTuple):
    """One matrix element of H as a linear combination of parameters."""

    text: str
    latex: str


def exact_root(x: float) -> tuple[Fraction, Fraction] | None:
    """(a, r) with |x| = a sqrt(r), a and r rational and r square-free, or None.

    Accepted if x or x^2 equals p/q to a relative 1e-12 with p q <= 1e9. About 0.6e-12 p q of all
    real numbers have such a fraction by accident, so a hit is chance in fewer than 1 case in 1000.

    >>> exact_root(-0.3 * 7 ** 0.5)
    (Fraction(3, 10), Fraction(7, 1))
    """
    for power in (1, 2):
        value = Fraction(abs(x)) ** power
        if not 1e-9 < value < 1e9:
            continue
        near = value.limit_denominator(isqrt(int(10**9 / value)))
        if near and abs(near / value - 1) < 1e-12:
            if power == 1:
                return near, Fraction(1)
            (a, c), (b, d) = _split_square(near.numerator), _split_square(near.denominator)
            return Fraction(a, b), Fraction(c, d)
    return None


def _split_square(n: int) -> tuple[int, int]:
    """(a, c) with n = a^2 c and c square-free."""
    a, c, d = 1, n, 2
    while d * d <= c:
        while c % (d * d) == 0:
            a, c = a * d, c // (d * d)
        d += 1
    return a, c


def _coefficient(x: float) -> tuple[str, str]:
    """|x| as text and LaTeX, "" for 1."""
    root = exact_root(x)
    if root is None:
        text = f"{abs(x):.12g}"
        mantissa, _, power = text.partition("e")
        return text, mantissa + (rf"\times 10^{{{int(power)}}}" if power else "")
    a, r = root
    parts = [(str(a), _fraction(a))] if a != 1 else []
    if r != 1:
        parts.append((f"sqrt({r})", rf"\sqrt{{{_fraction(r)}}}"))
    return "*".join(t for t, _ in parts), "".join(tex for _, tex in parts)


def _fraction(x: Fraction) -> str:
    return str(x) if x.denominator == 1 else rf"\frac{{{x.numerator}}}{{{x.denominator}}}"


def _symbol(name: str) -> str:
    """LaTeX symbol of a parameter."""
    if name in ("zeta", "alpha", "beta", "gamma"):
        return "\\" + name
    if name == "E0":
        return "E_{0}"
    if name[0] == "B":
        k, q, imag = parse_param(name)
        part = r"\mathrm{Im}\," if imag else r"\mathrm{Re}\," if q else ""
        return f"{part}B^{{{k}}}_{{{q}}}"
    stem, _, variant = name.partition("_")
    prime = r"\prime" if stem.endswith("p") else ""
    lower = rf"_{{\mathrm{{{variant}}}}}" if variant else ""
    return f"{stem[0]}^{{{stem[1:].rstrip('p')}{prime}}}{lower}"


def matrix_element(h, i: int, j: int) -> MatrixElement:
    """See :meth:`starkfield.hamiltonian.Hamiltonian.symbolic`."""
    text = latex = ""
    for name in _independent(h):
        extra = name in h._extra
        if not extra and ("_" in name or name == "T2p"):     # other versions of the same operator
            continue
        value = complex(h.operator(name)[i, j])
        for x, unit in ((value.real, ""), (value.imag, "i")):
            if abs(x) < 1e-12:
                continue
            plain, tex = _coefficient(x)
            text += (" - " if x < 0 else " + ") + "*".join(filter(None, (unit, plain, name)))
            factor = unit + tex + r"\," if unit or tex else ""
            symbol = rf"\mathrm{{{name}}}".replace("_", r"\_") if extra else _symbol(name)
            latex += (" - " if x < 0 else " + ") + factor + symbol
    return MatrixElement(*(_tidy(s) for s in (text, latex)))


def _tidy(expression: str) -> str:
    """Drop the leading plus sign, attach a leading minus sign."""
    if not expression:
        return "0"
    return expression[3:] if expression[1] == "+" else "-" + expression[3:]
