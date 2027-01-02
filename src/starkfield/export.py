# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Hamiltonians as plain data: matrices for other programs, and single elements as formulas.

``Hamiltonian.export(path)`` writes the matrices of H = sum_p p O_p, one sparse matrix O_p per
independent parameter, those of L and S for the Zeeman term, the basis and the conventions. The
suffix of the path selects the format:

``.npz``  numpy arrays ``<name>.row``, ``<name>.col``, ``<name>.value`` for every matrix,
          ``basis.level``, ``basis.S``, ``basis.L``, ``basis.J``, ``basis.M`` for the states, and
          the JSON text ``info`` with all the rest. No pickled objects.
``.h5``   HDF5 with the same names and arrays, if h5py is installed (``pip install
          ".[hdf5]"``).
``.json`` one object with the keys of ``info`` and, besides them, ``basis`` and ``matrices``:
          ``{"B20": {"row": [...], "col": [...], "re": [...]}, ...}``, plus ``"im"`` if the
          matrix is complex. Any JSON reader opens it, such as Import in Mathematica,
          jsondecode in Matlab and the package JSON in Julia.

An existing file is kept, and ``FileExistsError`` raised, unless ``overwrite=True``.

Two functions hand a spin system to another program: :func:`to_qutip` to QuTiP and
:func:`write_easyspin` to EasySpin.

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
import re
import sys
import tempfile
from contextlib import contextmanager
from decimal import ROUND_CEILING, ROUND_FLOOR, Context
from fractions import Fraction
from math import isqrt, pi, prod, sqrt
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import sparse

from ._citation import MARK, MARKED
from .constants import G_S, MU_B
from .symmetry import parse_param

log = logging.getLogger(__name__)

__all__ = ["MatrixElement", "exact_root", "write_matrices", "matrix_element", "replacing",
           "to_qutip", "write_easyspin"]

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
    info = {"format": "starkfield matrices 1", **MARKED, "ion": ion.name, "l": int(ion.l),
            "n": int(ion.n),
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
    sys.audit("starkfield.h5py", str(path), "w")          # opened in C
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


# ---------------------------------------------------------------- QuTiP

def to_qutip(system, dims=None):
    """(H0, [H1x, H1y, H1z], H2) of a spin system as QuTiP ``Qobj``, in rad/s.

    ``system`` is a :class:`~starkfield.hyperfine.SpinSystem` or a
    :class:`~starkfield.hyperfine.SpinHamiltonian`. H(B) = H0 + sum_a B_a H1[a]
    + sum_ab B_a B_b H2[a][b] with B in tesla; H2 is None if there is no quadratic term. With
    hbar = 1, as the solvers of QuTiP have it, times are in seconds. A static field Bz and a drive
    along x are written::

        H = [H0 + Bz * H1[2], [H1[0], lambda t: b1 * np.cos(2 * np.pi * f * t)]]    # b1 T, f Hz
        qutip.sesolve(H, psi0, np.linspace(0, 1e-5, 101),
                      options={"nsteps": 10**8, "atol": 1e-10, "rtol": 1e-9})

    (``nsteps``, the most steps between two times, is by default too small for microseconds of
    GHz levels, and its default tolerances miss populations by per cent. With a quadratic term
    add ``H2[a][b]`` with the product of the two fields.)

    **The order of the states is reversed** against the matrices of this package, which have m
    ascending: QuTiP has m descending. A state ``psi`` of ours is ``psi[::-1]`` here, and a
    dipole matrix ``D`` between the states of two systems is ``D[::-1, ::-1]``.

    ``dims`` : sizes of the tensor factors of a SpinSystem, electron first; it does not record
    them, so without them it is one factor. A SpinHamiltonian has its own, and with them the
    operators of QuTiP are (I the nuclear spin, n = 2I + 1):

    - doublet with a nucleus, ``[2, n]``: I_x = ``qutip.tensor(qutip.qeye(2), qutip.jmat(I, "x"))``,
      S_x = ``qutip.tensor(qutip.jmat(0.5, "x"), qutip.qeye(n))``;
    - singlet, ``[n]``: I_x = ``qutip.jmat(I, "x")``; there is no S;
    - doublet without nuclear spin, ``[2]``: S_x = ``qutip.jmat(0.5, "x")``; there is no I.

    A system from tensors takes the same ``dims`` and operators. In one from a crystal field the
    first factor is crystal-field states, m of them: with ``dims=[m, n]`` only the nuclear
    operators mean something, I_x = ``qutip.tensor(qutip.qeye(m), qutip.jmat(I, "x"))``.
    Sparse matrices become dense.

    QuTiP is needed (``pip install qutip``).
    """
    try:
        import qutip
    except ImportError as error:
        raise ImportError("to_qutip needs the package QuTiP: pip install qutip") from error
    from .hyperfine import SpinHamiltonian
    if isinstance(system, SpinHamiltonian):
        if dims is not None:
            raise ValueError("a SpinHamiltonian has its own dims: leave dims out")
        sizes = (1 if system.g is None else 2, round(2 * system.I) + 1)
        dims = [n for n in sizes if n > 1] or [1]           # a factor of one state fits no operator
        system = system.system()
    if system._near is not None:
        log.warning("to_qutip: %s", _second_order(system._near))
    dims = [system.dim] if dims is None else [int(n) for n in dims]
    if prod(dims) != system.dim:
        raise ValueError(f"dims {dims} do not multiply to the {system.dim} states of the system")

    def qobj(matrix):
        matrix = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        matrix = matrix[::-1, ::-1]                 # exactly Hermitian, or QuTiP's isherm says no
        # the half of the Hermitian part times 2 pi 10^9 (rad/s per GHz) is 1e9 pi
        return qutip.Qobj(1e9 * pi * (matrix + matrix.conj().T), dims=[dims, dims])

    h2 = None
    if system.H2 is not None and np.any(system.H2):
        h2 = [[qobj(m) for m in row] for row in system.H2]
    return qobj(system.H0), [qobj(m) for m in system.H1], h2


# ---------------------------------------------------------------- EasySpin

# EasySpin knows a nucleus by its name only (it gives the spin I); one isotope for each spin.
_STAND_IN = {0.5: "171Yb", 1: "2H", 1.5: "159Tb", 2: "36Cl", 2.5: "141Pr", 3: "10B",
             3.5: "167Er", 4: "40K", 4.5: "93Nb", 5: "138La", 6: "50V", 7: "176Lu", 9: "180Ta"}


def _matlab(matrix) -> str:
    return "[" + "; ".join(" ".join(f"{x + 0.0:.15g}" for x in row) for row in matrix) + "]"


def _round(x: float, rounding=ROUND_CEILING) -> str:
    """3 digits, rounded up: a limit must not come out too low."""
    return f"{float(Context(prec=3, rounding=rounding).create_decimal_from_float(float(x))):.3g}"


def _limits(at_01: float, at_1: float) -> str:          # GHz
    return f"at most {_round(1e3 * at_01)} MHz at 0.1 T, {_round(1e3 * at_1)} MHz at 1 T"


def _second_order(near) -> str:
    """How far second order in the crystal field, which left levels out, can be trusted."""
    safe = near.safe
    if safe < 0:
        return "second order in the crystal field: not below 10 MHz even at 0 T (estimate)"
    return (f"second order in the crystal field: error estimated (no limit) below 10 MHz up to "
            f"{_round(safe, ROUND_FLOOR)} T; above that no number here covers it")


def _left_out_terms(h) -> list[str]:
    """One sentence for each term that EasySpin cannot hold, with an upper limit on what it does to
    any level: no level moves by more than the largest eigenvalue of the term (Weyl)."""
    from .hyperfine import _rank_operators, _spin
    out = []

    def quadratic(name, size):                    # size in GHz/T^2
        if size > 1e-9:
            out.append(f"{name}: {_limits(size / 100, size)}")

    def static(name, matrix):                     # GHz
        size = np.linalg.norm(matrix, 2)
        if size > 1e-9:
            out.append(f"{name}: at most {_round(1e3 * size)} MHz at any field")

    def norm(tensor):                             # max |n.T.n| over unit vectors n
        return np.linalg.norm((tensor + tensor.T) / 2, 2)

    quadratic("quadratic Zeeman shift B.X.B (all levels alike)", norm(h.quadratic))
    if h.quadratic_spin is not None:              # |v.S| = |v|/2, v_c = B.Y_c.B
        quadratic("quadratic Zeeman splitting B.Y.B.S",
                  np.linalg.norm([norm(h.quadratic_spin[:, :, c]) for c in range(3)]) / 2)
    if h.octupole is not None:
        ops = _rank_operators(h.I, 3)
        static("term of rank 3 in I (octupole)",
               sum(np.kron(s, np.tensordot(row, ops, 1))
                   for s, row in zip(_spin(0.5), h.octupole)))
    if h.hexadecapole is not None:
        static("term of rank 4 in I (hexadecapole)",
               np.tensordot(h.hexadecapole, _rank_operators(h.I, 4), 1))
    return out


def write_easyspin(h, path: str | Path, overwrite: bool = False) -> None:
    """Write a :class:`~starkfield.hyperfine.SpinHamiltonian` as a MATLAB script that defines the
    EasySpin spin system ``Sys``: ``H = ham(Sys, B)`` then is H/h in MHz, B in mT.

    g, A, Q and the nuclear g tensor are full 3 x 3 matrices. EasySpin writes S.A.I, so its A is
    the transpose of ours. The nuclear g tensor goes into ``Sys.sigma`` (EasySpin 6.0 or later).
    ``splitting`` D.S of a pair goes into ``Sys.B1``. A singlet becomes S = 1/2 with g = A = 0,
    which shows every level twice. EasySpin has no place for the quadratic Zeeman terms and the
    terms of rank 3 and 4 in I: they are named, with upper limits on their effect on the levels, in
    a warning and in the file. The limits are relative to ``h``; for one from a crystal field its
    ``residual``, the reach of second order and a missing lattice part of Q are stated too.

    The file name must be one that MATLAB can run (letters, digits, _). An existing file is kept
    unless ``overwrite=True``. See https://easyspin.org/easyspin/documentation/.

    >>> from starkfield import library                                    # doctest: +SKIP
    >>> write_easyspin(library.load("yb171-yvo4-z1-ruskuc2021").spin_hamiltonian(),
    ...                "yb.m")                                            # doctest: +SKIP
    """
    from .hyperfine import SpinHamiltonian
    path = Path(path)
    if not isinstance(h, SpinHamiltonian):
        raise ValueError(f"write_easyspin takes a SpinHamiltonian, not a {type(h).__name__}: "
                         "SpinHamiltonian.from_tensors makes one from tensors")
    if path.suffix != ".m":
        raise ValueError(f"the file name must end in .m, not {path.name!r}")
    keywords = ("break case catch classdef continue else elseif end for function global if "
                "otherwise parfor persistent return spmd switch try while").split()
    if not re.fullmatch(r"[A-Za-z]\w{0,62}", path.stem, re.ASCII) or path.stem in keywords:
        name = re.sub(r"\W", "_", path.stem, flags=re.ASCII)
        if not name[:1].isalpha() or name in keywords:
            name = "sys_" + name
        raise ValueError(f"MATLAB cannot run a script named {path.name!r}: use letters, digits "
                         f"and _, a letter first, such as '{name[:63]}.m'")
    if h.I and h.I not in _STAND_IN:
        raise ValueError(f"EasySpin has no isotope with the nuclear spin {h.I:g}")
    zero = np.zeros((3, 3))
    left_out = _left_out_terms(h)
    lines = ["% EasySpin spin system written by starkfield: H = ham(Sys, B) is H/h in MHz, B in mT.",
             f"% {MARK}",
             "% Axes: B, I and the first index of g and of gn are those of the tensors (crystal-field",
             "% axes); S is the effective spin, in its own axes. EasySpin writes S.A.I, so Sys.A is",
             "% the transpose of the A of starkfield (I.A.S). Needs EasySpin 6.0 or later.",
             "Sys = struct();",
             "Sys.S = 1/2;"]
    if h.g is None:
        lines.append("% A singlet: S is a dummy with g = A = 0, so every level appears twice.")
    lines.append(f"Sys.g = {_matlab(zero if h.g is None else h.g)};")
    if h.g is not None and np.abs(h.splitting).max() > 1e-12:
        x, y, z = 1e3 * h.splitting
        lines += ["% D.S, as Stevens operators of rank 1, in the order S_x, S_z, S_y",
                  f"Sys.B1 = {_matlab([[x, z, y]])};"]
    if h.I:
        name = _STAND_IN[h.I]
        lines += [f"Sys.Nucs = '{name}';   % stands for the spin I = {h.I:g} only",
                  f"Sys.A = {_matlab(zero if h.A is None else 1e3 * h.A.T)};",
                  f"Sys.Q = {_matlab(1e3 * h.Q)};",
                  f"gn = {_matlab(h.g_n)};   % nuclear g tensor, H = -mu_N B.gn.I",
                  f"[~, gn0] = nucdata('{name}');",
                  "Sys.sigma = gn / gn0;"]
    notes = [f"not in the file, {sentence}" for sentence in left_out]
    if h.residual is not None:                  # largest component: sqrt 3 and 3 cover any B
        static, slope, curve = h.residual
        at = [static + sqrt(3) * slope * b + 3 * curve * b**2 for b in (0.1, 1.0)]
        notes.append(f"spin Hamiltonian against second order (residual {1e3 * static:.3g} MHz, "
                     f"{1e3 * slope:.3g} MHz/T, {1e3 * curve:.3g} MHz/T^2): {_limits(*at)}")
    if h.near is not None:
        notes.append(_second_order(h.near))
    if h.open_shell_only:
        notes.append("Q has the open shell only, not the lattice part: even its sign can be wrong")
    if notes:
        second = ""
        if h.near is not None:
            second = (", plus the 10 MHz estimated for second order" if h.near.safe >= 0 else
                      "; the error of second order, not bounded here, comes on top")
        lines += [f"% How far to trust the levels. The limits below add up{second}.",
                  "% Each holds for every level, relative to this spin Hamiltonian (the residual: to",
                  "% second order, a common shift apart).",
                  *(f"%   {note}" for note in notes)]
    with replacing(path, overwrite) as part:
        part.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    if notes:
        log.warning("%s, how far to trust its levels: %s", path.name, "; ".join(notes))
