# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""Nuclear data in the joint fit: hyperfine frequencies and spin-Hamiltonian tensors.

Both kinds of this module follow from the effective Hamiltonian of a group of crystal-field levels
times the nuclear states, in which all other levels act in second order, as in
:func:`~starkfield.hyperfine.hyperfine_levels` (``method="second-order"``):

    H = E + sum_t P X_t P K_t + sum_tu P X_t R X_u P K_t K_u,     R = sum_q |q><q|/(E_p - E_q)

(mean of the two E_p of the two states), with the electronic operators X_t (N - kappa S, C^2, the
moment) and the nuclear ones K_t. Energies are counted from the group, so nothing of the size of a
crystal-field energy (1e4 cm^-1) enters a frequency (1e-6 cm^-1). Derivatives with respect to the
crystal field are analytic; H is a polynomial of second order in each constant of the nucleus, for
which a central difference with any step is exact.

**What tensors say.** In H = mu_B B.g.S + I.A.S + I.Q.I - mu_N B.g_n.I of a doublet, a rotation O of
the effective spin, S -> O S, is a change of basis: g O and A O have the levels of g and A. The nine
or eighteen numbers of g and A so hold three that no experiment sees. The others are G = g g^T,
K = A A^T, C = g A^T and one sign: that of the triple products of the rows of g and A (det A and
det g; det g det A = det C), which a reflection O would reverse. The zero-field levels depend on
det A; without A nothing but circularly polarised microwaves shows det g. :class:`SpinTensors`
compares

    chi2 = min over O of sum ((g_calc O - g)/sigma_g)^2 + ((A_calc O - A)/sigma_A)^2 + ...,

over rotations O if A is among the data, and also over reflections if g stands alone. This is zero
exactly if G, K, C and the sign agree, it does not change if the data are turned (with one error for
a whole tensor), and the errors of
g and A stay what they are. The three angles of O are linear terms of the fit ("turn x" ...), so
they take three of the eighteen data away. In a singlet the same holds for the axes of the
nuclear spin: M O and O^T Q O have the levels of M and Q for every orthogonal O
(:meth:`~starkfield.hyperfine.SpinHamiltonian.equivalents`), unless ``signs_known`` says that the
axes of the data are those of the crystal. A trace of Q shifts all levels and is a linear term too.

**Signs.** Time reversal turns S, I and B round, and gives two more changes of the tensors:

    g, g_n reversed                every level stays where it is, at every field
    A, Q reversed                  every level changes its sign: all intervals stay, in reversed order
    A alone                        the intervals change, unless Q = 0 (then it is the second row)
    g and A together               the intervals change, unless Q = 0 and B = 0

(up to the small quadratic Zeeman terms in the second row, and in the last two with g_n kept).
Spectra without populations or circular polarisation show neither of the first two, and papers print
|g| and |A|, or A > 0 for a nucleus with a negative moment (167Er). In starkfield the sign of A follows from the moment. For tensors
with ``signs_known=False`` (the default of ``SpinHamiltonian.from_tensors``) :class:`SpinTensors`
takes the best of the four combinations of the first two rows and notes which. The
sign of g_n is that of the nucleus: where the tensors have a g_n of that sign and g fits only
reversed, spectra at a field do show the difference, and a warning says so. Two sets of one isotope
that need opposite choices for A and Q get a warning from the fit: one paper has one convention.
With ``signs_known=True`` the signs count, and a note says if another combination fits far better.
The last two rows are never tried: they are other sets of levels. Where A is not among the data,
only it could show the sign of Q (and in a doublet that of g_n): each is then tried alone as well,
and where one is taken reversed, a warning says so if the tensors as a whole, A included, cannot
have the levels of the solution. So does a note where g is compared without A and det g of the data,
with a sign in it, is opposite to that of the crystal field. Lines of a paper of the second row
are numbered from the top, see :class:`HyperfineTransitions`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np

from ..constants import GHZ
from ..hyperfine import (_MU_B, _MU_N, _ONE_LEVEL, _WRONG, _WRONG_PART, Isotope, SpinHamiltonian,
                         _couplings, _lattice, _missing_states, _Near, _nuclear_tensor, _spin,
                         isotope)
from .datasets import Curve, DataSet, GValues, _column, _each, _finite, check_field, kind


class TooClose(ValueError):
    """A level outside comes too close to the one of the data for second order."""


__all__ = ["Nucleus", "HyperfineTransitions", "SpinTensors"]

_CONSTANTS = ("r3", "kappa", "R_Q", "gamma_inf")
_UNITS = {"GHz": 1.0, "MHz": 1e-3, "kHz": 1e-6, "Hz": 1e-9}
_APART = 4.0                    # chi2 that opposite signs in two sets must save to be reported
_SAME_LEVEL = 1e-10             # part of the span: hyperfine levels closer than this are one
_CROSS = -np.array([[[0, 0, 0], [0, 0, 1], [0, -1, 0]],         # (W_k)_ij = -epsilon_kij
                    [[0, 0, -1], [0, 0, 0], [1, 0, 0]],
                    [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]], float)
_SIX = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]]).T


# ------------------------------------------------------------------------------ the nucleus

@dataclass(frozen=True)
class Nucleus:
    """The nucleus of hyperfine data and its constants, shared by all sets of the same isotope.

    isotope : name ("167Er") or :class:`~starkfield.hyperfine.Isotope`. r3 (<r^-3>, a0^-3; None: the
    tabulated value of the ion), kappa, R_Q, gamma_inf : as for
    :func:`~starkfield.hyperfine.hyperfine_levels`. They are fixed, except those in
    ``free``, {name: (lowest, highest)}, which are fitted from the value given here, as the
    parameters "167Er.r3" ... of the fit. priors : {name: (value, sigma)} for free ones; each
    counts as one datum, however many sets share the nucleus.

    Inside one J multiplet r3 and kappa change A by one common factor: only the quadrupole coupling,
    which holds r3 but not kappa, tells them apart. R_Q and gamma_inf both act on Q alone, and only
    levels with different <C^2>, or a crystal field known from elsewhere, tell those apart. Where
    the data do not, the fit says so (``result.state`` "open") and gives no errors: give a prior,
    or fix one.

    >>> Nucleus("167Er", r3=10.1, free={"r3": (7, 13)}).parameters
    {'167Er.r3': (10.1, 7.0, 13.0)}
    """

    isotope: str | Isotope
    r3: float | None = None
    kappa: float = 0.0
    R_Q: float = 0.0
    gamma_inf: float | None = None
    free: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    priors: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.isotope, str):
            object.__setattr__(self, "isotope", isotope(self.isotope))
        if "." in self.name:
            raise ValueError(f"the name of a nucleus needs to be without a dot: {self.name!r}")
        if self.isotope.I == 0:
            raise ValueError(f"{self.name} has no nuclear spin and so no hyperfine structure")
        for name in _CONSTANTS:
            value = getattr(self, name)
            if value is not None and not _finite(value):
                raise ValueError(f"{self.name}: {name} must be a finite number, not {value!r}")
        if self.r3 is not None and not self.r3 > 0:
            raise ValueError(f"{self.name}: r3 must be positive (a0^-3), not {self.r3:g}")
        for name, box in self.free.items():
            if name not in _CONSTANTS:
                raise ValueError(f"{self.name}: {name!r} cannot be free; choose from "
                                 f"{', '.join(_CONSTANTS)}")
            if getattr(self, name) is None:
                raise ValueError(f"{self.name}: a free {name} needs a start value")
            if len(box) != 2 or not box[0] <= getattr(self, name) <= box[1] or box[0] == box[1]:
                raise ValueError(f"{self.name}: the bounds of {name} are (lowest, highest) with "
                                 f"the start value {getattr(self, name):g} between them")
            if name == "r3" and not box[0] > 0:
                raise ValueError(f"{self.name}: the lower bound of r3 must be positive")
        if lost := [n for n in ("R_Q", "gamma_inf") if n in self.free
                    and (self.isotope.I < 1 or not self.isotope.Q)]:
            raise ValueError(f"{self.name} has no quadrupole moment, so {' and '.join(lost)} "
                             "cannot be fitted")
        for name, prior in self.priors.items():
            if name not in self.free:
                raise ValueError(f"{self.name}: a prior is for a free constant, and {name!r} is "
                                 "not free")
            if len(prior) != 2 or not (np.isfinite(prior[0]) and 0 < prior[1] < np.inf):
                raise ValueError(f"{self.name}: the prior of {name} is (value, sigma), sigma > 0")
            lowest, highest = self.free[name]
            if not lowest <= prior[0] <= highest:
                raise ValueError(f"{self.name}: the prior {name} = {prior[0]:g} is outside the "
                                 f"bounds ({lowest:g}, {highest:g}): change one of them")

    @property
    def name(self) -> str:
        return self.isotope.name

    @property
    def parameters(self) -> dict[str, tuple[float, float, float]]:
        """{"<isotope>.<name>": (start, lowest, highest)} of the free ones."""
        return {f"{self.name}.{n}": (float(getattr(self, n)), float(lo), float(hi))
                for n, (lo, hi) in self.free.items()}

    def constants(self, values: Mapping[str, float]) -> dict[str, float | None]:
        """r3, kappa, R_Q and gamma_inf with the fitted ``values`` of the free ones."""
        return {n: values.get(f"{self.name}.{n}", getattr(self, n)) for n in _CONSTANTS}

    def _quadrupole(self) -> bool:
        return self.isotope.I >= 1 and self.isotope.Q != 0


class _Priors(DataSet):
    """The priors on the constants of one nucleus, one datum each; added by the fit."""

    kind = "nuclear-priors"
    _per_datum = (*DataSet._per_datum, "names")

    def __init__(self, nucleus: Nucleus):
        value, sigma = np.array(list(nucleus.priors.values()), float).T
        super().__init__(f"{nucleus.name} priors", value, sigma)
        self.nucleus = nucleus
        self.names = np.array([f"{nucleus.name}.{n}" for n in nucleus.priors])
        self.parameters = {n: v for n, v in nucleus.parameters.items() if n in self.names}
        self.notes = [f"Prior used: {n} = {v:g} +- {s:g}."
                      for n, v, s in zip(self.names, value, sigma)]

    def curve(self, model, values) -> Curve:
        y = np.array([values[n] for n in self.names])

        def derivative(c):
            return (np.zeros((len(y), len(model.names))),
                    {n: np.array([float(m == n) for m in self.names]) for n in self.parameters})

        return Curve(y, np.zeros((len(y), 0)), [], np.zeros(0), derivative)


def with_priors(sets: list, ion) -> list:
    """``sets`` and one set of priors for each nucleus that has some. Sets of one isotope must
    agree on its constants: they are one nucleus."""
    seen: dict = {}
    for s in sets:
        nucleus = getattr(s, "nucleus", None)
        if nucleus is None:
            continue
        if seen.setdefault(nucleus.name, (nucleus, s.name))[0] != nucleus:
            raise ValueError(f"'{s.name}' and '{seen[nucleus.name][1]}' give different constants "
                             f"for {nucleus.name}. It is one nucleus: give both the same.")
        element = nucleus.name.lstrip("0123456789")
        if element != nucleus.name and element != ion.name.rstrip("+0123456789"):
            raise ValueError(f"'{s.name}': {nucleus.name} is not an isotope of {ion.name}")
    there = {s.name for s in sets}
    return sets + [_Priors(n) for n, _ in seen.values()
                   if n.priors and f"{n.name} priors" not in there]


# ------------------------------------------------------------------------------ the effective H

class _Effective:
    """H_eff of a group of levels x nucleus in GHz, H0, H1 (3) and H2 (3, 3), and derivatives.

    ``matrices`` : (H0, H1, H2). ``slopes()`` : the same with a leading axis for the parameters of
    the model. All in the states ``index`` of the model, so matrices of two
    choices of the constants of the nucleus can be subtracted.
    """

    def __init__(self, model, levels: tuple, nucleus: Isotope, constants: dict):
        scheme = model.scheme
        self.model, self.nucleus, self.constants = model, nucleus, constants
        first = np.r_[0, np.cumsum(scheme.degeneracy)]
        self.index = np.concatenate([np.arange(first[i], first[i + 1]) for i in levels])
        # one energy for each level: equal states differ by rounding only
        self.energy = np.repeat(scheme.energies[list(levels)], scheme.degeneracy[list(levels)])
        self.levels = levels
        self.couplings = couplings = _couplings(scheme, nucleus, **constants)
        self.nuclear = [k for _, k in couplings.terms]
        self.ops = [x for x, _ in couplings.terms] + couplings.zeeman
        self.n_h = len(self.nuclear)
        self.zeeman = couplings.nuclear_zeeman
        v = model.vectors
        self.U = np.array([v.conj().T @ (op @ v[:, self.index]) for op in self.ops])   # (t, n, P)
        self.Z = self.U[:, self.index]
        outside = np.ones(len(model.energies), bool)
        outside[self.index] = False
        # 1/(E_p - E_q) in 1/GHz for each energy E_p of the group, zero for q inside
        self.parts = []
        for e in dict.fromkeys(self.energy):
            gap = (e - model.energies) / GHZ
            self.parts.append((np.flatnonzero(self.energy == e), np.divide(
                1.0, gap, out=np.zeros_like(gap), where=outside & (gap != 0))))
        half = np.empty((len(self.ops), len(self.ops), *self.Z.shape[1:]), complex)
        for columns, r in self.parts:
            half[..., columns] = np.einsum("aqi,q,bqj->abij", self.U.conj(), r,
                                           self.U[:, :, columns], optimize=True)
        self.T = (half + half.transpose(1, 0, 3, 2).conj()) / 2
        self.matrices = tuple(m[0] for m in self._joined(
            ((self.energy - self.energy.min()) / GHZ)[None], self.Z[None], self.T[None],
            couplings.nuclear[None], 1.0))

    def near(self, B: float) -> _Near:
        """The levels outside that come close to the group at up to B tesla."""
        if (kept := self.__dict__.get("_near")) and kept[0] >= B:
            return kept[1]
        scheme, v = self.model.scheme, self.model.vectors
        first = np.r_[0, np.cumsum(scheme.degeneracy)]
        outer = {i: (v[:, first[i]:first[i + 1]], scheme.energies[i] / GHZ)
                 for i in range(len(scheme)) if i not in self.levels}
        up_to = max(2 * B, 1.0)
        self._near = up_to, _Near.of(v[:, self.index], self.energy / GHZ, outer, self.couplings,
                                     b_max=up_to)
        return self._near[1]

    def far(self, B: float, error: float = _WRONG) -> bool:
        """True if the gap to the levels outside is so large against the size of all hyperfine and
        Zeeman terms at B tesla that ``near`` need not be asked: coupling/gap is below 0.1 and the
        error of second order below ``error`` GHz."""
        if not hasattr(self, "_size"):
            def size(op):                                        # no eigenvalue is larger
                return float(np.max(np.abs(op).sum(axis=0)))
            self._size = (sum(size(x) * size(k) for x, k in zip(self.ops, self.nuclear)),
                          math.sqrt(sum(size(z) ** 2 for z in self.ops[self.n_h:])))
        gaps = np.abs(np.subtract.outer(self.energy, self.model.scheme.energies)) / GHZ
        gaps = np.delete(gaps, self.levels, axis=1)
        if not gaps.size:
            return True
        size, gap = self._size[0] + B * self._size[1], gaps.min()
        left = gap - 3 * size                               # the least that _Near can find for d
        # the most for v is size, for the coupling through a third level size^2/gap, so that
        # u^2 - v^2 <= 2 size^3/gap + size^4/gap^2, and gap > left
        return (left > 10 * size * (1 + size / gap)
                and 5 * size**3 / (gap * left) + 2 * size**4 / left**3 < error)

    def _joined(self, E, Z, T, K0, constant):
        """(H0, H1, H2) from the electronic matrices, all with a leading axis. constant : 1, or 0
        for a derivative, where the nuclear Zeeman term drops out."""
        n, P, m = self.n_h, Z.shape[-1], K0.shape[-1]
        one_e, one_i, size = np.eye(P), np.eye(m), P * m
        K = np.array(self.nuclear).reshape(n, m, m)
        KK = np.einsum("tij,ujk->tuik", K, K).reshape(n * n, m, m)

        def kron(electron, nuclear):                    # (..., t, P, P) x (t, m, m), summed over t
            out = np.einsum("...tij,tkl->...ikjl", electron, nuclear, optimize=True)
            return out.reshape(*out.shape[:-4], size, size)

        h0 = kron((E[:, :, None] * one_e)[:, None], one_i[None]) + kron(Z[:, :n], K)
        h0 = h0 + kron(T[:, :n, :n].reshape(len(T), n * n, P, P), KK)
        h0 = h0 + np.einsum("ij,xkl->xikjl", one_e, K0).reshape(len(K0), size, size)
        h1 = kron(Z[:, n:, None], one_i[None]) + kron(
            T[:, n:, :n] + T[:, :n, n:].swapaxes(1, 2), K)
        h1 = h1 + constant * np.array([np.kron(one_e, z) for z in self.zeeman])
        second = T[:, n:, n:]
        h2 = kron(((second + second.swapaxes(1, 2)) / 2)[:, :, :, None], one_i[None])
        return h0, h1, h2

    def slopes(self) -> tuple:
        """Derivatives with respect to the parameters ``model.names``.

        With T'_ab(p, p') = <p|A R(E_p') B|p'>, of which T is the Hermitian part, and |dp> =
        sum_m |m> x_mp: dT' = <dp|A R B|p'> + <p|A R (dH - dE_p') R B|p'> + <p|A R B|dp'>
        - sum_p'' (A_pp'' <dp''|R B|p'> + <p|A R|dp''> B_p''p'), the last two from the change of
        the states that R leaves out.
        """
        model, index = self.model, self.index
        v, names = model.vectors, model.names
        n_ops, P, n = len(self.ops), len(index), len(model.energies)
        x = model.mix(index)                                                        # (p, n, P)
        de = model.dE[:, index]
        dz = np.einsum("pqi,aqj->paij", x.conj(), self.U, optimize=True)
        dz = dz + dz.conj().swapaxes(-1, -2)
        half = np.empty((len(names), n_ops, n_ops, P, P), complex)
        for columns, r in self.parts:
            left = r[:, None] * self.U                                              # (a, n, P)
            right = left[:, :, columns]
            flat = v @ left.transpose(1, 0, 2).reshape(n, -1)                       # (dim, a P)
            images = np.array([(v.conj().T @ (op @ flat)).reshape(n, n_ops, P)
                               for op in self.ops])                                 # (b, n, a, P)
            out = np.einsum("pqi,aqbj->pabij", x.conj(), images[..., columns], optimize=True)
            out += np.einsum("bqai,pqj->pabij", images.conj(), x[:, :, columns], optimize=True)
            stack = flat.reshape(-1, n_ops, P)
            right_v = stack[:, :, columns].reshape(len(flat), -1)
            for i, name in enumerate(names):
                change = (flat.conj().T @ model.apply(name, right_v)).reshape(
                    n_ops, P, n_ops, len(columns))
                out[i] += change.transpose(0, 2, 1, 3) / GHZ
            rr = np.einsum("aqi,bqj->abij", left.conj(), right, optimize=True)
            out -= de[:, None, None, None, columns] / GHZ * rr
            # x^+ R B: rows p'' of the group
            xr = np.einsum("pqk,bqj->pbkj", x.conj(), right, optimize=True)
            lx = np.einsum("aqi,pqk->paik", left.conj(), x, optimize=True)
            out -= np.einsum("aik,pbkj->pabij", self.Z, xr, optimize=True)
            out -= np.einsum("paik,bkj->pabij", lx, self.Z[:, :, columns], optimize=True)
            half[..., columns] = out
        dT = (half + half.transpose(0, 2, 1, 4, 3).conj()) / 2
        zero = de[:, [self.energy.argmin()]]                    # the zero of energy moves too
        return self._joined((de - zero) / GHZ, dz, dT, self._lattice_slopes(), 0.0)

    def _lattice_slopes(self) -> np.ndarray:
        m = len(self.zeeman[0])
        out = np.zeros((len(self.model.names), m, m), complex)
        gamma, I = self.constants["gamma_inf"], self.nucleus.I
        if gamma is None or I < 1:
            return out
        spin = _spin(I)
        tensor, unit = _nuclear_tensor(spin), self.nucleus.Q / (I * (2 * I - 1))
        for i, name in enumerate(self.model.names):
            if name.startswith("B2"):
                one = SimpleNamespace(ion=self.model.ion, params={name: 1.0})
                out[i] = _lattice(one, unit, tensor, spin, gamma, None)
        return out


def _effective(model, levels, nucleus: Isotope, constants: dict) -> _Effective:
    """:class:`_Effective`, kept with the model: sets of one level share it."""
    kept = model.__dict__.setdefault("_hyperfine", {})
    key = (tuple(levels), nucleus, *constants.values())
    if key not in kept:
        kept[key] = _Effective(model, tuple(levels), nucleus, constants)
    return kept[key]


class _Hyperfine(DataSet):
    """What the two kinds share: the nucleus, the level and H_eff."""

    def _start(self, nucleus, level, site) -> None:
        self.nucleus = nucleus if isinstance(nucleus, Nucleus) else Nucleus(nucleus)
        self.parameters = dict(self.nucleus.parameters)
        self.level = level
        self.site = None if site is None else _orthogonal(site, self.name)
        if self.nucleus._quadrupole() and self.nucleus.gamma_inf is None:
            self.notes.append(f"{self.name}: the quadrupole coupling holds the open shell and the "
                              "second-order part only; for the part of the lattice, usually of "
                              "opposite sign and as large, give the nucleus a gamma_inf.")

    def _levels(self, model) -> list[int]:
        """Places of the levels ``level`` in the order of energies."""
        scheme, wanted = model.scheme, self.level
        inside = np.arange(len(scheme))
        if isinstance(wanted, (tuple, list)) and len(wanted) == 2 and isinstance(wanted[0], str):
            inside, wanted = np.array(scheme.multiplet(wanted[0]).indices), wanted[1]
        try:
            return sorted({int(inside[i]) for i in np.atleast_1d(wanted)})
        except IndexError:
            raise ValueError(f"{self.name}: there is no level {self.level}") from None

    def _check(self, effective: _Effective, fields, spreads) -> None:
        """``ValueError`` where second order does not hold: the search then shortens its step, and no
        result can end there. A note where it is off by something that matters for levels that span
        ``spreads`` (GHz, one for each field), see :class:`_Near`, and one if the basis is
        truncated."""
        remedy = "treat them together, level = a list of both"
        if isinstance(self, SpinTensors):
            remedy = "give the frequencies (HyperfineTransitions) with level = a list of both"
        doubt = ""
        largest = max(np.linalg.norm(b) for b in fields)
        if not effective.far(largest, min(_WRONG, _WRONG_PART * max(min(spreads), _ONE_LEVEL))):
            near = effective.near(largest)
            try:
                for b in () if self.beyond else fields:
                    near.refuse(b, remedy)
            except ValueError as error:
                raise TooClose(f"{self.name}: {error}") from None
            _, doubt = max((near.doubt(b, s, remedy) for b, s in zip(fields, spreads)),
                           key=lambda d: d[0])
        self._say("close levels", f": {doubt}." if doubt else None)
        missing = _missing_states(effective.model.scheme)
        self._say("the basis is truncated", f": {missing} of {effective.model.ion.dim} states are "
                  "missing, and their effect on the hyperfine levels is neither included nor part "
                  "of the errors." if missing else None)

    def _own_slopes(self, model, levels, values: dict, build) -> dict:
        """d build(H0, H1, H2)/d(constant), for a linear ``build``: H is of second order in each
        constant, so the central difference is exact."""
        out = {}
        for name in self.parameters:
            step = 0.1 * max(abs(values[name]), 1.0)
            ends = [_effective(model, levels, self.nucleus.isotope, self.nucleus.constants(
                values | {name: values[name] + h})).matrices for h in (step, -step)]
            out[name] = build(*((a - b)[None] / (2 * step) for a, b in zip(*ends)))[0]
        return out


def _magnitudes(t) -> bool:
    """No principal value of a tensor (3, 3) is negative: as a paper that leaves out signs."""
    return bool(np.linalg.eigvalsh((t + t.T) / 2).min() >= -1e-9 * np.abs(t).max())


def opposite_signs(sets: list) -> list[str]:
    """Warnings where sets, as they were last evaluated, need the signs of A and Q (of Q alone for a
    set without A) reversed in one and not in another: sets of one isotope, and sets without A of
    the isotopes of one element, whose quadrupole moments fix the sign of one Q against the other."""
    isotopes: dict = {}
    for s in sets:
        if isinstance(s, SpinTensors) and (costs := s.reversal()):
            isotopes.setdefault(s.nucleus.name, []).append((s.name, "A" in s.parts, *costs, s))
    elements: dict = {}
    for name, rows in isotopes.items():
        if alone := [row for row in rows if not row[1]]:
            elements.setdefault(name.lstrip("0123456789"), {})[name] = alone
    out, said = [], set()
    groups = list(isotopes.items()) + [("/".join(one), sum(one.values(), []))
                                       for one in elements.values() if len(one) > 1]
    for name, rows in groups:
        costs = np.array([row[2:4] for row in rows])
        apart = float(costs.sum(axis=0).min() - costs.min(axis=1).sum())
        if apart <= _APART or said & set(name.split("/")):      # one choice for all fits as well
            continue
        said.add(name)
        kept, turned = ([row[0] for row in rows if (row[3] < row[2]) == t] for t in (False, True))
        what, both = ("A and Q", "both") if any(row[1] for row in rows) else ("Q", "it")
        unsigned = [row[4].paper["A"] for row in rows if row[3] < row[2]]
        hint = (f" {', '.join(turned)}: no principal value of A is negative as given; a paper that "
                "prints A without its sign would do this, and then nothing is wrong."
                if all(a is not None and np.any(a) and _magnitudes(a) for a in unsigned) else "")
        out.append(
            f"{name}: {', '.join(kept)} fit with {what} as printed, {', '.join(turned)} with "
            f"{both} reversed. The nuclear moments fix these signs, so tensors of one paper need one "
            f"choice; with it chi2 is {apart:.3g} higher at these parameters. This is probably a "
            "wrong minimum: search from more starts, or give the tensors the signs of the nucleus "
            "and signs_known=True. If the sets come from papers with different conventions, nothing "
            "is wrong." + hint)
    return out


def _orthogonal(R, name: str) -> np.ndarray:
    R = np.asarray(R, float)
    if R.shape[-2:] != (3, 3) or R.ndim > 3 or not np.isfinite(R).all() or np.abs(
            R @ R.swapaxes(-1, -2) - np.eye(3)).max() > 1e-6:
        raise ValueError(f"'{name}': a site is an orthogonal 3 x 3 matrix R that turns the ion of "
                         "the crystal field into the one measured (or one matrix per datum)")
    return R


def _whole(values, n: int, name: str, what: str) -> np.ndarray:
    out = _each(values, n, name, what)
    if not np.all(np.isfinite(out) & (out == np.round(out))):
        raise ValueError(f"'{name}': the {what} are whole numbers, the places in the order of "
                         "energies, from 0")
    return out.astype(int)


# ------------------------------------------------------------------------------ frequencies

@kind("hyperfine-lines")
class HyperfineTransitions(_Hyperfine):
    """Frequencies between hyperfine levels of one crystal-field level (Raman heterodyne, ODMR, NMR,
    zero-field EPR), each assigned to its two states.

    frequency, sigma : in ``unit`` ("MHz", "GHz", "kHz"). lower, upper : numbers of the two states by
    energy among all states of the group at that field, from 0; equal energies count each.
    nucleus : isotope name or :class:`Nucleus`. B : tesla, one field (3,) or one per frequency
    (n, 3). level : a crystal-field level or a list of them (treated together, for close ones), or
    (multiplet, number or list), numbers by energy from 0. site : 3 x 3 rotation R, one or one per
    frequency: the ion measured is that of the crystal field turned by R, as
    :meth:`~starkfield.hyperfine.SpinHamiltonian.rotated`, so the field in the axes of the
    crystal field is R^T B. For the second magnetic subsite of Y2SiO5, R is half a turn about b.

    The assignment is held by the order of energies: "3 to 5" is the fourth and the sixth state at
    all parameters of the fit. Where two of them cross on the way, the number stays with the place
    in the order, not with the state; the frequency has a kink there and no jump. The order also
    has an end: a paper that counts from the other one (see the module on the sign of A) needs
    2I + 1 - 1 - n for a singlet and 2(2I + 1) - 1 - n for a doublet.

    Other crystal-field levels act in second order. A level too close for that (coupling/gap above
    0.3, see :func:`~starkfield.hyperfine.hyperfine_levels`) is an error that names it: a fit cannot
    enter such a region, and one that stops at its edge says so. From 0.1 on, or if the estimated error
    is above 10 MHz or 5 % of the spread of the levels, the result carries a warning. Give ``level``
    as a list then.

    >>> f = HyperfineTransitions([880.0, 1011.3], [0, 6], [2, 8], "167Er", sigma=1.0)
    >>> len(f), f.nucleus.name
    (2, '167Er')
    """

    _per_datum = (*DataSet._per_datum, "lower", "upper", "fields")

    def __init__(self, frequency, lower, upper, nucleus, B=0.0, level=0, sigma=None, *,
                 unit: str = "MHz", site=None, name: str = "hyperfine"):
        if unit not in _UNITS:
            raise ValueError(f"unknown unit {unit!r}; use one of {', '.join(_UNITS)}")
        f = _UNITS[unit]
        frequency = _column(np.atleast_1d(frequency), f"{name}: the frequencies")
        n = len(frequency)
        super().__init__(name, frequency * f, sigma, per_data=f)
        self.guess = 1e-3 / f                                            # 1 MHz
        self._start(nucleus, level, site)
        self.lower, self.upper = (_whole(v, n, name, "states") for v in (lower, upper))
        if np.any(self.lower < 0) or np.any(self.upper <= self.lower):
            raise ValueError(f"'{name}': the lower state of a line comes before the upper one in "
                             "the order of energies, and numbers start at 0")
        if np.any(frequency < 0):
            raise ValueError(f"'{name}': a frequency is not negative")
        B = np.asarray(B, float)
        if B.ndim == 0 and B == 0:
            B = np.zeros(3)
        if B.shape not in ((3,), (n, 3)) or not np.isfinite(B).all():
            raise ValueError(f"'{name}': B is 0, one field (3 numbers, tesla) or one per frequency")
        check_field(B, name)
        R = np.eye(3) if self.site is None else self.site
        if R.ndim == 3 and len(R) != n:
            raise ValueError(f"'{name}': {len(R)} sites but {n} frequencies")
        R = np.linalg.det(R)[..., None, None] * R                        # B is an axial vector
        self.fields = np.einsum("nba,nb->na", np.broadcast_to(R, (n, 3, 3)),
                                np.broadcast_to(B, (n, 3))) + 0.0

    def curve(self, model, values) -> Curve:
        self._off_degeneracy(model)
        levels = self._levels(model)
        effective = _effective(model, levels, self.nucleus.isotope,
                               self.nucleus.constants(values))
        h0, h1, h2 = effective.matrices
        if self.upper.max() >= len(h0):
            raise ValueError(f"{self.name}: a line ends in state {self.upper.max()}, but level "
                             f"{self.level} has {len(h0)} hyperfine states (from 0)")
        fields, which = np.unique(self.fields, axis=0, return_inverse=True)
        solved = [np.linalg.eigh(h0 + np.tensordot(b, h1, 1) + np.einsum("a,b,abij->ij", b, b, h2))
                  for b in fields]
        self._check(effective, fields, [np.ptp(e) for e, _ in solved])
        which = np.ravel(which)
        y = np.array([solved[i][0][u] - solved[i][0][low]
                      for i, low, u in zip(which, self.lower, self.upper)])

        def along(d0, d1, d2):                          # (p, ...) -> dy (p, n)
            out = np.empty((len(d0), len(y)))
            for i, (b, (e, v)) in enumerate(zip(fields, solved)):
                d = d0 + np.einsum("a,paij->pij", b, d1) + np.einsum("a,b,pabij->pij", b, b, d2)
                each = np.einsum("ik,pij,jk->pk", v.conj(), d, v, optimize=True).real
                near = np.abs(e[:, None] - e) <= _SAME_LEVEL * max(np.ptp(e), 1e-30)
                each = each @ (near / near.sum(axis=0))              # mean over equal levels
                rows = np.flatnonzero(which == i)
                out[:, rows] = each[:, self.upper[rows]] - each[:, self.lower[rows]]
            return out

        def derivative(c):
            return (along(*effective.slopes()).T,
                    self._own_slopes(model, levels, values, along))

        return Curve(y, np.zeros((len(y), 0)), [], np.zeros(0), derivative)


# ------------------------------------------------------------------------------ tensors

@lru_cache(maxsize=16)
def _projectors(I: float, size: int) -> dict:
    """{part: (which of H0, H1, F)}: tensor_ab = tr(F_ab H0) or tr(F_ab H1_a), in GHz and GHz/T,
    with g dimensionless; as :func:`starkfield.hyperfine._project`."""
    spin, n_i = _spin(I), round(2 * I) + 1
    one_s, one_i = np.eye(size), np.eye(n_i)
    norm = n_i * I * (I + 1) / 3
    out = {"M": (1, np.array([np.kron(one_s, i) for i in spin]) / (size * norm))}
    if I >= 1:
        rank2 = np.einsum("aij,bjk->abik", spin, spin)
        rank2 = (rank2 + rank2.swapaxes(0, 1)) / 2 - np.multiply.outer(np.eye(3), one_i) * (
            I * (I + 1) / 3)
        scale = 1.5 * size * np.trace(rank2[2, 2] @ rank2[2, 2]).real
        out["Q"] = 0, np.array([[np.kron(one_s, m) for m in row] for row in rank2]) / scale
    if size == 2:
        s = _spin(0.5)
        out["g"] = 1, np.array([np.kron(x, one_i) for x in s]) * 2 / n_i / _MU_B
        out["A"] = 0, np.array([[np.kron(x, i) for x in s] for i in spin]) * 2 / norm
    return out


def _tensors(h0, h1, I: float, size: int) -> dict[str, np.ndarray]:
    """g, A, Q and M = -mu_N g_n of matrices with a leading axis, shape (x, 3, 3)."""
    out = {}
    for part, (order, f) in _projectors(I, size).items():
        out[part] = (np.einsum("bij,xaji->xab", f, h1) if order
                     else np.einsum("abij,xji->xab", f, h0)).real
    return out


_CUBE = np.array([np.diag(s)[list(p)] for p in permutations(range(3))      # rotations first
                  for s in product((1.0, -1.0), repeat=3)])
_CUBE = _CUBE[np.argsort(-np.linalg.det(_CUBE), kind="stable")]


def _nearest_turn(pieces: list, mirrors: bool, signs: np.ndarray, extra: np.ndarray) -> tuple:
    """(k, O, chi2): the orthogonal O and the row k of ``signs`` of lowest chi2 = extra_k + sum over the
    pieces (w (t O - s y))^2, s = signs[k]; for Q of a singlet (w (O^T t O - s y))^2 without its trace.
    ``pieces`` : (part, t, y, w), y and w with 9 numbers or 6 for Q.

    With one error for each tensor the singular value decomposition gives the minimum itself. Else
    there can be several minima, and all are refined together from the 24 rotations of a cube (with
    ``mirrors`` 48) applied to the best O for equal weights.
    """
    linear = [(t, s[:, None, None] * y.reshape(3, 3), w.reshape(3, 3))
              for (p, t, y, w), s in zip(pieces, signs.T) if p != "Q"]
    quadratic = [(t, s[:, None] * y, w) for (p, t, y, w), s in zip(pieces, signs.T) if p == "Q"]
    first = []
    if linear:
        u, _, vt = np.linalg.svd(sum(t.T @ (w**2 * y) for t, y, w in linear))
        if not mirrors:
            u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
        first.append(u @ vt)
        if not quadratic and all(np.ptp(w) <= 1e-12 * w.max() for _, _, w in linear):
            chi2 = extra + sum(np.sum((w * (t @ first[0] - y)) ** 2, axis=(1, 2))
                               for t, y, w in linear)
            k = _first_lowest(chi2)
            return k, first[0][k], float(chi2[k])
    for t, y, _ in quadratic:
        observed = np.zeros((len(y), 3, 3))
        observed[:, _SIX[0], _SIX[1]] = observed[:, _SIX[1], _SIX[0]] = y
        first.append(np.linalg.eigh(t)[1] @ np.linalg.eigh(observed)[1].swapaxes(1, 2))

    cube = _CUBE[:48 if mirrors else 24]
    O = np.concatenate([(f[:, None] @ cube).reshape(-1, 3, 3) for f in first])
    which = np.concatenate([np.repeat(np.arange(len(f)), len(cube)) for f in first])

    def system(O, which):                   # chi2 (n,), half its slopes (n, 3) and curvature (n, 3, 3)
        chi2, slope, curvature = extra[which], np.zeros((len(O), 3)), np.zeros((len(O), 3, 3))
        for t, y, w in linear:
            turned = t @ O
            r = w * (turned - y[which])
            change = (w * (turned[:, None] @ _CROSS)).reshape(len(O), 3, 9)
            chi2 = chi2 + np.sum(r**2, axis=(1, 2))
            slope += (change @ r.reshape(len(O), 9, 1))[..., 0]
            bend = turned.swapaxes(1, 2) @ (w * r)
            curvature += (change @ change.swapaxes(1, 2) + (bend + bend.swapaxes(1, 2)) / 2
                          - np.trace(bend, axis1=1, axis2=2)[:, None, None] * np.eye(3))
        for t, y, w in quadratic:
            turned = O.swapaxes(1, 2) @ t @ O
            change = turned[:, None] @ _CROSS - _CROSS @ turned[:, None]
            trace = w * (_SIX[0] == _SIX[1])
            trace = trace / max(np.linalg.norm(trace), 1e-300)
            r, change = (rows - (rows @ trace)[..., None] * trace for rows in (
                w * (turned[:, _SIX[0], _SIX[1]] - y[which]), w * change[:, :, _SIX[0], _SIX[1]]))
            chi2 = chi2 + np.sum(r**2, axis=1)
            slope += (change @ r[..., None])[..., 0]
            curvature += change @ change.swapaxes(1, 2)
        return chi2, slope, curvature

    chi2, slope, curvature = system(O, which)
    damping = np.full(len(O), 1e-3)
    for count in range(200):
        size = np.linalg.norm(curvature, axis=(1, 2))
        # along the axes of the curvature: downhill whatever its sign, and no step where the slope is
        # rounding, as for a turn about the axis of an Ising doublet, which changes nothing
        bend, axes = np.linalg.eigh(curvature)
        along = np.einsum("nij,ni->nj", axes, slope)
        along[np.abs(along) <= 1e-15 * (size + chi2)[:, None]] = 0.0
        step = -along / np.maximum(np.abs(bend) + (damping * size)[:, None], 1e-300)
        step = np.einsum("nij,nj->ni", axes, step)
        step /= np.maximum(np.linalg.norm(step, axis=1), 1.0)[:, None]
        new = O @ _turn(step)
        trial = system(new, which)
        better = trial[0] <= chi2
        still = np.linalg.norm(step, axis=1) > 1e-9
        O[better] = new[better]
        for old, one in zip((chi2, slope, curvature), trial):
            old[better] = one[better]
        damping = np.where(better, damping / 10, damping * 8)
        if count == 9:                              # the rest for the lowest ones only
            keep = np.sort(np.argsort(chi2, kind="stable")[:8])
            O, which, chi2, slope, curvature, damping, still = (
                a[keep] for a in (O, which, chi2, slope, curvature, damping, still))
        if not still.any():
            break
    best = np.flatnonzero(chi2 <= chi2.min() * (1 + 1e-9) + 1e-20)
    best = best[np.argmin(which[best])]
    u, _, vt = np.linalg.svd(O[best])                       # orthogonal to rounding after the steps
    return int(which[best]), u @ vt, float(chi2[best])


def _first_lowest(chi2: np.ndarray) -> int:
    return int(np.flatnonzero(chi2 <= chi2.min() * (1 + 1e-9) + 1e-20)[0])


def _turn(angles: np.ndarray) -> np.ndarray:
    """Rotations by the vectors ``angles``, (n, 3) to (n, 3, 3)."""
    size = np.linalg.norm(angles, axis=1)[:, None, None]
    k = np.tensordot(angles, _CROSS, 1)
    return np.eye(3) + np.sinc(size / np.pi) * k + np.sinc(size / (2 * np.pi)) ** 2 / 2 * (k @ k)


def _printed(t, error, shift: bool = False) -> np.ndarray:
    """Which number each element (3, 3) of a printed tensor is; -1 for a zero that its form sets.

    xy and yx of a symmetric tensor are one number, and so are xx and yy of an axial one, if their
    errors agree. The form sets the zeros between axes that nothing connects, as in diag(a, b, c),
    and xx = yy = 0 of an Ising doublet. A zero of any other place was measured. shift: a term
    with the unit matrix only shifts the levels (Q), so no zero on the diagonal is one that the
    form sets.
    """
    number = np.arange(9).reshape(3, 3)
    tiny = 1e-9 * np.abs(t).max()
    if tiny == 0:
        return number
    joined = (np.abs(t) > tiny) | (np.abs(t.T) > tiny) | np.eye(3, dtype=bool)
    joined = np.linalg.matrix_power(joined.astype(int), 2) > 0
    if np.abs(t - t.T).max() <= tiny and np.array_equal(error, error.T):
        number = np.minimum(number, number.T)
    number[~joined] = -1
    alone = np.flatnonzero(joined.sum(axis=1) == 1)
    for i in alone:
        same = [j for j in alone if abs(t[i, i] - t[j, j]) <= tiny and error[i, i] == error[j, j]]
        kept = abs(t[i, i]) > tiny or shift
        number[i, i] = number[same[0], same[0]] if kept else -1
    return number


def _traceless(q, error) -> bool:
    """Is the diagonal of a printed Q (3, 3) without trace, within 2 % of its largest element or
    within the errors (3) of the diagonal?"""
    d = q.diagonal()
    return abs(d.sum()) <= max(0.02 * np.abs(d).max(), np.linalg.norm(error))


def _same_way(x, y) -> int:
    """1 or -1 where two tensors point the same or the opposite way, 0 where neither is clear."""
    both = float(np.sum(x * y))
    return int(np.sign(both)) if abs(both) > 0.1 * np.linalg.norm(x) * np.linalg.norm(y) else 0


def _handedness(x, y) -> int:
    """The sign of det x det y, 0 where one of them is (nearly) flat."""
    d = [np.linalg.det(t / np.abs(t).max()) if np.any(t) else 0.0 for t in (x, y)]
    return int(np.sign(d[0] * d[1])) if min(map(abs, d)) > 1e-3 else 0


def _det_known(t, error) -> bool:
    """Is the sign of det t (3, 3) beyond the errors of its elements: the smallest singular value
    against three times its own error."""
    u, s, vt = np.linalg.svd(t)
    return bool(s[-1] > 3 * np.linalg.norm(np.outer(u[:, -1], vt[-1]) * error))


def _axial_factors(q, number, error) -> np.ndarray:
    """What the errors 3 x 3 of the diagonal of a printed Q (3, 3) are multiplied by.

    xx = yy of an axial Q is one number at two places: sqrt(2) each, as for g and A. Where Q is
    printed without trace, zz = -2 xx is the same number once more, and all three get sqrt(2): a
    change of that number by its error (that of zz; half of it on xx and yy) then costs chi2 = 1
    after the trace is taken out. ``number``: from :func:`_printed`.
    """
    d = number.diagonal()
    twice = (d >= 0) & ((d[:, None] == d).sum(axis=1) == 2)
    return np.where(twice | (_traceless(q, error) and twice.any()), math.sqrt(2), 1.0)


@kind("spin-tensors")
class SpinTensors(_Hyperfine):
    """The tensors g, A, Q, M of one doublet or singlet, as an experiment or a paper gives them.

    tensors : a :class:`~starkfield.hyperfine.SpinHamiltonian`, e.g. of a library record
    (:meth:`starkfield.library.Record.spin_hamiltonian`), in the axes of the crystal field, S = 1/2.
    sigma : {part: error of an element}, with the parts to compare: "g", "A" and "Q" (in ``unit``),
    "M" (``unit`` per tesla; M = -mu_N g_n, the nuclear Zeeman tensor). An error is one number or
    3 x 3 numbers for the elements as printed. One number for Q is the error of xy, xz and yz; the
    diagonal gets sqrt(2) times that, for then the sum of squares is the same in all axes.
    nucleus, level, site : as for
    :class:`HyperfineTransitions`, for one level; g is compared at that level, a doublet for data
    with g or A and else a singlet, or at the nearest of this kind in energy.

    What no experiment sees does not count (see the module): the axes of the effective spin, the
    sign of det g if A is not among the parts, the trace of Q, and unless ``tensors.signs_known``
    the signs of g and g_n together and of A and Q together (without A among the parts: the sign of Q,
    and in a doublet that of g_n, each alone), and in a singlet the axes of the
    nuclear spin. With errors 3 x 3 the axes of S of the data matter, since the errors belong to
    them. Where the errors of Q or g_n are not small beside the values, the free sign lets the fit
    choose the better one, so their chi2 averages below the number of data.

    A tensor holds as many data as distinct numbers are printed: 9, or 6 in symmetric form, 3 for
    diag(a, b, c), 2 for an axial one (g_perp, g_par). A number of g, A or M that stands at n places
    gets sqrt(n) times its error at each. With errors 3 x 3, xx and yy of an axial Q get sqrt(2) in the
    same way, and all three diagonal numbers do where Q has no trace, since zz = -2 xx is then the same
    number: give zz twice the error of xx. Zeros that the form sets still have to agree, with the error
    given for them, but count as no data. Not so on the diagonal of Q: its trace only shifts the
    levels, and diag(0, 0, q) holds one datum. Its two zeros count as measured, so q off by its
    error costs less than 1; if q is the one number measured, give Q without trace,
    diag(-q/3, -q/3, 2q/3), with the error of Q_zz twice that of Q_xx. The turns take away what
    they can absorb of the errors of these numbers: three for tensors with nine numbers, nothing
    for axial ones. Of a doublet the axes
    of I are taken to be those of the crystal: strictly only the nuclear Zeeman term shows them.
    "Q" needs a nucleus with gamma_inf: without the part of the lattice the calculated
    one means nothing. Two close singlets (Tb3+, Ho3+) are not supported: use
    :class:`HyperfineTransitions` with both levels.
    """

    _per_datum = (*DataSet._per_datum, "rows", "number")

    def __init__(self, tensors: SpinHamiltonian, nucleus, sigma: Mapping, *, level=0,
                 unit: str = "MHz", site=None, name: str = "tensors"):
        if not isinstance(tensors, SpinHamiltonian):
            raise ValueError(f"'{name}': the tensors are a SpinHamiltonian, from a library record "
                             "or SpinHamiltonian.from_tensors()")
        if unit not in _UNITS:
            raise ValueError(f"unknown unit {unit!r}; use one of {', '.join(_UNITS)}")
        if not isinstance(sigma, Mapping) or not sigma or set(sigma) - set("gAQM"):
            raise ValueError(f"'{name}': sigma names the parts to compare with their errors, e.g. "
                             "{'g': 0.05, 'A': 5.0}; parts are g, A, Q and M")
        self.doublet = tensors.g is not None
        self.parts = [p for p in "gAQM" if p in sigma]
        if not self.doublet and {"g", "A"} & set(sigma):
            raise ValueError(f"'{name}': the tensors of a singlet have no g and no A")
        if self.doublet and np.abs(tensors.splitting).max() > 1e-6:                 # GHz
            raise ValueError(f"'{name}': the tensors of two close singlets are not supported; give "
                             "their frequencies as hyperfine lines")
        data = {"g": tensors.g, "A": tensors.A, "Q": tensors.Q, "M": -_MU_N * tensors.g_n}
        y, errors, factors, numbers = [], [], [], []
        for part in self.parts:
            f = 1.0 if part == "g" else _UNITS[unit]
            if np.shape(sigma[part]) not in ((), (3, 3)):
                raise ValueError(f"'{name}': the error of {part} is one number or 3 x 3 numbers")
            pick = tuple(_SIX) if part == "Q" else (slice(None),)
            y.append(data[part][pick].ravel())
            error = np.array(np.broadcast_to(sigma[part], (3, 3)), float)
            number = _printed(data[part], error, shift=part == "Q")
            if part != "Q":
                error *= np.sqrt([[max(np.sum(number == n), 1) if n >= 0 else 1 for n in row]
                                  for row in number])
            elif np.ndim(sigma[part]) == 0:
                error[np.diag_indices(3)] *= math.sqrt(2)      # the same in all axes, see the class
            else:
                error[np.diag_indices(3)] *= _axial_factors(data[part], number,
                                                             error.diagonal() * f)
            numbers.append(np.where(number < 0, -1, number + 9 * len(numbers))[pick].ravel())
            errors.append(error[pick].ravel())
            factors.append(np.full(len(y[-1]), f))
        super().__init__(name, np.concatenate(y), np.concatenate(errors),
                         per_data=np.concatenate(factors))
        self.rows, self.number = np.arange(len(self.y)), np.concatenate(numbers)
        self._start(nucleus, level, site)
        higher = [n for n in ("octupole", "hexadecapole")
                  if getattr(tensors, n) is not None and np.any(getattr(tensors, n))]
        if higher:
            self.notes.append(f"{name}: {' and '.join(higher)} of the tensors are not compared; to "
                              "use them, give the frequencies as hyperfine lines")
        for part in (p for p in self.parts if p != "Q"):
            t, error = data[part], np.array(np.broadcast_to(sigma[part], (3, 3)), float)
            off, size = np.abs(t - t.T).max(), np.abs(t).max()
            if 1e-9 * size < off <= 0.02 * size or off <= 1e-9 * size and not np.array_equal(
                    error, error.T):
                self.notes.append(f"{name}: {part} is symmetric or nearly so, but its elements or their "
                                  "errors are not the same on both sides, so xy and yx count as two "
                                  "numbers. If the paper means one, give both the same value and "
                                  "error.")
        if "Q" in self.parts and np.ndim(sigma["Q"]):
            d, e = data["Q"].diagonal(), np.broadcast_to(sigma["Q"], (3, 3)).diagonal()
            for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                size = np.abs(d).max()
                if (abs(d[i] - d[j]) <= 1e-9 * size < abs(d[i]) and e[i] == e[j]
                        and _traceless(data["Q"], e * _UNITS[unit])
                        and abs(e[k] - 2 * e[i]) > 0.05 * e[k]):
                    z, x = "xyz"[k] * 2, "xyz"[i] * 2
                    self.notes.append(
                        f"{name}: Q is axial and without trace, so its diagonal is one number, "
                        f"Q_{z} = -2 Q_{x}; but the error of Q_{z} ({e[k]:g}) is "
                        f"not twice that of Q_{x} ({e[i]:g}). Give the errors of one number.")
        if self.site is not None and self.site.ndim == 3:
            raise ValueError(f"'{name}': one tensor belongs to one site: give one 3 x 3 matrix")
        spin = self.nucleus.isotope.I
        if tensors.I != spin and (set(self.parts) - {"g"}):
            raise ValueError(f"'{name}': the tensors are for a nuclear spin {tensors.I:g}, but "
                             f"{self.nucleus.name} has {spin:g}")
        if "Q" in self.parts and spin < 1:
            raise ValueError(f"'{name}': {self.nucleus.name} has no quadrupole tensor")
        if "Q" in self.parts and self.nucleus.gamma_inf is None:
            raise ValueError(f"'{name}': to compare Q, give the nucleus a gamma_inf (and R_Q): the "
                             "lattice part of Q, usually as large as the rest and of opposite sign, "
                             "is missing without it")
        if self.parts == ["g"]:
            self.notes = [n for n in self.notes if "quadrupole" not in n]
        #: may the axes turn, and may they be reflected too?
        self.turns = self.doublet and bool({"g", "A"} & set(self.parts)) or (
            not self.doublet and not tensors.signs_known)
        self.mirrors = not self.doublet or "A" not in self.parts
        self.places, self.size = {}, 0                       # of the rows of each part
        for part in self.parts:
            n = 6 if part == "Q" else 9
            self.places[part], self.size = slice(self.size, self.size + n), self.size + n
        self.moment = data["M"]                                        # zero: not given
        self.paper = data                                              # all of it, also not compared
        self._g_error = np.array(np.broadcast_to(sigma.get("g", 0.0), (3, 3)), float)
        #: signs that intervals between levels leave open: (what is reversed, sign of each row)
        self.signs_open, self.choices = not tensors.signs_known, []
        reversals = ("", "gM", "AQ", "gMAQ")
        if "A" not in self.parts:       # only beside A does the sign of Q, or of M in a doublet, show
            reversals = [""] if tensors.signs_known else [
                r for r in ("", "Q", "gM", "gMQ")
                if ("Q" not in r or "Q" in self.parts)
                and ("gM" not in r or self.doublet and "M" in self.parts)]
        for reversed_ in reversals:
            words = [{"M": "g_n"}.get(p, p) for p in reversed_]
            sign = np.concatenate([np.full(6 if p == "Q" else 9, -1.0 if p in reversed_ else 1.0)
                                   for p in self.parts])
            if not any(np.array_equal(sign, s) for _, s in self.choices):
                self.choices.append((" and ".join([", ".join(words[:-1]), words[-1]][len(words) < 2:])
                                     if words else "", sign))
        self._trace = {p: np.eye(3)[None] * (p == "Q") for p in self.parts}

    def first(self) -> np.ndarray:
        """The row where each distinct number stands first, in the order of :meth:`printed`."""
        rows = np.unique(self.number, return_index=True)[1]
        return rows[self.number[rows] >= 0]

    def printed(self) -> np.ndarray:
        """(rows, distinct numbers): the residuals that one standard error of each number makes."""
        _, first, places = np.unique(self.number, return_index=True, return_inverse=True)
        out = np.eye(len(first))[np.ravel(places)][:, self.number[first] >= 0]
        return out / np.sqrt(out.sum(axis=0))

    def subset(self, keep: np.ndarray) -> SpinTensors:
        """Without the rows that ``keep`` leaves out and the others of the same numbers."""
        gone = np.ones(len(self), bool)
        gone[keep] = False
        return super().subset(~gone & ~(np.isin(self.number, self.number[gone])
                                        & (self.number >= 0)))

    def _tensor_level(self, model) -> int:
        levels = self._levels(model)
        if len(levels) != 1:
            raise ValueError(f"{self.name}: tensors belong to one level, not {self.level}")
        if self.doublet:
            asked, given = levels[0], self.level
            try:
                self.level = asked
                return GValues._doublet(self, model)
            finally:
                self.level = given
        singlets = np.flatnonzero(model.scheme.degeneracy == 1)
        if not len(singlets):
            raise ValueError(f"{self.name}: the data are those of a singlet, but no level of "
                             f"{model.ion.name} is one at this site")
        energies = model.scheme.energies
        used = int(singlets[np.argmin(np.abs(energies[singlets] - energies[levels[0]]))])
        self._say("level", None if used == levels[0] else
                  f" {self.level} is not a singlet at these parameters; the singlet nearest in "
                  f"energy, number {used} by energy, is compared.")
        return used

    def _column(self, tensors: dict, O=None) -> np.ndarray:
        """The compared elements (x, rows) of tensors with a leading axis, turned by O."""
        out = []
        for part in self.parts:
            t = tensors[part]
            if O is not None and (part in "gA" or not self.doublet):
                t = np.swapaxes(O, -1, -2) @ t @ O if part == "Q" else t @ O
            out.append(t[:, _SIX[0], _SIX[1]] if part == "Q" else t.reshape(len(t), 9))
        return np.concatenate(out, axis=1)[:, self.rows]

    def _terms(self, tensors: dict, O) -> tuple[list, np.ndarray]:
        """Names and columns (rows, terms) of what the data cannot see, at the turn O."""
        names, columns = [], []
        if self.turns:
            changes = {}
            for part in self.parts:
                t = tensors[part]
                if part in "gA" or not self.doublet:
                    if part == "Q":
                        t = O.T @ t @ O
                        changes[part] = t @ _CROSS - _CROSS @ t
                    else:
                        changes[part] = t @ O @ _CROSS
                else:
                    changes[part] = np.zeros((3, 3, 3))
            names, columns = ["turn x", "turn y", "turn z"], list(self._column(changes))
        if "Q" in self.parts:
            names.append("trace of Q")
            columns.append(self._column(self._trace)[0])
        return names, np.array(columns).reshape(len(names), len(self.rows)).T

    def _turned(self, tensors: dict, choices: list) -> tuple[np.ndarray, int, float]:
        """(O, number of the choice, chi2): the turn and the choice of sign that bring the
        calculated tensors closest to the data."""
        y, w = np.zeros(self.size), np.zeros(self.size)
        y[self.rows], w[self.rows] = self.y, 1 / self.shape
        signs = np.array([sign for _, sign in choices])
        turn = [p for p in self.parts if p in "gA" or not self.doublet] if self.turns else []
        extra = np.zeros(len(signs))
        for p in set(self.parts) - set(turn):
            r = self._elements(p, tensors[p]) - signs[:, self.places[p]] * y[self.places[p]]
            r = r * w[self.places[p]]
            if p == "Q":                                            # without the trace
                trace = self._elements("Q", np.eye(3)) * w[self.places[p]]
                r = r - (r @ trace / max(trace @ trace, 1e-300))[:, None] * trace
            extra += np.sum(r**2, axis=1)
        if not turn:
            k = _first_lowest(extra)
            return np.eye(3), k, float(extra[k])
        k, O, chi2 = _nearest_turn([(p, tensors[p], y[self.places[p]], w[self.places[p]])
                                    for p in turn], self.mirrors,
                                   np.array([signs[:, self.places[p].start] for p in turn]).T, extra)
        return O, k, chi2

    @staticmethod
    def _elements(part: str, t: np.ndarray) -> np.ndarray:
        return t[tuple(_SIX)] if part == "Q" else t.ravel()

    def _say_signs(self, tensors: dict, choice: str, chi2: float) -> None:
        """Which signs of a paper were reversed, or should be."""
        note = warning = of_g_n = of_q = None
        if choice:
            note = f": compared with {choice} reversed in the data."
            wrong = self._not_the_paper(tensors)
            if wrong == "AQ":
                of_q = (
                    " of the data is opposite, relative to A, to that of the crystal field: the "
                    "levels of the data's own tensors are not those of this solution. Compare A "
                    "too. That is in order only if the paper prints A or Q without its sign.")
            elif wrong == "g g_n":
                of_g_n = (
                    " of the data is opposite, relative to g, to that of the crystal field. Levels "
                    "at a field show it: the data's own tensors do not have the levels of this "
                    "solution. That is in order only if the paper prints g without its sign, or "
                    "g_n is from a table.")
            elif wrong:
                warning = (
                    " of the data is opposite, relative to A, to that of the crystal field: the "
                    "levels of the data's own tensors are not those of this solution. Compare A "
                    "too. That is in order only if the paper prints g or A without signs.")
            elif choice.startswith("g"):
                if "M" in self.parts or np.sum(self.moment * tensors["M"]) < 0:
                    note += " No spectrum shows the difference."
                elif not np.any(self.moment):
                    note += (" Without a field no spectrum shows the difference; at a field none does "
                             "if the paper means g_n with the opposite sign too.")
                else:
                    warning = (
                        " is opposite to that of the crystal field, and the g_n given with it has the "
                        "sign of the nucleus. Without a field nothing shows that, but at a field the "
                        "intervals of these tensors are not those of this solution. That is in order "
                        "if the paper prints g without its sign or g_n is from a table; if both "
                        "signs were measured, give the tensors with signs_known=True.")
            if "A" in choice:
                note += (" A and Q reversed keep every interval between the levels of the data and "
                         "turn their order upside down.")
                if "Q" not in self.parts and self.nucleus._quadrupole():
                    note += " Q is not compared here; it goes with A."
            elif "Q" in choice and not wrong:
                note += " Intervals between levels do not show the sign of Q here"
                note += (": it shows only beside A, which is not compared." if self.doublet else
                         ": H and -H have the same intervals.")
        if (warning is None and "A" not in self.parts and "g" in self.parts and choice[:1] != "g"
                and _handedness(self.paper["g"], tensors["g"]) < 0
                and _det_known(self.paper["g"], self._g_error)
                and not (self.signs_open and _magnitudes(self.paper["g"]))):
            warning = (
                " of the data is opposite to that of the crystal field (that of det g), and A is "
                "not compared, so chi2 does not show it. At a field only the nuclear Zeeman term "
                "shows this sign, and weakly; chi2 does if A is compared too and signs_known=True. "
                "That is in order if the paper prints g without its sign.")
        self._say("signs", note)
        self._say("the sign of g", warning)
        self._say("the sign of g_n", of_g_n)
        self._say("the sign of Q", of_q)
        note = None
        if not self.signs_open and len(self.choices) > 1 and chi2 > 25:
            _, k, low = self._turned(tensors, self.choices[1:])
            if low < chi2 / 2:
                what = self.choices[1 + k][0]
                note = (f" does not fit: chi2 is {chi2:.3g}, and {low:.3g} with {what} reversed. "
                        "Intervals between levels do not show these signs, and many papers print "
                        f"A > 0. If so, reverse {what} of the data, or give the tensors with "
                        "signs_known=False.")
        self._say("the sign of A", note)

    def _not_the_paper(self, tensors: dict) -> str:
        """For data without A: which signs of the g, A, Q and g_n of the paper keep them from having
        the intervals of the calculated tensors: "AQ", "g g_n", "g A", or "" for none.
        Only a rotation of S, g and g_n reversed together (a) and A and Q
        reversed together (b) keep them. Where g and A are both flat, with axes tilted against each
        other, no sign here is clear and a conflict is missed."""
        paper = self.paper
        if "A" in self.parts or paper["A"] is None or not np.any(paper["A"]):
            return ""
        a = {_handedness(paper["g"], tensors["g"]), _same_way(paper["M"], tensors["M"])} - {0}
        b = {_handedness(paper["A"], tensors["A"])}
        if "Q" in tensors and self.nucleus.gamma_inf is not None:       # else Q is not calculated well
            q, p = (x - np.trace(x) / 3 * np.eye(3) for x in (paper["Q"], tensors["Q"]))
            b.add(_same_way(q, p))
        b -= {0}
        both = _same_way(paper["g"] @ paper["A"].T, tensors["g"] @ tensors["A"].T)        # a b
        if len(b) > 1:
            return "AQ"
        if len(a) > 1:
            return "g g_n"
        return "g A" if a and b and both and min(a) * min(b) != both else ""

    def reversal(self) -> tuple[float, float] | None:
        """chi2 at the last evaluation with A and Q (without A: Q of a doublet) as printed and with
        them reversed; None if the data or ``signs_known`` leave no choice. The signs of a singlet
        are open in any case. None too for Q reversed where the A of the paper, not compared, is
        reversed as well: a paper that prints A > 0 does that level by level."""
        key = next((p for p in "AQ" if p in self.parts), None)
        if not self.signs_open or key is None or key == "Q" and not self.doublet:
            return None
        pairs = [[c for c in self.choices if (key in c[0]) == turned] for turned in (False, True)]
        if not all(pairs):
            return None
        printed, turned = (self._turned(self._seen, c)[2] for c in pairs)
        if key == "Q" and turned < printed and _handedness(self.paper["A"], self._seen["A"]) < 0:
            return None
        return printed, turned

    def curve(self, model, values) -> Curve:
        self._off_degeneracy(model)
        levels, size = [self._tensor_level(model)], 2 if self.doublet else 1
        spin = self.nucleus.isotope.I
        effective = _effective(model, levels, self.nucleus.isotope,
                               self.nucleus.constants(values))
        if self.parts != ["g"]:                       # g itself is of first order
            self._check(effective, np.zeros((1, 3)),
                        [np.ptp(np.linalg.eigvalsh(effective.matrices[0]))])

        def at_site(h0, h1, h2=None) -> dict:
            t = _tensors(h0, h1, spin, size)
            if (R := self.site) is None:
                return t
            axial = np.sign(np.linalg.det(R)) * R
            return {p: axial @ x if p in "gA" else R @ x @ R.T for p, x in t.items()}

        tensors = {p: t[0] for p, t in at_site(*(m[None] for m in effective.matrices)).items()}
        choices = self.choices if self.signs_open else self.choices[:1]
        O, k, chi2 = self._turned(tensors, choices)
        choice, sign = choices[k][0], choices[k][1][self.rows]
        self._seen = tensors
        self._say_signs(tensors, choice, chi2)
        names, columns = self._terms(tensors, O)
        y = sign * self._column({p: t[None] for p, t in tensors.items()}, O)[0]

        def derivative(c):
            return (sign[:, None] * self._column(at_site(*effective.slopes()), O).T,
                    self._own_slopes(model, levels, values,
                                     lambda *h: sign * self._column(at_site(*h), O)))

        return Curve(y, sign[:, None] * columns, names, np.full(len(names), -math.inf), derivative)
