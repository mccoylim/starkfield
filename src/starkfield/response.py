# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Response of the levels of an ion to strain (or stress) and to a static electric field.

Both perturbations are time-even operators V on the states of the ion, linear in the strain e or
the field E. Strain changes the crystal-field parameters, V = sum_c e_c dB^k_q/de_c C^k_q. An
electric field acts on a site without inversion symmetry through the effective dipole operator of
the optical transitions, V = e local_field E.D_eff (:func:`electric_operator`).

>>> from starkfield import Ion, Hamiltonian
>>> from starkfield.environment import Environment, reference_shape
>>> cube = Environment(2.3 * reference_shape("cube") / 3**0.5, -2, ion="Yb3+")
>>> coupling = strain_coupling(cube)
>>> squeeze = strain_field(coupling, -0.001 * np.eye(3))        # isotropic, e_aa = -0.001
>>> from starkfield.ligand_field import point_charge_field
>>> round(float(squeeze["B40"] / point_charge_field(cube)["B40"]), 4)    # (k + 1) * 0.001
0.005
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.linalg import eigh

from .constants import C_SI, E_SI, GHZ, H_SI
from .environment import Environment
from .field import CrystalField
from .hamiltonian import Hamiltonian, _derivative_of
from .hyperfine import _say_once, hyperfine_levels
from .levels import LevelScheme, equal_groups, finite_vector, rounding
from .magnetism import zeeman_operators
from .optical import dipole_operator
from .phonon import coupling_from_displacement

__all__ = ["COMPONENTS", "strain_coupling", "strain_field", "strain_from_stress",
           "electric_operator", "level_response", "perturbed", "g_response",
           "transition_response"]

#: Strain (and Voigt) components, in Voigt order.
COMPONENTS = ("xx", "yy", "zz", "yz", "xz", "xy")
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


# ---------------------------------------------------------------- strain and stress

def strain_coupling(env: Environment, model: Callable[[Environment], object] | None = None,
                    internal: Mapping[str, np.ndarray] | None = None,
                    **options) -> dict[str, dict[str, float]]:
    """Derivatives dB^k_q/de_c (cm^-1 per unit strain) for the six components c.

    The strain e is the symmetric 3 x 3 tensor in the axes of ``env``: a ligand at R moves to
    (1 + e) R. Engineering shear strains (2 e_xy) are not used: the derivative "xy" is that for
    e_xy = e_yx = 1, and likewise "yz" and "xz". Combine with :func:`strain_field`.

    A symmetric e holds no rotation. A shear applied in an experiment may also turn the crystal;
    crystal axes and the directions of fields and stresses must be given in the frame of the
    environment without that rotation.

    ``model`` and ``options`` are those of
    :func:`~starkfield.phonon.coupling_from_displacement` (default: point charges).

    Ligands follow the strain homogeneously. Internal displacements, by which atoms of one unit
    cell move relative to each other under a strain, are not included unless given:
    ``internal`` = {component: (n_ligands, 3) array}, the extra displacement of each ligand
    relative to the ion in angstrom per unit strain (from a structure relaxation, for instance).

    Users with measured or ab-initio derivatives write the returned dict themselves.
    """
    internal = dict(internal or {})
    unknown = sorted(set(internal) - set(COMPONENTS))
    if unknown:
        raise ValueError(f"unknown strain components {unknown}; use {COMPONENTS}")
    out = {}
    for name, (a, b) in zip(COMPONENTS, _PAIRS):
        e = np.zeros((3, 3))
        e[a, b] = e[b, a] = 1.0
        u = env.vectors @ e
        if name in internal:
            extra = np.asarray(internal[name], float)
            if extra.shape != u.shape:
                raise ValueError(f"internal[{name!r}] needs shape {u.shape}, one vector per "
                                 "ligand")
            u = u + extra
        out[name] = coupling_from_displacement(env, u, model, **options)
    return out


def _symmetric(tensor, name: str) -> np.ndarray:
    t = np.asarray(tensor, float)
    if t.shape != (3, 3) or not np.isfinite(t).all():
        raise ValueError(f"{name} must be a finite 3 x 3 matrix")
    if np.abs(t - t.T).max() > 1e-8 * np.abs(t).max():
        raise ValueError(f"{name} must be symmetric")
    return (t + t.T) / 2


def strain_field(coupling: Mapping[str, Mapping[str, float]], strain) -> dict[str, float]:
    """Change of the crystal-field parameters (cm^-1) under the strain tensor ``strain``:
    sum_c e_c dB/de_c with e_c the tensor components (not the engineering shears).

    coupling: from :func:`strain_coupling`; components that are absent count as zero.
    """
    e = _symmetric(strain, "the strain")
    out: dict[str, float] = {}
    for name, (a, b) in zip(COMPONENTS, _PAIRS):
        for parameter, value in coupling.get(name, {}).items():
            out[parameter] = out.get(parameter, 0.0) + float(e[a, b]) * value
    return out


def strain_from_stress(stress_GPa, compliance) -> np.ndarray:
    """Strain tensor (3 x 3) from a stress in GPa and a compliance matrix in 1/GPa.

    stress_GPa: symmetric 3 x 3 tensor, or (s_xx, s_yy, s_zz, s_yz, s_xz, s_xy); tension is
    positive, so a hydrostatic pressure P is -P times the unit matrix.

    compliance: 6 x 6 matrix S in the usual Voigt convention, (e_xx, e_yy, e_zz, 2 e_yz, 2 e_xz,
    2 e_xy) = S stress (J. F. Nye, *Physical Properties of Crystals*, 1957, ch. 8), in the same
    axes as the stress. The returned shear components are half the engineering strains.

    To use the result with :func:`strain_coupling` both must be in the axes of the environment:
    with rows of ``A`` the new axes in the old frame, e_new = A e A^T.
    """
    s = np.asarray(stress_GPa, float)
    if s.shape == (3, 3):
        s = _symmetric(s, "the stress")
        s = np.array([s[a, b] for a, b in _PAIRS])
    elif s.shape != (6,) or not np.isfinite(s).all():
        raise ValueError("the stress must be a 3 x 3 tensor or six Voigt components")
    matrix = np.asarray(compliance, float)
    if matrix.shape != (6, 6) or not np.isfinite(matrix).all():
        raise ValueError("the compliance must be a finite 6 x 6 matrix")
    if np.abs(matrix - matrix.T).max() > 1e-8 * np.abs(matrix).max():
        raise ValueError("the compliance matrix must be symmetric")
    voigt = matrix @ s
    voigt[3:] /= 2
    e = np.empty((3, 3))
    for value, (a, b) in zip(voigt, _PAIRS):
        e[a, b] = e[b, a] = value
    return e


# ---------------------------------------------------------------- electric field

def electric_operator(ion, A: Mapping[str, float], E, local_field: float = 1.0,
                      group=None) -> np.ndarray:
    """H_E (cm^-1) of a static electric field E (V/m, in the axes of the crystal field), dense.

        H_E = -mu_eff.E = +e local_field E.D_eff,     mu_eff = -e D_eff,

    with D_eff = :func:`~starkfield.optical.dipole_operator` (ion, A), the effective dipole of the
    optical transitions, in cm.

    Why the same operator: let V be the odd crystal field, which mixes the configuration l^n with
    configurations of opposite parity at a mean energy Delta above it. With P the projector on
    l^n and Q on the others, second-order perturbation theory in V - mu.E gives the terms linear
    in E, -(1/Delta) P [V Q (-mu.E) + (-mu.E) Q V] P = -E.[-(1/Delta) P (V Q mu + mu Q V) P],
    and the bracket is the effective transition dipole of the states mixed by V (B. R. Judd,
    Phys. Rev. 127, 750 (1962); G. S. Ofelt, J. Chem. Phys. 37, 511 (1962)). This is the closure
    approximation: one Delta for both the absorption and the static field. Any part of A from
    polarised ligands (dynamic coupling) is that at optical frequencies.

    Consequences:

    * Intensities are quadratic in A, so they do not fix the overall sign of A, and the sign of
      a linear Stark shift computed from fitted A is unknown.
    * A fitted with an optical local-field factor is the bare ion's; in a static field the field
      at the ion is E times the *static* local factor. Give it as ``local_field`` (default 1);
      it is not computed from a refractive index.
    * The field also moves the ligands (and other ions). This is a separate contribution: give
      the displacements per V/m to :func:`~starkfield.phonon.coupling_from_displacement` and add
      the resulting B^k_q.
    * The quadratic Stark effect of the excited configurations (terms in E^2) is not included.

    The lambda = 0 term of D_eff, which shifts all states of l^n alike (on polar sites; it cancels
    in transitions within l^n), is left out.

    With ``group``, A is checked against the site symmetry: a site with inversion allows none.
    """
    if not np.isfinite(local_field):
        raise ValueError("local_field must be finite")
    field = finite_vector(E, "E (V/m)")
    d = dipole_operator(ion, A, group)                     # cm
    factor = E_SI / (H_SI * C_SI) * 1e-4                   # e D[cm] E[V/m] / (h c), in cm^-1
    return factor * local_field * np.tensordot(field, d, 1)


# ---------------------------------------------------------------- levels

def _matrix(ion, V) -> np.ndarray:
    """V as a dense Hermitian matrix in the ion basis; dicts are crystal-field parameters."""
    if isinstance(V, (Mapping, CrystalField)):
        return _derivative_of(ion).matrix(V)
    m = V.toarray() if sparse.issparse(V) else np.asarray(V)
    if m.shape != (ion.dim, ion.dim) or not np.isfinite(m).all():
        raise ValueError(f"V must be a finite {ion.dim} x {ion.dim} matrix or a dict of B^k_q")
    if np.abs(m - m.conj().T).max() > 1e-8 * np.abs(m).max():
        raise ValueError("V must be Hermitian")
    return m


def _clusters(values: np.ndarray, tol: float) -> list[np.ndarray]:
    """Index sets of ascending ``values`` that agree within ``tol``."""
    return np.split(np.arange(len(values)), np.flatnonzero(np.diff(values) > tol) + 1)


def level_response(scheme: LevelScheme, V) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(first, second): E(lambda) = E + lambda first + lambda^2 second for H + lambda V.

    V: dict of B^k_q (cm^-1, e.g. from :func:`strain_field`) or a Hermitian matrix in the ion
    basis. Both lists have one array per level with one entry per state of the level, ascending in
    ``first``: the eigenvalues of V in the degenerate level, and for each the second-order
    coefficient sum_m |<m|V|n>|^2 / (E - E_m), diagonalised among states with equal ``first``.
    Time-even V shifts a Kramers doublet but never splits it.

    Levels of equal energy (a symmetry that was not declared) are treated together and receive the
    sorted values in turn. ``second`` sums over the states held by the scheme only, and is the
    part due to V taken twice: terms of d2H/dlambda2 are not in it. Both orders need
    |lambda V| much smaller than the distance to the next level.
    """
    if scheme.vectors is None:
        raise ValueError("solve with vectors=True for eigenvectors")
    matrix = _matrix(scheme.ion, V)
    w = scheme.vectors.conj().T @ matrix @ scheme.vectors
    energies = scheme.states
    tol = 1e-9 * np.abs(matrix).max()
    group = equal_groups(energies)
    first, second = np.empty(len(energies)), np.empty(len(energies))
    for g in range(group.max() + 1):
        inside, outside = np.flatnonzero(group == g), np.flatnonzero(group != g)
        a, u = np.linalg.eigh(w[np.ix_(inside, inside)])
        c = w[np.ix_(outside, inside)] @ u
        m = c.conj().T @ (c / (energies[inside].mean() - energies[outside])[:, None])
        b = np.empty(len(inside))
        for cluster in _clusters(a, tol):
            b[cluster] = np.linalg.eigvalsh(m[np.ix_(cluster, cluster)])
        first[inside], second[inside] = a, b
    cuts = np.cumsum(scheme.degeneracy)[:-1]
    return np.split(first, cuts), np.split(second, cuts)


def perturbed(hamiltonian: Hamiltonian, params, V, *, k: float = 1.0) -> LevelScheme:
    """Exact levels of H(params) + V without the site symmetry (``group=None``).

    V: dict of B^k_q in cm^-1 (added to the parameters) or a Hermitian, time-even matrix in the
    ion basis. k: orbital reduction factor, kept by the scheme for its g tensors and hyperfine
    levels. Level numbers differ from those with the symmetry where V splits a level.
    """
    values = hamiltonian.resolve(params)
    for name, tie in hamiltonian._ties.items():          # without a group, ties are explicit
        values[name] = sum(c * values.get(free, 0.0) for free, c in tie.items())
    extra = dict(hamiltonian._extra)
    if isinstance(V, (Mapping, CrystalField)):
        for name, value in _derivative_of(hamiltonian.ion).resolve(V).items():
            values[name] = values.get(name, 0.0) + value
    else:
        extra["response_V"] = _matrix(hamiltonian.ion, V)
        values["response_V"] = 1.0
    bare = Hamiltonian(hamiltonian.ion, None, truncate=hamiltonian.truncate, extra=extra)
    return bare.solve(values, k=k)


# ---------------------------------------------------------------- g values and spin transitions

def g_response(scheme: LevelScheme, V, level: int, level2: int | None = None) -> np.ndarray:
    """d(g g^T)/dlambda (3 x 3) of a doublet, or of two singlets, for H + lambda V.

    g g^T is given because the axes of the effective spin are not observable; |g| along the
    direction n is sqrt(n.g g^T.n). V as in :func:`level_response`. The derivative is analytic:
    the two states change by sum_m |m><m|V|i> / (E_i - E_m), m outside the pair, and
    g g^T = 2 tr(t_a t_b) with t_a the traceless part of k L_a + g_s S_a in the pair.
    The arguments ``level`` and ``level2`` are those of :meth:`LevelScheme.g_tensor`.
    """
    scheme.g_tensor(level, level2)                             # refuses what has no g tensor
    index = np.arange(len(scheme))
    chosen = [index[n] for n in (level, level2) if n is not None]
    v = np.hstack([scheme.states_of(i) for i in chosen])
    start = np.r_[0, np.cumsum(scheme.degeneracy)]
    mine = np.concatenate([np.arange(start[i], start[i + 1]) for i in chosen])
    energies = scheme.states
    others = np.setdiff1d(np.arange(len(energies)), mine)
    basis = scheme.vectors[:, others]
    coupling = basis.conj().T @ (_matrix(scheme.ion, V) @ v)
    change = basis @ (coupling / (energies[mine] - energies[others][:, None]))
    z, dz = [], []
    for op in zeeman_operators(scheme.ion, scheme.k):
        z.append(v.conj().T @ (op @ v))
        x = v.conj().T @ (op @ change)
        dz.append(x + x.conj().T)
    t = np.array([m - np.trace(m) / 2 * np.eye(2) for m in z])
    # tr(dt_a t_b) = tr(dz_a t_b), because t_b has no trace
    half = 2 * np.einsum("aij,bji->ab", np.array(dz), t).real
    return half + half.T


@_say_once()
def transition_response(hamiltonian: Hamiltonian, params, V, isotope, levels: Sequence[int],
                        lower: int, upper: int, B=(0.0, 0.0, 0.0), step: float = 1e-2,
                        *, k: float = 1.0, **options) -> float:
    """d(frequency)/dlambda (GHz per unit lambda) of an electro-nuclear transition, H + lambda V.

    ``levels`` are crystal-field levels of ``hamiltonian.solve(params)``; ``lower`` and ``upper``
    number the states of :func:`~starkfield.hyperfine.hyperfine_levels` of that group at the
    field B (tesla), from 0, ascending. ``options`` go to it (r3, kappa, R_Q, gamma_inf,
    lattice; the second-order method is used). k: orbital reduction factor in the Zeeman term.
    V as in :func:`level_response`; the lattice
    quadrupole term (``gamma_inf``) follows V only if V is a dict.

    Central difference with steps of ``step`` and step/2 (cm^-1, largest element of lambda V),
    extrapolated (Richardson). The two states are followed by their overlap, not their number.
    ``ValueError`` if a state is degenerate, cannot be followed, or if the two differences
    disagree by more than 1e-4 of the value (plus rounding): then ``step`` is too large for a
    nearby crossing.

    Near a crossing the slope at lambda = 0 holds only over a tiny range of lambda (171Yb at
    B = 1e-6 T): a smaller ``step`` is needed, and the value must not be extrapolated.
    """
    if "method" in options:
        raise ValueError("only the second-order method is used here")
    field = finite_vector(B, "B (tesla)")
    matrix = _matrix(hamiltonian.ion, V)
    size = np.abs(matrix).max()
    if not (0 < step < np.inf):
        raise ValueError("step must be positive")
    base = hamiltonian.solve(params)
    group = np.hstack([base.states_of(i) for i in np.unique(levels)])

    def states(lam):
        """(energies in GHz, eigenvectors on electron x nucleus states of the ion basis)."""
        v = ({n: lam * x for n, x in _derivative_of(hamiltonian.ion).resolve(V).items()}
             if isinstance(V, (Mapping, CrystalField)) else lam * matrix)
        scheme = perturbed(hamiltonian, params, v, k=k)
        mine = [j for j in range(len(scheme))
                if np.sum(np.abs(group.conj().T @ scheme.states_of(j)) ** 2)
                > scheme.degeneracy[j] / 2]
        if sum(scheme.degeneracy[mine]) != group.shape[1]:
            raise ValueError("the group of levels mixes strongly with others; include them or "
                             "give a smaller step")
        system = hyperfine_levels(scheme, isotope, mine, field, **options).system
        energies, vectors = eigh(system.hamiltonian(field))
        electron = np.hstack([scheme.states_of(j) for j in mine])
        full = vectors.reshape(electron.shape[1], -1, len(energies))
        return energies, np.tensordot(electron, full, 1).reshape(-1, len(energies))

    energies, vectors = states(0.0)
    lower, upper = (range(len(energies))[n] for n in (lower, upper))
    noise = rounding(base.energies) / GHZ
    for n in (lower, upper):
        gaps = np.abs(np.delete(energies, n) - energies[n])
        if gaps.min() <= max(noise, rounding(energies)):
            raise ValueError(f"state {n} is degenerate: its derivative is not defined")
    if size == 0:
        return 0.0

    def difference(h):
        frequency = []
        for lam in (-h, h):
            e, v = states(lam)
            found = []
            for n in (lower, upper):
                weight = np.abs(vectors[:, n].conj() @ v) ** 2
                if weight.max() < 0.9:
                    raise ValueError(f"state {n} cannot be followed; give a smaller step")
                found.append(e[weight.argmax()])
            frequency.append(found[1] - found[0])
        return (frequency[1] - frequency[0]) / (2 * h)

    h = step / size
    coarse, fine = difference(h), difference(h / 2)
    if abs(coarse - fine) > 1e-4 * abs(fine) + 4 * noise / h:
        raise ValueError(f"the differences with two steps disagree ({coarse:g}, {fine:g}); "
                         "give a smaller step")
    return float((4 * fine - coarse) / 3)
