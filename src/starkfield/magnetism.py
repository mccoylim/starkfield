"""Zeeman levels, g tensors, magnetisation, susceptibility and thermal quantities of a level system.

The magnetic moment of one ion is mu = -mu_B (k L + g_s S), k the orbital reduction factor, so
H_Z = mu_B B.(k L + g_s S). In the "multiplet" and "term" bases L and S are projected on the
basis (for a multiplet, L + g_s S = g_J J), which is exact for a field-independent basis.

Magnetisations are in mu_B per ion, fields in tesla, temperatures in kelvin. Molar
susceptibilities are in emu/mol ("cgs", i.e. cm^3/mol) or m^3/mol ("si" = 4 pi 1e-6 x cgs);
heat capacity and entropy in J/(mol K).

A molecular field is the isotropic mean-field coupling B_eff = B + lambda M, with lambda in
T per mu_B of the moment per ion (negative for antiferromagnetic coupling).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment, root

from .constants import G_S, K_B, K_B_SI, MU_0, MU_B, MU_B_SI, N_A
from .levels import above_ground, equal_groups, finite_vector, populations

__all__ = ["GTensor", "ZeemanPath", "g_tensor", "zeeman_operators", "zeeman_levels",
           "magnetization", "sphere_quadrature", "powder_magnetization", "susceptibility",
           "inverse_susceptibility", "heat_capacity", "entropy", "partition_function"]

_AXES = "xyz"


def zeeman_operators(ion, k: float = 1.0) -> list:
    """[k L_a + g_s S_a for a = x, y, z] = -mu_a/mu_B, sparse, in the basis of the ion."""
    return [k * ion.operator("L" + a) + G_S * ion.operator("S" + a) for a in _AXES]


# ---------------------------------------------------------------- g tensor

@dataclass(frozen=True, eq=False)
class GTensor:
    """g values of a doublet, from H = mu_B sum_ab B_a g_ab S_b (effective spin S = 1/2).

    G = g g^T is independent of the basis chosen in the doublet. ``values`` are the principal
    |g|, ascending; ``axes[:, i]`` is the axis of ``values[i]``. ``signed`` = det g, the product
    g_x g_y g_z including its sign, for Kramers doublets (None otherwise). ``matrices`` are the
    2 x 2 matrices of mu_a/mu_B.
    """

    G: np.ndarray
    values: np.ndarray
    axes: np.ndarray
    signed: float | None
    matrices: np.ndarray

    def along(self, direction) -> float:
        """|g| for a field along ``direction``: sqrt(n.G.n)."""
        n = finite_vector(direction, "direction", nonzero=True)
        n = n / np.linalg.norm(n)
        return float(np.sqrt(max(n @ self.G @ n, 0.0)))


def g_tensor(matrices, kramers: bool = True) -> GTensor:
    """GTensor from the matrices Z_a = <i|k L_a + g_s S_a|j> in a doublet, shape (3, 2, 2).

    With Z_a - tr(Z_a)/2 = sum_b g_ab sigma_b/2: G_ab = 2 tr(Z_a Z_b) (traceless parts) and
    det g = 2 Im tr(Z_x [Z_y, Z_z]) (A. Abragam and B. Bleaney, *Electron Paramagnetic
    Resonance of Transition Ions*, 1970; for the sign, L. F. Chibotaru and L. Ungur, J. Chem.
    Phys. 137, 064112 (2012), 10.1063/1.4739763). The traces (equal shifts of both states) do not
    split the doublet and are dropped; they vanish for Kramers doublets.
    """
    z = np.asarray(matrices, complex)
    if z.shape != (3, 2, 2):
        raise ValueError("need the three 2 x 2 matrices of a doublet")
    t = z - np.trace(z, axis1=1, axis2=2)[:, None, None] / 2 * np.eye(2)
    big = 2 * np.einsum("aij,bji->ab", t, t).real
    squares, axes = np.linalg.eigh(big)
    signed = None
    if kramers:
        signed = float(2 * np.imag(np.trace(t[0] @ (t[1] @ t[2] - t[2] @ t[1]))))
    return GTensor(big, np.sqrt(np.clip(squares, 0, None)), axes, signed, -z)


# ---------------------------------------------------------------- Zeeman paths

@dataclass(frozen=True, eq=False)
class ZeemanPath:
    """``energies[f, n]`` (cm^-1) of state n at ``fields[f]`` (T); n follows one state.

    ``vectors[f]`` has the eigenvectors as columns, if requested.
    """

    fields: np.ndarray
    energies: np.ndarray
    vectors: np.ndarray | None = None


def zeeman_levels(hamiltonian, params, fields, k: float = 1.0, *, n_states: int | None = None,
                  vectors: bool = False) -> ZeemanPath:
    """Energies along a path of field vectors, shape (n_fields, 3), following each state.

    States are numbered by ascending energy at the first field (states degenerate there: at the
    second); at the next points they are matched by the largest overlap with the previous
    eigenvectors. Real crossings are therefore followed; an anticrossing is followed adiabatically
    only if the steps resolve it. ``n_states`` keeps only the lowest states at the first field.
    """
    fields = np.array([finite_vector(b, "each field (tesla)")
                       for b in np.atleast_2d(np.asarray(fields, float))])
    blocks = hamiltonian._field_blocks(params, fields, k)

    def solve(block, field):
        _, constant, slopes = block
        return np.linalg.eigh(constant + sum(field[a] * m for a, m in slopes.items()))

    first, second = [], []
    for block in blocks:          # the second point fixes the basis where the first is degenerate
        e, v = solve(block, fields[0])
        e1, v1 = solve(block, fields[1]) if len(fields) > 1 else (e, v)
        first.append(_follow(v1, e, v))
        second.append(e1)
    start = np.concatenate([e for e, _ in first])
    order = np.lexsort((np.concatenate(second), equal_groups(start)))[:n_states]
    owner = np.repeat(np.arange(len(blocks)), [len(e) for e in second])[order]
    column = np.concatenate([np.arange(len(e)) for e in second])[order]

    energies = np.empty((len(fields), len(order)))
    kept = [None] * len(blocks)
    for b in np.unique(owner):
        mine, wanted = np.flatnonzero(owner == b), column[owner == b]
        e, v = first[b]
        path = []
        for f, field in enumerate(fields):
            if f:
                e, v = _follow(v, *solve(blocks[b], field))
            energies[f, mine] = e[wanted]
            if vectors:
                path.append(blocks[b][0] @ v[:, wanted])
        kept[b] = mine, path
    if not vectors:
        return ZeemanPath(fields, energies)
    kept = [x for x in kept if x is not None]
    stack = np.empty((len(fields), hamiltonian.ion.dim, len(order)),
                     np.result_type(*(path[0] for _, path in kept)))
    for mine, path in kept:
        stack[:, :, mine] = path
    return ZeemanPath(fields, energies, stack)


def _follow(previous: np.ndarray, energies: np.ndarray, vectors: np.ndarray):
    """Reorder (and rotate within degenerate sets) ``vectors`` to continue ``previous``."""
    edges = np.flatnonzero(np.diff(equal_groups(energies))) + 1
    clusters = np.split(np.arange(len(energies)), edges)
    overlap = np.abs(previous.conj().T @ vectors) ** 2
    for cluster in clusters:          # only the weight in the whole degenerate set is defined
        if len(cluster) > 1:
            overlap[:, cluster] = overlap[:, cluster].sum(axis=1, keepdims=True)
    _, column = linear_sum_assignment(overlap, maximize=True)
    out = vectors.astype(np.result_type(vectors, previous))
    for cluster in clusters:
        if len(cluster) > 1:
            tracked = np.flatnonzero(np.isin(column, cluster))
            u, _, wh = np.linalg.svd(vectors[:, cluster].conj().T @ previous[:, tracked])
            out[:, column[tracked]] = vectors[:, cluster] @ (u @ wh)     # closest basis
    return energies[column], out[:, column]


# ---------------------------------------------------------------- thermal quantities

def _expectations(vectors: np.ndarray, operators: list) -> np.ndarray:
    """<n|O_a|n> for every state, shape (3, n_states)."""
    return np.array([np.einsum("ij,ij->j", vectors.conj(), op @ vectors).real for op in operators])


def _magnetizations(hamiltonian, params, temperatures, field, k, coupling, operators):
    """M(T) at one external field, shape (n_T, 3), with an optional molecular field."""
    cache: dict = {}

    def moments(b):
        key = tuple(b)
        if key not in cache:
            e, v = hamiltonian.eigenstates(params, b, k)
            cache[key] = e, -_expectations(v, operators)
        return cache[key]

    def bare(b, T):
        e, m = moments(b)
        return m @ populations(e, T)

    out = []
    for T in temperatures:
        m = bare(field, T)
        if coupling:
            solution = root(lambda x: x - bare(field + coupling * x, T), m, tol=1e-13)
            if np.abs(solution.fun).max() > 1e-9:
                raise RuntimeError(f"molecular-field equation not solved at T = {T}, B = {field}")
            m = solution.x
        out.append(m)
    return np.array(out)


def magnetization(hamiltonian, params, T, B, k: float = 1.0,
                  molecular_field: float = 0.0) -> np.ndarray:
    """Magnetisation vector (mu_B per ion) at temperature T and field B.

    M_a = sum_n p_n <n|mu_a/mu_B|n>. T: scalar or array; B: (3,) or (n_B, 3). The result has
    shape (n_T, n_B, 3) with scalar axes removed. With ``molecular_field`` the self-consistent
    solution reached from the uncoupled one is returned.
    """
    temperatures, fields = np.atleast_1d(T), np.atleast_2d(np.asarray(B, float))
    operators = zeeman_operators(hamiltonian.ion, k)
    out = np.stack([_magnetizations(hamiltonian, params, temperatures, b, k, molecular_field,
                                    operators) for b in fields], axis=1)
    index = (0 if np.ndim(T) == 0 else slice(None), 0 if np.ndim(B) == 1 else slice(None))
    return out[index]


def sphere_quadrature(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Directions (2 n^2, 3) and weights (sum 1) for averages over the sphere.

    Gauss-Legendre with n points in cos(theta) times 2 n equal steps in phi: exact for spherical
    harmonics of degree up to 2 n - 1.
    """
    x, w = np.polynomial.legendre.leggauss(n)
    phi = np.pi * (np.arange(2 * n) + 0.5) / n
    sin = np.sqrt(1 - x**2)
    directions = np.stack([np.outer(sin, np.cos(phi)), np.outer(sin, np.sin(phi)),
                           np.outer(x, np.ones(2 * n))], axis=2).reshape(-1, 3)
    return directions, np.repeat(w / (4 * n), 2 * n)


def powder_magnetization(hamiltonian, params, T, B: float, n: int = 8, k: float = 1.0,
                         molecular_field: float = 0.0):
    """Powder average of M along the field (mu_B per ion) for field magnitude B (T).

    Uses ``sphere_quadrature(n)``, halved with M(-B) = -M(B) (time reversal): n^2 field
    directions. M(B n).n contains harmonics of all even degrees, falling off like powers of
    g_J J mu_B B / max(k_B T, level spacing); degrees up to 2 n - 1 are integrated exactly, so
    compare two n to check the accuracy. Scalar T gives a float.
    """
    directions, weights = sphere_quadrature(n)
    # the grid is inversion symmetric: take one of each pair +-n
    upper = (directions[:, 2] > 1e-12) | ((np.abs(directions[:, 2]) <= 1e-12)
                                         & (directions[:, 1] > 0))
    directions, weights = directions[upper], 2 * weights[upper]
    m = magnetization(hamiltonian, params, np.atleast_1d(T), B * directions, k, molecular_field)
    out = np.einsum("tda,da,d->t", m, directions, weights)
    return float(out[0]) if np.ndim(T) == 0 else out


def susceptibility(hamiltonian, params, T, method: str = "vanvleck", units: str = "cgs",
                   k: float = 1.0, molecular_field: float = 0.0, step: float = 1e-4,
                   B=None) -> np.ndarray:
    """Molar susceptibility tensor chi_ab = dM_a/dH_b, shape (3, 3) or (n_T, 3, 3).

    B : field (T, 3 components) at which the derivative is taken, default zero. In a field chi is
        the differential susceptibility: chi_ab n_a n_b is the slope of M.n for a field along n.

    ``method="vanvleck"``: with Z = k L + g_s S and populations p_n,
    dm_a/dB_b = mu_B sum_nm W_nm <n|Z_a|m><m|Z_b|n> - mu_B <Z_a><Z_b>/(k_B T), where
    W_nm = p_n (1 - exp(-(E_m - E_n)/k_B T))/(E_m - E_n), which is p_n/(k_B T) for degenerate
    states and (p_n - p_m)/(E_m - E_n) in general (J. H. Van Vleck, *The Theory of Electric and
    Magnetic Susceptibilities*, 1932). The states are those in the field B.
    ``method="field"``: central difference of the magnetisation at fields B +- ``step`` (T).

    With ``molecular_field`` the states and populations are those in B + lambda M(B), and chi is
    the slope of the self-consistent M(B) that :func:`magnetization` returns.
    """
    scale = {"cgs": 1e6 / (4 * np.pi), "si": 1.0}
    if units not in scale:
        raise ValueError("units must be 'cgs' or 'si'")
    temperatures = np.atleast_1d(np.asarray(T, float))
    if not np.all((temperatures > 0) & np.isfinite(temperatures)):
        raise ValueError("T must be positive and finite")
    field = np.zeros(3) if B is None else finite_vector(B, "B")
    if method == "vanvleck":
        if molecular_field and field.any():
            m = _magnetizations(hamiltonian, params, temperatures, field, k, molecular_field,
                                zeeman_operators(hamiltonian.ion, k))
            chi = np.concatenate([_van_vleck(hamiltonian, params, [t], k, b)
                                  for t, b in zip(temperatures, field + molecular_field * m)])
        else:
            chi = _van_vleck(hamiltonian, params, temperatures, k, field)
        if molecular_field:           # dM = chi0 (dB + lambda dM), chi0 at fixed lambda M
            chi = np.linalg.solve(np.eye(3) - molecular_field * chi, chi)
    elif method == "field":
        fields = field + step * np.vstack([np.eye(3), -np.eye(3)])
        m = magnetization(hamiltonian, params, temperatures, fields, k, molecular_field)
        chi = ((m[:, :3] - m[:, 3:]) / (2 * step)).transpose(0, 2, 1)
    else:
        raise ValueError("method must be 'vanvleck' or 'field'")
    chi = chi * N_A * MU_B_SI * MU_0 * scale[units]     # mu_B/T per ion -> molar
    return chi[0] if np.ndim(T) == 0 else chi


def _van_vleck(hamiltonian, params, temperatures, k, field) -> np.ndarray:
    """dm_a/dB_b at the given field in mu_B per tesla, shape (n_T, 3, 3)."""
    e, v = hamiltonian.eigenstates(params, field if field.any() else None, k)
    z = np.array([v.conj().T @ (op @ v) for op in zeeman_operators(hamiltonian.ion, k)])
    diagonal = np.einsum("aii->ai", z).real
    e = above_ground(e)
    # pairs n <= m, E_n <= E_m; the pair (m, n) adds the complex conjugate
    n, m = np.triu_indices(len(e))
    gap = e[m] - e[n]
    products = np.array([[(za[n, m] * zb[n, m].conj()).real for zb in z] for za in z])
    products[:, :, n != m] *= 2
    out = []
    for T in temperatures:
        beta = 1 / (K_B * T)
        p = populations(e, T)
        # initial states with p < 1e-40 add nothing; n ascends and p descends, so they come last
        stop = np.searchsorted(n, np.count_nonzero(p > 1e-40))
        chi = products[:, :, :stop] @ (p[n[:stop]] * _thermal_weight(gap[:stop], beta))
        mean = diagonal @ p
        out.append(MU_B * (chi - beta * np.outer(mean, mean)))
    return np.array(out)


def _thermal_weight(gap: np.ndarray, beta: float) -> np.ndarray:
    """(1 - exp(-beta gap))/gap for gap >= 0; beta at gap = 0."""
    return np.divide(-np.expm1(-beta * gap), gap, out=np.full(gap.shape, beta), where=gap > 0)


def inverse_susceptibility(hamiltonian, params, T, direction=None, **options):
    """1/chi (mol/emu, or mol/m^3 with units="si") for a powder or along ``direction``.

    The powder value is 1/(trace(chi)/3), which holds in zero field only; ``options`` go to
    :func:`susceptibility`.
    """
    if direction is None and np.any(options.get("B")):
        raise ValueError("in a field the powder average is not trace(chi)/3: give a direction, or "
                         "take the difference of powder_magnetization at two fields")
    chi = susceptibility(hamiltonian, params, T, **options)
    if direction is None:
        return 3 / np.trace(chi, axis1=-2, axis2=-1)
    n = finite_vector(direction, "direction", nonzero=True)
    n = n / np.linalg.norm(n)
    return 1 / np.einsum("...ab,a,b->...", chi, n, n)


def _state_energies(levels, degeneracy) -> np.ndarray:
    """Energy of every state, from zero."""
    if hasattr(levels, "states"):
        if degeneracy is not None:
            raise ValueError("a level scheme has its own degeneracies")
        return above_ground(levels.states)
    if degeneracy is None:
        raise ValueError("give degeneracy= with an array of energies: the number of states of each "
                         "level, or 1 if the array has one energy per state (Hamiltonian.energies "
                         "has one per level); or pass the LevelScheme")
    energies = np.atleast_1d(np.asarray(levels, float))
    return above_ground(np.repeat(energies, np.broadcast_to(degeneracy, energies.shape)))


def heat_capacity(levels, T, degeneracy=None):
    """Schottky heat capacity, J/(mol K): C = R (<E^2> - <E>^2)/(k_B T)^2, and 0 at T = 0.

    levels : a :class:`~starkfield.levels.LevelScheme`, which knows its degeneracies, or an array of
        energies (cm^-1).
    T : scalar or array, not negative.
    degeneracy : required with an array: the number of states of each level, or 1 if every state has
        its own entry. Without the weights a quartet would count like a doublet, which changes
        both C and S.
    """
    e = _state_energies(levels, degeneracy)
    out = []
    for t in np.atleast_1d(T):
        p = populations(e, t)
        x = np.where(p > 0, e, 0.0) / (K_B * t) if t > 0 else np.zeros_like(e)
        out.append(N_A * K_B_SI * (p @ (x - p @ x) ** 2))
    return float(out[0]) if np.ndim(T) == 0 else np.array(out)


def entropy(levels, T, degeneracy=None):
    """Entropy of the level system, J/(mol K): S = -R sum_n p_n ln p_n over the states.

    At T = 0 it is R ln(degeneracy of the ground level). Arguments as in :func:`heat_capacity`.
    """
    e = _state_energies(levels, degeneracy)
    p = np.array([populations(e, t) for t in np.atleast_1d(T)])
    out = -N_A * K_B_SI * np.sum(p * np.log(p, where=p > 0, out=np.zeros_like(p)), axis=1)
    return float(out[0]) if np.ndim(T) == 0 else out


def partition_function(levels, T, degeneracy=None):
    """Partition function Z = sum_n exp(-(E_n - E_0)/(k_B T)) over the states, no unit.

    The energies are counted from the ground level E_0, so Z is the degeneracy of the ground level
    at T = 0 and tends to the number of states at high T. Arguments as in :func:`heat_capacity`.
    """
    e = _state_energies(levels, degeneracy)
    # the population of a ground state is 1/Z, because its Boltzmann factor is 1
    out = [1 / populations(e, t).max() for t in np.atleast_1d(T)]
    return float(out[0]) if np.ndim(T) == 0 else np.array(out)
