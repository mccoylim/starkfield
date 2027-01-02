# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Local environment of an ion: point-group detection, quantisation axes, continuous shape
measure, export and plot. Lengths are in angstrom, charges in units of e.

>>> env = Environment([[0, 0, 2.3], [0, 0, -2.3], [2.3, 0, 0], [-2.3, 0, 0]], -2)
>>> env.find_symmetry()[1]
'D4h'
"""
from __future__ import annotations

import itertools
import logging
from collections import Counter
from dataclasses import dataclass, field, replace
from math import pi, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial.transform import Rotation

from ._citation import MARK
from .export import replacing
from .radial import parse_ion

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------- point-group search

def _nearest_orthogonal(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """R in O(3) minimising sum |R source_i - target_i|^2."""
    U, _, Vt = np.linalg.svd(target.T @ source)
    return U @ Vt


def _permutation(moved: np.ndarray, points: np.ndarray, types: np.ndarray,
                 tol: float) -> tuple[np.ndarray | None, float]:
    """Partner of every moved point among points of the same type, or None if not within tol."""
    dist = np.linalg.norm(moved[:, None] - points[None], axis=2)
    dist[types[:, None] != types[None, :]] = np.inf
    partner = dist.argmin(axis=1)
    worst = float(dist[np.arange(len(moved)), partner].max())
    if worst > tol or len(set(partner)) != len(points):
        return None, worst
    return partner, worst


def _symmetry_operations(v: np.ndarray, types: np.ndarray, tol: float) -> list[np.ndarray]:
    """Orthogonal matrices permuting non-collinear points; the largest closed set found."""
    lengths = np.linalg.norm(v, axis=1)
    alike = (types[:, None] == types[None, :]) & (np.abs(lengths[:, None] - lengths[None]) < tol)
    rarity = alike.sum(axis=1)
    i = min(range(len(v)), key=lambda a: (rarity[a], -lengths[a]))
    sines = np.linalg.norm(np.cross(v[i], v), axis=1) / (lengths[i] * lengths)
    j = min((a for a in range(len(v)) if sines[a] > min(0.3, 0.9 * sines.max())),
            key=lambda a: (rarity[a], -sines[a]))
    normal = np.cross(v[i], v[j])
    normal /= np.linalg.norm(normal)
    found: list[tuple[float, np.ndarray]] = [(0.0, np.eye(3))]
    for a, b in itertools.product(np.flatnonzero(alike[i]), np.flatnonzero(alike[j])):
        image = np.cross(v[a], v[b])
        if np.linalg.norm(image) < 1e-6 or abs(v[a] @ v[b] - v[i] @ v[j]) > 4 * tol * lengths.max():
            continue
        image /= np.linalg.norm(image)
        for sign in (1, -1):                           # proper and improper completions
            R = _nearest_orthogonal(np.array([v[i], v[j], normal]),
                                    np.array([v[a], v[b], sign * image]))
            partner, _ = _permutation(v @ R.T, v, types, 3 * tol)
            if partner is None:
                continue
            R = _nearest_orthogonal(np.vstack([v, normal]), np.vstack([v[partner], R @ normal]))
            partner, worst = _permutation(v @ R.T, v, types, tol)
            if partner is not None and all(np.abs(R - S).max() > 0.05 for _, S in found):
                found.append((worst, R))
    found.sort(key=lambda item: item[0])
    candidates = [R for _, R in found]

    def lookup(M):
        return next((k for k, R in enumerate(candidates) if np.abs(M - R).max() < 0.15), None)

    group = [0]
    for k in range(1, len(candidates)):
        if k in group:
            continue
        trial, frontier = list(group) + [k], [k]
        while frontier:                    # None: a product is missing, reject
            new = []
            for a, b in itertools.product(frontier, trial):
                for M in (candidates[a] @ candidates[b], candidates[b] @ candidates[a]):
                    c = lookup(M)
                    if c is None:
                        new = None
                        break
                    if c not in trial:
                        trial.append(c)
                        new.append(c)
                if new is None:
                    break
            frontier = new
        if frontier is not None:
            group = trial
    return [candidates[k] for k in group]


def _axis(R: np.ndarray) -> np.ndarray:
    """Unit axis of a rotation, rotoreflection or (normal of a) mirror."""
    proper = R * np.sign(np.linalg.det(R))
    _, vectors = np.linalg.eigh((proper + proper.T) / 2)
    return vectors[:, -1]


def _order(R: np.ndarray) -> int:
    power = R
    for n in range(1, 121):
        if np.abs(power - np.eye(3)).max() < 0.1:
            return n
        power = power @ R
    raise ValueError("operation of unbounded order")


def _elements_of(ops: list[np.ndarray]) -> tuple[list, list[np.ndarray]]:
    """([(axis, proper order, rotoreflection order)], mirror normals)."""
    axes: list[list] = []
    mirrors = []
    for R in ops:
        det, trace = np.linalg.det(R), np.trace(R)
        if abs(trace - 3 * det) < 0.1:                 # identity, inversion
            continue
        if det < 0 and abs(trace - 1) < 0.1:
            mirrors.append(_axis(R))
            continue
        axis = _axis(R)
        for entry in axes:
            if abs(entry[0] @ axis) > 0.99:
                break
        else:
            entry = [axis, 1, 1]
            axes.append(entry)
        slot = 1 if det > 0 else 2
        entry[slot] = max(entry[slot], _order(R))
    return axes, mirrors


def _classify(ops: list[np.ndarray]) -> str:
    """Schoenflies symbol of a finite group of orthogonal matrices."""
    size = len(ops)
    proper = sum(np.linalg.det(R) > 0 for R in ops)
    inversion = any(np.abs(R + np.eye(3)).max() < 0.1 for R in ops)
    axes, mirrors = _elements_of(ops)
    if sum(a[1] >= 3 for a in axes) > 1:
        if proper == 12:
            return "Th" if inversion else ("Td" if size == 24 else "T")
        if proper == 24:
            return "Oh" if inversion else "O"
        return "Ih" if inversion else "I"
    n = max([a[1] for a in axes], default=1)
    if n == 1:
        return "C1" if size == 1 else ("Ci" if inversion else "Cs")
    dihedral = proper == 2 * n
    principal = max(axes, key=lambda a: (a[1], a[2]))[0]
    horizontal = any(abs(m @ principal) > 0.99 for m in mirrors)
    if size == proper:
        return f"{'D' if dihedral else 'C'}{n}"
    if dihedral:
        return f"D{n}{'h' if horizontal else 'd'}"
    if horizontal:
        return f"C{n}h"
    return f"C{n}v" if mirrors else f"S{2 * n}"


# ------------------------------------------------------------------------------ environments

# continuous shape measure references (Pinsky & Avnir, Inorg. Chem. 37, 5575 (1998))
def _ring(n: int, radius: float, z: float, phase: float = 0.0) -> list[list[float]]:
    return [[radius * np.cos(2 * pi * k / n + phase), radius * np.sin(2 * pi * k / n + phase), z]
            for k in range(n)]


def reference_shape(name: str) -> np.ndarray:
    """Vertices of an ideal polyhedron, centred at the origin.

    All edges are equal except in the pentagonal bipyramid. Its vertices are all at distance 1 from the
    centre, so the edges are 1.176 in the pentagon and 1.414 to the apices.
    """
    octahedron = np.vstack([np.eye(3), -np.eye(3)])
    cube = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    shapes = {
        "tetrahedron": lambda: cube[[0, 3, 5, 6]],
        "square": lambda: np.array(_ring(4, 1, 0)),
        "octahedron": lambda: octahedron,
        "trigonal_prism": lambda: np.array(
            _ring(3, 1 / sqrt(3), 0.5) + _ring(3, 1 / sqrt(3), -0.5)),
        "pentagonal_bipyramid": lambda: np.array(_ring(5, 1, 0) + [[0, 0, 1], [0, 0, -1]]),
        "cube": lambda: cube,
        "square_antiprism": lambda: np.array(
            _ring(4, 1 / sqrt(2), 2**-1.25) + _ring(4, 1 / sqrt(2), -2**-1.25, pi / 4)),
    }
    if name not in shapes:
        raise KeyError(f"unknown shape {name!r}; known: {sorted(shapes)}")
    return shapes[name]()


def continuous_shape_measure(points: np.ndarray, reference: str | np.ndarray,
                             include_center: bool = True, starts: int = 60) -> float:
    """S = 100 min sum |q_i - p_i|^2 / sum |q_i - <q>|^2 over size, rotation, translation and
    labelling of the ideal shape p (0 = the ideal shape). Pinsky & Avnir (1998).

    ``include_center`` counts the central ion as an extra vertex, as the SHAPE program does. It is at the
    origin of ``points`` and at the origin of a ``reference`` given as an array. The labelling is found by
    multistart assignment/rotation alternation, which is not a proof of the global minimum.

    Only proper rotations are used. For a reference with a mirror plane, an inversion centre or
    another improper operation, as all the named ones have, this makes no difference. A chiral reference
    is not the same shape as its mirror image: S of a left-handed environment to a right-handed
    reference is not 0. The SHAPE program does not distinguish the two (user's guide of version 2.1);
    take the smaller of S(points, p) and S(points, -p) to compare with it.
    """
    q = np.asarray(points, dtype=float)
    p = reference_shape(reference) if isinstance(reference, str) else np.asarray(reference, float)
    if len(p) != len(q):
        raise ValueError(f"the reference has {len(p)} vertices, the environment {len(q)}")
    n = len(q)
    if include_center:
        q, p = np.vstack([q, np.zeros(3)]), np.vstack([p, np.zeros(3)])
    q, p = q - q.mean(axis=0), p - p.mean(axis=0)
    if not (np.linalg.norm(q) > 1e-9 and np.linalg.norm(p) > 1e-9):          # also if nan
        raise ValueError("points that all coincide (or are not finite) have no shape")
    best = 0.0
    for R in Rotation.random(starts, random_state=0).as_matrix():
        order = None
        for _ in range(50):
            overlap = q[:n] @ R @ p[:n].T
            new = linear_sum_assignment(overlap, maximize=True)[1]
            if order is not None and np.array_equal(new, order):
                break
            order = new
            matched = np.vstack([p[order], p[n:]])
            U, _, Vt = np.linalg.svd(q.T @ matched)
            U[:, -1] *= np.sign(np.linalg.det(U @ Vt))     # proper rotation only
            R = U @ Vt
        best = max(best, float(np.trace(R.T @ q.T @ matched)))
    return max(0.0, 100.0 * (1 - best**2 / ((q**2).sum() * (p**2).sum())))


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        raise ValueError("an axis has zero length (is y parallel to z?)")
    return v / norm


def _save(text: str, path: str | Path | None, overwrite: bool) -> str:
    if path is not None:
        with replacing(path, overwrite) as part:
            part.write_text(text, encoding="utf-8")
    return text


def _oriented(v: np.ndarray) -> np.ndarray:
    """Fix the sign of an axis: positive along the input z, else y, else x."""
    for c in (2, 1, 0):
        if abs(v[c]) > 1e-3:
            return v * np.sign(v[c])
    return v


@dataclass
class Environment:
    """An ion at the origin with point ligands.

    ``vectors`` (N, 3) in angstrom, ``charges`` (N,) in units of e. The rows of ``axes`` are the
    current x, y, z expressed in the frame in which the environment was built.
    """
    vectors: np.ndarray
    charges: np.ndarray
    ion: str | None = None
    elements: list[str] | None = None
    labels: list[str] | None = None
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))
    # (ligands it was computed for, name, tol) of the last find_symmetry, for __repr__
    _found: tuple | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.vectors = np.atleast_2d(np.asarray(self.vectors, dtype=float))
        self.charges = np.broadcast_to(np.asarray(self.charges, dtype=float),
                                       len(self.vectors)).copy()
        if np.any(np.linalg.norm(self.vectors, axis=1) < 1e-6):
            raise ValueError("a ligand sits on the ion")
        self.elements = self.elements or ["X"] * len(self.vectors)
        self.labels = self.labels or list(self.elements)

    def __repr__(self) -> str:
        count = Counter(self.elements)
        text = (f"Environment {self.ion or '(no ion)'}: {len(self.vectors)} ligands "
                f"({', '.join(f'{e} {n}' for e, n in count.items())}), "
                f"distances {self.distances.min():.3f}-{self.distances.max():.3f} angstrom")
        if self._found and self._found[0] == self._state():
            text += f"\n  point group {self._found[1]} (tol {self._found[2]:g} angstrom)"
        return text

    def _state(self) -> tuple:
        return self.vectors.tobytes(), self.charges.tobytes(), tuple(self.elements)

    @property
    def distances(self) -> np.ndarray:
        """Ion-ligand distances in angstrom."""
        return np.linalg.norm(self.vectors, axis=1)

    def rotated(self, R: np.ndarray) -> "Environment":
        """Active rotation (or reflection): every ligand vector v becomes R v."""
        R = np.asarray(R, dtype=float)
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
            raise ValueError("R must be orthogonal")
        return replace(self, vectors=self.vectors @ R.T, axes=R @ self.axes)

    def _types(self) -> np.ndarray:
        keys = [(e, round(float(q), 6)) for e, q in zip(self.elements, self.charges)]
        return np.array([keys.index(k) for k in keys])

    def find_symmetry(self, tol: float = 0.05) -> tuple[list[np.ndarray], str]:
        """(operations as O(3) matrices, Schoenflies name) of the ligand set.

        ``tol`` is the largest allowed ligand displacement in angstrom. Ligands are equivalent only
        when element and charge agree. For collinear ligands only the identity (and inversion) is
        returned, with the name Cinfv or Dinfh.
        """
        v, types = self.vectors, self._types()
        if np.linalg.matrix_rank(v, tol=tol) < 2:
            inversion = _permutation(-v, v, types, tol)[0] is not None
            ops = [np.eye(3), -np.eye(3)] if inversion else [np.eye(3)]
            name = "Dinfh" if inversion else "Cinfv"
        else:
            ops = _symmetry_operations(v, types, tol)
            name = _classify(ops)
        self._found = (self._state(), name, tol)
        return ops, name

    def equivalent_groups(self, tol: float = 0.05) -> np.ndarray:
        """Group number of each ligand: ligands related by a symmetry operation share one."""
        ops, _ = self.find_symmetry(tol)
        types = self._types()
        perms = [_permutation(self.vectors @ R.T, self.vectors, types, 3 * tol)[0] for R in ops]
        first = [min(p[i] for p in perms if p is not None) for i in range(len(types))]
        order = list(dict.fromkeys(first))
        return np.array([order.index(f) for f in first])

    def continuous_shape_measure(self, reference: str | np.ndarray,
                                 include_center: bool = True) -> float:
        """See :func:`continuous_shape_measure`."""
        return continuous_shape_measure(self.vectors, reference, include_center)

    def choose_axes(self, method: str = "symmetry", z: np.ndarray | None = None,
                    y: np.ndarray | None = None, tol: float = 0.05,
                    threshold: float = 2.0) -> "Environment":
        """Rotate into local quantisation axes.

        ``z`` and ``y`` are directions in the current Cartesian frame (use ``Crystal.cartesian``
        for lattice directions) and override ``method``:

        - "symmetry": z is the principal (rotation or rotoreflection) axis, or the mirror normal
          for Cs; y is the normal of a mirror containing z, else a two-fold axis. Cubic groups use
          their cube axes. With no symmetry element the inertia method is used.
        - "inertia": z is the outlying principal axis of the ligand moment of inertia.
        - "shape": z is the best approximate 4-, 3-, 5- or 2-fold axis (in this order) whose
          symmetry measure 100 sum |R v - v'|^2 / (2 sum |v|^2) is below ``threshold``.

        The third axis is x = y cross z, so x, y, z are right-handed. Of a ``y`` that is given,
        only the part normal to ``z`` is used. A y that comes from a symmetry element (also with
        ``z`` given and no ``y``) or from the search for a mirror has its sign chosen so that the
        highest ligand off z nearest the xz plane has x > 0; this fixes the signs of the odd-q
        parameters.
        """
        if method not in ("symmetry", "inertia", "shape"):
            raise ValueError("method must be 'symmetry', 'inertia' or 'shape'")
        if z is not None:
            zz = _unit(np.asarray(z, dtype=float))
            if y is None:
                yy = self._y_from_symmetry(zz, *self.find_symmetry(tol))
            else:
                yy = _unit(np.asarray(y, dtype=float) - (np.asarray(y, dtype=float) @ zz) * zz)
        else:
            if y is not None:
                raise ValueError("y can only be given together with z")
            zz = yy = None
            if method == "symmetry":
                ops, name = self.find_symmetry(tol)
                zz = self._z_from_symmetry(ops, name)
                if zz is not None:
                    yy = self._y_from_symmetry(zz, ops, name)
                else:
                    log.info("point group %s fixes no axis: using the moment of inertia", name)
            elif method == "shape":
                zz = self._z_from_shape(threshold)
                if zz is not None:
                    yy = self._y_from_mirror_scan(zz)
                else:
                    log.info("no approximate rotation axis: using the moment of inertia")
            if zz is None:
                zz, yy = self._inertia_axes()
        return self.rotated(np.array([np.cross(yy, zz), yy, zz]))

    def _inertia_axes(self) -> tuple[np.ndarray, np.ndarray]:
        v = self.vectors
        inertia = (v**2).sum() * np.eye(3) - v.T @ v
        values, vectors = np.linalg.eigh(inertia)
        spread = np.abs(values[:, None] - values[None]).sum(axis=1)
        if spread.max() < 1e-6 * values.max():
            log.warning("isotropic moment of inertia: the axes are arbitrary")
        iz = int(spread.argmax())
        iy = min((i for i in range(3) if i != iz), key=lambda i: spread[i])
        return _oriented(vectors[:, iz]), _oriented(vectors[:, iy])

    def _z_from_symmetry(self, ops: list[np.ndarray], name: str) -> np.ndarray | None:
        axes, mirrors = _elements_of(ops)
        axes = [(a, max(p, s)) for a, p, s in axes]
        if name[0] in "TO":                              # cube axes: 4-fold, S4 or 2-fold
            axes = [(a, n) for a, n in axes if n in (2, 4)]
        if not axes:
            return _oriented(mirrors[0]) if mirrors else None
        top = max(n for _, n in axes)
        best = [_oriented(a) for a, n in axes if n == top]
        if len(best) > 1:
            # cubic and icosahedral axes are equivalent; otherwise (D2) the outlying one
            outlier = np.zeros(3) if name[0] in "TOI" else self._inertia_axes()[0]
            best.sort(key=lambda a: (-round(abs(a @ outlier), 3), *(-np.round(a[::-1], 3))))
        return best[0]

    def _y_from_symmetry(self, z: np.ndarray, ops: list[np.ndarray], name: str) -> np.ndarray:
        axes, mirrors = _elements_of(ops)
        twofold = [a for a, p, _ in axes if p % 2 == 0 and abs(a @ z) < 0.05]
        normals = [m for m in mirrors if abs(m @ z) < 0.05]
        if name[0] in "TO":                               # the other cube axes
            cube = [(max(p, s), a) for a, p, s in axes if abs(a @ z) < 0.05 and max(p, s) in (2, 4)]
            candidates = [a for n, a in cube if n == max(m for m, _ in cube)]
        else:
            candidates = []
        candidates = candidates or normals or twofold     # cubic with z off the cube axes as well
        if candidates:
            y = max((_oriented(c) for c in candidates), key=lambda c: tuple(np.round(c[::-1], 3)))
        else:
            y = self._y_from_ligand(z)
        return self._fix_x_sign(z, _unit(y - (y @ z) * z))

    def _y_from_ligand(self, z: np.ndarray) -> np.ndarray:
        """y such that the nearest ligand off the z axis lies in the xz plane."""
        across = self.vectors - np.outer(self.vectors @ z, z)
        off = np.flatnonzero(np.linalg.norm(across, axis=1) > 0.1)
        if not len(off):
            return _unit(np.cross(z, np.eye(3)[np.argmin(np.abs(z))]))
        i = min(off, key=lambda a: (round(float(self.distances[a]), 3), -self.vectors[a] @ z))
        return _unit(np.cross(z, across[i]))

    def _fix_x_sign(self, z: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Choose y (hence x = y cross z) so that the highest off-axis ligand nearest the xz plane
        has x > 0. This fixes the sign of the odd-q parameters."""
        x = np.cross(y, z)
        height, along = self.vectors @ z, self.vectors @ x
        off = np.flatnonzero(np.hypot(along, self.vectors @ y) > 0.1)
        if not len(off):
            return y
        i = max(off, key=lambda a: (round(float(height[a]), 2), round(abs(float(along[a])), 2),
                                    round(float(along[a]), 2)))
        return -y if along[i] < -0.01 else y

    def _operation_measure(self, R: np.ndarray) -> float:
        v, types = self.vectors, self._types()
        cost = (((v @ R.T)[:, None] - v[None]) ** 2).sum(axis=2)
        cost[types[:, None] != types[None, :]] = 1e9
        return 50.0 * cost[linear_sum_assignment(cost)].sum() / (v**2).sum()

    def _z_from_shape(self, threshold: float) -> np.ndarray | None:
        def direction(angles):
            theta, phi = angles
            return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                             np.cos(theta)])

        k = np.arange(150) + 0.5                         # Fibonacci points on a hemisphere
        grid = np.stack([np.arccos(1 - k / 150), k * pi * (3 - sqrt(5))], axis=1)
        for n in (4, 3, 5, 2):
            def measure(angles):
                R = Rotation.from_rotvec(2 * pi / n * direction(angles)).as_matrix()
                return self._operation_measure(R)

            starts = sorted(grid, key=measure)[:6]
            fits = [minimize(measure, s, method="Nelder-Mead",
                             options={"xatol": 1e-7, "fatol": 1e-10}) for s in starts]
            best = min(fits, key=lambda f: f.fun)
            if best.fun < threshold:
                return _oriented(direction(best.x))
        return None

    def _y_from_mirror_scan(self, z: np.ndarray) -> np.ndarray:
        """Normal of the best approximate mirror containing z."""
        e1 = self._y_from_ligand(z)
        e2 = np.cross(z, e1)

        def normal(angle):
            return np.cos(angle[0]) * e1 + np.sin(angle[0]) * e2

        def measure(angle):
            m = normal(angle)
            return self._operation_measure(np.eye(3) - 2 * np.outer(m, m))

        start = min(np.linspace(0, pi, 90, endpoint=False), key=lambda a: round(measure([a]), 8))
        best = minimize(measure, [start], method="Nelder-Mead", options={"xatol": 1e-8})
        return self._fix_x_sign(z, _oriented(normal(best.x)))

    # -- export -------------------------------------------------------------------------------

    def _centre(self) -> tuple[str, int]:
        return parse_ion(self.ion) if self.ion else ("X", 0)

    def to_xyz(self, path: str | Path | None = None, overwrite: bool = False) -> str:
        """XYZ text (ion first, ligand charge as a fifth column); written if ``path`` is given.

        An existing file raises ``FileExistsError`` unless ``overwrite``.
        """
        centre = self._centre()[0]
        lines = [str(len(self.vectors) + 1),
                 f"ion {self.ion or '?'} and ligands (angstrom, e). {MARK}",
                 f"{centre} 0.00000000 0.00000000 0.00000000"]
        lines += [f"{e} {v[0]:.8f} {v[1]:.8f} {v[2]:.8f} {q:g}"
                  for e, v, q in zip(self.elements, self.vectors, self.charges)]
        return _save("\n".join(lines) + "\n", path, overwrite)

    def to_cif(self, path: str | Path | None = None, overwrite: bool = False) -> str:
        """P1 CIF of the cluster in a cubic box much larger than it, ion at the centre (label M0).

        An unnamed ion or ligand is written as element X, which :func:`starkfield.cif.read_cif` accepts.
        An existing file raises ``FileExistsError`` unless ``overwrite``.
        """
        box = 2 * float(self.distances.max()) + 10.0
        centre, charge = self._centre()
        kinds: dict[tuple[str, float], str] = {}
        for e, q in zip(self.elements, self.charges):
            seen = sum(k[0] == e for k in kinds)
            kinds.setdefault((e, float(q)), e if not seen else f"{e}_{seen + 1}")
        lines = [f"# {MARK}", "data_environment",
                 *[f"_cell_length_{x} {box:.6f}" for x in "abc"],
                 *[f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")],
                 "loop_", "_space_group_symop_operation_xyz", "'x, y, z'",
                 "loop_", "_atom_type_symbol", "_atom_type_oxidation_number"]
        lines += [f"{symbol} {q:.8g}" for (_, q), symbol in kinds.items()]
        lines += [f"{centre}_ion {charge}", "loop_", "_atom_site_label",
                  "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
                  "_atom_site_fract_z", "M0 " + f"{centre}_ion 0.5 0.5 0.5"]
        for i, (e, q, v) in enumerate(zip(self.elements, self.charges, self.vectors), 1):
            f = 0.5 + v / box
            lines.append(f"L{i} {kinds[e, float(q)]} {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}")
        return _save("\n".join(lines) + "\n", path, overwrite)

    def plot(self, ax=None):
        """3D sketch of the ion, ligands and axes; returns the matplotlib axes."""
        import matplotlib.pyplot as plt

        if ax is None:
            ax = plt.figure().add_subplot(projection="3d")
        ax.scatter(0, 0, 0, s=120, label=self.ion or "ion")
        for element in dict.fromkeys(self.elements):
            pts = self.vectors[[e == element for e in self.elements]]
            ax.scatter(*pts.T, s=60, label=element)
        for v in self.vectors:
            ax.plot(*np.array([[0, 0, 0], v]).T, color="gray", lw=0.8)
        reach = 1.2 * self.distances.max()
        for i, name in enumerate("xyz"):
            end = reach * np.eye(3)[i]
            ax.plot(*np.array([[0, 0, 0], end]).T, color="black", lw=0.5, ls=":")
            ax.text(*end, name)
        ax.set(xlim=(-reach, reach), ylim=(-reach, reach), zlim=(-reach, reach))
        ax.set_box_aspect((1, 1, 1))
        ax.legend()
        return ax
