# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The solver behind :func:`starkfield.holes.burn`: rate equations of stacks of classes, and the
burning light followed into a crystal that absorbs it.

In a slice of optical depth tau (frequency by frequency), the light that enters as T leaves as
T exp(-tau), and the ions of the slice see on average T (1 - exp(-tau)) / tau. So they absorb
T (1 - exp(-tau)) photons for every photon that entered the crystal: what the light loses."""
from __future__ import annotations

import numpy as np

_BLOCK = 2_000_000          # numbers in the matrices of one block of classes, slices and all
_CUTS = 10000               # carried edges x lines x steps, above which _pieces leaves them out
_LEFT = 0.1                 # optical depth of the line's wing below which its pieces may be coarse


def _distinct(values):
    """The values sorted, without the slivers that rounding leaves."""
    values = np.unique(values)
    return values[np.diff(values, prepend=-np.inf) > 1e-12]


def _width(apart, total, fwhm):
    """The default width of a piece: half a line distance, at least 1/50 of what is lit near the
    line; finer for a narrow line, down to 1/200 of what is lit."""
    return min(max(apart / 2, total / 50), max(fwhm / 25, total / 200))


def _note(steps, widest, fwhm, left_out):
    """Words for the case that pieces up to ``widest`` may be too wide, else None: for the line,
    or, where edges were ``left_out``, for the burns and the gaps between them."""
    finest = fwhm / 25
    if left_out:
        each = [intervals for intervals, _, _ in steps]
        for intervals in [*each, [pair for one in each for pair in one]]:    # and all together
            low, high = np.array(sorted(intervals)).T
            gaps = low[1:] - np.maximum.accumulate(high)[:-1]
            finest = min(finest, (high - low).min() / 2, gaps[gaps > 1e-12].min(initial=np.inf) / 2)
    if widest <= 1.01 * finest:
        return None
    return (f"the frequency pieces, up to {widest:.3g} GHz wide, are wide against the structure "
            f"({finest:.3g} GHz), and Burnt.error may miss part of the error: halve the resolution "
            f"once (resolution={widest / 2:.2g}) and compare")


def _pieces(steps, resolution, lines, line, depth):
    """The frequency pieces, each with light of one intensity, as (coarse [piece, 2], fine
    [piece, 2], note). ``lines``: the frequencies E_u - E_l of the lines that absorb.

    Near the ions means within 2 widths of a line, or as far as the crystal, of optical depth
    ``depth`` at the centre, keeps more than _LEFT: the wings of a Lorentzian go far.

    The burn ranges are cut at all their ends, and at these ends carried from one line of an ion to
    another (e + nu_b - nu_a): there the holes and antiholes of a burn have their edges, which a
    later step, or the same one, finds. Every stretch then goes into equal pieces, ``count`` coarse
    and 2 count + 1 fine ones, no wider than 2 and 1 resolution: the two sets share no cut inside
    a stretch, so no symmetry of the structure can make them agree. ``note``: words for the case
    that the pieces may be too wide.

    Carried edges are left out where there are more than _CUTS / (lines x steps) of them (and more
    than 200): the time grows as cuts x lines x steps."""
    intervals = np.array([pair for intervals, _, _ in steps for pair in intervals])
    lines = _distinct(lines)
    fwhm = np.inf if line is None else line[1]
    centres = lines + (0.0 if line is None else line[0])
    cuts = intervals.ravel()
    core = reach = 2 * fwhm                       # beyond: hardly an ion, unless deep or Lorentzian
    if line is not None:
        ratio = max(depth / _LEFT, 1.0)           # the line at its centre over what matters
        far = np.sqrt(ratio - 1) if line[2] == "lorentzian" else np.sqrt(np.log2(ratio))
        reach = max(core, fwhm / 2 * far)
        cuts = np.r_[cuts, centres - core, centres + core, centres - reach, centres + reach]
        if line[2] == "lorentzian":            # the far wings in stretches that double
            far = reach * 2.0 ** np.arange(1, 20)
            cuts = np.r_[cuts, centres.min() - far, centres.max() + far]

    def stretches(cuts):                          # what is lit, and whether ions are near
        cuts = _distinct(cuts)
        a, b = cuts[:-1], cuts[1:]
        middle = (a + b) / 2
        inside = np.zeros(len(middle), bool)
        for low, high in intervals:
            inside |= (middle > low) & (middle < high)
        near = np.ones(len(middle), bool)
        if line is not None:
            near = (np.abs(middle[:, None] - centres) < reach).any(axis=1)
        return a[inside], b[inside], near[inside]

    def in_core(a, b):
        if line is None:
            return np.ones(len(a), bool)
        return (np.abs((a + b)[:, None] / 2 - centres) < core).any(axis=1)

    a, b, near = stretches(cuts)
    total = (b - a)[in_core(a, b)].sum()          # what sets the width
    apart = np.diff(lines).min(initial=np.inf)
    default = resolution is None
    if default:
        resolution = _width(apart, total, fwhm)

    # the ends of the burns on the other lines, a part at a time: no further than one too many
    ends, moves = _distinct(intervals.ravel()), _distinct(lines[:, None] - lines)
    limit = max(_CUTS // (len(lines) * len(steps)), 200)
    edges = np.empty(0)
    for part in np.array_split(ends, 1 + len(ends) * len(moves) // 10**5):
        e = (part[:, None] + moves).ravel()
        j = np.clip(np.searchsorted(a, e, side="right") - 1, 0, None)
        edges = _distinct(np.r_[edges, e[(e > a[j] + 1e-12) & (e < b[j] - 1e-12) & near[j]]])
        if len(edges) > limit:
            break
    left_out = len(edges) > limit
    if not left_out:
        a, b, near = stretches(np.r_[cuts, edges])

    width = np.full(len(a), float(resolution))
    if default:                                   # the wings and the tails of the line
        wings = near & ~in_core(a, b)
        width[wings] = max(resolution, (b - a)[wings].sum() / 500)    # many widths: bounded
        if line is not None and line[2] == "lorentzian":     # a tenth of the distance from a line
            away = np.abs((a + b)[~near, None] / 2 - centres).min(axis=1)
            width[~near] = np.maximum(max(resolution, fwhm / 4), away / 10)
        else:
            width[~near] = max(resolution, fwhm / 4, (b - a)[~near].sum() / 20)
    counts = np.maximum(np.ceil((b - a) / (2 * width) - 1e-6), 1).astype(int)
    if (2 * counts + 1).sum() > 20000:
        raise ValueError(f"a resolution of {resolution} GHz cuts the burns into more than "
                         "20000 pieces: give a coarser one")
    widest = ((b - a) / (2 * counts + 1))[near].max(initial=0.0)
    coarse, fine = [], []
    for low, high, count in zip(a, b, counts):
        for pieces, parts in ((coarse, count), (fine, 2 * count + 1)):
            at = np.linspace(low, high, parts + 1)
            pieces += zip(at[:-1], at[1:])
    return np.array(coarse), np.array(fine), _note(steps, widest, fwhm, left_out)


def _through(shifts, hits, pieces, nu, strength, decay, share, ions, steps, start, lifetime,
             kinetic, slices, tolerance):
    """The steps one after the other through the crystal. The excited ions stay excited from one
    step to the next; those left after the last one decay. ``share``: depth of a slice per unit
    of strength, ions and 1/GHz. Returns (populations [slice, class, lower], transmitted
    fraction of every step)."""
    n_u, n_l = strength.shape
    n = n_l if lifetime is None else n_l + n_u
    basis = np.zeros((n_u, n_l, n, n))             # the generator of one line at rate 1
    for u, low in np.ndindex(n_u, n_l):
        basis[u, low, low, low] -= 1
        if lifetime is None:                       # absorbed, the ion has moved at once
            basis[u, low, :n_l, low] += decay[u]
        else:                                      # up, and stimulated down
            basis[u, low, n_l + u, low] += 1
            basis[u, low, low, n_l + u] += 1
            basis[u, low, n_l + u, n_l + u] -= 1
    at = shifts.mean(axis=1)[:, None, None] + nu
    piece = np.searchsorted(pieces[:, 0], at, side="right") - 1      # of use where a burn meets
    # optical depth that class c would add to its piece on line u <- l with all its ions there
    weight = share * ions[:, None, None] * strength / (pieces[:, 1] - pieces[:, 0])[piece]
    state = np.zeros((slices, len(shifts), n))
    state[..., :n_l] = start
    light = []
    for index, (_, photons, time) in enumerate(steps):
        lit = hits[:, index].any(axis=(1, 2)) & (photons > 0)
        rest = np.zeros((n, n))                    # what goes on without light
        if time is not None:
            rest[:n_l, :n_l] = kinetic * time
        if lifetime is not None:
            rest[:n_l, n_l:] += time / lifetime * decay.T
            rest[n_l:, n_l:] -= time / lifetime * np.eye(n_u)
        state[:, ~lit] = state[:, ~lit] @ _exp_rates(rest).T
        if not lit.any():
            light.append(np.empty((0, 3)))
            continue
        multiple = hits[lit, index]
        state[:, lit], out, used = _step(state[:, lit], photons * multiple * strength, piece[lit],
                                         weight[lit], basis, rest, tolerance)
        light.append(np.column_stack([pieces[used], out]))
    if lifetime is not None:                       # the excited ions decay before the probe
        state[..., :n_l] += state[..., n_l:] @ decay
    return state[..., :n_l], light


def _step(state, pump, piece, weight, basis, rest, tolerance):
    """One step for the lit classes, ``state`` [slice, class, level], with the light followed
    through the slices as they bleach. ``pump`` [class, upper, lower]: photons of this step on
    each line at the input face. Exponential midpoint rule, the steps in time chosen so that
    neither a population nor the transmitted fraction of the light misses more than
    ``tolerance``. The matrices of the classes are built block by block, to bound the memory: only
    the depths couple classes. Returns (state, transmitted fraction [lit piece], the lit
    pieces)."""
    c, u, low = np.nonzero(pump)                       # sorted by class
    used, b = np.unique(piece[c, u, low], return_inverse=True)
    n_l = basis.shape[1]
    slices, classes, n = state.shape
    n_b = len(used)
    size = max(_BLOCK // (slices * n * n), 1)
    blocks = [(start, min(start + size, classes), *np.searchsorted(c, [start, start + size]))
              for start in range(0, classes, size)]    # classes, then their lines

    def depths(p):                       # optical depth of every slice, [slice, piece]
        total = np.zeros(slices * n_b)
        for _, _, i, j in blocks:
            here = c[i:j], u[i:j], low[i:j]
            difference = p[:, here[0], here[2]] - (
                p[:, here[0], n_l + here[1]] if n > n_l else 0)
            index = (np.arange(slices)[:, None] * n_b + b[i:j]).ravel()
            total += np.bincount(index, (weight[here] * difference).ravel(), slices * n_b)
        return total.reshape(slices, n_b)

    def flux(tau):                       # of every slice, the mean over it, [slice, piece]
        thick = np.where(tau == 0, 1.0, tau)
        inside = np.where(tau == 0, 1.0, -np.expm1(-thick) / thick)
        return np.exp(tau - np.cumsum(tau, axis=0)) * inside

    def generator(light, block):         # of the whole step, [slice, class, level, level]
        start, end, i, j = block
        rates = np.zeros((slices, end - start, *pump.shape[1:]))
        rates[:, c[i:j] - start, u[i:j], low[i:j]] = pump[c[i:j], u[i:j], low[i:j]] * light[:, b[i:j]]
        return np.einsum("kcul,ulij->kcij", rates, basis, optimize=True)

    done, h = 0.0, 1.0
    out = np.zeros(n_b)
    tau = depths(state)
    half, new, before = np.empty_like(state), np.empty_like(state), np.empty_like(state)
    while done < 1:
        while True:
            light = flux(tau)
            for block in blocks:
                part = slice(block[0], block[1])
                first = generator(light, block)
                half[:, part] = _act((first + rest) * (h / 2), state[:, part])
                before[:, part] = (first @ half[:, part, :, None])[..., 0]
            middle = depths(half)
            light = flux(middle)
            change = 0.0
            for block in blocks:
                part = slice(block[0], block[1])
                second = generator(light, block)
                new[:, part] = _act((second + rest) * h, state[:, part])
                moved = (second @ half[:, part, :, None])[..., 0] - before[:, part]
                change = max(change, np.abs(moved).max(initial=0.0))
            after = depths(new)
            seen = [np.exp(-x.sum(axis=0)) for x in (tau, middle, after)]
            error = h * max(change, np.abs(seen[0] - 2 * seen[1] + seen[2]).max(initial=0.0))
            if error <= tolerance or h < 1e-12:
                break
            h *= max(0.2, 0.9 * np.sqrt(tolerance / error))
        state, new = new, state
        tau = after
        out += h * seen[1]
        done += h
        h = min(1 - done, h * (min(4.0, 0.9 * np.sqrt(tolerance / error)) if error > 0 else 4.0))
    return state, out, used


def _act(q, p):
    """exp(q) p for stacks of rate matrices [..., n, n] and of populations [..., n]."""
    fastest = -np.diagonal(q, axis1=-2, axis2=-1).min(initial=0.0)
    if fastest > 30:
        return (_exp_rates(q) @ p[..., None])[..., 0]
    positive = q + fastest * np.eye(q.shape[-1])            # no term of the series is negative
    term = total = p[..., None]
    order = 0
    while order < fastest or term.max(initial=0.0) > 1e-16 * total.max(initial=0.0):
        order += 1
        term = positive @ term / order
        total = total + term
    return (total / total.sum(axis=-2, keepdims=True))[..., 0]


def _difference(shifts, populations, half_shifts, half):
    """The largest difference between the populations of the classes of two cuttings: each class
    of the finer one against the class of the coarser that holds its middle. No average over the
    finer ones first, which would take away the error of first order."""
    middle = shifts.mean(axis=1)
    j = np.clip(np.searchsorted(half_shifts[:, 0], middle, side="right") - 1, 0, None)
    inside = middle <= half_shifts[j, 1]
    return float(np.abs(populations[inside] - half[j[inside]]).max(initial=0.0))


def _exp_rates(q):
    """exp(q) of a rate matrix (nothing negative off the diagonal, columns summing to zero), or
    of a stack of them, for rates of any size. :func:`scipy.linalg.expm` loses the slow rates
    beside fast ones (about 1e-16 times the largest rate), so: the series of a small step, with no
    term negative, then squared up with the columns kept at sum 1."""
    if not np.isfinite(q).all():
        raise ValueError("the dose or the rates are too large for floating point numbers")
    largest = max(-np.diagonal(q, axis1=-2, axis2=-1).min(initial=0.0), 1.0)
    squarings = int(np.ceil(np.log2(largest)))
    step = np.ldexp(q, -squarings)
    fastest = -np.diagonal(step, axis1=-2, axis2=-1).min(initial=0.0)
    one = np.eye(q.shape[-1])
    positive = step + fastest * one
    term = total = one
    for order in range(1, 22):                     # fastest <= 1: the next term is below 1e-19
        term = term @ positive / order
        total = total + term
    total = total / total.sum(axis=-2, keepdims=True)
    for _ in range(squarings):
        total = total @ total
        total = total / total.sum(axis=-2, keepdims=True)
    return total
