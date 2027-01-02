# Conventions of the crystal-field parameters

k = 2, 4, 6 for f shells (2, 4 for d shells). C^k_q = sqrt(4 pi/(2k+1)) Y_kq: Racah normalisation,
Condon-Shortley phases. The Hamiltonian is a sum over the open-shell electrons. z is the main axis
of the site; x lies on a two-fold axis or in a mirror plane, except for D3 in the default setting,
whose two-fold axis is along y (`axes` of `levels --json` says where x, y, z lie for the group at
hand).

## `starkfield` (the default; also `qlanth`, `dieke`, `reid`)

    H = sum_k sum_{q=-k..k} B^k_q C^k_q,    B^k_{-q} = (-1)^q conj(B^k_q)

Only q >= 0 is written: `B44` is the real part B, `B44i` the imaginary part S. For q > 0

    B (C_q + (-1)^q C_-q) + i S (C_q - (-1)^q C_-q)

so a q < 0 is not a parameter of its own.

## `carnall` (also `wybourne-carnall`)

For q > 0, with the names `B44` (B) and `S44` (S):

    B (C_-q + (-1)^q C_q) + i S (C_-q - (-1)^q C_q)

The `starkfield` parameter is B^k_q = (-1)^q (B - i S): the real part changes sign for odd q and
the imaginary part for even q (`S44` = 500 is `B44i` = -500).

## `stevens`

H = sum B_n^m O_n^m on one J multiplet, names `B44`, `B4-4` (m < 0: the sine combinations).
B_n^m = theta_n A_n^m<r^n>, theta_n the Stevens factor alpha, beta or gamma of the multiplet. It
needs the ion, and a project file with `basis multiplet`. In Python and with `convert --ion` no
project file is needed (`starkfield guide python`, "Stevens parameters").

## `ar` (also `hutchings`) and `a`

`ar`: the numbers A_n^m<r^n> (M. T. Hutchings, Solid State Phys. 16, 227 (1964)), names `A44`,
`A4-4`. `a`: the bare A_n^m, which need <r^2>, <r^4>, <r^6> (`--rk`).

## `wybourne` is refused

Papers use the name both for the `starkfield` form and for the `carnall` form. Look at the
Hamiltonian that the paper writes, then say `starkfield` or `carnall`.

## Convert

    starkfield convert A20=50 A44=-900 --from ar --json
    starkfield convert --result fit.json --to carnall --unit-to meV --json

The second line takes a result of `fit --json` and converts its errors with the values (the change
is linear, parameter by parameter).
