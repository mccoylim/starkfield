# Benchmarks

`run.py` times the same tasks in starkfield, dieke and PyCrystalField, on one thread, with each
program in processes of its own. It takes about five minutes and under 0.5 GB of memory here.

```
python benchmarks/run.py                               # starkfield and, if installed, dieke
python benchmarks/run.py --pcf-python OTHER/python     # if PyCrystalField lives in another one
python benchmarks/run.py --update                      # rewrite the results below
```

These are measurements on one machine. They do not show that anything is optimal; what is proved is
in `docs/optimality.tex`. qlanth was not run: it needs Mathematica, and no licence was available.

## Where starkfield is slower

In the runs below:

- **First levels.** After the operators exist, the first set of levels takes 27-73 ms in starkfield,
  which builds its symmetry blocks then. dieke needs 9-20 ms and PyCrystalField under 1 ms.
- **Small matrices, against dieke.** For Yb3+ (14 states) one diagonalisation takes about 7 times as
  long (180 against 26 us), and the Jacobian and the fit with the common driver about twice as long.
- **Without a symmetry group** (Nd3+ and Er3+, 364 states), starkfield takes about 2.5 times as long
  as dieke for one diagonalisation and 1.6 to 2.3 times as long for the fit with the common driver.
- **Against PyCrystalField** (one multiplet or term), one diagonalisation of Yb3+ and Nd3+ is 10 to
  20 % slower, and building the term-basis operators of Cr3+ takes 78 ms against 3.5 ms.
- **`LevelFit`** takes about 100-300 ms with the D2d blocks, 15 to 80 times a bare `least_squares`
  call on the same model: it also assigns levels, computes errors and checks what the data fix.
  PyCrystalField's `fitdata` is quicker for Yb3+ (19 against 132 ms) and Nd3+ (91 against 124 ms).

With the D2d blocks and 364 states, starkfield builds the operators about 30 times as fast as dieke,
diagonalises nearly 3 times as fast, and fits with the common driver 8 to 11 times as fast. One
Jacobian is analytic in starkfield; the other two programs have none, so differences are used for
them. The fit with the common driver uses differences for every program.

## What is compared

- **Same physics.** Before anything is timed, all levels and their derivatives with respect to the
  fitted parameters are compared. dieke's tables are printed to a few digits, so it is allowed
  3e-3 cm^-1 in a level and 1e-3 in a derivative; the others must agree to rounding (derivatives to
  1e-6). The three-body term T7 is left out for all, because dieke's f^3 and f^11 tables have a wrong
  entry in it.
- **dieke** covers the full f^n basis. It has no derivatives and no fit. Its matrices are made dense
  and real once, then summed and passed to `numpy.linalg.eigh`.
- **PyCrystalField** covers one multiplet (`CFLevels`) or one term with spin-orbit coupling
  (`LS_CFLevels`), and diagonalises with a banded solver. The version run here is 2.3.10.
- **Fit, same driver:** the same `scipy.optimize.least_squares` call, with difference derivatives,
  around each program's levels. **Fit, own routine:** `LevelFit` (method `lm`, analytic Jacobian),
  or PyCrystalField's `fitdata` (Powell).
- **Data and starts.** All programs are fitted to the same levels, made by starkfield from known
  parameters, from a start 2 % off them. With its printed tables dieke ends about 2.5e-4 cm^-1 from
  those parameters for Nd3+ and Er3+. A local fit depends on its start in any program: from 10 %
  off, the Cr3+ term case ended in another minimum for every driver except PyCrystalField's `fitdata`.
- **Build operators, full basis.** Both sides make the free-ion matrices that dieke's constructor
  makes (for f^13 only zeta), C^k_q of ranks 2, 4 and 6 for every q, and L and S. starkfield reads
  its reduced matrix elements from tables shipped with the package, which `tools/build_tables.py`
  made once; dieke computes its matrices from the Crosswhite files. "Of which the constructor" is
  `Ion(...)` against `dieke.RareEarthIon(n)`, which makes all of them at once. The dense copies that
  `eigh` needs of dieke's matrices are listed by themselves.
- **Build operators, one multiplet or term.** starkfield makes the free-ion operator, C^k_q and L and
  S; PyCrystalField makes its object with the operators of the same ranks. Its functions are compiled
  when first used, and compilation is included.
- **Memory** is the peak of the whole process, with Python and the libraries.
- The full-basis and the multiplet runs used different interpreters and BLAS libraries (listed
  below). Compare columns within a table, not tables with each other. Other jobs were running.

<!-- results -->
Machine: 11th Gen Intel(R) Core(TM) i7-11700KF @ 3.60GHz, 16 logical processors, Windows 11. One thread per process. Date of the run: 2026-12-22.

- starkfield, full basis runs: python 3.12.12, numpy 2.0.1, scipy 1.16.0, blas mkl 2023.1-Product
- dieke, full basis runs: python 3.12.12, numpy 2.0.1, scipy 1.16.0, blas mkl 2023.1-Product, dieke 0.5.0
- starkfield, multiplet and term basis runs: python 3.13.2, numpy 2.2.4, scipy 1.15.2, blas scipy-openblas 0.3.28
- PyCrystalField, multiplet and term basis runs: python 3.13.2, numpy 2.2.4, scipy 1.15.2, blas scipy-openblas 0.3.28, PyCrystalField 2.3.10

Times: median [smallest-largest] wall time, then the median CPU time in the same unit (left out for single calls below 0.1 s, since the CPU clock ticks in 16 ms). Import, build and first levels: 3 fresh processes. The rest: 7 batches (fits 3).

### Yb3+, full basis: 14 states; fit of 5 parameters to 7 levels

| task | starkfield (D2d blocks) | starkfield (no symmetry) | dieke |
|---|---|---|---|
| import | 582 ms [553-586], CPU 453 | 592 ms [582-596], CPU 422 | 762 ms [748-773], CPU 500 |
| build operators | 31.5 ms [31-32.4] | 35.6 ms [32.6-44.3] | 307 ms [297-337], CPU 312 |
| ... of which the constructor | 7.92 ms [7.78-8.06] | 8.34 ms [8.3-8.92] | 307 ms [297-337], CPU 312 |
| dense copies for numpy | - | - | 305 us [283-518] |
| first levels after that | 40.3 ms [36.3-41.1] | 15 ms [14-17.9] | 8.61 ms [7.85-9.29] |
| one diagonalisation | 180 us [177-191], CPU 191 | 146 us [141-161], CPU 143 | 26.3 us [25.5-27.2], CPU 28 |
| one Jacobian | 407 us [403-424], CPU 421 | 299 us [285-322], CPU 291 | 236 us [223-246], CPU 239 |
| fit, same driver | 4.41 ms [4.29-4.47], CPU 4.39 | 3.87 ms [3.81-3.97], CPU 3.91 | 1.98 ms [1.97-2.02], CPU 2.06 |
| fit, own routine | 135 ms [132-144], CPU 133 | 39.7 ms [39.2-40.2], CPU 40.2 | - |
| peak memory after import / build / Jacobian / fits, MB | 76 / 76 / 77 / 78 | 77 / 77 / 77 / 78 | 95 / 97 / 99 / 99 |

starkfield (no symmetry) against starkfield (D2d blocks): levels differ by at most 9.1e-12 cm^-1 (allowed 7.1e-06), derivatives by 9.7e-16.

dieke against starkfield (D2d blocks): levels differ by at most 5.5e-12 cm^-1 (allowed 3.0e-03), derivatives by 5.1e-10.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 8.9e-08; starkfield (D2d blocks) own routine 8.4e-11; starkfield (no symmetry) same driver 2.2e-08; starkfield (no symmetry) own routine 2.9e-10; dieke same driver 3.7e-10.

### Nd3+, full basis: 364 states; fit of 5 parameters to 30 levels

| task | starkfield (D2d blocks) | starkfield (no symmetry) | dieke |
|---|---|---|---|
| import | 571 ms [570-604], CPU 438 | 569 ms [555-575], CPU 391 | 768 ms [746-788], CPU 578 |
| build operators | 524 ms [519-549], CPU 516 | 515 ms [493-536], CPU 516 | 15.6 s [15.5-15.6], CPU 15.5 |
| ... of which the constructor | 8.81 ms [8.35-9.61] | 9.69 ms [9.4-11.6] | 15.6 s [15.5-15.6], CPU 15.5 |
| dense copies for numpy | - | - | 26.8 ms [24.8-29.9] |
| first levels after that | 72.5 ms [68.2-73.3] | 48.6 ms [46.7-48.6] | 18.1 ms [16.9-18.8] |
| one diagonalisation | 3.24 ms [3.02-3.41], CPU 3.26 | 22 ms [20.5-23], CPU 21.6 | 9.15 ms [9.05-9.62], CPU 9.16 |
| one Jacobian | 2.77 ms [2.71-2.9], CPU 2.77 | 36 ms [35.2-36.9], CPU 35.2 | 50.9 ms [50.3-54.2], CPU 52.1 |
| fit, same driver | 14.1 ms [13.9-14.4], CPU 13.9 | 252 ms [251-257], CPU 250 | 160 ms [153-162], CPU 164 |
| fit, own routine | 262 ms [260-268], CPU 266 | 1.19 s [1.18-1.19], CPU 1.19 | - |
| peak memory after import / build / Jacobian / fits, MB | 76 / 78 / 89 / 95 | 76 / 78 / 98 / 105 | 95 / 144 / 144 / 144 |

starkfield (no symmetry) against starkfield (D2d blocks): levels differ by at most 1.5e-10 cm^-1 (allowed 3.8e-05), derivatives by 4.0e-14.

dieke against starkfield (D2d blocks): levels differ by at most 6.0e-04 cm^-1 (allowed 3.0e-03), derivatives by 1.3e-05.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 3.4e-09; starkfield (D2d blocks) own routine 2.0e-10; starkfield (no symmetry) same driver 2.3e-08; starkfield (no symmetry) own routine 2.1e-10; dieke same driver 2.4e-04.

### Er3+, full basis: 364 states; fit of 5 parameters to 30 levels

| task | starkfield (D2d blocks) | starkfield (no symmetry) | dieke |
|---|---|---|---|
| import | 607 ms [577-642], CPU 453 | 622 ms [550-674], CPU 500 | 893 ms [799-916], CPU 562 |
| build operators | 570 ms [519-586], CPU 562 | 576 ms [565-582], CPU 578 | 16 s [15.4-16.1], CPU 15.9 |
| ... of which the constructor | 11.1 ms [9.21-11.7] | 11.3 ms [9.61-12.1] | 16 s [15.4-16.1], CPU 15.9 |
| dense copies for numpy | - | - | 24.1 ms [18.9-24.4] |
| first levels after that | 71.5 ms [68.1-76.5] | 52.7 ms [51.8-53.6] | 20.4 ms [17.5-21.7] |
| one diagonalisation | 3.18 ms [3.05-3.43], CPU 3.16 | 23.4 ms [22.6-28], CPU 22.7 | 8.78 ms [8.54-9.29], CPU 8.62 |
| one Jacobian | 2.92 ms [2.86-3.04], CPU 2.91 | 37.5 ms [36.7-43.5], CPU 36.5 | 47.9 ms [46.5-49.7], CPU 46.9 |
| fit, same driver | 18.4 ms [17.8-18.4], CPU 17.9 | 340 ms [338-348], CPU 328 | 145 ms [143-148], CPU 141 |
| fit, own routine | 280 ms [271-294], CPU 281 | 1.35 s [1.33-1.37], CPU 1.33 | - |
| peak memory after import / build / Jacobian / fits, MB | 76 / 78 / 90 / 96 | 76 / 78 / 98 / 105 | 95 / 139 / 139 / 139 |

starkfield (no symmetry) against starkfield (D2d blocks): levels differ by at most 1.5e-10 cm^-1 (allowed 5.4e-05), derivatives by 5.6e-14.

dieke against starkfield (D2d blocks): levels differ by at most 8.2e-04 cm^-1 (allowed 3.0e-03), derivatives by 1.4e-06.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 1.3e-09; starkfield (D2d blocks) own routine 6.8e-10; starkfield (no symmetry) same driver 5.2e-10; starkfield (no symmetry) own routine 4.2e-10; dieke same driver 2.5e-04.

### Cr3+, full basis: 120 states; fit of 3 parameters to 30 levels

| task | starkfield (D2d blocks) | starkfield (no symmetry) |
|---|---|---|
| import | 624 ms [620-627], CPU 453 | 659 ms [651-678], CPU 453 |
| build operators | 116 ms [116-131], CPU 109 | 118 ms [117-121], CPU 109 |
| first levels after that | 46.6 ms [40.8-51.6] | 20.7 ms [20-24.5] |
| one diagonalisation | 483 us [476-539], CPU 498 | 1.63 ms [1.5-1.97], CPU 1.67 |
| one Jacobian | 941 us [930-1.04e+03], CPU 915 | 2.81 ms [2.43-2.95], CPU 2.65 |
| fit, same driver | 5.38 ms [5.32-5.6], CPU 5.32 | 17.6 ms [17.5-18.2], CPU 17.9 |
| fit, own routine | 155 ms [149-155], CPU 156 | 132 ms [128-135], CPU 133 |
| peak memory after import / build / Jacobian / fits, MB | 75 / 75 / 78 / 79 | 75 / 75 / 78 / 79 |

starkfield (no symmetry) against starkfield (D2d blocks): levels differ by at most 5.1e-11 cm^-1 (allowed 4.3e-05), derivatives by 1.1e-14.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 1.2e-10; starkfield (D2d blocks) own routine 1.4e-11; starkfield (no symmetry) same driver 2.5e-10; starkfield (no symmetry) own routine 5.8e-11.

### Yb3+, multiplet basis: 8 states; fit of 2 parameters to 4 levels

| task | starkfield (D2d blocks) | PyCrystalField |
|---|---|---|
| import | 616 ms [602-636], CPU 438 | 1.21 s [1.16-1.26], CPU 0.844 |
| build operators | 21.3 ms [19.4-21.4] | 702 ms [673-702], CPU 672 |
| first levels after that | 29.3 ms [27.2-32.9] | 681 us [412-707] |
| one diagonalisation | 172 us [166-190], CPU 170 | 144 us [137-160], CPU 142 |
| one Jacobian | 299 us [295-319], CPU 300 | 603 us [567-677], CPU 579 |
| fit, same driver | 1.65 ms [1.65-1.66], CPU 1.66 | 1.82 ms [1.8-1.95], CPU 1.82 |
| fit, own routine | 132 ms [127-137], CPU 130 | 19.1 ms [18.3-20.2], CPU 18.2 |
| peak memory after import / build / Jacobian / fits, MB | 77 / 77 / 77 / 77 | 114 / 149 / 149 / 150 |

PyCrystalField against starkfield (D2d blocks): levels differ by at most 1.1e-13 cm^-1 (allowed 1.3e-06), derivatives by 1.0e-11.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 4.7e-10; starkfield (D2d blocks) own routine 1.1e-13; PyCrystalField same driver 4.5e-10; PyCrystalField own routine 3.4e-13.

### Nd3+, multiplet basis: 10 states; fit of 3 parameters to 5 levels

| task | starkfield (D2d blocks) | PyCrystalField |
|---|---|---|
| import | 598 ms [597-656], CPU 453 | 1.18 s [1.16-1.23], CPU 0.844 |
| build operators | 121 ms [113-125], CPU 125 | 701 ms [698-713], CPU 656 |
| first levels after that | 27 ms [25.6-27.9] | 510 us [499-517] |
| one diagonalisation | 178 us [170-190], CPU 181 | 162 us [155-177], CPU 161 |
| one Jacobian | 323 us [313-347], CPU 313 | 951 us [913-1.01e+03], CPU 977 |
| fit, same driver | 2.78 ms [2.75-2.94], CPU 2.88 | 3.25 ms [3.21-3.71], CPU 3.25 |
| fit, own routine | 124 ms [119-140], CPU 125 | 90.6 ms [89.3-92.5], CPU 93.8 |
| peak memory after import / build / Jacobian / fits, MB | 77 / 77 / 77 / 78 | 114 / 149 / 150 / 150 |

PyCrystalField against starkfield (D2d blocks): levels differ by at most 5.7e-14 cm^-1 (allowed 1.3e-06), derivatives by 6.3e-12.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 1.7e-11; starkfield (D2d blocks) own routine 2.3e-12; PyCrystalField same driver 4.4e-11; PyCrystalField own routine 4.3e-11.

### Er3+, multiplet basis: 16 states; fit of 5 parameters to 8 levels

| task | starkfield (D2d blocks) | PyCrystalField |
|---|---|---|
| import | 611 ms [588-643], CPU 438 | 1.08 s [1.07-1.17], CPU 0.844 |
| build operators | 135 ms [126-138], CPU 141 | 701 ms [687-719], CPU 656 |
| first levels after that | 29 ms [28-31.7] | 554 us [545-596] |
| one diagonalisation | 190 us [180-203], CPU 190 | 224 us [218-237], CPU 230 |
| one Jacobian | 378 us [361-393], CPU 399 | 2.36 ms [2.26-2.57], CPU 2.39 |
| fit, same driver | 4.14 ms [4.13-4.24], CPU 3.91 | 6.75 ms [6.6-7.46], CPU 6.94 |
| fit, own routine | 127 ms [127-129], CPU 125 | 168 ms [160-173], CPU 164 |
| peak memory after import / build / Jacobian / fits, MB | 77 / 77 / 77 / 77 | 113 / 149 / 149 / 150 |

PyCrystalField against starkfield (D2d blocks): levels differ by at most 1.4e-13 cm^-1 (allowed 1.2e-06), derivatives by 2.0e-10.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 8.5e-09; starkfield (D2d blocks) own routine 3.4e-13; PyCrystalField same driver 7.7e-09; PyCrystalField own routine 1.8e-11.

### Cr3+, term basis: 28 states; fit of 3 parameters to 14 levels

| task | starkfield (D2d blocks) | PyCrystalField |
|---|---|---|
| import | 629 ms [619-661], CPU 375 | 1.13 s [1.07-1.18], CPU 0.844 |
| build operators | 77.8 ms [77.3-91.9] | 3.49 ms [3.43-3.8] |
| first levels after that | 28.8 ms [27.2-31.7] | 691 us [644-720] |
| one diagonalisation | 213 us [207-229], CPU 205 | 364 us [346-376], CPU 365 |
| one Jacobian | 380 us [372-407], CPU 392 | 2.26 ms [2.12-2.8], CPU 2.21 |
| fit, same driver | 3.72 ms [3.65-4.01], CPU 3.73 | 8.55 ms [8.28-8.93], CPU 8.37 |
| fit, own routine | 97.7 ms [96.9-104], CPU 99 | 101 ms [96.3-102], CPU 99 |
| peak memory after import / build / Jacobian / fits, MB | 77 / 77 / 77 / 77 | 114 / 114 / 116 / 116 |

PyCrystalField against starkfield (D2d blocks): levels differ by at most 1.8e-11 cm^-1 (allowed 2.0e-05), derivatives by 6.9e-10.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 1.1e-11; starkfield (D2d blocks) own routine 7.0e-12; PyCrystalField same driver 5.2e-11; PyCrystalField own routine 2.8e-10.

The tables of Yb3+, Nd3+ and Er3+ in the full basis are from a second run of these three cases on the
same day (228 s); the others are from the first run of all cases (288 s).
<!-- end of results -->
