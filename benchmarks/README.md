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

In the run below:

- **First levels.** After the operators exist, the first set of levels takes 27-85 ms in starkfield,
  which builds its symmetry blocks then. dieke needs 9-24 ms and PyCrystalField under 1 ms.
- **Small matrices, against dieke.** For Yb3+ (14 states) one diagonalisation takes about 7 times as
  long (184 against 28 us), and the Jacobian and the fit with the common driver about twice as long.
- **Without a symmetry group** (Nd3+ and Er3+, 364 states), starkfield takes about twice as long as
  dieke for one diagonalisation and 1.5 to 2 times as long for the fit with the common driver.
- **Against PyCrystalField** (one multiplet or term), one diagonalisation of Yb3+ and Nd3+ is 10 to
  20 % slower, and building the term-basis operators of Cr3+ takes 78 ms against 3.5 ms.
- **`LevelFit`** takes about 100-300 ms with the D2d blocks, 15 to 80 times a bare `least_squares`
  call on the same model: it also assigns levels, computes errors and checks what the data fix.
  PyCrystalField's `fitdata` is quicker for Yb3+ (19 against 132 ms) and Nd3+ (91 against 124 ms).

With the D2d blocks and 364 states, starkfield builds the operators 25 to 30 times as fast as dieke,
diagonalises 2 to 3 times as fast, and fits with the common driver 8 to 12 times as fast. Its
Jacobian is analytic; the other two programs have none, so differences are used for them.

## What is compared

- **Same physics.** Before anything is timed, all levels of the two programs are compared. dieke's
  tables are printed to a few digits, so it is allowed 3e-3 cm^-1; the others must agree to
  rounding. The three-body term T7 is left out for all, because dieke's f^3 and f^11 tables have a
  wrong entry in it.
- **dieke** covers the full f^n basis. It has no derivatives and no fit. Its matrices are made dense
  and real once, then summed and passed to `numpy.linalg.eigh`.
- **PyCrystalField** covers one multiplet (`CFLevels`) or one term with spin-orbit coupling
  (`LS_CFLevels`), and diagonalises with a banded solver. The version run here is 2.3.10.
- **Fit, same driver:** the same `scipy.optimize.least_squares` call, with difference derivatives,
  around each program's levels. **Fit, own routine:** `LevelFit` (method `lm`, analytic Jacobian),
  or PyCrystalField's `fitdata` (Powell).
- **Starts.** The data are levels made from known parameters, and the start is 2 % off them. A local
  fit depends on its start in any program: from 10 % off, the Cr3+ term case ended in another
  minimum for every driver except PyCrystalField's `fitdata`.
- **Build operators** is the free-ion, C^k_q, L and S matrices. dieke's constructor also makes them
  all. For PyCrystalField, whose functions are compiled when first used, compilation is included.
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
| import | 591 ms [589-599], CPU 406 | 593 ms [587-630], CPU 422 | 839 ms [807-848], CPU 500 |
| build operators | 32.6 ms [31.1-32.9] | 32.8 ms [30.7-33.5] | 323 ms [314-327], CPU 328 |
| first levels after that | 37.1 ms [34.9-37.6] | 14.7 ms [13.7-16.1] | 8.54 ms [8.41-8.68] |
| one diagonalisation | 184 us [179-194], CPU 178 | 146 us [141-150], CPU 144 | 27.6 us [26.7-29.5], CPU 28.9 |
| one Jacobian | 393 us [390-408], CPU 407 | 288 us [276-298], CPU 285 | 219 us [214-223], CPU 222 |
| fit, same driver | 4.19 ms [4.13-4.43], CPU 4.31 | 3.83 ms [3.81-3.92], CPU 3.91 | 1.95 ms [1.94-1.96], CPU 1.89 |
| fit, own routine | 125 ms [118-126], CPU 120 | 41.4 ms [40.5-41.6], CPU 41.7 | - |
| peak memory after import / build / Jacobian / fits, MB | 75 / 75 / 77 / 77 | 76 / 76 / 76 / 76 | 95 / 96 / 98 / 98 |

starkfield (no symmetry) against starkfield (D2d blocks): levels differ by at most 9.1e-12 cm^-1 (allowed 7.1e-06), derivatives by 9.7e-16.

dieke against starkfield (D2d blocks): levels differ by at most 5.5e-12 cm^-1 (allowed 3.0e-03), derivatives by 5.1e-10.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 8.9e-08; starkfield (D2d blocks) own routine 8.4e-11; starkfield (no symmetry) same driver 2.5e-07; starkfield (no symmetry) own routine 3.6e-10; dieke same driver 8.3e-11.

### Nd3+, full basis: 364 states; fit of 5 parameters to 30 levels

| task | starkfield (D2d blocks) | starkfield (no symmetry) | dieke |
|---|---|---|---|
| import | 606 ms [586-617], CPU 391 | 608 ms [604-643], CPU 469 | 1.05 s [0.914-1.06], CPU 0.703 |
| build operators | 547 ms [534-559], CPU 531 | 557 ms [551-582], CPU 547 | 16.7 s [16.7-16.9], CPU 16.7 |
| first levels after that | 70.5 ms [70.4-74.1] | 50.8 ms [50.1-51.4] | 23.5 ms [23.5-26.3] |
| one diagonalisation | 3.44 ms [3.27-3.53], CPU 3.42 | 22.7 ms [22.2-23.9], CPU 23.4 | 10.2 ms [9.72-11.6], CPU 10.2 |
| one Jacobian | 2.85 ms [2.8-3.04], CPU 2.86 | 36.9 ms [35.5-38.8], CPU 37.1 | 56.7 ms [54-62.6], CPU 56.2 |
| fit, same driver | 14.5 ms [14.4-15.3], CPU 14.7 | 264 ms [263-269], CPU 266 | 180 ms [173-180], CPU 180 |
| fit, own routine | 268 ms [260-272], CPU 250 | 1.33 s [1.33-1.35], CPU 1.33 | - |
| peak memory after import / build / Jacobian / fits, MB | 75 / 77 / 89 / 95 | 75 / 77 / 97 / 105 | 95 / 144 / 144 / 144 |

starkfield (no symmetry) against starkfield (D2d blocks): levels differ by at most 1.5e-10 cm^-1 (allowed 3.8e-05), derivatives by 4.0e-14.

dieke against starkfield (D2d blocks): levels differ by at most 6.0e-04 cm^-1 (allowed 3.0e-03), derivatives by 1.3e-05.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 3.4e-09; starkfield (D2d blocks) own routine 2.0e-10; starkfield (no symmetry) same driver 8.6e-09; starkfield (no symmetry) own routine 2.8e-10; dieke same driver 9.6e-10.

### Er3+, full basis: 364 states; fit of 5 parameters to 30 levels

| task | starkfield (D2d blocks) | starkfield (no symmetry) | dieke |
|---|---|---|---|
| import | 775 ms [757-797], CPU 562 | 647 ms [645-653], CPU 453 | 1.04 s [0.895-1.09], CPU 0.672 |
| build operators | 615 ms [578-650], CPU 609 | 560 ms [555-570], CPU 562 | 16 s [16-16.3], CPU 16 |
| first levels after that | 85.1 ms [83.1-92.4] | 53.3 ms [53-69.4] | 21.4 ms [20.7-25] |
| one diagonalisation | 4.67 ms [4.21-4.84], CPU 4.51 | 23.9 ms [23.3-24.8], CPU 24.1 | 10.1 ms [8.82-10.7], CPU 9.9 |
| one Jacobian | 3.3 ms [3.23-3.55], CPU 3.42 | 37.9 ms [36.5-39.9], CPU 37.9 | 52.5 ms [50.9-58], CPU 53.1 |
| fit, same driver | 19.7 ms [19.3-21.4], CPU 19.9 | 332 ms [328-341], CPU 328 | 158 ms [151-165], CPU 156 |
| fit, own routine | 295 ms [292-299], CPU 297 | 1.37 s [1.37-1.37], CPU 1.36 | - |
| peak memory after import / build / Jacobian / fits, MB | 74 / 77 / 89 / 95 | 75 / 77 / 97 / 105 | 95 / 139 / 139 / 139 |

starkfield (no symmetry) against starkfield (D2d blocks): levels differ by at most 1.5e-10 cm^-1 (allowed 5.4e-05), derivatives by 5.6e-14.

dieke against starkfield (D2d blocks): levels differ by at most 8.2e-04 cm^-1 (allowed 3.0e-03), derivatives by 1.4e-06.

Largest error of a fitted parameter, cm^-1: starkfield (D2d blocks) same driver 1.3e-09; starkfield (D2d blocks) own routine 6.8e-10; starkfield (no symmetry) same driver 8.0e-10; starkfield (no symmetry) own routine 7.1e-10; dieke same driver 1.0e-09.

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

The whole run took 288 s.
<!-- end of results -->
