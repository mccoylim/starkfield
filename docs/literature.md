# Published crystal-field analyses, repeated with starkfield

Each case is a script in `examples/`. It runs alone and prints the numbers quoted here: `python
examples/<name>.py`. Data and their sources (DOI, table, page) are in `examples/literature/`.
`tests/test_examples.py` checks these numbers (`pytest -m slow` for the long ones).

Words used below. "rms" is the unweighted root-mean-square level residual in cm^-1. "certified"
means the best fit of this model, data and assignment inside the stated parameter box; it does not
mean the model is physically right. "best found" means the lowest minimum from many local fits, with
no proof that none is lower. "informative" levels leave out those that a free zero or a free
multiplet centre reproduces exactly; "dof" is informative levels minus centres and parameters.

| Case | Paper | What is compared | Published | Ours | Verdict |
|---|---|---|---|---|---|
| 1 Tm2+:CaF2 | Kiss 1962 | two cubic parameters | lambda 18.7, mu 1.08 cm^-1 | 18.65, 1.09; certified in +-4000 cm^-1 | same |
| 2 Yb3+:YAG | Buchanan 1967 | seven levels, then three g | no parameters compared | 4 open combinations; with g, 2 | levels do not fix the field |
| 3 Er3+:LiYF4 | Kulpa 1975 data | rms of 15 informative levels; rms of 11 g_par | 2016 set: 5.38; 2.25 | S4 fit to these levels: 0.45; 0.62 | closer, and g predicted; the 2016 set was not fitted to these data |
| 4 Er3+:YVO4 | Capobianco 1997 | rms, 58 levels | 7.05 (printed set, our code) | 6.88 best found | too close to prefer |
| 5 Nd3+:CaWO4 | Gualtieri 1971 | rms, 24 levels | 9.51 (their set, our code; they print 9.4) | 9.44 certified in +-2500 cm^-1; 3.85 with J mixing | their set is nearly the best of their model; J mixing matters |
| 5 Er3+:CaWO4 | Gualtieri 1971 | rms, 14 levels | 10.32 (rebuilt model; they print 7.19) | 4.64 rebuilt, certified in +-2500 cm^-1; 6.33 with J mixing | data do not fix the field; set D does not give the observed ground doublet |
| 6 Er3+:CaF2 | Moull 2024 (preprint) | the paper's own objective, 23 f values | printed A: 2.035 | 2.035 from the printed A; 2.021 best found | their fit comes out; other A fit about as well |
| 7 Ho3+:LiYF4 | Matmon 2016 | rms of 13 hyperfine spacings, magnitudes | 0.063 | 0.064, hyperfine constant not used | equal |
| 8 171Yb3+ | Kindem 2018, Tiranov 2018 | zero-field spacings, ODMR lines | printed | reproduced; two lines 3.4 MHz off | consistency check |
| 9 Yb2Ti2O7, neutrons | Gaudet 2015 (preprint) | levels, wavefunctions, g_z and g_perp | g 1.85, 3.62 | 1.99, 3.75, also from their wavefunctions | levels agree; printed g do not follow |
| 10 Cr3+:Al2O3 (3d3) | Fairbank 1975 levels, Gen 2020 parameters | rms of 13 line and band positions; ground splitting | 743 (their set, our code, not fitted to these data); 11.46 GHz measured | 67 with seven fitted parameters; 4.9 +- 2.3 GHz predicted, which misses the measured 11.46 | levels fit with Trees alpha; the positions do not determine the ground splitting |
| 11 U3+:LaCl3 | Carnall 1989 (ANL-89/39) | calculated levels; rms, 82 levels | their calculated column: 25.15 | levels from their parameters to 1.26 rms; 25.26; 25.01 with their 17 parameters refitted | their fit comes out; ground g not reproduced (3.88, 2.15; EPR 4.153, 1.520) |
| 12 Nd3+:NdGaO3, field maps | Hiraishi 2026 data, Novak 2013 field | slopes of optical lines, GHz/T | 13.58 (b, pi), 12.82 (c, pi), 23.20 (c, sigma), from the published field | ratios 0.93-1.00, 1.11-1.18, 0.93-1.04; R1 split 9.6-12.7 GHz at B = 0 if sigma and pi share a position without exchange | b pi agrees, c pi does not; moment and spin exchange not told apart; a bending c sigma branch is not explained |
| 13 Yb3+:CaF2, uniaxial stress | Calvo 1974 | two stress coefficients of g, 10^-6 per kg/cm^2 | 2.10, -0.60 measured | point charges 3.65, -1.13; shielded 1.47, -0.43; nothing fitted | signs agree; ratio agrees if the ligands follow the crystal (internal strain not modelled); sizes are off by factors 0.7-1.9; the paper's trigonal calculation has a factor 2 |
| 14 Er3+:KErSe2, neutron spectra and susceptibility | Scheie 2020, the authors' data files | six parameters, two minima | Tables I and II; reduced chi^2 31.9 and 29.8 (another count of points) | fits from them: Table I within 0.8 %, Table II within 1.6 %; neutron chi^2 ratio 0.94 | not determined: both fit; with the paper's temperature factor, added after the first fit |
| 15 167Er3+:Y2SiO5, hyperfine lines | Horvath 2019 (preprint) | 13 lines, MHz; largest g of Z1 | 5.3; 14.11 | 5.4 and 14.11 in the paper's basis of two multiplets, three nuclear numbers fitted; 28 and 13.75 with all states | their g follows in their basis; their lines only with r3 = 10.50, not the printed 10.69; their field does not carry over to the whole basis |

The parameter counts differ in case 3 (see there). In the other rows that compare rms, both sides
have the same data and the same number of crystal-field parameters.

## 1. Tm2+ in CaF2 (`01_tm_caf2.py`)

Three lines, two splittings. With Kiss's two-parameter model (no J mixing) the fit is exact and the
certificate says there is no second solution in the box |B40|, |B60| <= 4000 cm^-1. With J mixing
and zeta free the three lines are again reproduced exactly (zeta 2513.4, B40 -1510.7, B60 435.6): 3
informative levels for 3 parameters, so no degrees of freedom. That certificate holds for zeta
2000-3000, |B40| <= 3047 and |B60| <= 5000 cm^-1, where the observed ground level is the calculated
one. The two models put the unobserved E1/2 level at 544.7 and 608.6 cm^-1, on opposite sides of the
fourfold level at 555.8, so these data cannot say which is right. Without the representation labels
the full model has at least 7 different exact fits.

## 2. Yb3+ in Y3Al5O12 (`02_yb_garnet.py`, `--full`)

Nine B^k_q and zeta against six level differences: 4 combinations are undetermined, and fits that
reproduce every level spread the ground |g| over about 1.0-2.6, 2.7-4.2, 3-5 (12 starts) or
0.1-3, 0.4-4.2, 3-5 (`--full`, 100 starts). Each fit stops somewhere in a flat valley, so the ends of
these ranges differ between computers, by up to 0.6. Adding the three measured g values (9 data,
10 unknowns) the best chi2 is 0.451 (errors of 0.05 on g are our assumption), found from 2 of 12
starts and 22 of 100; these are one parameter set up to the choice of axes. No start reaches the
measured g exactly, and 2 first-order flat directions remain, so there are no error bars.

What do these data then say about the two doublets whose g values were not measured? `--full` takes
every parameter set in the bounds with chi2 <= 1.45, the best plus 1, and looks for the smallest and
the largest of each principal g value (ordered by size, each on its own). For one quantity this is
the usual 68 % interval, if the errors are right.

| doublet | smallest g | middle g | largest g |
|---|---|---|---|
| second of 2F7/2 | 0.10-2.51 | 1.40-2.90 | 2.50-5.80 |
| lowest of 2F5/2 | 0.00-0.37 | 1.30-1.85 | 2.47-2.89 |

The g values of the second doublet are practically not determined. No end lies on a parameter bound.
The ends come from 1800 local searches and are not certified, so the true ranges can only be wider.
`tests/test_examples.py` checks with `LevelFit` that a parameter set reaches each end with a chi2
inside the limit. The ten-parameter fits of the 1967 companion paper were not read and are not
compared.

## 3. Er3+ in LiYF4 (`03_er_liyf4.py`, `--full`)

| | rms, 18 levels | rms, 15 informative | g rms (11 g_par) | Z1 g_par (3.137) | Z1 g_perp (8.10) |
|---|---|---|---|---|---|
| 2016 set, not fitted to these data | 4.91 | 5.38 | 2.25 | 8.45 | 4.46 |
| D2d (5 parameters), levels only | 2.69 | 2.95 | 1.11 | 3.90 | 7.99 |
| S4 (6 parameters), levels only | 0.41 | 0.45 | 0.62 | 2.57 | 8.31 |
| D2d, levels and g | 4.07 | 4.46 | 0.24 | 3.34 | 8.09 |
| S4, levels and g | 1.44 | 1.57 | 0.12 | 3.24 | 8.14 |

4I11/2, 4F9/2 and 4S3/2 have one level each, which their free centre reproduces exactly. So 15
levels inform, and the level fits have 8 (D2d) and 7 (S4) degrees of freedom. In the two "levels
only" rows the g values were in neither the fit nor a prior, so they are predictions; the
representation labels of the levels, which the paper assigns, are used. Each multiplet's centre is
free in all rows and the free-ion part is taken from the 2016 set. The extra S4 parameter (|B64i| =
141 cm^-1; its sign depends on the choice of axes) lowers the level rms from 2.95 to 0.45. It does
not show that S4 always predicts g better: the second-best D2d minimum of the levels (rms 4.08) has
g rms 0.54. The best D2d fit of levels and g puts a level other than the observed one lowest. On the
9 doublets for which the paper lists N. Karayianis's calculated g, his rms is 1.31 and ours (S4,
levels only) 0.68; he fitted spin-orbit and crystal-field parameters to another group's 4I levels
(p. 1317). Signs of g were not compared.

The 2016 set is that of Cheng et al., J. Rare Earths 34, 1048 (2016), with the ratios of its p. 1049.
Its Er3+ parameters were fitted to 108 levels taken from other works (Table 1; sigma 12.0 cm^-1);
Kulpa's paper is not among its references. It puts Z2 and Z3 at 6.0 and 6.9 cm^-1 (observed 17.25,
28.97). Its large g_par of Z1 is the paper's own result: Table 3 prints g_z, g_x = 8.452, 4.376
(measured 3.137, 8.105); ours are 8.446, 4.456. The g_x differs by 0.08, more than rounding of the
printed parameters explains if g_z agrees too (g_x >= 4.44 at g_z = 8.452); the cause is not known.
The paper itself proposes B64 = -580 (with B20 = 344) to repair this: printed 3.062, 8.037, ours
3.065, 8.148, again with g_x higher by 0.11.

## 4. Er3+ in YVO4 (`04_er_yvo4.py`, `--full`)

The paper prints an rms of 6.71 for 59 levels and does not define it; the calculated values of its
Table 3 give 6.75 over the 58 rows (6.70 if divided by 59). With its parameters our calculation
gives 7.05 (J mixing differs slightly). Every multiplet with data has at least two levels, so all 58
inform: 40 degrees of freedom. Starting from its set a local fit reaches 6.93. From many starts
there are three minima, 6.88, 6.90 and 6.93, with B20 between -192 and -222.5 and B40 between 186
and 224 cm^-1; 400 starts find nothing lower. The differences are too small to prefer one, and
errors scaled by sqrt(chi2/dof) are 24 to 39 cm^-1. Leaving one level out, the fit predicts it with
an rms of 10.1, against 6.88 in the fit. The measured ground g_par, g_perp (3.544, 7.085, Ranon 1968
as quoted later) are not given by the printed set (6.26, 5.71) or by the level fit (6.01, 5.81).
With g in the fit they are nearly reached (3.57, 7.13) at a level rms of 8.75.

## 5. Nd3+ and Er3+ in CaWO4 (`05_cawo4.py`)

The authors fitted without J mixing, minimising the unweighted sum of squares from each multiplet's
centre of gravity (p. 1541). For Nd (set B) our rebuilt model reproduces their residuals (9.51; the
printed rows of Table II give 9.54, the paper states 9.4). The certified minimum for the printed
representations in |B^k_q| <= 2500 cm^-1, 9.44 (15 degrees of freedom), is next to their set (B44,
B64 with both signs reversed give the same levels). So their set is within 0.07 cm^-1 in rms of the
best that model can do. The same five parameters with J mixing give 3.85, and leaving one level out,
6.6.

For Er the authors' wavefunctions are not printed, and with ours their set D gives 10.32, not 7.19
(the rows of Table IV give 6.87): the rebuilt model is not theirs, and the certified 4.64 (same box,
and the certificate finds nothing lower outside it; 5 degrees of freedom) does not test their fit.
With J mixing there are two minima within 1 % (B40 = 130 or -227 cm^-1) and the leave-one-out rms is
20.7: these 14 levels do not determine the field.

Set D does not give the observed ground doublet: its lowest doublet of 4I15/2 holds M = 1/2 mod 4 (g 0.987 along and
8.430 across c), and the M = 3/2 doublet that the paper itself, Wortman and Bernal find lowest is 11.5 cm^-1 higher (3.226,
5.873; measured 1.247, 8.38).

## 6. Er3+ in CaF2, transition intensities (`06_er_caf2_intensity.py`)

The paper's intensity fit minimises the sum of |(measured - calculated)/(measured + calculated)|^2
over the oscillator strengths (sec. 5.3.1, p. 13). It does not say how many lines; Table 2 has 23
that are measured and not marked as left out.

| objective | lines | bound | best found | printed A |
|---|---|---|---|---|
| the paper's ratio | 23 | none | 2.021 | 2.035 |
| the paper's ratio, F4 + F5 summed | 22 | none | 1.798 | 1.846 |
| equal weights, sum of (measured - calculated)^2 | 23 | 1.075e8 | 1.085e8 | 3.236e8 |
| equal weights, F4 + F5 summed | 22 | 1.390e7 | 2.201e7 | 2.288e8 |

With 23 lines a local fit from the printed A ends at (489, 114, -190, -134, 74, -197), within 4 of
the printed (486, 110, -189, -133, 74, -197) in 1e-12 cm: the printed set is a minimum of the
paper's own objective. It is not the lowest found (2.021), and further minima lie at 2.047 and
2.088, with quite different A. F4 and F5 of 2H11/2 have the same representation and mix, so we also
fit their sum: the local fit from the printed A then moves to (497, 160, -182, -132, 83, -189),
inside the printed errors (1.824), and the lowest minima are 1.798, 1.817 and 1.824. The ratio is
not quadratic in f, so there is no convex bound and "best found" is not certified. With equal
weights there is one (A A^T relaxed to a positive matrix); it comes out with rank 4 and is not
reached.

With |measured - calculated|^2 the paper says "the sign of A^2_10 became negative". Our
equal-weight fit from the printed A keeps A210 positive and turns A230 negative (-61; -95 with F4 +
F5 summed). A230 (110 +- 93) is the one with the large uncertainty, A210 (486 +- 61) is not, so the
sentence may mean A^2_30; that is our reading.

Every set has a twin that gives the same f on every line: each pair (A_lambda-1,0, A_lambda+1,0)
reflected, which changes the sign of the dipole along C3 against the dipole across it. The twin of
the printed set is (205, 454, -153, -173, -191, 89). These intensities cannot choose between them.
Our f from the printed A agree with the printed calculation within 2 % (as a fraction of f + 50e-10)
with F4 and F5 summed; taken singly these two differ by 7 and 5 %. This is an arXiv preprint; no
journal version was found.

Two things in it do not follow from its printed parameters. Our multiplet centres lie 5 to 18 cm^-1
below its calculated ones (Table 2, p. 10) in all seven excited multiplets with the Carnall (`_cw`)
operator tables, 13 to 49 with the corrected magnetic operators, while the splittings agree to 0.7
and 2.2 cm^-1; the cause is not known (no change of a single printed free-ion parameter removes it).
And the g_par and g_perp headings of Table 4 (p. 12) seem exchanged: it prints g_par = 0 for the
gamma_5,6 doublets, where symmetry makes g_perp vanish.

## 7. Ho3+ in LiYF4, hyperfine structure (`07_ho_liyf4.py`)

Both calculations use the same crystal field, fitted elsewhere to LiHoF4 data. Ours takes a_l from a
tabulated <r^-3> and the nuclear moment instead of the printed constant. Magnitudes are compared:
the paper prints signed spacings, and its calculated sign differs from the measured one for 4 of the
13 (with signs its rms would be 0.094 cm^-1), while our script computes no sign. Over the magnitudes
of the 13 measured spacings the rms is 0.064 cm^-1 against 0.063; for 5I8 and 5I7 it is 0.015
against 0.016. In 5I6, 5I5 and 5F5, whose levels lie close together, both miss several spacings by a
factor of two or more. The script also gives the fields along c where electro-nuclear levels of the
ground doublet cross (every 22.6 mT); the paper has no field data.

## 8. 171Yb3+ in YVO4 and Y2SiO5, zero field (`08_yb171.py`)

The printed spin Hamiltonians give the printed spacings to 5 MHz or better. Seven of nine measured
ODMR lines agree within 0.8 MHz; two lines of Y2SiO5 site I are 3.4 and 3.3 MHz off, more than the
quoted linewidths. The tensors come from EPR (ground state of YVO4) and from spectroscopy like that
compared here, so this checks transcription and conventions, not predictive power. The script also
lists the second field derivative of each zero-field transition: 10.70 MHz/mT^2 for the 0.675 GHz
transition of YVO4 along c, equal to the closed form, with g_par < 0 as the paper gives it (the
other sign would give 10.71). No published values for these were compared.

## 9. Yb3+ in Yb2Ti2O7, neutron spectra (`09_yb2ti2o7_neutron.py`)

The six printed Stevens parameters give levels of 76.80, 82.12 and 116.24 meV against the printed
76.706, 81.764 and 116.23, inside what rounding of the parameters allows (B66 has one digit), and
wavefunction weights that differ from Table II by at most 0.0004. The g values in the text, g_z =
1.85(10) and g_perp = 3.62(15), are not what the paper's own Table II wavefunctions give: those give
1.99 and 3.75, as we do. g_z is outside its quoted error. The script also prints the intensities of
the three excitations (117.2, 412.2, 78.5 mb/sr per ion at Q -> 0, 5 K) and chi T (5 K: 1.343 along
x, 0.376 along the local [111]; 300 K: 2.419, 0.930 emu K/mol). The paper shows the spectra only as
figures, so these are not compared and nothing is refitted.

## 10. Cr3+ in Al2O3, ruby (`10_cr_al2o3.py`)

The only d-shell case. The site is C3; for k = 2 and 4 this gives the same field as C3v after a
turn about the axis. The script's docstring derives B20, B40, B43 from 10Dq and the two trigonal
matrix elements K, K' (checked on the one-electron d matrix), with F2 = 49 B + 7 C and F4 = 63 C / 5.
The published set (Gen et al. 2020) has zeta and k reduced by 0.86 between t2 and e; that operator is
added through `extra=`.

The 13 data are band and line positions from Fairbank et al. (1975), known to us only as printed
with two decimals in eV by Ogasawara et al. (2020), and R2 - R1 = 29.0 cm^-1. Weights: sigma 1
cm^-1 for R2 - R1, 40 cm^-1 (the rounding) for all else. A broad band is compared with the centre
of the E or A part of 4T2 or 4T1, found by symmetry (weights of the levels, so that it stays
continuous when they mix or cross); vibrational structure is not modelled.

| | published | 6 fitted | 7 fitted (with alpha) | 7 fitted, zeta' = zeta, k = 1 |
|---|---|---|---|---|
| rms of 13 positions, cm^-1 | 743 | 287 | 67 | 67 |
| chi2 (degrees of freedom) | - | 587 (7) | 30.9 (6) | 30.7 (6) |
| ground splitting, GHz (11.46) | 1.6 | 15.5 | 4.9 | 5.6 |
| ground g_par, g_perp (1.982, 1.982) | 1.987, 1.987 | 1.977, 1.978 | 1.989, 1.990 | 1.978, 1.979 |
| \|g_par\| of R1, R2 (2.445, 1.46) | 2.46, 1.46 | 2.37, 1.46 | 2.33, 1.67 | 2.42, 1.56 |

The 743 cm^-1 is a property of the published set, not of the conversion. Gen et al. take 10Dq, B, C
from Hunault et al., J. Phys. Chem. A 122, 4399 (2018), where 10Dq = 2.32 eV goes with a further
trigonal term (the effective value there is 2.24 eV) that K, K' do not contain, and where the
2T2 lines also come out 0.1 eV high. The set was never fitted to these band positions.

Fit with alpha: 10Dq 18102(53), B 707(12), C 2759(38), K -211(54), K' -342(68), zeta 160(34),
alpha 138(14) cm^-1; in starkfield's names F2 53952, F4 34768, B20 -736, B40 -23128, B43 31216.

Without alpha the model misses 2E by 370 cm^-1, 2T1 by up to 430 and 2T2 by up to 380. With alpha
the rms falls to 67 cm^-1, but chi2 = 31 on 6 degrees of freedom: the model is still worse than the
rounding of the data. The ground splitting and all g values were not fitted: |+-3/2> comes out
lowest, as measured. The last column, which borrows nothing from the published set, gives |g_par| of
R1 and R2 within 0.1; |g_perp| of R1 comes out 0.003 (measured 0.05) and its ground g values are
0.003 to 0.004 low. In the other 7-parameter column k = 0.72 is the published one, which was chosen
to fit g values.

The positions do not determine the ground splitting, and the best fit misses it. It is 4.9 +- 2.3
GHz from the covariance against 11.46 measured, and other minima of the same fit (chi2 84 and 246,
the latter with zeta on its upper bound of 500 cm^-1) give 0.1 and 66 GHz. Near the best fit 1 %
more zeta adds 0.10 GHz, 1 % more K' 0.05 GHz and 1 % more 10Dq takes away 0.05 GHz. Without alpha
the splitting also depends on how E and A are read while they mix: taking the four states most like
E instead of the weights gives chi2 576 and 20.6 GHz (checked once, not in the script). The default
30 starts of each fit reach the same best minimum as 100 starts with two other seeds.

## 11. U3+ in LaCl3 (`11_u_lacl3.py`)

The only 5f case. The report prints the free-ion and D3h crystal-field parameters, 151 calculated
levels up to 25800 cm^-1 and 82 observed ones. From the printed parameters we reproduce the printed
calculated column with an rms of 1.26 cm^-1 after one common shift, which the report does not give.
Rounding to integers explains about 0.3 of this; the rest is not explained. This needs the old Crosswhite tables of the magnetic operators (`M0_cw` ...
`P6_cw`): with the correct operators the rms is 18.84. T4 is hard to read in the scan; 188 gives the
agreement above, 88 gives 31.15. The sign of B66 cannot be tested, as it is a turn of the axes by 30
degrees. Four levels differ by more than 2 cm^-1 (printed 41, 228, 419, 9882; ours 43.2, 230.5,
421.3, 9893.5). For 9882 the printed E - C of -3 points to a misprint of 9892; five rows of the
table do not add up in this way.

Against experiment the printed calculated column has an rms of 25.15 and our levels from the printed
parameters 25.26. The report quotes a deviation sqrt(sum/(n - p)) of 29 with n = 82; its columns give
28.26 with p = 17, the parameters it shows as varied. Keeping the report's assignment of every level,
a refit of B20, B40, B60, B66 and the common shift (free-ion values as printed; 77 degrees of
freedom) moves them by less than 10 cm^-1 and does not lower the rms (25.26), and eight random starts
reach nothing lower. Refitting all 17 parameters of the report and the shift (64 degrees of freedom,
P4 = 0.5 P2 and P6 = 0.1 P2 tied, T8 and M^k held as there) gives 25.01: every value stays within
half of its printed error, and our errors, scaled by sqrt(chi2/dof), are within 15 % of the printed
ones. The 0.14 cm^-1 below their column is not a better description of the data. Other assignments of
the levels were not searched, and no certificate is given.

The ground doublet's g values were not fitted by the report or here. Measured by EPR: |g_par| =
4.153, |g_perp| = 1.520. Printed parameters: 3.88, 2.15; after the refits 3.86, 2.16. This is a
disagreement of the model with experiment. Reducing B66 alone (0.8 B66: 4.21, 1.89; 0.6 B66: 4.55,
1.55) does not give both at one value. The same parameters put the other levels of the ground
multiplet at 183, 187, 378 and 398 cm^-1, where 208, 245, 440 and 451 are measured: a fit to 82
levels up to 25800 cm^-1 describes this multiplet poorly, and g depends strongly on its wave
functions (half of B60 gives 2.81, 2.70). So the g values were weakly determined from the start; which
term is missing is not known.

## 12. Nd3+ in NdGaO3, optical lines in a field (`12_nd_ndgao3_fieldmap.py`, `--full`)

Open data (CC-BY 4.0): transmission of the Z1 to R1 transition below 40 mK against field. The
crystal field is Novak et al.'s, calculated from first principles, so nothing was fitted to optical
data. Our g values of the ground doublet along a, b, c and at 45 degrees are 1.998, 2.734, 2.574,
1.905 against their printed 1.998, 2.735, 2.576, 1.907. Only the narrow lines 250 GHz above the main
lines are used (the paper takes them for ions next to defects). Numbers below are printed by the
script, with `--full` for the ranges, unless a test of `tests/test_examples.py` is named.

**Selection rules.** The Nd site has one mirror, normal to c (Cs), and each of the doublets Z1 and R1
has one state of each mirror parity. Light with its electric field along b (sigma) is even under the
mirror and connects states of equal parity; along c (pi) it connects the two parities. This is Table I
of the paper. A field along c keeps the mirror, so each polarisation has one line from each ground
state. A field along b breaks it, the states mix, and the rules say nothing about the lines in field.
The four Nd sites are images of each other under inversion and twofold axes; for B and E along b or
c they give the same lines, and differ only through the magnetic order. With
`Transition(rule="electric")` the fits obey these rules: at the calculated slope, chi2 with the rule
of the other polarisation is 5.3 (sigma, B along c) and 3.4 (pi, B along c) times larger, and the
same (1.00) with B along b.

**Model.** Along c below 0.85 T: two sublattices with constant exchange fields +-b along c, thermal
populations at 40 mK, pumping 0. Along b above 2 T the sublattices are equivalent and a field along b
cannot be told from the line position. The noise of the maps along c rises with frequency, so each
frequency row has its own sigma (fifth differences along the spectra, a straight line in f); at the
lines it is 10-20 % above that of a line-free window below them (`test_nd_ndgao3_noise`).

**Slopes**, one map at a time. Fitted: the line position, one width and the factor on the field, the
two line strengths and a quadratic background in each spectrum. The calculated slope is a prediction.

| line | calculated, GHz/T | measured / calculated | over field ranges and frequency windows |
|---|---|---|---|
| B along b, pi, 2-3 T | 13.58 | 0.96 | 0.93-1.00 |
| B along c, pi, 0-0.5 T | 12.82 | 1.16 | 1.11-1.18 |
| B along c, sigma, 0-0.5 T | 23.20 | 1.00 (not agreement) | 0.93-1.04 |

- B along b, pi agrees to within 8 %.
- B along c, sigma: the factor averages a straight and a bending branch and depends on the fields.
- B along c, pi does not agree. It assumes that the two branches meet at B = 0, as they do for a
  constant exchange field; a straight line through the positions with a free intercept gives 1.10
  (`test_nd_ndgao3_pi_c_depends_on_the_intercept`).
- With this assumption the slopes along c give g_c = 2.72 (2.57-2.81) for Z1 (calculated 2.57) and
  0.59 (0.51-0.67) for R1 (calculated 0.74).

**The offset between sigma and pi.** Without exchange the two states of a Kramers doublet coincide
at B = 0, and sigma and pi of one ion would sit at one frequency. Their dips in the three spectra up
to 0.05 T are at 265.0-265.3 and 252.4-252.8 GHz (`test_nd_ndgao3_exchange_fit`).

- **The maps alone do not show that this is exchange.** Two positions, one for each polarisation,
  and no field fit exactly as well as one position and a field: chi2 8689 up to 0.5 T and 25604 up to
  0.85 T, both ways.
- **If sigma and pi have one position without exchange**, the offset is the splitting of R1: 12.1 GHz
  (9.6-12.7 over field ranges and windows), a field on R1 of 1.16 T (0.93-1.22) on the moment or
  0.71 T on the spin. This is a measurement with the calculated g, not a test of them. The slope
  factors stay 0.93-1.04 (sigma) and 1.11-1.17 (pi).
- From one position without a field to one position with it chi2 falls by 11333; on 104 pairs of
  maps simulated without it, by 13 at most (`calibrate(104, seed=0)` in the script, which `main`
  does not call). That shows an offset between the two maps, not its cause.

**Moment or spin cannot be told apart.** Half of the splitting of Z1 is part of the line position, so
the maps do not measure the exchange field on Z1. They only require that the two ground states of a
sublattice do not cross below 0.85 T. `InFieldFit` has one field for both multiplets, which on the
spin splits Z1 by 21-23 GHz only: the doublet then crosses near 0.6 T, and chi2 up to 0.85 T is about
10000 above that of the moment. With a field of its own on Z1
(`test_nd_ndgao3_ground_splitting` makes these states outside the module) the spin fits as well:

| exchange on the spin, Z1 split by | 23 GHz | 30 GHz | 34 GHz | 52 GHz |
|---|---|---|---|---|
| chi2, 0-0.85 T (moment, one field: 25604) | 36424 | 26605 | 25590 | 25603 |

The splitting of Z1 has to be above about 33 GHz, on the moment or on the spin. Free populations do
not replace it: with the pumping free the one-field spin fit stays more than 5000 above.

| exchange on | g along c that it sees, Z1, R1 | field that splits Z1 by 57.1 GHz | R1 is then split by | field on R1 that gives 12.1 GHz |
|---|---|---|---|---|
| moment, L + 2S | 2.57, 0.74 | 1.58 T | 16.4 GHz | 1.16 T |
| spin, 2S | 2.07, 1.21 | 1.97 T | 33.5 GHz | 0.71 T |

The 57.1 GHz are the 2.74 K of the paper's exchange constants (-0.65 K to four neighbours, +0.07 K to
two). The measured offset is below the 16.4 GHz of "moment" and far below the 33.5 GHz of "spin". The
satellite ions sit next to a defect, so their neighbours need not be those of the bulk, and the
assumption above may not hold for them: this is not a test of the constants.

**The bending sigma branch is not explained.** Read from the spectra alone, the slope of the upper
branch is 23, 13 and 2 GHz/T over 0.1-0.3, 0.3-0.6 and 0.5-0.85 T, while the lower one stays at
24-26. At 0.8 T the upper branch is about 7 GHz below the calculated straight line
(`test_nd_ndgao3_sigma_c_bends`).

- It is not the nonlinear Zeeman effect: the whole 4f3 basis (364 states) moves the line by 0.04 GHz,
  upwards (0.4 GHz at 2.4 T). The next level is 88 cm^-1 above Z1 and 121 cm^-1 above R1.
- It is not a constant exchange field, in any direction, on the moment or on the spin, the same or
  not on the two multiplets. The line goes from the lower ground state to the upper excited one: the
  largest eigenvalue of a matrix linear in B minus the smallest of another, which is convex in B.
  Such a branch bends up, if at all.
- Fields with free components across c on each sublattice lower chi2 by 370 up to 0.5 T, against at
  most 19 on 104 simulations without them, and by 2000 up to 0.85 T. This is not taken as a detection
  of a tilted field: the pi slope factor moves from 1.16 to about 1.5 and the reduced chi2 stays at
  1.5 (2.5 up to 0.85 T). The extra parameters take up what the model misses.
- The paper suspects a changing exchange field. In a two-sublattice mean field with one field for
  both multiplets, each sublattice following the magnetisation of the other, the bend needs 0.33 K
  (0.6 K with the field of the printed constants) where 40 mK was measured, and the upper pi branch
  then bends by 3.9 GHz. It departs from a straight line by 1-2 GHz, but the lower pi branch, where
  no bend is predicted, departs by 0.8-4.5 GHz: the pi positions cannot decide this
  (`test_nd_ndgao3_mean_field_would_need_heating`).

Not used: sigma with B along b (not in the shipped file), whose line has a shoulder on its high side,
about 5 GHz above the dip at 2 T and 2 GHz at 3 T (read by eye from the authors' file), which one
transition does not give; the lines along c above 0.85 T (the paper's intermediate phase starts at
about 1.1 T); and the antiferromagnetic phase with B along b.

**About `InFieldFit` on these maps.**

- Improved: the selection rule acts on the fitted operator itself, where magnetic-dipole intensities
  of the same parity stood in before (the transition is not magnetic-dipole allowed). One ion with a
  free operator has two minima for pi along c, at 0.78 and 1.17 of the calculated slope, the wrong
  one lower (chi2 3809 and 4011). The rule removes it; so do the two sublattices, with which the rule
  costs less than 1 in chi2 (`test_nd_ndgao3_free_operator_has_two_minima`). The exchange field lets
  sigma and pi share a position.
- Not improved: the slopes. Pi along c stays 11-18 % above the calculated one, and the sigma branch
  bends.
- Missing: an exchange field for each multiplet. With one field, the ground splitting that a fit
  implies need not be the crystal's.
- Open: the residuals are 1.2-1.9 times the noise, over the maps and field ranges, and correlated
  (weak lines that the model does not have, and the bending), so the statistical errors (below 0.02
  on a slope factor) are too small; use the ranges. One spectrum of the pi map has a dark spot
  (0.725 T, 231 GHz): masking 3 GHz around it moves no slope by as much as 0.01, but takes about 6000
  off chi2 in the field ranges that hold it (`test_nd_ndgao3_dark_spot`). The exchange field is not
  self-consistent, so it cannot follow moments that change with the applied field.

## 13. Yb3+ in CaF2 under uniaxial stress (`13_yb_caf2_stress.py`)

The comparison of `response` with a measured strain coefficient. Calvo et al. (1974) squeezed the
crystal along [110] and followed the g value of the cubic centre's Gamma7 doublet, dg/g =
A sin^2(theta) + B with the field in the (110) plane at theta from [001]. B is the response to the
tetragonal strain alone, 2A/3 + B to the trigonal strain alone (the hydrostatic part is
negligible). Within J = 7/2 only the Gamma7 to
Gamma8 splitting of the cubic field enters (604 cm^-1, quoted by the paper). The model is eight F-
point charges at a sqrt(3)/4 that follow the crystal, with the package's radial integrals; no
parameter is fitted, so both numbers are predictions (2 data, 0 free).

| 10^-6 per kg/cm^2 of compression | 2A/3 + B | B | ratio |
|---|---|---|---|
| measured | 2.10(12) | -0.60(6) | -3.50(40) |
| point charges | 3.65 | -1.13 | -3.24 |
| point charges with Sternheimer shielding | 1.47 | -0.43 | -3.42 |
| paper's point charges, as printed | 4.91 | -0.74 | -6.64 |

- Both signs are right, and the ratio agrees within its error if the ligands follow the crystal.
  Rank 2 gives nearly all of the shift, and for rank 2 alone the ratio is -(8/9) s44/(s11 - s12):
  no charge, radius, distance or splitting enters.
- Internal strain is not modelled. A shear may move the F sublattices against each other by u_z =
  zeta e_xy a/4: zeta from -0.5 to 0.5 gives ratios -1.1 to -5.4 (bare charges; B does not move).
  The measured ratio needs zeta about -0.03 to +0.16 (shielded: -0.07 to +0.10); no value of zeta
  was opened.
- The strength does not agree: bare charges give 1.7 and 1.9 times the measured sizes, shielded ones 0.7
  times. The paper's factor 0.787 for further shells would bring the bare sizes to about
  1.4-1.5. We do not pick a model; relaxation and covalency are left out too.
- The paper's printed 2A/3 + B is twice too large. It has G5(2) = -G3(2) (Eq. (9)), so its
  coefficients in Eq. (10), -1.290 and -0.2108, give a rank-2 ratio of -6.12, where geometry gives
  -3.1; the compliances would have to give s44/(s11 - s12) = 6.9 instead of 3.5. The likely place
  is the shear strain, printed as P s44/2 (p. 4890, and Phys. Rev. 177, 486 (1969)) for the
  tensor component e_xy, which is P s44/4. Halved, its trigonal value is 2.46. No erratum was
  found in one web search.
- The compliances are a manufacturer's room-temperature values (S11 = 6.83, S12 = -1.53,
  S44 = 29.58 x 10^-12 /Pa); the measurement was at 55 K. Other quoted room-temperature
  stiffnesses change the ratio by under 1 %. Low-temperature constants were not opened.

The other rows of the paper's Table I (Er3+ in CeO2 and ThO2, Dy3+ in CaF2, Yb3+ in ThO2) need
further constants and were not repeated.

## 14. Er3+ in KErSe2, from the data files (`14_kerse2_neutron.py`)

Scheie, Garlea, Sanjeewa, Xing and Sefat, Phys. Rev. B 101, 144432 (2020) (arXiv:2001.03175v3),
fitted six Stevens parameters to powder neutron spectra at 1.8, 15 and 100 K. Their files are in
`examples/literature/kerse2` (GPL-3.0): the energy cuts as their reduction software wrote them, the
powder susceptibility and M(H) of a single crystal. Three recipes and a project file read them, so
`starkfield fit` and `starkfield report` run on the project as it stands. All published numbers
below are from that paper and the authors' code.

**Nothing here is determined.** Two published parameter sets describe the powder data about equally
well. The powder data prefer one of them, Model 2 (easy axis; Table II, Appendix B). The
magnetisation of a single crystal, which is not fitted, favours the other, Model 1 (easy plane;
Table I), the choice of the paper, by its anisotropy; for H along ab at 5.4 T Model 2 is closer.

The fitted points are the authors' 289, and so are the Gaussian width and the temperature factor.
Each spectrum has its own scale, shift, Lorentzian width, constant background and elastic line,
which moves with the shift. The paper has one intensity factor and one energy shift for the three
spectra and leaves the elastic line out; its text calls the background linear, its code has one
constant per temperature, as here. The susceptibility (20-300 K) enters the same fit but carries
almost no weight, chi^2 7 of 14238: its sigma is estimated, and its misfit is an offset (calculated
4.3 % high on average, 4.4 % rms), not scatter.

What would count as agreement was set before the first fit:

| set before the first fit | outcome |
|---|---|
| the four observed levels within 0.05 meV | met with the temperature factor; without it E4 misses by 0.058 meV |
| g_perp and g_z within two combined errors of 6.0(1) and 4.9(2) | not met as printed; met with g_J (below) |
| B20, B40, B43 (magnitude), B60 and B66 within two combined errors of Table I | met (B63 is not significant there) |
| the susceptibility above 20 K within 10 % rms, with no fitted scale | met: 4.4 % (Model 2: 4.5 %) |
| M(H) at 2 K, H along ab, within 10 % at the highest field; H along c expected to disagree | met by Model 1, only just (9.97 % low at 5.4 T). Along c it is a third high at 1 T and within 4 % at 5.4 T |
| the cuts followed with one intensity scale for the three temperatures | never tested: each spectrum has its own scale; they come out 8.62, 9.67 and 9.71 (in 1e-6), 13 % apart |

| meV | E1 | E2 | E3 | E4 | chi^2/dof of the cuts |
|---|---|---|---|---|---|
| observed at 1.8 K (Sec. III) | 0.915 | 3.504 | 5.15 | 5.56 | |
| Table IV | 0.903 | 3.491 | 5.134 | 5.538 | |
| Table I in our code | 0.902 | 3.488 | 5.133 | 5.535 | |
| our fit from Table I, with the temperature factor | 0.902 | 3.489 | 5.133 | 5.536 | 53 |
| our fit from Table I, energy axes as measured | 0.890 | 3.468 | 5.101 | 5.502 | 71 |

The last column counts the cuts alone, 289 points less 21 parameters. The paper's reduced chi^2 of
31.9 cannot be compared with it: its code divides the chi^2 of the 289 fitted points by 540 - 16,
all points of the files (on the fitted points it would be 61). Only the ratio of the two models can
be compared.

- **Model 1.** With the factor (every level energy falls as 1 - 2.17e-4 T, Appendix B; value from
  the authors' notebook) all six parameters of the fit from Table I are within 0.8 % of it. With the
  energy axes as measured they are within 8 %, inside the errors, but E4 misses the 0.05 meV. The
  factor was added after the first fit, which used the axes as measured. The authors fitted it to
  these same spectra, so landing on Table I with it repeats their fit and is not independent
  evidence for that table. starkfield has no such parameter; the recipes scale the data.
- **Model 2.** The fit from Table II ends within 1.6 % of it, with g_perp = 0 and g_z = 11.6. Its
  neutron chi^2 is 0.94 times that of Model 1 (reduced chi^2 of Appendix B: 29.8 / 31.9 = 0.93). It
  is fitted with the factor of Model 1; with its own, 2.03e-4, chi^2 is 13265 instead of 13325 and
  no parameter changes by 0.2 %. The powder susceptibility cannot tell the two models apart.
- **M(H)**, not fitted, in mu_B per Er at 2 K:

  | | measured | Model 1 | Model 2 |
  |---|---|---|---|
  | H along ab, 1 T | 4.66 | 4.31 | 1.98 |
  | H along c, 1 T | 2.00 | 2.67 | 5.80 |
  | H along ab, 5.4 T | 7.28 | 6.55 | 6.97 |
  | H along c, 5.4 T | 5.92 | 6.12 | 6.86 |

  What favours Model 1 is the anisotropy at 1 T (more along ab than along c, as measured; Model 2
  has it the other way round) and H along c at 5.4 T. For H along ab at 5.4 T Model 2 is the closer
  one. Our model has no exchange between the ions; the paper adds molecular-field constants for the
  differences that remain.
- **g.** The printed g = 6.0(1) and 4.9(2) (Sec. IV) are 2<J> without the Lande factor g_J = 6/5 of
  Er3+, confirmed in the authors' code of January 2020: `gtensor()` of PyCrystalField (commit
  ef3582e of 2020-01-09, `PyCrystalField.py` line 1127) returns 2<J>, and cell 21 of their notebook
  `KES_CEF_loopthrough-PlotResults.ipynb` prints 5.979 and 4.872 from it, then 6.0(1) and 4.9(2).
  The g of Table I's parameters are 7.17 and 5.86, 6/5 of these. From the ground state of Eq. (2),
  2 g_J <Jz> = 5.9.
- **Misfit and errors.** chi^2/dof of 53 says that the statistical errors of the cuts are far
  smaller than what the model leaves out. starkfield names the misfit and enlarges the errors, for
  Model 1 to about half of those of Table I, which come from another rule (Appendix D). They do not
  contain the error of the model.
- **Without start values** (`--blind` and the slow test: 20 starts, seeds 0 to 2), as it comes out:

  | sigmas of the cuts | temperature factor | result |
  |---|---|---|
  | given | with | "several", 3 of 3: Model 2, then Model 1 (chi^2 13325 and 14238, z = 0.8) |
  | given | without | "several", 3 of 3: Model 2, then Model 1 (chi^2 17073 and 18992, z = 1.1) |
  | estimated | with | "single", 3 of 3: near Model 2 (B20 9 %, B63 5 % from Table II). The next, near Model 1 (B63 10 % from Table I), is 45 behind in chi^2 (z = 1.84) and is not listed |
  | estimated | without | "single", 3 of 3: near Model 2. The next, near Model 1, has z = 2.0 |

  The sigma of the susceptibility is estimated in all four. z is the difference in chi^2 over its
  scatter. With estimated sigmas and the factor, the z of the next solution is below the limit of 2,
  but a solution is listed only if it also describes every data set that the best one describes, and
  this one misses the 1.8 K spectrum. For an estimated sigma that is judged by how far neighbouring
  residuals go together: 1.93, just above the limit of 1.72 (Model 2: 1.40). So small a difference is
  weak evidence against Model 1; by the same measure both models miss the 100 K spectrum (2.97 and
  2.06, limit 1.50). "single" means that the search found one solution, not that the parameters are
  determined (`determined` is False in every run). Without the factor the last row is fragile: with
  one point more in each spectrum, one seed of the three gave "several" with five solutions, the
  best near neither published model.
- **The sigma of the susceptibility.** Its file states none: starkfield estimates one and warns that
  its weight against the cuts is then uncertain; a given 0.005 emu/mol instead changes no parameter
  by more than 0.3 %. It was measured at 1 T and is calculated in zero field, which changes no
  parameter in the four digits printed and is more than 10 times faster.
- **Other choices.** With a linear background the parameters change by 1.3 % at most. With a fitted
  Gaussian width per spectrum instead of the authors' line the four observed levels move by less
  than 0.01 meV, B63 by 16 % and B20 by 7 %, within the errors of Table I. With the position of
  each elastic peak fitted too (`elastic_shift`) no parameter changes by more than 1.1 %; at 1.8 K,
  where only one side of the peak is kept, it ends on its limit.

## 15. 167Er3+ in Y2SiO5, hyperfine structure at a C1 site (`15_er_y2sio5_hyperfine.py`, `--full`)

The paper fits 27 crystal-field and five free-ion numbers and two hyperfine couplings to 95 data. Its
stated deviations follow from its tables (51.23 and 5.26 MHz; 13.9 cm^-1 from the whole numbers
printed, against 13.8).

| | paper | printed field, basis of the paper | printed field, all states | joint fit, all states, levels to 3 cm^-1 |
|---|---|---|---|---|
| certain levels, cm^-1 | 13.8 | - | 20.4 | 6.8 |
| largest g of Z1 | 14.11 | 14.11 | 13.75 | - |
| 13 lines against measurement, MHz | 5.3 | 5.4 | 28.3 | 0.9 |
| zero-field levels of Z1 against the measured spin Hamiltonian, MHz | 51.2 | 51.2 | 128 | 43 |
| nuclear numbers fitted | - | r3 10.50, R_Q 1.37, kappa -0.21 | R_Q 1.46 (r3 = 10.69 as printed) | r3 10.72, gamma_inf -96 |

- **The basis.** The supplement (PDF p. 8) says that the hyperfine structure is calculated in the
  states of 4I15/2 and 4I13/2 alone. In that basis the printed field gives the paper's g of Z1 with no
  number fitted. With all 364 states the lines are 28 MHz off, and 26 MHz with r3, R_Q and kappa all
  fitted. The printed field is therefore one for the small basis; use `truncate=9000` with it.
- **The lines follow only in part.** With r3, R_Q and kappa fitted to them, the 13 lines that the paper
  calculates follow to 0.44 MHz and its zero-field levels to 0.33 MHz, but r3 is then 10.50 and not
  10.69, the value of its printed coupling. With 10.69 held they follow to 4.3 MHz, about its misfit to
  the measured lines (5.3), and with kappa = 0 as well to 12.7 MHz. The three numbers are fixed by Z1 and
  Y1 together: fitted to the Z1 lines alone (11.84, 1.33, 0.25) they miss those of Y1 by 54 MHz.
- **A check of these three numbers.** The later paper arXiv:2206.09080 (Tables III and V) uses the same
  basis (p. 5). Take a_l > 0 as printed, for which the 13 lines follow to 0.17 MHz (r3 10.496, R_Q 0.631,
  kappa -0.212), and scale r3 with its printed a_l and r3 (1 - R_Q) with its a_Q. With no number fitted,
  g g^T of Z1 and Y1 of both sites then follows to 0.09 % of the largest element, A g^T to 0.16 % and Q to
  0.10 MHz of 4.2 to 6.3. So the operator of the authors differs from ours by fixed numbers: 1.8 % in
  the conversion of a_l, and kappa. The papers do not print it, and the cause is open. The tensors
  printed in the supplement of the earlier paper follow less well (A g^T to 2.2 %, Q to 2.1 MHz of 9.6).
- **What does not matter.** With all states the largest g of Z1 is 13.75. It is 13.74 without M and P or
  without T2, 13.75 without all T_i, 13.82 without alpha, beta and gamma, 13.57 for k = 0.98, 13.20 for
  4I15/2 as a pure multiplet, and 13.44 to 14.02 in 24 draws within the printed errors of the field.
  M and P move Y by 28 cm^-1 against Z: Y is 24 cm^-1 too high with the ratios assumed here and 4 too
  low without them.
- **Not explained.** kappa = -0.21 is a fitted number: the paper does not print its hyperfine operator.
  It says that the small basis has 224 states (PDF p. 8); the two multiplets have 30 x 8 = 240.
  A_zz = A_yz = 586.95 MHz in its calculated tensor of Z1 looks like a misprint.
- **The joint fit** has no error bars: the data do not determine the 27 parameters (B40 = 805, printed
  1131), and the measured A tensor of Z1 is missed by 76 MHz rms. It is one local minimum from one
  start. With the levels to 14 cm^-1 the fit ends where Z2 lies 0.36 cm^-1 above Z1 (42 measured);
  second order does not hold there, and that field is no result.

## 16. 151Eu3+:Y2SiO5, clock field and optical lines (`16_eu_yso_memory.py`)

The tensors are those of Ma et al. (arXiv:1711.01814, Table 1), fitted by their authors. The sign choice uses the 21 bold
entries of the branching table of arXiv:2507.05140. The page is `tutorial_memory.md`, part 1.

| | paper | starkfield |
|---|---|---|
| zero-field splittings of 7F0, MHz (the fit's own data) | 46.18, 34.54 (arXiv:1711.01814) | 46.18, 34.54 |
| the same, measured in another study | 46.25, 34.54 (arXiv:1710.07591, Table II, p. 8) | 46.18, 34.54 |
| zero-field branching of that study, not used for the sign choice | errors 3 points | within 2.6 points (printed signs: 14.6) |
| branching at (-30.8, 227, 0) mT, the data that choose the signs | arXiv:2507.05140, Table II | rms 1.4 points, next solution 11.4 |
| clock field, T (given by Ma et al. with their ref. [13], Fig. 5, p. 12) | 1.261 | 1.2618; 12.457 MHz with the image of the printed tensors, 17.00 MHz at that field without |
| clock field measured, T; frequency, MHz (arXiv:2511.12537, p. 2) | 1.2968 +- 0.0002; 12.456 | 1.2618 (2.8 % below); 12.457 |
| branching at the clock field (arXiv:2511.12537, Table I, calculated there) | two digits | within 1.1 points |
| ground splittings there, MHz (Fig. 2a, calculated there) | 0.890, 40.473, 12.456, 11.674, 39.410 | within 0.01 MHz |
| excited splittings there, MHz | 23.871, 55.993, 23.265, 79.902, 21.905 | 23.98, 56.07, 23.86, 79.88, 20.81: up to 1.1 MHz apart |

The direction that Lv et al. print is 1.6 degrees from ours if their D1 and D2 are -D2 and D1 of Ma et al. Neither paper
states that relation; it is our inference, and the comparison does not fix it (5.8 degrees with D2 alone reversed; D1, D2 =
D2, -D1 gives 1.6 degrees for the other subsite). Independent draws of the printed errors of Ma et al. move the eight fitted
lines, at the 80 mT of the spectra (p. 5), by 41 kHz and the splittings by 58 kHz (rms, median), against their fit error of
14 kHz per peak (p. 8): too wide by a factor of 3 to 4.

## 17. Nd3+:YVO4, Lambda system (`17_nd_yvo4_lambda.py`)

g of Z1 and Y1 and R = weaker over stronger pi line: arXiv:1002.2917. Crystal field: Anderson et al., Phys. Rev. B 50,
14802 (1994), Table IV, x in a mirror plane, fitted to levels only. The page is `tutorial_memory.md`, part 2.

| | paper | starkfield |
|---|---|---|
| R at 45 and 51 degrees, calculated there from the same g | 0.270, 0.278 (p. 4) | 0.270, 0.278 (g tensors) |
| R at 45 degrees, 0.31 T, measured | 0.29 +- 0.02 (p. 5) | 0.270 (g tensors), 0.270 (crystal field, middle of 30 random sets) |
| g of Z1 (par, perp) from the crystal field, not fitted to them | 0.915, 2.361 (p. 3) | 0.878, 2.381 |
| g of Y1 (par, perp) | 1.130, 0.280 (p. 3) | 1.148, 0.306 |
| R at 45 degrees with the x axis on a two-fold axis | - | 0.78 (g tensors), 0.86 (crystal field) |

## 18. 167Er3+:CaWO4, clock points (`18_er_cawo4_memory.py`)

J. A. Marsh et al., arXiv:2601.16362, and G. Mair et al., arXiv:2611.38235 (a preprint of one group). Both sets were fitted
by their authors, with the g_n of the bare nucleus (-0.1618; Marsh et al. do not print the number). Table II of Marsh et al.
is calculated there, so agreeing with it only checks that their tensors are read right. The page is `tutorial_memory.md`,
part 3.

| | paper | starkfield |
|---|---|---|
| five clock points, field in T (Marsh, Table II, p. 5) | 1.569, 1.587, 1.980, 1.997 (a); 4.208 (c) | 1.568, 1.587, 1.979, 1.996; 4.207 |
| their frequencies, MHz | 449.6, 441.8, 445.6, 455.4, 77.40 | 449.54, 441.76, 445.60, 455.41, 77.38 |
| their half second derivatives, 1e-3 GHz/T^2 (the header of the table says GHz/T^2) | 2.04, 1.93, 1.24, 1.26, 1240 | 2.04, 1.93, 1.24, 1.26, 1239 |
| zero-field clock line near 3.4844 GHz (Marsh, Table I) | 3.4844 | 3.4844 |
| its S2, MHz/mT^2 (Marsh, Table I, p. 5) | 127.8 | 63.9 as half the second derivative (p. 3 defines it so), 127.8 as the derivative itself |
| clock line G, GHz; half second derivatives, MHz/mT^2 (Mair, p. 11; with the strain term) | 3.0266; 3.96, 3.82 | 3.0266 and 3.0280; 3.87, 3.76 (without the strain term) |
| splittings of the m_F = +-2 pairs, MHz | 0.86, 0.55 | 0.86, 0.55 |
| curvature of K over G at zero field | about 17 | 17.3 (lines (0, 15) over (4, 11)) and 16.8 (over (3, 12)) |

With the g_n that a crystal field gives in place of the bare one, and everything else as Marsh et al. measured it, the four
points of Table II near 1.6 and 2 T move to 0.14 to 0.38 T, the point of (4, 5) near 113 mT is gone, and that of (5, 6)
moves from 49.7 to between 50.6 and 53.9 mT. The fields:

| crystal field | g_n across, along c | g of Z1 along, across c (measured 1.247, 8.38) |
|---|---|---|
| Bernal, J. Chem. Phys. 55, 2538 (1971), fitted by him to levels and to four measured g values | -6.5, -6.9 | 1.33, 8.44 |
| fitted here to 15 levels of 4I15/2 and 4I13/2 of Wortman, J. Chem. Phys. 54, 314 (1971), Table VI, no g value | -7.5, -6.5 | 1.16, 8.42 |
| the same levels, the two ends of the 95 % range of g_n across c | -17.2, -9.4 and -4.5, -9.9 | 0.80, 8.36 and 1.81, 8.39 |

The levels do not fix g_n: over the fits that they allow it runs from -17.2 to -4.5 across c and from -15.1 to -3.8 along
c. At the end with the smallest g_n the two doublets next above the ground one come in the wrong order (M = +-3/2 below
+-1/2): the labels of the levels are fitted, the order of the two kinds is not. These are not measurements of g_n either;
they show how much the field of a clock point rests on it. Above about 1 T
second order itself fails (in the best fit to Wortman's levels it is off by 19 MHz on (5, 6) at 1.57 T), so no spin
Hamiltonian or second-order calculation places a clock point there. The slope of the nuclear line (3, 4) near 0.2 T across
c reads g_n back 2 to 10 % too small for the four fields (all 2912 states, the mean of two azimuths); at 1 T it reads 10 to
39 % too small.

## Hyperfine terms of rank 3 and 4 in CaWO4 (`tests/test_rank34.py`)

Mair et al., arXiv:2611.38235v2, a preprint of one group. The values of Table II (rows "Eq. (8)") in
the paper's Hamiltonian, with g from arXiv:2106.14974 (Er) and arXiv:2504.01592 (Yb), give:

| | paper | starkfield |
|---|---|---|
| zero-field levels, largest difference from the column E_fit of Table S1, MHz: 167Er, 171Yb, 173Yb | - | 0.006, 0.018, 0.060 |
| 167Er, splittings of the m_F = +-2 pairs, MHz | 0.86 and 0.55 | 0.86 and 0.55 |
| clock transition, GHz | 3.0266 | 3.0266 |
| its curvature, MHz/mT^2, m_F = -2 and +2 | 3.96 and 3.82 | 3.96 and 3.82 |
| transition near 3.485 GHz: its curvature over that of the clock transition | 17 | 16.7 and 17.3 |

- **One sign does show.** Without the hexadecapole the sign of alpha_31 changes no frequency, as the paper
  says (p. 8). With it, the levels fix the sign of alpha_31 d_perp: with alpha_31 reversed alone, the pairs
  split by 0.66 and 0.75 MHz. The caption of Table II, which calls the sign of alpha_31 indeterminate, holds
  only if d_perp is reversed too.
- **alpha_00.** The paper sets it to zero. At zero field A_par, P_par, A_perp and alpha_11 take up its
  effect, so the fitted A_par and P_par hold the unknown alpha_00 too (15 and -1.9 MHz per MHz of it).
- **Second order.** The terms that second order gives from the crystal field of Bernal (J. Chem. Phys.
  55, 2538 (1971), as quoted in arXiv:cond-mat/0703364) are of the size of the fitted ones:
  |alpha_31 + i beta_31| = 0.027 (fitted alpha_31 0.030) and |d_4| = 5.0e-4 MHz (fitted d_perp
  4.6e-4). Table I of the paper (p. 5) puts upper bounds of about 1e-2 (rank 3) and 1e-5 MHz (rank 4)
  on second order. Our rank 4 is 50 times its bound. A diagonalisation of all states, without
  perturbation theory, gives the same pair splittings within 0.01 MHz, and a separate calculation with J
  operators in 4I15/2 alone gives |d_4| = 3.0e-4 to 3.9e-4 MHz (3.2e-4 here with the same states).
- **Why the bound fails.** The paper prints no formula for it. P_true^2 / gap = 8e-6 MHz would fit (our
  reconstruction). But the P of the ground doublet is what remains after the parts of the 4f electrons and of
  the lattice nearly cancel. The lattice part does not connect electronic levels, the 4f part does, with
  elements up to 28 MHz.
- **The field matters.** A field fitted without g values to the levels of D. E. Wortman (example 18) gives
  |alpha_31 + i beta_31| = 0.035 and |d_4| = 6.4e-4 MHz, near those of Bernal. At the two ends of the 95 % range of g_n
  of such fits they are 0.101 and 1.8e-3, and 0.007 and 1.7e-4: factors of 14 and 11, although all these fields have the
  observed ground doublet and give A_par the sign that the paper reads. The fitted values are therefore not shown to be
  those of nuclear moments, and second order from a known field is not yet a prediction of them.

## Relaxation, diffusion and pulse sequences (repeated by tests)

The tests named repeat these; not every one has a script. Rates depend on inputs that no paper fixes (the strain
coupling, line widths, where the ions sit), so most rows agree to a factor at best; the grade printed with a rate says
which. The page is `tutorial_rates.md`
(`examples/20_rates.py`).

| Case and paper | What is compared | Published | Ours | Test |
|---|---|---|---|---|
| Er3+:CaWO4, Le Dantec et al., arXiv:2106.14974 | T1, T to 0; 7.881 GHz and 47 deg are assumed (Fig. S10 states neither) | 4.8 s | 1.4 s, point charges, nothing fitted | `test_relaxation.py::test_er_cawo4_angle_and_absolute_time` |
| same | T1 against frequency and temperature | omega^-5, tanh(h nu / 2 k T) | the same | `test_relaxation.py::test_er_cawo4_field_and_temperature_dependence` |
| same | slowest relaxation in the ab plane, from a | 0 +- 2 deg | 7.5 deg off | `test_relaxation.py::test_er_cawo4_angle_and_absolute_time` |
| V4+ in 4H-SiC, arXiv:2405.16303 | T1 at 1.9 K, 250 mT | 3.1 ms | 0.60 ms from hyperfine mixing, nothing fitted | `test_relaxation.py::test_v4_sic_hyperfine_mixing_alone_gives_a_t1_of_the_measured_size` |
| Er3+:Y2SiO5, Dibos et al., supplement, eq. 1 | three amplitudes from data **made up** with their law | direct, T^9, Orbach | returned within 3 errors | `test_rate_fit.py::test_fit_returns_the_published_amplitudes` |
| Er3+:CaWO4, Le Dantec et al. | instantaneous diffusion, their Eq. 11, three set-ups | T2 400, 190, 31 ms (33 +- 2 fitted at the last) | 394, 187, 30.6 ms | `test_dopants.py::test_le_dantec_2021` |
| Er3+:Y2SiO5, Car et al., arXiv:1811.10285 | flip-flop time of their lattice formula, 133 and 27 deg | 165 ms, 32 us | 135 ms, 29 us; their measured rates inside our factor 30 | `test_dopants.py::test_car_2018` |
| Er3+:Y2SiO5, Welinski et al., arXiv:1802.03354, and Boettger et al. | flip-flop rate | 2.1e4 1/s; below 1e3 1/s | 0.9e3 to 2.5e3; 2.8e4, inside a factor 30 | `test_dopants.py::test_welinski_and_boettger_flip_flops` |
| Er3+:Y2SiO5, Boettger et al., PRB 73, 075101 (2006) | spectral diffusion width, 0.02, 0.005, 0.0015 % and 3 T | 4680, 820, 240, 174 kHz | 2900, 720, 220, 170 kHz | `test_dopants.py::test_published_widths` |
| Er3+:Y2SiO5, Welinski et al. | the same, 50 ppm | 430 kHz | 4.9 MHz, 11 times, inside a factor 15 (site 1 only; `spectral_diffusion` says that with site 2 it is 24 times, outside) | `test_dopants.py::test_published_widths` |
| NV centre in diamond, Zhao, Ho and Liu, PRB 85, 115303, Fig. 15(a) | time of 1/e after 1, 2, 4, 6, 8, 10 CPMG pulses (read from the figure) | 1.0, 1.5, 2.65, 3.7, 4.85, 5.95 ms | 1.10, 1.57, 2.64, 3.75, 4.34, 5.28 ms | `test_coherence.py::test_cpmg_of_an_nv_centre_against_zhao_ho_liu` |

Where Boettger et al. say "below the kilohertz level" for flip-flops, our central value is 30 times that, with the lower
end of the range just inside (and only for a spin line of about 10 MHz or wider). For the NV centre `t2()` states a
time for 1 and 2 pulses only: from 4 pulses on a stretched exponential misses the curve, and the times above are read
from the curve itself.

## What the papers say about their own fits

| Paper | Objective and weights | Data counted | rms | Where |
|---|---|---|---|---|
| Kiss 1962 | none: two parameters from two splittings | 2 splittings | none | p. 720 |
| Buchanan 1967 | no fit here (left to paper II); levels carry an "approx error", which we use as weights | 7 levels | none | p. 251; Fig. 5, p. 249 |
| Kulpa 1975 | no fit of its own; quotes Karayianis's least-squares fit | - | none | p. 1317; Table 2, p. 1320 |
| Capobianco 1997 | least squares; weights and centres not stated | 59 in the text, 58 in Table 3 | 6.71, not defined | sec. 4.2, p. 335; Table 3 |
| Gualtieri 1971 | unweighted sum of squares from centres of gravity; no J mixing | 24 of 26 (Nd), 14 (Er) | sqrt(sum/N); 9.4, 10.7, 7.19 | p. 1541 |
| Moull 2024 | crystal field: chi^2, g values 3000 times a level; intensity: the ratio above | 34 levels and 2 g; lines not counted | none printed | secs. 5.2 and 5.3.1, pp. 9 and 13 |
| Matmon 2016 | crystal field not fitted here (from their ref. 2, neutron data of LiHoF4) | - | none | p. 205132-3 |
| Kindem 2018 | excited-state tensors fitted to absorption spectra; ground state from earlier EPR | - | none | pp. 024404-4, -5 |
| Tiranov 2018 | A eigenvalues from ODMR and hole burning; orientations fitted to spectra in a field; g from earlier work | - | none | pp. 195110-5 to -7 |
| Gaudet 2015 | chi^2 between calculated and measured S(Q, w) | one Q-integrated cut at 5 K | none | preprint pp. 3-5 |
| Carnall 1989 | least squares; weights not stated; common barycentre not printed | 82 levels (84 in the text) | sigma = 29 | Table 3; p. 11 |
| Burdick 2003 | standard deviation weighted by the experimental intensity | intensities not printed | eq. (7) | p. 911 |
| Novak 2013 | crystal field calculated, one adjustable hybridisation energy fixed beforehand | none fitted | none | arXiv:1306.5948, Sec. II B |
| Hiraishi 2026 | no fit: line positions calculated from published parameters; one exchange constant adjusted | - | none | arXiv:2511.07747, Sec. III, Fig. 4 |
| Calvo 1974 | A and B of dg/g = A sin^2(theta) + B fitted to the angular dependence; calculation by point charges, not fitted | 2 coefficients | none | Fig. 1, Eq. (2), Table I |
| Scheie 2020 | reduced chi^2 of the neutron cuts; errors: the range of B20 over which chi^2 stays within one of its minimum, all else refitted | cuts at 1.8, 15 and 100 K | reduced chi^2 31.9, 29.8 (two models) | Appendices B and D |
| Horvath 2019 | weighted chi^2, weights not printed; levels, spin Hamiltonians sampled at 0.05 T, and lines | 95 | 13.8 cm^-1, 51.2 MHz, 5.3 MHz (standard deviations) | arXiv:1809.01058v2, supplement, PDF pp. 8-9 |
| Mair 2026 | global weighted least squares of the levels that follow from the zero-field frequencies; 171Yb solved exactly | count not printed | 167Er transitions: 0.47, 0.08 and 0.06 MHz (Eq. 1, with rank 3, with ranks 3 and 4) | arXiv:2611.38235v2, pp. 7-9 |

## Not done

- Judd-Ofelt analysis of Ln(oda)3 (Burdick et al. 2003): the paper prints fitted parameters and local
  minima but none of the intensities they were fitted to, so nothing can be refitted from it.
