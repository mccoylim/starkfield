# Published crystal-field analyses, repeated with starkfield

Each case is a script in `examples/`. It runs alone and prints the numbers quoted here:
`python examples/<name>.py`. Data and their sources (DOI, table, page) are in `examples/literature/`.
`tests/test_examples.py` checks these numbers (`pytest -m slow` for the long ones).

Words used below. "rms" is the unweighted root-mean-square level residual in cm^-1. "certified"
means the best fit of this model, data and assignment inside the stated parameter box; it does not
mean the model is physically right. "best found" means the lowest minimum from many local fits, with
no proof that none is lower.

| Case | Paper | What is compared | Published | Ours | Verdict |
|---|---|---|---|---|---|
| 1 Tm2+:CaF2 | Kiss 1962 | two cubic parameters | lambda 18.7, mu 1.08 cm^-1 | 18.65, 1.09; certified | same |
| 2 Yb3+:YAG | Buchanan 1967 | seven levels, then three g | no parameters compared | 4 open combinations; with g, 2 | levels do not fix the field |
| 3 Er3+:LiYF4 | Kulpa 1975 data | level rms; rms of 11 g_par | 2016 set: 4.91; 2.25 | S4 fit to these levels: 0.40; 0.62 | closer, and g predicted; the 2016 set was not fitted to these data |
| 4 Er3+:YVO4 | Capobianco 1997 | rms, 58 levels | 7.05 (printed set, our code) | 6.88 best found | too close to prefer |
| 5 Nd3+:CaWO4 | Gualtieri 1971 | rms, 24 levels | 9.51 | 9.44 certified; 3.85 with J mixing | their set is nearly the best of their model; J mixing matters |
| 5 Er3+:CaWO4 | Gualtieri 1971 | rms, 14 levels | 10.32 (rebuilt model; they print 7.19) | 4.64 rebuilt; 6.33 with J mixing | data do not fix the field |
| 6 Er3+:CaF2 | Moull 2024 (preprint) | misfit of 22 f values, four weightings | printed A | 10 to 79 % of the printed set's misfit | printed A not the best; paper's weights unknown |
| 7 Ho3+:LiYF4 | Matmon 2016 | rms of 13 hyperfine spacings | 0.063 | 0.064, hyperfine constant not used | equal |
| 8 171Yb3+ | Kindem 2018, Tiranov 2018 | zero-field spacings, ODMR lines | printed | reproduced; two lines 3.4 MHz off | consistency check |
| 9 Yb2Ti2O7, neutrons | Gaudet 2015 (preprint) | levels, wavefunctions, g_z and g_perp | g 1.85, 3.62 | 1.99, 3.75, also from their wavefunctions | levels agree; printed g do not follow |

The parameter counts differ in case 3 (see there). In the other rows that compare rms, both sides
have the same data and the same number of crystal-field parameters.

## 1. Tm2+ in CaF2 (`01_tm_caf2.py`)

Three lines, two splittings. With Kiss's two-parameter model (no J mixing) the fit is exact and the
certificate says there is no second solution in the box +-4000 cm^-1. With J mixing and zeta free the
three lines are again reproduced exactly (zeta 2513.4, B40 -1510.7, B60 435.6). The two models put
the unobserved E1/2 level at 544.7 and 608.6 cm^-1, on opposite sides of the fourfold level at
555.8, so these data cannot say which is right. Without the representation labels the full model has
6 different exact fits.

## 2. Yb3+ in Y3Al5O12 (`02_yb_garnet.py`, `--full`)

Nine B^k_q and zeta against six level differences: 4 combinations are undetermined, and fits that
reproduce every level spread the ground |g| over 1.01-2.65, 2.73-4.21, 2.79-5.02 (12 starts) or
0.05-2.95, 0.41-4.22, 2.79-5.09 (`--full`, 100 starts). Adding the three measured g values (9 data,
10 unknowns) the best chi2 is 0.451 (errors of 0.05 on g are our assumption), found from 2 of 12
starts and 22 of 100; these are one parameter set up to the choice of axes. No start reaches the
measured g exactly, and 2 first-order flat directions remain, so there are no error bars. Moving
each g by +-0.05 (`--full`) changes the second 2F7/2 doublet's g over 0.73-2.33, 1.84-2.61,
2.70-3.39, and the lowest 2F5/2 doublet's over 0.20-0.32, 1.45-1.90, 2.59-2.82. The ten-parameter
fits of the 1967 companion paper were not read and are not compared.

## 3. Er3+ in LiYF4 (`03_er_liyf4.py`, `--full`)

| | level rms | g rms (11 g_par) | Z1 g_par (3.137) | Z1 g_perp (8.10) |
|---|---|---|---|---|
| 2016 set, not fitted to these data | 4.91 | 2.25 | 8.44 | 4.47 |
| D2d (5 parameters), levels only | 2.69 | 1.11 | 3.90 | 7.99 |
| S4 (6 parameters), levels only | 0.40 | 0.62 | 2.57 | 8.31 |
| D2d, levels and g | 4.08 | 0.24 | 3.34 | 8.09 |
| S4, levels and g | 1.43 | 0.12 | 3.24 | 8.14 |

In the two "levels only" rows the g values were in neither the fit nor a prior, so they are
predictions; the representation labels of the levels, which the paper assigns, are used. Each
multiplet's centre is free in all rows and the free-ion part is taken from the 2016 set. The extra S4 parameter (B64i = 141 cm^-1) lowers the level rms from 2.69 to 0.40. It does not
show that S4 always predicts g better: the second-best D2d minimum of the levels (rms 3.73) has g rms
0.55. The best D2d fit of levels and g puts a level other than the observed one lowest. On the 9
doublets for which the paper lists N. Karayianis's calculated g, his rms is 1.31 and ours (S4, levels
only) 0.68; he fitted another group's levels, and we do not know what else he used. Signs of g were
not compared. The 2016 paper (Cheng et al.) was not read: its numbers come from qlanth, and we do not
know which data it was fitted to. Its Z2 and Z3 are at 6.0 and 6.9 cm^-1 (observed 17.25, 28.97).

## 4. Er3+ in YVO4 (`04_er_yvo4.py`, `--full`)

The paper prints an rms of 6.71; with its parameters our calculation gives 7.05 (J mixing differs
slightly). Starting from its set a local fit reaches 6.93. From many starts there are three minima,
6.88, 6.90 and 6.93, with B20 between -192 and -222 and B40 between 186 and 224 cm^-1; 400 starts
find nothing lower. The differences are too small to prefer one, and errors scaled by chi2/dof are 24
to 39 cm^-1. Leaving one level out, the fit predicts it with an rms of 10.1, against 6.88 in the fit.
The measured ground g_par, g_perp (3.544, 7.085, Ranon 1968 as quoted later) are not given by the
printed set (6.26, 5.71) or by the level fit (6.01, 5.81). With g in the fit they are nearly reached
(3.57, 7.13) at a level rms of 8.75.

## 5. Nd3+ and Er3+ in CaWO4 (`05_cawo4.py`)

The authors fitted without J mixing. For Nd (set B) our rebuilt model reproduces their residuals
(9.51, they print 9.4), and the certified minimum for the printed representations, 9.44, is next to
their set (B44, B64 with both signs reversed give the same levels). So their set is within
0.07 cm^-1 in rms of the best that model can do. The same five parameters with J mixing give 3.85, and leaving one level out, 6.6.

For Er the authors' wavefunctions are not printed, and with ours their set D gives 10.32, not 7.19:
the rebuilt model is not theirs, and the certified 4.64 does not test their fit. With J mixing there
are two minima within 1 % (B40 = 130 or -227 cm^-1) and the leave-one-out rms is 20.7: these 14
levels do not determine the field.

## 6. Er3+ in CaF2, transition intensities (`06_er_caf2_intensity.py`)

f is quadratic in the six A^lambda_tp, so replacing A A^T by a positive matrix gives a convex fit and
a lower bound for every possible A. Sums of squared weighted misfits:

| error assigned to each f (1e-10) | lines | bound | best found | printed A |
|---|---|---|---|---|
| equal | 22 | 1.39e7 | 2.201e7 | 2.288e8 |
| sqrt(f + 100) | 22 | 5820 | 8828 | 1.620e4 |
| 0.2 f + 100 | 22 | 32.53 | 45.11 | 57.14 |
| equal, without 2H11/2 and 4F7/2 | 17 | 1.811e6 | 2.002e6 | 1.150e7 |

The matrix comes out with rank 4, so the bound is not reached and the best fit is not certified. The
printed A are above the best found under all four weightings, but the paper does not state its
weights and may have fitted differently prepared data. The fitted A change strongly with the weights
(A210 from 60 to 466 in 1e-12 cm), so no single set should be preferred on this evidence. Our f from
the printed A agree with the printed calculation within 2 % (as a fraction of f + 50e-10), with F4
and F5 of 2H11/2 summed. This is an arXiv preprint; no journal version was found.

## 7. Ho3+ in LiYF4, hyperfine structure (`07_ho_liyf4.py`)

Both calculations use the same crystal field, fitted elsewhere to LiHoF4 data. Ours takes a_l from a
tabulated <r^-3> and the nuclear moment instead of the printed constant. Over 13 measured spacings the
rms is 0.064 cm^-1 against 0.063; for 5I8 and 5I7 it is 0.015 against 0.016. In 5I6, 5I5 and 5F5, whose
levels lie close together, both miss several spacings by a factor of two or more. The script also gives the fields along c where
electro-nuclear levels of the ground doublet cross (every 22.6 mT); the paper has no field data.

## 8. 171Yb3+ in YVO4 and Y2SiO5, zero field (`08_yb171.py`)

The printed spin Hamiltonians give the printed spacings to 5 MHz or better. Seven of nine measured
ODMR lines agree within 0.8 MHz; two lines of Y2SiO5 site I are 3.4 and 3.3 MHz off, more than the
quoted linewidths. The tensors came from measurements of these kinds, so this checks transcription
and conventions, not predictive power. The script also lists the second field derivative of each
zero-field transition (10.71 MHz/mT^2 for the 0.675 GHz transition of YVO4 along c, equal to the
closed form). No published values for these were compared.

## 9. Yb3+ in Yb2Ti2O7, neutron spectra (`09_yb2ti2o7_neutron.py`)

The six printed Stevens parameters give levels of 76.80, 82.12 and 116.24 meV against the printed
76.706, 81.764 and 116.23, inside what rounding of the parameters allows (B66 has one digit), and
wavefunction weights that differ from Table II by at most 0.0004. The g values in the text, g_z =
1.85(10) and g_perp = 3.62(15), are not what the paper's own Table II wavefunctions give: those give
1.99 and 3.75, as we do. g_z is outside its quoted error. The script also prints the intensities of
the three excitations (117.2, 412.2, 78.5 mb/sr per ion at Q -> 0, 5 K) and chi T (5 K: 1.343 along
x, 0.376 along the local [111]; 300 K: 2.419, 0.930 emu K/mol). The paper shows the spectra only as
figures, so these are not compared and nothing is refitted.

## Not done

- Judd-Ofelt analysis of Ln(oda)3 (Burdick et al. 2003): the paper prints fitted parameters and local
  minima but none of the intensities they were fitted to, so nothing can be refitted from it.
