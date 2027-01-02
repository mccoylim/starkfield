# How far the results of `DataFit` can be trusted

`DataFit` states what it found: a state, a list of solutions, the data sets that the model misses, and
error bars. The rules are in the text of `starkfield/fit/_claims.py`. Here is what they did in
simulations, the bad cases included. Unless something else is stated, the noise is 2 % of the range of
the data, and the errors of the model are inventions of ours: smooth curves or a background that
the model lacks. Real errors may be worse.

## Words used here and in `summary()`

- **misfit**: the model misses a data set by more than its errors. `result.misfit` gives a factor for
  each such set: chi2 per spare point (points minus fitted parameters), times a number that counts the
  correlation of neighbouring residuals. The error bars are enlarged by it.
- **distance**: how much worse another solution fits, in chi2, after the chi2 of each set is divided by
  its factor. Without a misfit this is the plain difference of chi2.
- **z**: the same difference divided by the scatter that it should have. With a misfit, a solution with
  z < 2 does not fit clearly worse. It is listed if it also describes every set that the best one
  describes. Such solutions "cannot be told apart safely".
- **local**: the fit found one solution, but nobody looked for others to the end: one start, a method
  that keeps one minimum, a time limit, or too few data. The error bars hold near this solution.
- **length, size** of an error of the model: it changes over that many points, and is that many sigma
  large.

## "failed": is the ion, the point group or the minimum wrong?

A set is judged only if the fit without a crystal field misses it by more than 4 times its spare
points; the result is "failed" if the crystal field removes less than half of that. Fits of one set of
each kind and of four sets together, Ce3+, Nd3+, Yb3+ and Er3+ in D3d, D4h and D2:

| model | fits | with a misfit | "failed" |
|---|---|---|---|
| wrong ion | 127 | 67 | 32 |
| wrong point group | 153 | 61 | 14 |
| wrong minimum | 311 | 301 | 163 |
| right, without an error | 156 | 9 | 0 |
| right, smooth error of 3 % of the range | 156 | 129 | 1 |
| right, smooth error of 10 % | 156 | 145 | 17 |
| right, smooth error of 20 % | 156 | 145 | 61 |
| right, background of 10 % that it lacks | 156 | 80 | 4 |
| right, background of 30 % that it lacks | 156 | 144 | 23 |

So 209 of 429 wrong models with a misfit are caught, and 106 of 652 right ones are refused. A
threshold of 0.8 instead of one half would catch 282 and refuse 256. **A misfit without "failed" does
not say that the ion and the point group are right**, and about half of the fits with a wrong ion or
group have no misfit at all: one data set often cannot tell.

A sigma that is given too small acts like an error of the model: from a factor of about 1.7 to 2 on, a
good fit of a weak signal can come out "failed". Points of a neutron spectrum on the elastic line are
not judged, because the model has no exact shape for them.

## A misfit that is only noise

White noise with the right sigma is named as a misfit in 1 to 2 % of the sets (8 to 1000 points), so in
several per cent of the fits of four sets. The factor also counts how long neighbouring residuals stay
correlated, and for a long correlation it is too small: it finds 15, 12 and 7 instead of 19 for a curve
of 1000, 150 and 40 points whose residuals keep 0.9 of their value from point to point, and 25 instead
of 66 for 150 points and 0.97.

## One size for all errors, where they are not given

Without errors, one sigma is estimated for each data set. The noise of a susceptibility, a magnetisation
or a heat capacity that spans decades is often proportional to the value instead, and then the parameters
and their error bars are others: Ce3+ in D2d, two levels and chi from 2 to 300 K with a noise of 0.4 % of
the value, gives B40 = -844 +- 11 cm^-1 with one size (true: -900) and -912 +- 11 with 0.4 % given.

For each bulk set without errors whose calculated values span more than a factor of 5, the fit takes two
or three Gauss-Newton steps from the minimum found with errors proportional to the calculated values (a
value below 1 % of the largest gets the error of one at 1 %), with the same share of chi2 for the set.
It warns where a parameter moves by more than 2 of its error bars, **unless the residuals clearly speak for
one size** (likelihood ratio below 1/20): with noise of one size the other errors give the noisiest points
the largest weight, and the move means nothing. No number is changed, but the values then rest on an
assumption that the data do not support: `determined` is false, `state_text` says why, and
`sigma_doubted` names the set. The same holds for a bulk set whose estimated sigma is more than 3 times
its scatter from point to point: most often the model misses something. Give `sigma`, as a column, a
number or a percentage (`sigma=0.5%`).

How often this is right, with the default search (Ce3+ in D2d, two levels and 21 points of chi, 24 sets
in each line; "wrong": some parameter more than 5 error bars from the truth):

| chi has | determined | of these wrong |
|---|---|---|
| noise of one size | 23 | 0 |
| noise of 0.4 % of the value | 11 | 0 |
| noise of 2 % of the value | 1 | 0 |
| a molecular field of 0.1 mol/emu, not in the model | 0 | 0 |

With the molecular field the search finds another crystal field (B20 = +344 instead of -480 cm^-1). With
`sigma=0.5%`, tried on three of these sets, it finds the right one and names the misfit.

The price (fits from the true values): with noise of one size, 3 to 15 of 100 fits to 5 to 8 points of chi are doubted without need,
and 25 to 41 if a constant chi0 is fitted to 6 or 8 points; with 21 points at most 1 of 100. A single
point far off (20 sigma) also raises the doubt, in 13 to 59 of 100. Look at the curve first.

Ce3+ in D2d, fits from the true values, 50 sets in each line with a seed each
(`python benchmarks/weights.py`). chi and M: B20, B40, B44; Cp: B40, B44. "Outside": some true parameter
is more than 2 error bars from the fit with one size. "Right": the likelihood ratio is beyond 20 for the
noise that the data were made with.

| set | noise | outside | moved by 2 errors | warned | of these, the named parameter outside | likelihood: right / wrong / undecided |
|---|---|---|---|---|---|---|
| chi | one size | 4 | 29 | 0 | - | 50 / 0 / 0 |
| chi | proportional | 30 | 24 | 24 | 23 | 50 / 0 / 0 |
| M | one size | 7 | 37 | 0 | - | 50 / 0 / 0 |
| M | proportional | 5 | 3 | 3 | 2 | 50 / 0 / 0 |
| Cp | one size | 6 | 48 | 0 | - | 50 / 0 / 0 |
| Cp | proportional | 6 | 0 | 0 | - | 50 / 0 / 0 |

**Silence is no proof.** Of the 41 fits with noise proportional to the value and a parameter outside 2
errors, 25 were warned; in the other 16 no parameter moved by 2 error bars. Nothing is said either where
the steps do not settle, as for heat capacities that hardly fix the parameters. Errors that are partly of
one size and partly proportional are neither of the two, and no such mix is estimated. Each set is asked
about by itself, with the others as they are.

## Is the right solution in the list?

599 fits of the right model with the errors of the first table; 534 had a misfit and at least two
minima. "Rule": a distance of at most 4, or z < 2 and no further set missed. The minimum next to the
true parameters:

| | sigma given (276) | sigma estimated (258) |
|---|---|---|
| is the best | 95 | 91 |
| is another in the list, by the distance alone | 152 | 141 |
| is another in the list, by the rule | 174 | 162 |
| is left out by the rule | 7 | 4 |
| moved when the sigmas were estimated again, and is not in the list | 0 | 1 |
| more than 3 solutions, distance alone / rule | 232 / 264 | 214 / 242 |
| mean length of the list, distance alone / rule | 24 / 36 | 13 / 21 |

The right one is nearly always in the list, and the list is mostly too long to choose from. More data
of another kind help more than a longer search. These searches were short (8 starts, at most 100 s). In
about 70 % of them the minimum next to the truth was not among those found, and it was added by hand for this
table: the table tests the rule, not the search.

In 32 + 26 of these fits, all "open" or "failed", that minimum lies in a valley where chi2 hardly
changes. One more refinement moves it along the valley, so that it no longer looks like the entry in the
list. For all but the 1 in the table the entry is there; they count as listed.

## "disagrees with the other data"

`summary()` can say that one data set disagrees with the others. A linear test first asks whether a set
pulls the parameters away from where the others put them. If it does, or if a set has a chi2 of more than
3 per spare point, the fit is repeated without each set in turn. The set without which the others fit
best is named, if no other comes close. If the linear test fires but no set stands out, the text says
that it is not clear which one is wrong.

Yb3+ in D3d, neutron + chi + M + Cp, sigmas given, fits from the true parameters, 8 draws per line. One
set was multiplied by the factor:

| set | factor | named rightly | "not clear which" | nothing said |
|---|---|---|---|---|
| Cp | 1.05 / 1.2 | 0 / 1 | 0 / 0 | 8 / 7 |
| Cp | 1.5 / 3 / 10 | 8 / 7 / 8 | 0 | 0 / 1 / 0 |
| chi | 1.05 | 4 | 4 | 0 |
| chi | 1.2 | 1 | 0 | 7 (these are "open") |
| chi | 1.5 | 8 | 0 | 0 |
| M | 1.05 / 1.2 | 8 / 8 | 0 | 0 |
| M | 10 | 0 | 8 | 0 |
| neutron | 1.05 | 0 | 0 | 8 |
| neutron | 1.2 / 2 | 0 / 0 | 0 | 8 / 8 (these are "open") |

No other set was named in these fits. The known energies of the levels as a
further set help: Cp x 1.2 is then named in 8 of 8 fits, chi x 1.2 in 5, M x 10 in 8 and neutron x 1.05
in 4.

In 30 fits each of the right model, with white noise and with residuals that keep 0.6 or 0.9 of their
value from point to point, sigmas given or estimated, nothing was said. **With estimated sigmas the test
is nearly blind**: a larger sigma absorbs the fault. It then spoke only for chi x 1.05, and 2 of 8 fits
named the neutron data, which were right.

So silence is no proof that the sets agree, least of all for Cp off by less than 20 %. The refits
take 1 to 40 s.

## Error bars

Yb3+ in D3d, 100 draws per line, fits from the true parameters. The error of the model is random and
smooth; "5, 2" is its length and size. The share of parameters whose
true value lies inside one / two errors, over the fits that give errors (ideal: .68 / .95):

| length, size | neutron, sigma given | neutron, estimated | neutron + chi + M + C, given | the same, estimated | chi + M + C + levels, given | the same, estimated |
|---|---|---|---|---|---|---|
| none | .69 / .97 | .71 / .97 | .64 / .95 | .64 / .95 | .76 / .96 (27 open) | .75 / .95 (35 open) |
| 1, 1 | .65 / .94 | .65 / .94 | .64 / .94 | .62 / .93 | .73 / .94 (31 open) | .68 / .94 (79 open) |
| 1, 2 | .67 / .94 | .67 / .94 | .68 / .94 | .63 / .93 | .77 / .92 (56 open) | all open |
| 1, 5 | .71 / .95 | .72 / .94 (71 open) | .66 / .94 | .62 / .92 (6 open) | .90 / .99 (80 open) | all open |
| 5, 1 | .67 / .94 | .67 / .94 | .69 / .94 | .58 / .87 | .65 / .87 (67 open) | .42 / .77 (90 open) |
| 5, 2 | .70 / .95 | .70 / .95 (35 open) | .66 / .94 | .53 / .85 (1 open) | .76 / .90 (79 open) | .50 / .83 (97 open) |
| 5, 5 | .86 / .97 (24 open) | .50 / .72 (97 open) | .81 / .96 (12 open) | .71 / .90 (25 open) | .97 / 1.00 (94 open) | all open |
| 15, 1 | .71 / .94 | .71 / .94 | .71 / .94 | .59 / .88 | .42 / .74 (65 open) | .39 / .73 (73 open) |
| 15, 2 | .80 / .98 (1 open) | .77 / .97 (49 open) | .82 / .98 (1 open) | .58 / .86 (4 open) | .42 / .69 (86 open) | .23 / .69 (92 open) |
| 15, 5 | .93 / .99 (31 open) | .96 / .98 (81 open) | .91 / .98 (15 open) | .66 / .88 (43 open) | .61 / .83 (97 open) | all open |

"open" means that no fit gave errors. **chi, M and C with level energies are the bad case**: with a
smooth error of the model that changes over 15 points, the truth is outside two errors in up to a third
of the cases, and many of these fits are "open". Without the enlargement, neutron data and the four
sets would be inside one error in only 8 to 41 % and inside two in 14 to 75 % of the cases.

An error of the model that is the same in every repetition stays. Over repetitions with one fixed
error, 7 to 30 % of the parameters are almost never within their error bar, and nothing in the
residuals can tell which.

### Enlarged errors when the residuals go together

One factor for a whole data set cannot be right for every parameter. Noise with an exponential
correlation over 2 to 30 % of the curve, 2 % of the maximum in size, 300 draws per case (Er3+ in D2d,
one true field, sigma given). The table has the true scatter of a parameter divided by its quoted error:
below 1 the quoted error is too large, **above 1 it is too small**.

| | crystal-field parameters | constant offset (chi0 for M) | line width |
|---|---|---|---|
| neutron spectrum | 0.35 to 0.63 | 1.2 to 2.8 | 0.39 to 0.59 |
| optical spectrum | 0.19 to 0.60 | 1.6 to 3.3 | 0.61 to 0.76 |
| M(B) | 1.3 to 3.0 | 1.4 to 2.6 | - |

White noise gives 0.95 to 1.14 everywhere. So for a smooth misfit the errors from the lines of a spectrum are
on the safe side, but **those from a magnetisation curve can be three times too small**: a smooth error
looks like a change of the field there. Take the difference between two independent measurements as the
error then, if you have them.

## Does the search find the best solution?

- Yb3+ neutron data in D3d without start values (96 fits, before the rules above were final): in 14 the
  search missed a set of parameters that fits better by more than 4 in chi2. None of the 9 "single" ones
  was wrong. Of 24 repeated with the present rules, 4 were "single", none of them wrong.
- Yb3+ absorption with intensity parameters, no start values: in 18 of 24 fits the search came to the
  truth or a set within 4 of its chi2. The 6 others are at least 40 above it and have a misfit. The 14
  that are `determined` are all right.
- Yb3+ neutron + chi + M, the right model without an error, no start values: 2 of 16 fits missed the truth
  (chi2 1120 and 436 instead of 211 and 204). Both were named as a misfit. In 8 of them repeated with the
  faster powder average, the same one of these 8 was missed again.

A fit with a misfit that should describe the data deserves a second search, with another `seed`, with
`start` or with level energies.

## Time

One core of a Threadripper 9970X, 12 fits at once, no start values, Yb3+ in D3d, neutron spectrum + chi + M:

| data | fits | shortest | median | longest |
|---|---|---|---|---|
| the model is right | 8 | 1.1 min | 1.6 min | 1.9 min |
| an error in one set that the model lacks | 16 | 0.8 min | 2.6 min | 6.1 min |

Yb3+ in D2d, neutron spectrum + M at two temperatures, took 0.4 to 2.5 minutes (25 fits, median 1.1), and
real data of KErSe2, three neutron spectra + chi, 3 to 16. `workers` spreads the refinement of the start
values over processes, but the search for other solutions after it runs on one core. `max_seconds` ends
the search, and `notes` then says that the list may lack solutions. Start values or level energies
shorten a fit most.

Coarse refinements use a powder grid with a tolerance 20 times larger; all that is reported comes from
the checked grid. In 50 fits with and without this shortcut the state was always the same, and the best chi2 the
same to 1e-3 in 49 (0.29 higher in one, with an estimated sigma). One of the listed solutions within 4 of
the best had other parameters at the same chi2. A grid finer than the checked one, which changes only the
path of the search, changed such solutions in 5 of the 50 fits.
