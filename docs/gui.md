# The desktop program

```
pip install ".[gui]"      # in the folder of the starkfield sources; it is not on PyPI
starkfield gui                    # or: starkfield gui project.json
```

The list on the left is the order of the work: ion and site, parameters, data, fit, result,
prediction. A mark
and a few words under each line say whether it is complete, needs input or carries a warning
(point at the line for the whole sentence). The
page in the middle shows the chosen line, the panel on the right holds its settings. The program
does nothing that the package cannot do: what it saves is a problem file, and
`starkfield fit project.json` repeats its fit with the same numbers.

## From files to a fit

1. **New** (Ctrl+N): a template for optical levels, neutron scattering, magnetometry or several
   kinds of data. Then set the ion, the basis and the point group of your site.

   A project can also start from what is known already: a crystal structure (a CIF file; a
   point-charge estimate, a place to start a fit and no result), published crystal-field parameters
   (their convention and unit must be chosen, neither is guessed) or observed levels. "Check what
   is assumed" shows the sentences of what the program takes for granted before anything is made;
   the page "Ion and site" keeps showing them while the program runs. They are not written to the
   project file, except that of a start from a structure the file names the model, so the page
   still says after opening that its values are an estimate. Undo takes the start back as one
   step.
2. **Data**: drop measurement files on the window, or press Ctrl+I. The format is detected. If a
   recipe of the library matches the file it is chosen; otherwise choose the kind of data, the
   columns and the units. What the program proposes is marked "suggested": check it against the
   preview. Fields marked `*` (mass, molar mass, temperature ...) must be filled in; the list of
   files says what each still needs. Return goes on to the next field, the Import button or
   Ctrl+Return imports. A file that is a map (several |Q| or angles) is cut to a range and binned in
   energy before it is used, so give the range and the step. "Save as a recipe for this
   instrument" keeps the choices for the next file.

   ![The import dialog with a MultiVu file, its recipe and the preview](figures/gui_import.png)

   Line positions (a peak list, or Zeeman lines with their field) and field-swept EPR spectra are
   kinds of data like the others. Lines in a field need its direction, from the file or typed. If a
   recipe refuses a file, the fields that its sentence names appear in the form; a column that it
   offers to leave out gets a box, which is never ticked for you. A column of fields without a
   unit gets an entry for its unit. The kind that is suggested for a column of fields: a field
   sweep if there is a signal, the field changes and any frequency beside it is one value that an
   EPR spectrometer has (below 2 THz); a list of lines if there are line positions; a spectrum if
   the signal was taken in one field.

   Level energies are typed instead, one line per multiplet: `2F7/2: 0 231.3+-0.5 - 491.4`.
3. **A data set**: "Select range" keeps or leaves out a part of the plot. This and every other
   treatment of the data is a recipe step, listed on the right, where it can be moved, switched off
   or removed. Under the plot are the notes of the reader and what was assumed because neither the
   file nor the recipe says it.

   ![A neutron spectrum with the fit and its residuals](figures/gui_data.png)
   While data are added or changed the package is asked, in the background, whether something
   about them looks wrong (a unit, a sample mass, the ion). What it asks stands on the page of the
   data set and on "Data", with a button that leads to the entry where one answers it. Nothing is
   changed for you and a question never stops a fit. A set of lines of several multiplets has a
   choice "Lines shown", so that the splitting of one in a field can be seen.

   **Ion and site** also holds the orbital reduction factor k (1 for a free ion; held at the
   value typed, it is not fitted) and, for a point group whose axes can be set in two ways, the
   choice of the setting. A project that writes the group as `-42m`, `312` and so on keeps that
   name until you choose another.
4. **Parameters**: only those that the point group allows. Each is free, fixed or tied; values and
   bounds can be shown in cm^-1, meV, K, GHz or THz and in the starkfield, Carnall, Stevens or
   A<sub>n</sub><sup>m</sup> convention.
5. **Fit** (F5): runs in a process of its own with its progress shown; Esc stops it. The page
   shows the command line of the same fit. Level energies alone are fitted like any other data.
   Method, seed and number of starts belong to the project and are saved with it (key `search`).
   With multiple starts a time limit in seconds can be given; it is not saved with the project.
   A fit that the limit stopped before it was finished says "not finished".
6. **Result**: first, with an icon, what the fit claims about its parameters (determined, not
   determined, several solutions, or no acceptable fit), then the warnings. What was assumed is on the
   tab "Assumptions".
   Parameters with standard errors, or words where there is none, in the unit and convention chosen
   at the top of the page ("-" where a convention has no such parameter); where the model misses a
   data set, a line under the table says by how much the errors were enlarged. Below that, chi2 and
   the number of points of each data set, so that many easy points cannot hide one bad set (chi2
   per point is left out where sigma was estimated from the residuals). Above the table stands
   chi2/dof of the whole fit, and a sentence names the sets with fewer than three points per free
   parameter: a small chi2 per point of such a set tests little, a large one still means that the
   model misses it. With as many parameters as data it says only that nothing tests the fit. If a
   calculated curve cannot be drawn, a line at the plot and the report say so, with the reason
   where the package gives one. Data against fit; for line
   positions a table gives each observed line, the calculated one it is compared with and its two
   levels (in a field a, b, ... are the states of a level, the lowest first), and in a field the
   plot shows the calculated positions against B, in one colour for each direction (a curve
   follows its two states by their order in energy, so it bends where states cross);
   the level diagram; the errors without each data set ("By data set"); correlations. If several
   solutions fit about equally well, or the data cannot tell them apart because the model misses
   some of them, a table lists the first five and their number (a button shows the rest): choosing
   one (their tab then stands second) shows its parameters, levels and curves, marked as not the
   best, or as fitting equally well (reports and scripts are always of solution 1), and each can be
   taken as the start of the next fit. Export an HTML report, a report folder or a Python script.
   A report folder is a new folder of its own (`<project>_report` is offered); a folder that holds
   a project file or anything else is refused, and nothing is replaced without a question. Data
   files outside the project folder are copied into the report folder only if you say so.

   ![What each data set determines](figures/gui_result.png)

   If other parameter sets give the same calculated values as the one in the table (fields of
   other signs, for example), a line beside the table says how many and which parameters differ.

   **When the model misses the data**, "Look for the cause of the misfit" tries known mistakes
   (units, amounts, the ion) on the data and fits again, for up to two minutes; Stop or Esc ends
   it. Causes that the data cannot tell apart are listed as equal choices. The tab "Misfit
   cause" always says what such a search cannot recognise, and nothing in the project changes.

7. **Prediction** (Ctrl+6): what the parameters give for a measurement, for every quantity that
   `starkfield predict` knows. Choose the quantity and its conditions on the right; only those that
   the quantity uses are shown. Before a fit the start parameters are used and there is no band.
   After a fit the band comes from the errors, with one curve per listed solution, and the page
   says, as `predict` does, what is not fixed by the data. Solutions are counted from 1, as on the
   Result page (the CSV files count them from 0, as `predict` does). More than 12 curves have no
   legend, and a line under the plot says so. The calculation runs in a process of its
   own; Stop or Esc ends it. The curves can be saved as CSV files (those of
   `starkfield predict -o FOLDER`) or as a picture, and be put into the report of the fit (if the
   ticked prediction cannot go in, for example because its numbers are old, the window says that the
   report was written without it). The
   conditions are kept in a file beside the project (`project.prediction.json`), not in the
   project file.

## Good to know

- What you type is never thrown away. Saving, fitting, exporting, undoing, changing the page, the
  unit or the theme, and closing first take the field you are typing in. If it cannot be read,
  nothing else happens and the page says why; Escape in the field or table cell, or "Discard the
  typed text", gives it up.
- A result belongs to the project and the data files it was computed from. If either changes it
  is marked out of date: no curve, no residuals and no report until the fit is repeated.
- The fit is drawn as a line calculated on a fine grid over each stretch of the data; it is broken
  where the step of the axis is more than three times the median step. Data without an abscissa
  (g values, resonance fields) have rings at the data points; line positions have them always, at
  the calculated values. Residuals are at the data points.
- New, Open and closing ask first while there are unsaved changes, while a fit runs, and when a
  result is in no report (the project file holds no results). Saving asks before it replaces a
  project file that was changed outside the window.
- Every change can be undone (Ctrl+Z, Ctrl+Y), also after saving, except the method, seed and
  number of starts of the search. Ctrl+1 to Ctrl+6 go to the six
  parts.
- A plot is exported as SVG, PNG or CSV (the numbers: x, observed, sigma, calculated).
- The window and the HTML report use the font Source Sans 3, which comes with the package (the
  report carries it inside, so it looks the same offline and on every computer).
- A recipe step that is switched off is remembered while the program runs; it is not written to the
  project file.
- Observed levels that carry g values cannot be typed in this form: edit them in the project file.
- Recipes that you save are in your user folder (the Data page names it); the environment variable
  `STARKFIELD_RECIPES` chooses another one.
- To open the window from your own script, call `starkfield.gui.run()` under
  `if __name__ == "__main__":`, because the fit starts a new process.
