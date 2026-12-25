# The desktop program

```
pip install ".[gui]"      # in the folder of the starkfield sources; it is not on PyPI
starkfield gui                    # or: starkfield gui project.json
```

The list on the left is the order of the work: ion and site, parameters, data, fit, result. A mark
and a few words under each line say whether it is complete, needs input or carries a warning
(point at the line for the whole sentence). The
page in the middle shows the chosen line, the panel on the right holds its settings. The program
does nothing that the package cannot do: what it saves is a problem file, and
`starkfield fit project.json` repeats its fit with the same numbers.

## From files to a fit

1. **New** (Ctrl+N): a template for optical levels, neutron scattering, magnetometry or several
   kinds of data. Then set the ion, the basis and the point group of your site.
2. **Data**: drop measurement files on the window, or press Ctrl+I. The format is detected. If a
   recipe of the library matches the file it is chosen; otherwise choose the kind of data, the
   columns and the units. What the program proposes is marked "suggested": check it against the
   preview. Fields marked `*` (mass, molar mass, temperature ...) must be filled in; the list of
   files says what each still needs. Return goes on to the next field, the Import button or
   Ctrl+Return imports. A file that is a map (several |Q| or angles) is cut to a range and binned in
   energy before it is used, so give the range and the step. "Save as a recipe for this
   instrument" keeps the choices for the next file.

   ![The import dialog with a MultiVu file, its recipe and the preview](figures/gui_import.png)

   Level energies are typed instead, one line per multiplet: `2F7/2: 0 231.3+-0.5 - 491.4`.
3. **A data set**: "Select range" keeps or leaves out a part of the plot. This and every other
   treatment of the data is a recipe step, listed on the right, where it can be moved, switched off
   or removed. Under the plot are the notes of the reader and what was assumed because neither the
   file nor the recipe says it.

   ![A neutron spectrum with the fit and its residuals](figures/gui_data.png)
4. **Parameters**: only those that the point group allows. Each is free, fixed or tied; values and
   bounds can be shown in cm^-1, meV, K, GHz or THz and in the starkfield, Carnall, Stevens or
   A<sub>n</sub><sup>m</sup> convention.
5. **Fit** (F5): runs in a process of its own with its progress shown; Esc stops it. The page
   shows the command line of the same fit. Level energies alone are fitted like any other data.
   Method, seed and number of starts belong to the project and are saved with it (key `search`).
6. **Result**: first, with an icon, what the fit claims about its parameters (determined, not
   determined, several solutions, or no acceptable fit), then the warnings. What was assumed is on the
   tab "Assumptions".
   Parameters with standard errors, or words where there is none, in the unit and convention chosen
   at the top of the page ("-" where a convention has no such parameter); where the model misses a
   data set, a line under the table says by how much the errors were enlarged. Data against fit;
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

## Good to know

- What you type is never thrown away. Saving, fitting, exporting, undoing, changing the page, the
  unit or the theme, and closing first take the field you are typing in. If it cannot be read,
  nothing else happens and the page says why; Escape in the field or table cell, or "Discard the
  typed text", gives it up.
- A result belongs to the project and the data files it was computed from. If either changes it
  is marked out of date: no curve, no residuals and no report until the fit is repeated.
- The fit is drawn as a line calculated on a fine grid over each stretch of the data; it is broken
  where the step of the axis is more than three times the median step. Data without an abscissa
  (g values, resonance fields) have rings at the data points. Residuals are at the data points.
- New, Open and closing ask first while there are unsaved changes, while a fit runs, and when a
  result is in no report (the project file holds no results). Saving asks before it replaces a
  project file that was changed outside the window.
- Every change can be undone (Ctrl+Z, Ctrl+Y), also after saving, except the method, seed and
  number of starts of the search. Ctrl+1 to Ctrl+5 go to the five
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
