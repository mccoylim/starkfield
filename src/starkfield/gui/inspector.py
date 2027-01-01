# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The right side of the window: the settings of what is chosen on the left. It is built anew
after every change."""
from __future__ import annotations

import json
from math import isfinite
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (QApplication, QFrame, QLineEdit, QListWidget, QListWidgetItem,
                               QScrollArea, QWidget)

from ..ion import SUPPORTED_IONS, Ion
from ..symmetry import HERMANN_MAUGUIN
from . import forecast, names, state, theme
from . import widgets as w

METHODS = names.METHODS
_COLUMN_OPTIONS = ("column", "x", "y", "field", "angle", "energy")
#: point group -> the other choice of its axes (starkfield.symmetry), besides the standard one
_SETTINGS = {"C2": "y", "Cs": "y", "C2h": "y", "D2d": "mirror", "D3": "x", "C3v": "x", "D3d": "x",
             "D3h": "y", "T": "111", "Th": "111", "O": "111", "Td": "111", "Oh": "111"}


def text_of(value) -> str:
    """A value of the project as it is typed: text as it is, the rest as JSON."""
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value)


def value_of(text: str):
    """The inverse of :func:`text_of`; "" is None."""
    text = text.strip()
    return None if not text else state.io.read_value(text)


class Inspector(QScrollArea):
    def __init__(self, window):
        super().__init__()
        self.window_ = window
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)          # its fields take the keyboard
        self.setAccessibleName("settings of the chosen item")
        self.body = None

    @property
    def session(self) -> state.Session:
        return self.window_.session

    def refresh(self) -> None:
        focus = self.window_.focused_name(self)
        held = QApplication.focusWidget()
        cursor = held.cursorPosition() if focus and isinstance(held, QLineEdit) else None
        scrolled = self.verticalScrollBar().value()
        if self.body is not None:
            for old in self.body.findChildren(QWidget):
                old.blockSignals(True)          # a field that is thrown away takes nothing
        self.body = QWidget()
        self.box = w.column(self.body, theme.L, theme.S)
        section = self.window_.section
        kind = "set" if section.startswith("set:") else section
        getattr(self, f"_{kind}")()
        self.box.addStretch(1)
        w.align_forms(self.body)
        self.setWidget(self.body)
        self.verticalScrollBar().setValue(scrolled)
        self.window_.restore_focus(self, focus, cursor)

    def add(self, *items) -> None:
        for item in items:
            if isinstance(item, QWidget):
                self.box.addWidget(item)
            else:
                self.box.addLayout(item)

    def attempt(self, action) -> None:
        self.window_.change(action)

    def field(self, key: tuple, name: str, text: str, take, tip: str = "",
              placeholder: str = "") -> QLineEdit:
        """A field that stands alone: taken with Return or when the keyboard leaves it."""
        edit = w.line(name, text, tip=tip, placeholder=placeholder)
        self.window_.drafts.bind(key, {"text": edit}, lambda t: take(t["text"]), leave=True)
        return edit

    # ------------------------------------------------------------ ion and site
    def _site(self) -> None:
        session = self.session
        problem = session.problem()

        def take(**values):
            said = session.set_site(**values)
            if said:
                self.window_.statusBar().showMessage(said, 15000)

        def change(**values):
            self.attempt(lambda: take(**values))

        self.add(w.section("Ion", first=True))
        form = w.form()
        ions = list(SUPPORTED_IONS)
        ion = w.combo("ion", ions, problem.ion, None, "Element and charge of the magnetic ion",
                      editable=True)
        drafts = self.window_.drafts
        drafts.bind(("ion",), {"text": ion}, lambda t: take(ion=t["text"].strip()), leave=True)
        ion.activated.connect(lambda _: drafts.commit(("ion",)))
        form.addRow("Ion", ion)
        form.addRow("Basis", w.combo(
            "basis", [(label, key) for key, label in names.BASES.items()], problem.basis,
            lambda v: change(basis=v),
            "All states: J mixing included. One multiplet: Stevens operators, fast, no J mixing"))
        if problem.basis != "full":
            levels = [lev.label for lev in Ion(problem.ion, "full").levels]
            form.addRow("Multiplet", w.combo(
                "multiplet", [("ground (Hund)", None), *levels], problem.multiplet,
                lambda v: change(multiplet=v), "Which multiplet or term"))
        self.add(form)
        self.add(w.section("Site"))
        form = w.form()
        # "-42m" or "312" in the project: the group it means; the written name stays unless
        # another entry of the list is chosen
        shown = state.group_shown(problem.group)
        # the entry of the group in use carries the symbol of its present setting
        groups = [("none (C1)", None)] + [(
            f"{n}  ({state.group_symbol(problem.group, problem.setting) if n == shown else hm})", n)
            for n, hm in HERMANN_MAUGUIN.items()]

        def chosen(name) -> None:        # the group already meant: nothing changes
            if name != state.group_shown(self.session.problem().group):
                change(group=name)

        form.addRow("Point group", w.combo(
            "point group", groups, shown, chosen,
            "Site symmetry of the ion; it decides which parameters exist"))
        choices, present = state.setting_choices(problem.group, problem.setting)
        if choices:
            form.addRow(w.label("Axis setting"))     # its words take the whole width
            form.addRow(w.combo(
                "axis setting", choices, present, lambda v: change(**state.setting_of(v)),
                "Where the x and y axes lie; see the manual, chapter on symmetry"))
        form.addRow("Orbital reduction k", self.field(
            ("k",), "orbital reduction k", text_of(float(problem.k)),
            lambda t: take(k=_float(t) if t.strip() else 1.0),
            "A factor on the orbital moment and on the orbital angular momentum: 1 for a free "
            "ion, below 1 with covalency. It acts on levels in a field, g values and every "
            "magnetic or optical quantity"))
        self.add(form)
        self.add(w.muted("k is held at this value: it is not fitted."))
        if problem.basis != "multiplet":
            self.add(w.section("Free ion"))
            form = w.form()
            form.addRow("Parameters from", w.combo(
                "free-ion parameter set", [("none", None), *state.FREE_ION_SETS],
                problem.free_ion, lambda v: change(free_ion=v),
                "Published free-ion parameters; values in the project take precedence"))
            form.addRow("Leave out above", self.field(
                ("truncate",), "truncate", text_of(problem.truncate),
                lambda t: take(truncate=value_of(t)),
                "cm\u207b\u00b9: states of the free ion above this energy are dropped (faster)",
                "cm\u207b\u00b9, empty: keep all"))
            self.add(form)
        self.add(w.section("Source"))
        self.add(self.field(("citation",), "citation", problem.citation,
                            lambda t: take(citation=t),
                            "Where the numbers of this project come from; repeated in the report",
                            "citation or note"))

    # ------------------------------------------------------------ parameters
    def _parameters(self) -> None:
        session, window = self.session, self.window_
        rows = {r.name: r for r in session.parameter_rows()}
        name = window.selected_parameter
        if name not in rows:
            self.add(w.section("Parameter", first=True),
                     w.muted("Choose a parameter in the table to see and change its value, "
                             "bounds and ties here."))
            return
        row = rows[name]
        problem = session.problem()
        shown = state.shown_as(problem, name, window.convention, window.unit)
        factor, unit = shown.factor, w.symbols(window.unit)
        self.add(w.section(names.parameter(shown.name), first=True))
        if factor is None:
            self.add(w.muted(f"No value in this convention: {shown.why}. Choose another "
                             "convention to see or change it."))
        if row.status == "symmetry":
            terms = state.tie_text(problem, name, row.terms, window.convention)
            self.add(w.label(f"The point group {problem.group} fixes it:\n{names.parameter(shown.name)} = {terms}"
                             + (f"\n({window.convention} convention)" if terms != "-" else "")))
            return
        what = {"free": "Fitted. The value is where the search also starts.",
                "fixed": "Held at its value.", "tied": "Follows from other parameters."}
        self.add(w.muted(what[row.status]))
        form = w.form()
        if row.status != "tied" and factor is not None:
            form.addRow(f"Value ({unit})", self.field(
                ("value", name), f"value of {name}",
                "" if row.value is None else f"{row.value * factor:.10g}",
                lambda t: session.set_value(name, None if not t.strip() else _float(t) / factor),
                "Start value of a free parameter; value of a fixed one"))
        if row.status == "free" and factor is not None:
            low = high = None
            if row.bounds:
                low, high = sorted((row.bounds[0] * factor, row.bounds[1] * factor))
            edits = {end: w.line(f"{end} bound of {name}", "" if v is None else f"{v:.10g}",
                                 placeholder="default")
                     for end, v in (("lower", low), ("upper", high))}

            def take(texts):
                a, b = texts["lower"].strip(), texts["upper"].strip()
                if not a and not b:
                    session.set_bounds(name, None, None)
                elif a and b:
                    x, y = sorted((_float(a) / factor, _float(b) / factor))
                    session.set_bounds(name, x, y)
                else:
                    raise ValueError("give both bounds, or empty both for the defaults")
            key = "bounds", name
            window.drafts.bind(key, edits, take)
            form.addRow("Lower bound", edits["lower"])
            form.addRow("Upper bound", edits["upper"])
            self.add(form, w.row(w.button(
                "Set bounds", lambda: window.drafts.apply(key, edits, take),
                "Take both bounds; empty both for the defaults")))
        else:
            self.add(form)
        self.add(w.section("Tie"))
        self.add(w.muted("As a number times other parameters, in cm\u207b\u00b9 and the starkfield "
                         "convention: 0.56 M0, or 0.5 B44 - 0.1 B40."))
        tie = w.line(f"tie of {name}", row.tie, placeholder="0.56 M0")

        def take_tie(texts):
            if texts["text"].strip():
                session.set_tie(name, texts["text"])
            elif row.status == "tied":
                raise ValueError("type a tie, or press Remove tie")
        key = "tie", name
        window.drafts.bind(key, {"text": tie}, take_tie, leave=True)
        self.tie = tie
        buttons = [w.button("Apply tie",
                            lambda: window.drafts.apply(key, {"text": tie}, take_tie))]
        if row.status == "tied":
            buttons.append(w.button("Remove tie", lambda: self.attempt(
                lambda: session.set_status(name, "fixed"))))
        self.add(tie, w.row(*buttons))

    # ------------------------------------------------------------ data
    def _data(self) -> None:
        self.add(w.section("Files", first=True),
                 w.muted("A recipe says how to read a file: which column is what, the units, and "
                         "steps such as cropping. Recipes that you save are kept in:"),
                 w.path(str(state.user_folder()), "folder of the saved recipes"))

    def _levels(self) -> None:
        session = self.session
        problem = session.problem()
        self.add(w.section("Level data", first=True))
        form = w.form()
        form.addRow("Sigma (cm\u207b\u00b9)", self.field(
            ("sigma",), "sigma of the levels", text_of(problem.sigma),
            lambda t: session.set_setting("sigma", _float(t)),
            "Standard deviation of the levels that have none of their own"))
        form.addRow("Zero of energy", w.combo(
            "zero of energy", [("auto", "auto"), ("lowest calculated level", "ground"),
                               ("one fitted shift", "common"),
                               ("a shift per multiplet", "multiplet"), ("absolute", None)],
            problem.offset,
            lambda v: self.attempt(lambda: session.set_setting("offset", v)),
            "What the observed energies are measured from"))
        self.add(form)

    # ------------------------------------------------------------ one data set
    def _set(self) -> None:
        session, window = self.session, self.window_
        name = window.selected_set
        entry = session.entry(name)
        recipe = entry["recipe"]
        loaded = window.ensure_loaded(name)
        self.add(w.section("Data set", first=True))
        form = w.form()
        form.addRow("Name", self.field(("name", name), "name of the data set", name,
                                       window.rename_set))
        form.addRow("Kind", w.label(state.KIND_TITLES.get(recipe["kind"], (recipe["kind"],))[0]))
        file = w.path(Path(entry["file"]).name, "file of the data set")
        file.setToolTip(entry["file"])
        form.addRow("File", file)
        self.add(form, w.row(w.button("Remove data set", lambda: self.attempt(
            lambda: window.remove_set(name)), "Take it out of the project; the file stays")))
        table = None if loaded is None else loaded.table

        columns = recipe.get("columns", {})
        if table is not None and columns:
            self.add(w.section("Columns"))
            form = w.form()
            in_file = [*table.columns, *table.text]
            for argument, chosen in columns.items():
                wanted = chosen if isinstance(chosen, list) else [chosen]
                current = next((c for c in wanted if c in in_file), None)
                # none of the names that the recipe knows: not the first of them as if chosen
                items = in_file if current else [("none", None), *in_file]       # fits the field
                title = argument.lstrip("_")
                shown = names.argument(title)
                form.addRow(shown, w.combo(
                    f"column of {title}", items, current,
                    lambda v, a=argument: self.attempt(lambda: session.set_column(name, a, v)),
                    f"The column of the file for {shown} (argument {title})"))
            self.add(form)
            self._units(name, recipe, table)

        self.add(w.section("Conditions and options"))
        form = w.form()
        # "ask?:NAME" of a recipe that was not given is no value of the data set
        options = {k: v for k, v in recipe.get("options", {}).items()
                   if not (isinstance(v, str) and v.startswith("ask?:"))}
        units = state.column_units(recipe["kind"], columns, recipe.get("units", {}), table, options)
        if loaded is not None and loaded.data is not None:       # what the data set was built with
            found = loaded.data.units
            units |= {k: found[k] for k in ("energy", "y") if found.get(k)}
        specs = state.option_specs(recipe["kind"], columns)
        # and what is stated already, or asked by the refusal or the warning of this data set
        said = [] if loaded is None else [loaded.error, *getattr(loaded.data, "notes", [])]
        others = [*options, *(key for text in said if text == loaded.error or state.SEVERAL in text
                              for key in state.asked_in(text))]
        specs += [state.asked_option(key, kind=recipe["kind"]) for key in dict.fromkeys(others)
                  if key in state.OPTION_HELP and key not in {s.key for s in specs}]
        for spec in specs:
            spec = state.in_unit(spec, recipe["kind"], units)
            self._option(form, name, spec, options.get(spec.key))
        self.add(form)
        self._steps(name, loaded)

    def _units(self, name, recipe, table) -> None:
        declared = recipe.get("units", {})
        unitless = state.columns_without_unit(recipe, table)
        if not unitless:
            return
        form = w.form()
        for column in unitless:
            form.addRow(f"Unit of {column}", self.field(
                ("unit", name, column), f"unit of {column}", declared.get(column, ""),
                lambda t, c=column: self.session.set_unit(name, c, t.strip()),
                "The file states no unit for this column, e.g. K, T, Oe, meV, cm^-1, nm",
                "not stated"))
        self.add(form)

    def _option(self, form, name: str, spec: state.Option, value) -> None:
        """One line of a form for an option of a data set."""
        def apply(new):
            self.attempt(lambda: self.session.set_option(name, spec.key, new))
        label = w.symbols(spec.label) + ("\u00a0*" if spec.required else "")
        if isinstance(spec.default, bool):
            box = w.check("", bool(spec.default if value is None else value),
                          lambda on: apply(None if on == spec.default else on), spec.tip,
                          spec.label)
            form.addRow(label, box)
        elif spec.choices:
            default = "none" if spec.default is None else spec.default
            items = [(f"default ({default})", None), *spec.choices]
            if spec.default in spec.choices and len(str(default)) > 6:     # cut off otherwise
                items = [(str(default), None), *(c for c in spec.choices if c != default)]
            if value is not None and value not in spec.choices:
                items.append((text_of(value), value))
            form.addRow(label, w.combo(spec.label, items, value, apply, spec.tip))
        else:
            placeholder = ("needed" if spec.required else
                           "" if spec.default is None else f"default {text_of(spec.default)}")
            form.addRow(label, self.field(
                ("option", name, spec.key), spec.label, text_of(value),
                lambda t: self.session.set_option(name, spec.key, value_of(t)),
                spec.tip, placeholder))

    # ------------------------------------------------------------ recipe steps
    def _steps(self, name: str, loaded) -> None:
        session, window = self.session, self.window_
        items = session.steps_of(name)
        self.add(w.section("Recipe steps"),
                 w.muted("Applied to the table from top to bottom. A step that is switched off "
                         "is not written to the project file."))
        rows = dict(loaded.rows) if loaded is not None else {}
        listing = QListWidget()
        listing.setAccessibleName("recipe steps")
        number = 0
        for i, (step, on) in enumerate(items):
            text = names.step(step["step"])
            if on:
                number += 1
                count = rows.get(f"step {number}: {step['step']}")
                if count is not None:
                    text += f"\n{count} rows left"
            item = QListWidgetItem(text)
            item.setSizeHint(QSize(0, theme.HEIGHT + theme.L))      # two lines
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                          | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            item.setToolTip(f"{step['step']}: {state.step_text(step['step'])}")
            listing.addItem(item)
        listing.setFixedHeight(max(1, min(len(items), theme.LIST_ROWS)) * (theme.HEIGHT + theme.L)
                               + 2 * theme.RING)
        chosen = window.selected_step if window.selected_step < len(items) else len(items) - 1
        listing.setCurrentRow(chosen)

        def change(edit, select=None):
            """``edit(steps)`` on the steps as they are after what was typed has been taken."""
            def apply():
                new = list(session.steps_of(name))
                edit(new)
                if select is not None:
                    window.selected_step = select
                session.set_steps(name, new)
            self.attempt(apply)

        def toggled(item):
            i, on = listing.row(item), item.checkState() == Qt.CheckState.Checked
            change(lambda new: new.__setitem__(i, (new[i][0], on)), i)

        def selected(i):
            if i >= 0 and i != window.selected_step:
                if window.commit():
                    window.selected_step = i
                window.refresh_inspector()
        listing.itemChanged.connect(toggled)
        listing.currentRowChanged.connect(selected)

        def move(by):
            j = chosen + by
            if 0 <= chosen < len(items) and 0 <= j < len(items):
                def swap(new):
                    new[chosen], new[j] = new[j], new[chosen]
                change(swap, j)

        def remove():
            if 0 <= chosen < len(items):
                change(lambda new: new.pop(chosen))

        def add(step_name):
            if step_name:
                change(lambda new: new.append(({"step": step_name}, False)), len(items))
        if items:
            self.add(listing, w.row(
                w.button("Up", lambda: move(-1), "Move the step up", name="move step up"),
                w.button("Down", lambda: move(1), "Move the step down", name="move step down"),
                w.button("Remove", remove, "Remove the step", name="remove step"), spacing=theme.XS))
        else:
            self.add(w.muted("No step yet. Add one here, or use Select range on the plot."))
        self.add(w.combo("add a recipe step",
                         [("Add a step...", None),
                          *sorted((names.step(s), s) for s in state.steps())], None, add,
                         "The new step is switched off until its values are filled in"))
        if 0 <= chosen < len(items):
            self._step_form(name, chosen, items, loaded)

    def _step_form(self, name, index, items, loaded) -> None:
        step, _ = items[index]
        kind = step["step"]
        heading = w.label(f"Step {index + 1}: {names.step(kind)}", bold=True)
        heading.setToolTip(kind)
        self.add(heading, w.muted(state.step_text(kind)))
        table = None if loaded is None else loaded.table
        columns = [] if table is None else list(table.columns)
        form = w.form()
        editors = {}
        for spec in state.step_specs(kind):
            value = step.get(spec.key)
            label = names.argument(spec.key) + ("\u00a0*" if spec.required else "")
            if spec.key in _COLUMN_OPTIONS and columns:
                editor = w.combo(f"{spec.key} of step {kind}", [("", None), *columns], value,
                                 editable=True, tip="A column of the table")
                if value is None:
                    editor.setEditText("")
            else:
                editor = w.line(f"{spec.key} of step {kind}", text_of(value),
                                placeholder="needed" if spec.required else "")
            editors[spec.key] = editor
            form.addRow(label, editor)

        def take(texts):
            new = {"step": kind}
            for key, text in texts.items():
                if (value := value_of(text)) is not None:
                    new[key] = value
            missing = [s.key for s in state.step_specs(kind) if s.required and s.key not in new]
            if missing:
                raise ValueError(f"the step {kind} needs {', '.join(missing)}")
            changed = list(self.session.steps_of(name))
            changed[index] = new, True
            self.window_.selected_step = index
            self.session.set_steps(name, changed)
        key = "step", name, index
        self.window_.drafts.bind(key, editors, take)
        self.add(form, w.row(w.button(
            "Apply step", lambda: self.window_.drafts.apply(key, editors, take),
            "Take these values and switch the step on")))

    # ------------------------------------------------------------ prediction
    def _predict(self) -> None:
        session = self.session
        quantity = session.prediction_quantity
        self.add(w.section("Quantity", first=True))
        self.add(w.combo(
            "quantity to predict", [(title, key) for key, title in names.QUANTITIES.items()],
            quantity, lambda v: self.attempt(lambda: session.set_prediction(quantity=v)),
            "What to calculate"))
        self.add(w.section("Conditions"))
        values = session.prediction_values(quantity)
        typed = session.prediction_settings["entries"].get(quantity, {})
        form = w.form()
        for key, label, tip in forecast.entries(quantity, typed):
            name = f"prediction {key}"
            take = self._taker(key)
            if key == "unit":
                usual = "meV" if quantity == "neutron" else "cm^-1"
                items = [(f"usual ({w.symbols(usual)})", ""),
                         *((w.symbols(u), u) for u in forecast.UNIT_CHOICES)]
                widget = w.combo(name, items, values.get(key, ""), take, tip)
            elif key == "pol":
                widget = w.combo(name, names.POLARISATIONS, values.get(key, "isotropic"), take,
                                 tip)
            elif key == "upper" and session.multiplets[1:]:
                widget = w.combo(name, session.multiplets[1:], values.get(key), take, tip)
            else:
                widget = self.field(("predict", quantity, key), name, values.get(key, ""),
                                    lambda t, k=key: session.set_prediction(key=k, text=t),
                                    tip, "empty")
            form.addRow(w.symbols(label), widget)
        self.add(form)
        if not forecast.entries(quantity, typed):
            self.add(w.muted("This quantity needs no condition."))
        self.add(w.muted("Kept with the project, in a file beside it. An entry left as proposed "
                         "follows the project."))

    def _taker(self, key: str):
        return lambda text: self.window_.change(
            lambda: self.session.set_prediction(key=key, text=text))

    # ------------------------------------------------------------ fit and result
    def _fit(self) -> None:
        window = self.window_
        self.add(w.section("Search", first=True))
        form = w.form()
        method = w.combo(
            "method of the fit", METHODS, window.method, window.set_method,
            "Multiple starts (multistart), the recommended choice, tries many starting points; "
            "a local fit (lm) only refines the start values")
        form.addRow("Method", method)
        seed = w.Spin()
        seed.setAccessibleName("seed of the random numbers")
        seed.setToolTip("The same seed gives the same fit")
        seed.setRange(0, 10**6)
        seed.setValue(window.seed)
        seed.valueChanged.connect(window.set_seed)
        form.addRow("Seed", seed)
        starts = self.field(("starts",), "number of starting points", window.starts,
                            window.set_starts, "Empty: the default of the fit. More starts find "
                            "better minima more surely and take longer", "default")
        form.addRow("Starts", starts)
        limit = self.field(
            ("limit",), "time limit of the fit", window.limit, window.set_limit,
            "For multiple starts only. The search, the start values included, stops after 80 % "
            "of the limit, wherever it then is. The best point found is then refined until the "
            "limit, and for at least 1 s. Then the errors are calculated; where they would take "
            "more than 5 s, their time is kept free; where they still do not fit, they are left "
            "out. The result says "
            "what the limit cut short; a point that is no minimum gets no error bars",
            "none")
        limit.setEnabled(window.method == "multistart")
        method.activated.connect(      # this side is not rebuilt when the method changes
            lambda _: limit.setEnabled(window.method == "multistart"))
        form.addRow("Time limit (s)", limit)
        self.add(form)
        self.add(w.muted("The fit runs in a process of its own, so the window stays usable and "
                         "the fit can be stopped. The time limit is not saved with the "
                         "project."))

    def _result(self) -> None:
        session, window = self.session, self.window_
        result = session.result
        self.add(w.section("Statements", first=True))
        if result is None:
            self.add(w.muted("Run a fit to see what it can claim."))
            return
        for key, title in (("best_fit", "Best fit found"), ("global_minimum", "Global minimum")):
            self.add(w.label(title, bold=True),
                     w.label(w.sentence(w.minus(w.symbols(result.statements()[key]))),
                             selectable=True))
        self.add(w.section("Export"))
        stale = session.stale
        if stale:
            self.add(w.muted("The result is out of date: run the fit again to write a report."))
        for text, slot, tip, report in (
                ("Report (HTML)...", window.export_report_dialog, "One file with the data, "
                 "assumptions, parameters and figures (Ctrl+E)", True),
                ("Report folder...", window.export_folder_dialog, "A new folder with HTML, CSV "
                 "tables, data, project and script", True),
                ("Python script...", window.export_script_dialog, "Loads the saved project and "
                 "repeats this fit", False)):
            button = w.button(text, slot, tip)
            button.setEnabled(not (report and stale))
            self.add(button)


def _float(text: str) -> float:
    try:
        value = float(text.strip().replace("\u2212", "-"))
    except ValueError:
        raise ValueError(f"{text!r} is not a number; write decimals with a point") from None
    if not isfinite(value):
        raise ValueError("the number must be finite")
    return value
