"""Figures of the manual, drawn from its own listings: python docs/figures/make_figures.py"""
import contextlib
import io
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from starkfield import Hamiltonian, Ion, LevelFit, free_ion  # noqa: E402
from starkfield.freeion import crystal_field  # noqa: E402

HERE = Path(__file__).resolve().parent
BLACK, BLUE, ORANGE, GREEN = "#000000", "#0072B2", "#D55E00", "#009E73"      # Okabe and Ito
STYLE = {"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 9, "xtick.labelsize": 9,
         "ytick.labelsize": 9, "axes.titlesize": 9, "legend.frameon": False,
         "figure.constrained_layout.use": True, "pdf.fonttype": 42}


def listing(name):
    """The variables of docs/listings/NAME.py after it has run."""
    code = (HERE.parent / "listings" / f"{name}.py").read_text(encoding="utf-8")
    earlier = re.findall(r"^# continues (\w+)\.py$", code, re.M)
    variables = listing(earlier[0]) if earlier else {"__name__": "listing"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, name, "exec"), variables)
    return variables


def splitting():
    """4I15/2 of Er3+ in LaF3: term, multiplet, crystal-field levels."""
    ion, free = Ion("Er3+"), free_ion("Er3+")
    scheme = Hamiltonian(ion, "C2v").solve({**free, **crystal_field("Er3+")})
    alone = Hamiltonian(ion).solve(free)
    labels = ("4I15/2", "4I13/2", "4I11/2", "4I9/2")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.0, 2.9), width_ratios=(1.2, 1))
    centres = {m: alone.multiplet(m).barycentre - alone.energies[0] for m in labels}
    mean = sum((ion.states_of(m).stop - ion.states_of(m).start) * e for m, e in centres.items())
    mean /= sum(ion.states_of(m).stop - ion.states_of(m).start for m in labels)
    left.hlines(mean / 1e3, 0, 1, color=BLACK)
    left.text(0.5, mean / 1e3 + 0.25, r"$^4I$", ha="center")
    ground = scheme.energies[0]
    for name, energy in centres.items():
        left.plot([1, 1.5], [mean / 1e3, energy / 1e3], ":", color="0.6", lw=0.8)
        left.hlines(energy / 1e3, 1.5, 2.5, color=BLUE)
        left.text(2.6, energy / 1e3, rf"$^4I_{{{name[2:]}}}$", va="center")
    left.set(xlim=(-0.1, 3.4), xticks=[0.5, 2.0], ylabel=r"Energy (10$^3$ cm$^{-1}$)",
             xticklabels=["repulsion", "+ spin-orbit"])
    levels = scheme.multiplet("4I15/2").energies - ground
    centre = scheme.multiplet("4I15/2").barycentre - ground
    right.hlines(centre, 0, 1, color=BLUE)
    right.text(0.5, centre + 12, r"$^4I_{15/2}$", ha="center")
    for energy in levels:
        right.plot([1, 1.5], [centre, energy], ":", color="0.6", lw=0.8)
        right.hlines(energy, 1.5, 2.5, color=ORANGE)
    right.set(xlim=(-0.1, 2.6), xticks=[0.5, 2.0], ylabel=r"Energy (cm$^{-1}$)",
              xticklabels=["free ion", "+ crystal field"])
    return fig


def two_fields():
    """The same seven levels from the true field and from the certified best fit."""
    v = listing("fit_planted")
    names, truth, best = v["names"], v["truth"], v["best"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.0, 2.6), width_ratios=(1.25, 1))
    fit = v["fit"]
    x = np.arange(7)
    for shift, params, colour, marker, label in (
            (-0.15, truth, BLUE, "o", "true field"),
            (0.15, best.values, ORANGE, "s", "certified best fit")):
        left.errorbar(x + shift, fit(params), yerr=1, fmt=marker, ms=4, color=colour, label=label)
        right.barh(np.arange(5) + shift * 1.2, [params[n] for n in names], height=0.34,
                   color=colour)
    left.axhline(0, color="0.6", lw=0.8)
    left.set(xticks=x, xticklabels=range(1, 8), xlabel="Level", ylim=(-4.5, 6),
             ylabel=r"Calculated $-$ data (cm$^{-1}$)")
    left.legend(loc="upper left")
    right.axvline(0, color="0.6", lw=0.8)
    right.set(yticks=range(5), yticklabels=names, xlabel=r"$B^k_q$ (cm$^{-1}$)")
    right.invert_yaxis()
    return fig


def neutron():
    """Powder spectrum of Yb2Ti2O7 calculated from the published field."""
    v = listing("neutron")
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    ax.plot(v["E"], v["curve"], color=BLUE)
    ax.set(xlabel="Energy transfer (meV)", ylabel=r"mb sr$^{-1}$ meV$^{-1}$ per Yb",
           xlim=(60, 130), ylim=(0, None))
    return fig


def zefoz():
    """Hyperfine levels of 171Yb:YVO4 and the transition that is flat at zero field."""
    ground = listing("spinham")["ground"]
    field = np.linspace(-20, 20, 201)                                          # mT
    levels = np.array([ground.levels([0, 0, b * 1e-3]) for b in field])
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.0, 2.5), gridspec_kw={"wspace": 0.1})
    for i, colour in enumerate((BLACK, BLACK, BLUE, ORANGE)):
        left.plot(field, levels[:, i], color=colour)
    left.set(xlabel=r"Field along $c$ (mT)", ylabel="Energy (GHz)")
    right.plot(field, levels[:, 3] - levels[:, 2], color=GREEN)
    right.set(xlabel=r"Field along $c$ (mT)", ylabel="Upper two levels:\nfrequency (GHz)",
              ylim=(0, None))
    return fig


def field_map():
    """Simulated absorption map with noise, and its fit."""
    v = listing("fieldmap")
    data, report = v["data"][0], v["report"]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5), sharey=True)
    for ax, z, title in zip(axes, (data.intensity, report.model), ("data (simulated)", "fit")):
        mesh = ax.pcolormesh(v["B"], v["nu"], z, shading="nearest", cmap="cividis", vmin=0,
                             vmax=np.max(report.model), rasterized=True)
        ax.set(xlabel="Field (T)", title=title)
    axes[0].set_ylabel(r"Detuning (cm$^{-1}$)")
    fig.colorbar(mesh, ax=axes, label="Absorbance")
    return fig


FIGURES = {f.__name__: f for f in (splitting, two_fields, neutron, zefoz, field_map)}


def main(folder=HERE):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")                 # the same file every time
    with plt.rc_context(STYLE):
        for name, draw in FIGURES.items():
            fig = draw()
            fig.savefig(Path(folder) / f"{name}.pdf", dpi=300)
            plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
