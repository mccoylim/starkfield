# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""How to cite starkfield: the one source of the line that files carry and of the BibTeX entry.

The line says which program and version wrote a file and how to cite it, which also helps to repeat
the work. It holds no date, user, host or path: files stay the same byte for byte. A paper that is
to be cited instead goes in here (and in CITATION.cff and the README, which a test ties to this).
"""
from __future__ import annotations

from . import __version__

__all__ = ["citation"]

_TITLE = "starkfield: crystal-field levels, spectra and fits for open-shell ions"
_YEAR = 2026
_URL = "https://github.com/mccoylim/starkfield"
_DOI = "10.5281/zenodo.25807400"     # of all versions together: it leads to the newest one

MARK = (f"Made with starkfield {__version__} (M. Lim, https://doi.org/{_DOI}). "
        "Please cite it in published work.")
MARKED = {"made_with": MARK}        # the key of a JSON file whose readers allow further keys
SOURCES = "Cite also the sources of the data and of the parameters that you use."


def citation(bibtex: bool = False) -> str:
    """The line that asks for the citation; ``bibtex=True``: the BibTeX entry."""
    if not bibtex:
        return MARK
    return ("@software{lim_starkfield,\n"
            "  author  = {Lim, McCoy},\n"
            f"  title   = {{{_TITLE}}},\n"
            f"  version = {{{__version__}}},\n"
            f"  year    = {{{_YEAR}}},\n"
            f"  doi     = {{{_DOI}}},\n"
            f"  url     = {{{_URL}}},\n"
            "}")
