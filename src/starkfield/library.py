"""Published parameter sets, each with its source and with what is known about it.

One record is one file ``data/library/<id>.json``. The numbers are as printed: units, order and
signs of the paper, nothing converted, so read ``convention``, ``angles``, ``frame`` and ``notes``
before using them. ``status`` says how far a record was checked: "transcribed" (copied from the
page; a ``check``, if there is one, says what did and did not follow), "recomputed" (everything that
``check`` compares agrees to print precision or to a stated bound) or "disputed" (a printed number
does not follow). ``second_reader`` says whether the numbers were read again, independently, from
the page. What a paper does not state is None.

>>> from starkfield import library
>>> library.search(ion="Eu3+", host="Y2SiO5")[:2]
['eu151-y2sio5-1-5d0-ma2017', 'eu151-y2sio5-1-5d0-zambrini2017']
>>> record = library.load("eu151-y2sio5-1-7f0-ma2017")
>>> record.values["D"]
{'value': -12.3819, 'error': 0.0001, 'unit': 'MHz'}
>>> print(record.cite())
arXiv:1711.01814, doi:10.1016/j.jlumin.2018.05.041, Table 1, p. 9
"""
from __future__ import annotations

import json
import logging
import re
import textwrap
from dataclasses import dataclass
from difflib import get_close_matches
from importlib.resources import files

import numpy as np

__all__ = ["Record", "search", "load"]

log = logging.getLogger(__name__)

KINDS = ("crystal_field", "spin_hamiltonian")


def _number(x: float) -> str:
    """Every digit that is needed to read the float back, and no exponent."""
    return np.format_float_positional(float(x), trim="-")


def _wrap(text: str) -> str:
    return textwrap.fill(text, 100, initial_indent="  ", subsequent_indent="    ",
                         break_long_words=False, break_on_hyphens=False)


@dataclass(frozen=True)
class Record:
    """One published parameter set. ``values`` maps a name to value, error (or None) and unit;
    ``fixed`` maps the names the paper held fixed (or did not fit) to where they are from;
    ``source`` has doi, arxiv, table, page (of the PDF named in version) and version."""

    id: str
    ion: str
    isotope: str | None
    host: str
    site: str
    point_group: str | None
    level: str | None
    kind: str
    values: dict
    error_kind: str | None
    fixed: dict
    convention: str
    angles: str | None
    frame: str | None
    temperature_K: float | None
    source: dict
    status: str
    check: str | None
    notes: list
    second_reader: bool

    def __repr__(self) -> str:
        level = f", {self.level}" if self.level else ""
        temperature = ("" if self.temperature_K is None
                       else f", {_number(self.temperature_K)} K")
        once = "" if self.second_reader else ", numbers read once only"
        lines = [f"Record {self.id} ({self.status}{once})",
                 f"  {self.isotope or self.ion} in {self.host}, site {self.site}{level}, "
                 f"{self.kind.replace('_', ' ')}{temperature}"]
        for name, entry in self.values.items():
            error = "" if entry["error"] is None else f" +- {_number(entry['error'])}"
            unit = "" if entry["unit"] == "1" else f" {entry['unit']}"
            lines.append(f"  {name:8s} = {_number(entry['value'])}{error}{unit}")
        error_kind = self.error_kind
        if error_kind is None and any(e["error"] is not None for e in self.values.values()):
            error_kind = "not stated"
        prose = {"convention": self.convention, "angles": self.angles,
                 "frame": self.frame or "not stated", "error kind": error_kind,
                 "fixed or not fitted": ", ".join(self.fixed), "check": self.check}
        lines += [_wrap(f"{label}: {text}") for label, text in prose.items() if text]
        lines += [_wrap(f"note: {note}") for note in self.notes]
        lines.append(_wrap(f"from {self.cite()}"))
        return "\n".join(lines)

    def cite(self) -> str:
        """Where the numbers are printed."""
        s = self.source
        names = [f"arXiv:{s['arxiv']}" if s["arxiv"] else None,
                 f"doi:{s['doi']}" if s["doi"] else None, s["table"], f"p. {s['page']}"]
        return ", ".join(name for name in names if name)


def _folder():
    return files(__package__) / "data" / "library"


def _read(name: str) -> dict:
    return json.loads((_folder() / f"{name}.json").read_text(encoding="utf-8"))


def _ids() -> list[str]:
    return sorted(f.name[:-5] for f in _folder().iterdir() if f.name.endswith(".json"))


def _has_ion(record: dict, text: str) -> bool:
    """``text`` (lower case) names the record's ion, its element or an isotope it holds for."""
    element = re.match("[a-z]+", record["ion"].lower()).group()
    if text in (record["ion"].lower(), element):
        return True
    return (re.fullmatch(rf"\d+{element}", text) is not None
            and (record["isotope"] is None or record["isotope"].lower() == text))


def search(ion: str | None = None, host: str | None = None, kind: str | None = None) -> list[str]:
    """Ids of the records with this ion, host and kind, sorted; None takes all.

    ``ion`` is an ion ("Er3+"), an element ("Er") or an isotope ("167Er"); an isotope also finds
    the records of its element that are not tied to one. ``host`` is a formula ("Y2SiO5"). Both are
    read without regard to case or outer spaces. ``kind`` is "crystal_field" or "spin_hamiltonian".
    An empty list: the library has none. If it has no record at all with the ion or the host, the
    log says at INFO which ions and hosts it has.
    """
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind is one of {', '.join(KINDS)}, not {kind!r}")
    for label, value in (("ion", ion), ("host", host)):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{label} is a string such as {'Er3+' if label == 'ion' else 'Y2SiO5'!r}"
                             f", not {value!r}")
    records = [_read(name) for name in _ids()]
    wanted = []                                       # (what was asked, does a record fit)
    if ion is not None:
        wanted.append((f"ion {ion!r}", lambda r: _has_ion(r, ion.strip().lower())))
    if host is not None:
        wanted.append((f"host {host!r}", lambda r: r["host"].lower() == host.strip().lower()))
    missing = [asked for asked, fits in wanted if not any(map(fits, records))]
    if missing:
        ions, hosts, isotopes = (", ".join(sorted({r[key] for r in records if r[key]}))
                                 for key in ("ion", "host", "isotope"))
        log.info("the library has no %s; it has the ions %s (isotopes %s) and the hosts %s",
                 " and no ".join(missing), ions, isotopes, hosts)
    return [r["id"] for r in records
            if (kind is None or r["kind"] == kind) and all(fits(r) for _, fits in wanted)]


def load(id: str) -> Record:
    """The record with this id. A disputed one logs a warning that says why."""
    ids = _ids()
    if id not in ids:
        nearest = get_close_matches(str(id), ids, n=3, cutoff=0)
        raise ValueError(f"no record {id!r} in the library; the nearest ids are "
                         f"{', '.join(nearest)}")
    record = Record(**_read(id))
    if record.status == "disputed":
        log.warning("%s is disputed: %s", record.id, record.check)
    return record
