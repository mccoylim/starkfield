# Working on starkfield

Read `DESIGN.md` first. It fixes the conventions, the public API and the licence rules.

Run from the repo root with any Python 3.10+ that has numpy, scipy, matplotlib and pytest:

```
python -m pip install -e .[test]
python -m pytest            # fast suite
python -m pytest -m slow    # long checks
python -m pytest --doctest-modules src/starkfield
ruff check --ignore E741,E731 .     # l is the orbital quantum number
```

A change is ready when the fast suite passes, new physics has an independent check, and every
literature number has its citation beside it.
