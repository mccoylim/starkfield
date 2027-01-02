# For an agent that works in this repository

To use the program, read `src/starkfield/data/guide/start.md` (`starkfield guide`); from Python,
`src/starkfield/data/guide/python.md` (`starkfield guide python`).

To change it:

- `DESIGN.md` is binding: conventions, public API, rules for every module, licences.
- Dependencies: numpy and scipy only. Python 3.10 or newer.
- `python -m pip install -e .[test]`, then `python -m pytest` (fast suite), `python -m pytest -m slow`,
  `python -m pytest --doctest-modules src/starkfield`, `ruff check .`.
- New physics needs an independent check; every number from the literature its citation.
- Never loosen a tolerance or skip a case to make a test pass; find the cause.
- What `--json` promises (`starkfield.headless`) is a contract: keys are added, not renamed or
  removed, and `tests/test_headless.py` holds the guide and the schemas to it.
