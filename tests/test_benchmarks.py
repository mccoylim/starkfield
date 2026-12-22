"""benchmarks/run.py: nothing is timed before the programs agree, and all fit the same data."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

RUN = Path(__file__).parents[1] / "benchmarks" / "run.py"


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))            # run.py puts src first
    spec = importlib.util.spec_from_file_location("benchmark_run", RUN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer(shift=0.0):
    """What a "check" process returns: 4 Kramers doublets, derivatives with respect to 2."""
    states = np.repeat([1.0, 3.0, 7.0, 12.0], 2)
    return {"states": states.tolist(), "jacobian": (np.ones((8, 2)) + shift).tolist()}


def test_wrong_derivatives_stop_the_run_before_any_timing(bench, monkeypatch):
    tasks = []

    def run(python, program, case, task, data=None):
        tasks.append(task)
        return answer(0.0 if program == "starkfield" else 9.0)     # the levels agree

    monkeypatch.setattr(bench, "run", run)
    with pytest.raises(RuntimeError, match="derivatives by 9"):
        bench.main(["--only", "Yb3+"])
    assert set(tasks) == {"check"}


def test_every_program_is_fitted_to_the_same_levels(bench, monkeypatch):
    given = []

    def measure(python, program, case, data):
        given.append(data)
        return {"environment": {}}

    monkeypatch.setattr(bench, "run", lambda *args, **options: answer())
    monkeypatch.setattr(bench, "measure", measure)
    monkeypatch.setattr(bench, "report", lambda results, environments: "")
    bench.main(["--only", "Yb3+"])
    assert len(given) >= 3 and all(data == [0.0, 2.0, 6.0, 11.0] for data in given)


def test_the_fits_of_a_worker_use_the_data_it_is_given(bench):
    case = ("multiplet", "Yb3+", ("starkfield",), ("B20", "B40"), None)
    shifted = [0.0, 300.0, 500.0, 900.0]                        # not the levels of the truth
    out = bench.worker(bench.specification("starkfield", case, "all", shifted))
    assert out["fit"]["error"] > 1.0 and out["own"]["error"] > 1.0
