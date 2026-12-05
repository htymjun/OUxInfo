"""Free-threading (no-GIL) support of the C++ backend.

On a free-threaded interpreter (python3.13t, 3.14t) importing ouxinfo must
keep the GIL disabled, and estimators called from many Python threads at once
must return the same values as serial calls. The concurrency test also runs
on a regular interpreter, where the calls are serialised by the GIL.
"""
import os
import subprocess
import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import ouxinfo as ox

FREE_THREADED_BUILD = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


@pytest.mark.skipif(not FREE_THREADED_BUILD, reason="needs a free-threaded CPython build")
def test_import_keeps_gil_disabled():
    # Fresh interpreter: other test modules import packages (e.g. scipy on 3.13t)
    # that may re-enable the GIL themselves, which says nothing about ouxinfo.
    # CPython emits a RuntimeWarning naming each extension that re-enables it.
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    code = "import ouxinfo._core"
    res = subprocess.run([sys.executable, "-W", "always::RuntimeWarning", "-c", code],
                         capture_output=True, text=True, env=env)
    assert res.returncode == 0, res.stderr
    assert "'ouxinfo._core'" not in res.stderr, (
        "ouxinfo._core re-enabled the GIL; it must be declared with py::mod_gil_not_used()"
    )


def _calls():
    rng = np.random.default_rng(0)
    N = 800
    x = rng.standard_normal((N, 1))
    y = 0.6 * np.roll(x, 1, axis=0) + 0.8 * rng.standard_normal((N, 1))
    z = rng.standard_normal((N, 2))
    X = rng.standard_normal((4, 400))
    X[1, 1:] += 0.7 * X[0, :-1]
    tau = np.ones(4, dtype=np.int32)
    return {
        "shannon_entropy": lambda: ox.shannon_entropy(np.hstack([x, y]), k=4),
        "KL_div": lambda: ox.KL_div(x, y, k=4),
        "mutual_info": lambda: ox.mutual_info(x, y, k=4),
        "conditional_mutual_info": lambda: ox.conditional_mutual_info(x, y, z, k=4),
        "transfer_entropy": lambda: ox.transfer_entropy(x, y, tau=1, m=2, k=4, trial=2, seed=7),
        "information_flow": lambda: ox.information_flow(x, y, tau=1, k=4, Z=z),
        "te_causal_map": lambda: ox.transfer_entropy_causal_map(X, tau, k=4, trial=2, n_threads=2),
        "if_causal_map": lambda: ox.information_flow_causal_map(X, tau, k=4, n_threads=2, full=True),
    }


def _as_arrays(v):
    return [np.asarray(a, dtype=float) for a in (v if isinstance(v, tuple) else (v,))]


def test_concurrent_calls_match_serial():
    calls = _calls()
    ref = {name: _as_arrays(f()) for name, f in calls.items()}

    n_workers = 8
    jobs = [name for _ in range(3) for name in calls]
    barrier = threading.Barrier(n_workers)

    def run(name):
        try:
            barrier.wait(timeout=1)  # start the first wave together
        except threading.BrokenBarrierError:
            pass
        return name, _as_arrays(calls[name]())

    with ThreadPoolExecutor(n_workers) as ex:
        for name, got in ex.map(run, jobs):
            for g, r in zip(got, ref[name]):
                np.testing.assert_allclose(g, r, rtol=1e-12, atol=1e-14, err_msg=name)
