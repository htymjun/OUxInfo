"""Regression tests for memory-safety defects found with AddressSanitizer.

1. transfer_entropy / transfer_entropy_causal_map computed (m-1)*lag, m*dim and
   N - tau - (m-1)*lag in 32-bit int.  Huge m, lag or tau wrapped around to a
   positive length and the history copy read and wrote far outside the buffers
   (heap-buffer-overflow, segfault).
2. transfer_entropy_causal_map allocated its work buffers inside an OpenMP
   parallel region; std::bad_alloc escaping the region called std::terminate
   and aborted the Python process instead of raising MemoryError.
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import ouxinfo as ox

BIG = 2**31 - 1
rng = np.random.default_rng(0)


@pytest.mark.parametrize("m, lag, tau", [
    (2**30 + 1, 4, 1),     # (m-1)*lag and m*dim wrap to small values
    (3, BIG, 1),           # (m-1)*lag wraps negative
    (2, 2000, BIG),        # N - tau - (m-1)*lag wraps positive
    (10**9, 1, 1),         # history buffer would need terabytes
])
def test_transfer_entropy_huge_embedding_raises(m, lag, tau):
    x = rng.standard_normal((100, 4))
    y = rng.standard_normal((100, 4))
    with pytest.raises(RuntimeError, match="Not enough data"):
        ox.transfer_entropy(x, y, tau=tau, m=m, lag=lag)


@pytest.mark.parametrize("dx", [1, 4])
@pytest.mark.parametrize("m, lag, tau", [
    (2**30 + 1, 4, 1),
    (3, BIG, 1),
    (2, 2000, BIG),
    (10**9, 1, 1),
])
def test_te_causal_map_huge_embedding_is_nan(dx, m, lag, tau):
    X = rng.standard_normal((3, 100, dx))
    TE = ox.transfer_entropy_causal_map(X, np.full(3, tau, np.int32), m=m, lag=lag, trial=1)
    assert TE.shape == (3, 3)
    assert np.isnan(TE).all()   # no pair has enough samples


def test_te_causal_map_mixed_tau_only_short_pairs_nan():
    # pairs whose target delay overflows the series are NaN, the others are finite
    X = rng.standard_normal((3, 200))
    TE = ox.transfer_entropy_causal_map(X, np.array([1, BIG, 2], np.int32), m=2, lag=3, trial=1)
    off = ~np.eye(3, dtype=bool)
    assert np.isnan(TE[:, 1]).all()
    assert np.isfinite(TE[off & (np.arange(3) != 1)[None, :]]).all()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses RLIMIT_AS")
@pytest.mark.skipif("asan" in os.environ.get("LD_PRELOAD", ""),
                    reason="AddressSanitizer needs an unlimited address space")
def test_te_causal_map_out_of_memory_raises_memoryerror(tmp_path):
    # The per-thread history buffer needs Neff * m * 8 bytes ~ 8 GB here; with the
    # address space capped at 3 GB the allocation fails.  The process must survive
    # and raise MemoryError (it used to abort in std::terminate).
    code = textwrap.dedent("""
        import resource, numpy as np, ouxinfo as ox
        X = np.random.default_rng(0).standard_normal((2, 60_000))
        cap = 3 * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        try:
            ox.transfer_entropy_causal_map(X, np.ones(2, np.int32), m=30_000, lag=1)
        except MemoryError:
            print("MemoryError")
    """)
    # Import the same ouxinfo as this process: `python -c` puts the working directory first
    # on sys.path, and from the repository root that is the source tree, which has no
    # compiled _core when the package was installed as a wheel (CI).
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(ox.__file__)))
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "PYTHONPATH": os.pathsep.join(filter(None, [pkg_root, os.environ.get("PYTHONPATH")]))}
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env=env, cwd=tmp_path, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.strip() == "MemoryError"
