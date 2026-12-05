"""Theiler window (argument Thei) of the transfer entropy and information flow estimators.

Samples whose time indices differ by at most Thei are never neighbours of each other: they are
left out of the k-NN search in the joint space and out of every marginal count. In the KSG MI
the psi(N) term becomes the mean of psi(M_i + 1), with M_i the number of samples outside the
window of sample i; the Frenzel-Pompe CMI has no sample-size term.

Checks:
  1. agreement with an exhaustive-distance reference for every code path (single pair, all
     causal-map paths, conditional variants, TE with history embedding),
  2. agreement with the separate implementation mutual_info(..., Thei) and the identity
     T_{X->Y|Y} = TE(X -> Y) (two separate CMI implementations),
  3. the minimum sample size k + 2 Thei + 1, input validation, and the Python wrappers.
"""
import os
import numpy as np
import pytest
from scipy.special import digamma
from ouxinfo import (mutual_info, information_flow, information_flow_causal_map,
                     transfer_entropy, transfer_entropy_causal_map, backward_transfer_entropy,
                     information_flow_1d, TEIFL)


def _c(a):
  a = np.asarray(a, dtype=np.float64)
  return np.ascontiguousarray(a.reshape(len(a), -1))


def _cheb(a, b):
  return np.max(np.abs(a[:, None, :] - b[None, :, :]), axis=-1)


def _window(n, thei):
  t = np.arange(n)
  return np.abs(t[:, None] - t[None, :]) <= thei


def _ksg_t(x, y, k, thei):
  """KSG type-1 MI with a Theiler window (thei = 0 is the ordinary estimator)."""
  x, y = _c(x), _c(y)
  W = _window(len(x), thei)
  dx, dy = _cheb(x, x), _cheb(y, y)
  dj = np.maximum(dx, dy); dj[W] = np.inf
  eps = np.partition(dj, k - 1, axis=1)[:, k - 1][:, None]
  nx = ((dx < eps) & ~W).sum(1); ny = ((dy < eps) & ~W).sum(1); M = (~W).sum(1)
  return digamma(k) + np.mean(digamma(M + 1)) - np.mean(digamma(nx + 1) + digamma(ny + 1))


def _cmi_t(x, y, z, k, thei):
  """Frenzel-Pompe CMI with a Theiler window."""
  x, y, z = _c(x), _c(y), _c(z)
  W = _window(len(x), thei)
  dx, dy, dz = _cheb(x, x), _cheb(y, y), _cheb(z, z)
  dj = np.maximum(np.maximum(dx, dy), dz); dj[W] = np.inf
  eps = np.partition(dj, k - 1, axis=1)[:, k - 1][:, None]
  nz = ((dz < eps) & ~W).sum(1)
  nxz = ((np.maximum(dx, dz) < eps) & ~W).sum(1)
  nyz = ((np.maximum(dy, dz) < eps) & ~W).sum(1)
  return digamma(k) + np.mean(digamma(nz + 1) - digamma(nxz + 1) - digamma(nyz + 1))


def _if_ref(x, y, tau, dt, k, thei, z=None):
  m = len(x) - tau
  if z is None:
    return (_ksg_t(x[:m], y[tau:], k, thei) - _ksg_t(x[:m], y[:m], k, thei)) / (tau * dt)
  return (_cmi_t(x[:m], y[tau:], z[:m], k, thei) - _cmi_t(x[:m], y[:m], z[:m], k, thei)) / (tau * dt)


def _te_ref(x, y, tau, m, lag, dt, k, thei):
  x, y = _c(x), _c(y)
  i0 = (m - 1) * lag
  n = len(x) - tau - i0
  past = np.hstack([y[i0 - j * lag:i0 - j * lag + n] for j in range(m)])
  return _cmi_t(x[i0:i0 + n], y[i0 + tau:i0 + tau + n], past, k, thei) / (tau * dt)


def _system(n, d=1, seed=0):
  """Autocorrelated chain X0 -> X1 -> X2, shape (3, n) or (3, n, d)."""
  rng = np.random.default_rng(seed)
  X = np.zeros((3, n, d))
  for t in range(n - 1):
    e = rng.standard_normal((3, d))
    X[0, t + 1] = 0.9 * X[0, t] + e[0]
    X[1, t + 1] = 0.8 * X[1, t] + 0.5 * X[0, t] + e[1]
    X[2, t + 1] = 0.7 * X[2, t] + 0.4 * X[1, t] + e[2]
  return np.ascontiguousarray(X[..., 0] if d == 1 else X)


# ---------------------------------------------------------------------------
# 1. exhaustive-distance reference
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 4])
@pytest.mark.parametrize("thei", [1, 3, 12])
@pytest.mark.parametrize("tau", [1, 3])
def test_single_pair_matches_brute_force(k, thei, tau):
  dt = 0.1
  X = _system(500, d=2, seed=k + thei + tau)
  x1, y1, z1 = _c(X[0, :, 0]), _c(X[1, :, 0]), _c(X[2, :, 0])
  x2, y2, z2 = _c(X[0]), _c(X[1]), _c(X[2])
  for x, y in ((x1, y1), (x2, y1), (x1, y2)):
    assert information_flow(x, y, tau=tau, dt=dt, k=k, Thei=thei) == \
      pytest.approx(_if_ref(x, y, tau, dt, k, thei), abs=1e-12)
  for x, y, z in ((x1, y1, z1), (x1, y1, z2), (x2, y1, z1)):
    assert information_flow(x, y, tau=tau, dt=dt, k=k, Z=z, Thei=thei) == \
      pytest.approx(_if_ref(x, y, tau, dt, k, thei, z=z), abs=1e-12)
  for x, y in ((x1, y1), (x2, y2)):
    for m, lag in ((1, 1), (2, 1), (3, 2)):
      assert transfer_entropy(x, y, tau=tau, m=m, lag=lag, dt=dt, k=k, Thei=thei) == \
        pytest.approx(_te_ref(x, y, tau, m, lag, dt, k, thei), abs=1e-12)


def _if_map_ref(X, tau, dt, k, thei, Z=None):
  N = X.shape[0]; m = X.shape[1] - tau
  I = (lambda a, b: _ksg_t(a, b, k, thei)) if Z is None else \
      (lambda a, b: _cmi_t(a, b, Z[:m], k, thei))
  IF = np.full((N, N), np.nan); dI = np.full((N, N), np.nan)
  for a in range(N):
    for b in range(N):
      if a != b:
        xa, xb = _c(X[a]), _c(X[b])
        IF[a, b] = (I(xb[:m], xa[tau:]) - I(xb[:m], xa[:m])) / (tau * dt)   # X_b -> X_a
        dI[a, b] = (I(xa[tau:], xb[tau:]) - I(xa[:m], xb[:m])) / (tau * dt)
  return IF, dI - IF - IF.T, dI


@pytest.mark.parametrize("thei", [2, 7])
@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("cond", [False, True])
def test_information_flow_maps_match_brute_force(thei, d, cond):
  tau, dt, k = 2, 0.5, 3
  X = _system(400, d=d, seed=thei + d)
  Z = _c(np.random.default_rng(thei).standard_normal(400)).ravel() if cond else None
  ref = _if_map_ref(X, tau, dt, k, thei, Z=None if Z is None else _c(Z))
  off = ~np.eye(3, dtype=bool)
  masks = [None, off] if (d == 1 or cond) else [None]
  for mask in masks:
    for full in (False, True):
      for n_threads in (1, 3):
        out = information_flow_causal_map(X, tau, mask=mask, dt=dt, k=k, n_threads=n_threads,
                                          full=full, Z=Z, Thei=thei)
        for got, want in zip(out if full else (out,), ref):
          np.testing.assert_allclose(got[off], want[off], rtol=0, atol=1e-12)
  # a sparse mask fills only the requested pairs (both directions)
  if d == 1 or cond:
    mask = np.zeros((3, 3), dtype=bool); mask[2, 0] = True
    IF, Leak, dI = information_flow_causal_map(X, tau, mask=mask, dt=dt, k=k, full=True, Z=Z,
                                               Thei=thei)
    for got, want in zip((IF, Leak, dI), ref):
      for (i, j) in ((2, 0), (0, 2)):
        assert got[i, j] == pytest.approx(want[i, j], abs=1e-12)
      assert got[1, 0] == 0 and got[2, 1] == 0


@pytest.mark.parametrize("m, lag", [(1, 1), (2, 3)])
@pytest.mark.parametrize("d", [1, 2])
def test_transfer_entropy_map_matches_brute_force(m, lag, d):
  tau, dt, k, thei = 2, 0.5, 3, 5
  X = _system(400, d=d, seed=m + d)
  TE = transfer_entropy_causal_map(X, np.full(3, tau, dtype=np.int32), m=m, lag=lag, dt=dt,
                                   k=k, n_threads=2, Thei=thei)
  for i in range(3):
    for j in range(3):
      if i != j:   # TE[i, j] = TE(X_j -> X_i)
        assert TE[i, j] == pytest.approx(_te_ref(X[j], X[i], tau, m, lag, dt, k, thei), abs=1e-12)
        assert TE[i, j] == pytest.approx(
          transfer_entropy(_c(X[j]), _c(X[i]), tau=tau, m=m, lag=lag, dt=dt, k=k, Thei=thei), abs=1e-12)


# ---------------------------------------------------------------------------
# 2. separate implementations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize("thei", [1, 10, 40])
def test_information_flow_agrees_with_mutual_info_thei(k, thei):
  """mutual_info(Thei) is an older, separate implementation (knnSearch over k + 2 Thei + 1
  candidates and radiusSearch); the information flow must equal the difference of two calls."""
  tau, dt = 2, 0.3
  X = _system(3000, d=2, seed=thei)
  for x, y in ((_c(X[0, :, 0]), _c(X[1, :, 0])), (_c(X[0]), _c(X[1]))):
    m = len(x) - tau
    want = (mutual_info(_c(x[:m]), _c(y[tau:]), k=k, Thei=thei)
            - mutual_info(_c(x[:m]), _c(y[:m]), k=k, Thei=thei)) / (tau * dt)
    assert information_flow(x, y, tau=tau, dt=dt, k=k, Thei=thei) == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("thei", [1, 10])
def test_conditional_flow_given_target_is_transfer_entropy(thei):
  """Z = Y: I(X_t; Y_t | Y_t) = 0, so T_{X->Y|Y} = TE(X -> Y) (m = 1). The two sides use
  cmi_with_prebuilt and conditional_mutual_info respectively."""
  X = _system(3000, seed=thei)
  x, y = _c(X[0]), _c(X[1])
  for tau in (1, 4):
    assert information_flow(x, y, tau=tau, k=4, Z=y, Thei=thei) == \
      pytest.approx(transfer_entropy(x, y, tau=tau, k=4, Thei=thei), abs=1e-12)


def test_window_changes_the_estimate():
  """Guards against Thei being silently ignored on a path."""
  X = _system(2000, seed=1)
  x, y = _c(X[0]), _c(X[1])
  pairs = [(information_flow(x, y, Thei=t), transfer_entropy(x, y, m=2, Thei=t),
            information_flow(x, y, Z=_c(X[2]), Thei=t),
            information_flow_causal_map(X, 1, full=True, Thei=t)[2][0, 1],
            transfer_entropy_causal_map(X, np.ones(3, dtype=np.int32), Thei=t)[1, 0])
           for t in (0, 20)]
  # far above the 1e-16 run-to-run jitter of the multithreaded sums
  assert all(abs(a - b) > 1e-8 for a, b in zip(*pairs))


# ---------------------------------------------------------------------------
# 3. sample size, validation, Python wrappers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 4])
def test_minimum_sample_size(k):
  """Every sample needs k neighbours outside its window: Neff >= k + 2 Thei + 1."""
  thei, tau, m, lag = 3, 2, 2, 2
  rng = np.random.default_rng(k)
  off = ~np.eye(3, dtype=bool)
  for neff, invalid in ((k + 2 * thei, True), (k + 2 * thei + 1, False)):
    n = neff + tau
    x, y, z = (rng.standard_normal((n, 1)) for _ in range(3))
    X = rng.standard_normal((3, n))
    vals = [information_flow(x, y, tau=tau, k=k, Thei=thei),
            information_flow(x, y, tau=tau, k=k, Z=z, Thei=thei),
            transfer_entropy_causal_map(X, np.full(3, tau, dtype=np.int32), k=k, Thei=thei)[off]]
    for full in (False, True):
      for mask in (None, off):
        for Z in (None, z.ravel()):
          out = information_flow_causal_map(X, tau, mask=mask, k=k, full=full, Z=Z, Thei=thei)
          vals += [a[off] for a in (out if full else (out,))]
    xe, ye = (rng.standard_normal((neff + tau + (m - 1) * lag, 1)) for _ in range(2))
    vals.append(transfer_entropy(xe, ye, tau=tau, m=m, lag=lag, k=k, Thei=thei))
    vals = np.concatenate([np.ravel(v) for v in vals])
    assert np.all(np.isnan(vals)) if invalid else np.all(np.isfinite(vals)), (neff, vals)


@pytest.mark.parametrize("kind", ["slow", "quantized"])
@pytest.mark.parametrize("thei", [5, 60])
def test_no_spurious_nan(kind, thei):
  """Above the minimum size every path is finite, also for slowly varying and tied data.

  thei = 60 leaves about k + 20 admissible samples for the middle rows (N = 150).
  """
  k, n, tau = 5, 150, 2
  rng = np.random.default_rng(thei)
  X = np.zeros((3, n))
  for t in range(n - 1):
    X[:, t + 1] = 0.98 * X[:, t] + rng.standard_normal(3) + np.r_[0, 0.5 * X[0, t], 0]
  if kind == "quantized":   # few levels: many exact ties in every space
    X = np.round(X / X.std(axis=1, keepdims=True) * 2)
  X = np.ascontiguousarray(X)
  x, y, z = _c(X[0]), _c(X[1]), _c(X[2])
  off = ~np.eye(3, dtype=bool)
  taus = np.full(3, tau, dtype=np.int32)
  vals = [information_flow(x, y, tau=tau, k=k, Thei=thei),
          information_flow(x, y, tau=tau, k=k, Z=z, Thei=thei),
          transfer_entropy(x, y, tau=tau, m=2, k=k, Thei=thei),
          transfer_entropy(x, y, tau=tau, m=1, k=k, trial=3, seed=1, Thei=thei),
          backward_transfer_entropy(x, y, tau=tau, m=2, k=k, Thei=thei),
          transfer_entropy_causal_map(X, taus, m=2, k=k, Thei=thei)[off]]
  X3 = np.ascontiguousarray(np.stack([X, np.roll(X, 1, axis=1)], axis=2))
  for XX in (X, X3):
    for full in (False, True):
      for mask in ((None, off) if XX is X else (None,)):
        for Z in (None, z.ravel()):
          out = information_flow_causal_map(XX, tau, mask=mask, k=k, full=full, Z=Z, Thei=thei)
          vals += [a[off] for a in (out if full else (out,))]
  flux = information_flow_1d(X, tau=tau, k=k, Thei=thei)
  vals += [flux[q] for q in sorted(flux)]
  vals = np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in vals])
  assert np.all(np.isfinite(vals)), vals


def test_huge_window_is_nan_not_overflow():
  x = np.random.default_rng(0).standard_normal((50, 1))
  X = np.ascontiguousarray(x.reshape(2, 25))
  big = 2**31 - 1
  assert np.isnan(information_flow(x, x, Thei=big))
  assert np.isnan(transfer_entropy(x, x, Thei=big))
  assert np.isnan(information_flow_causal_map(X, 1, Thei=big)[0, 1])
  assert np.isnan(transfer_entropy_causal_map(X, np.ones(2, dtype=np.int32), Thei=big)[0, 1])


def test_negative_window_raises():
  x = np.random.default_rng(0).standard_normal((100, 1))
  X = np.ascontiguousarray(x.reshape(2, 50))
  for call in (lambda: transfer_entropy(x, x, Thei=-1),
               lambda: information_flow(x, x, Thei=-1),
               lambda: information_flow(x, x, Z=x, Thei=-1),
               lambda: transfer_entropy_causal_map(X, np.ones(2, dtype=np.int32), Thei=-1),
               lambda: information_flow_causal_map(X, 1, Thei=-1),
               lambda: information_flow_causal_map(X, 1, Thei=-1, Z=X[0])):
    with pytest.raises(ValueError):
      call()


def test_python_wrappers_pass_the_window(tmp_path):
  thei, tau, k = 6, 2, 4
  X = _system(600, seed=3)
  x, y = _c(X[0]), _c(X[1])
  assert backward_transfer_entropy(x, y, tau=tau, m=2, k=k, Thei=thei) == pytest.approx(
    transfer_entropy(_c(x[::-1]), _c(y[::-1]), tau=tau, m=2, k=k, Thei=thei), abs=1e-12)

  flux = information_flow_1d(X, tau=tau, k=k, Thei=thei)
  for i in range(2):
    IF = information_flow_causal_map(np.ascontiguousarray(X[i:i + 2]), tau, k=k, Thei=thei)
    assert flux['J_fwd'][i] == pytest.approx(IF[1, 0], abs=1e-12)
    assert flux['J_bwd'][i] == pytest.approx(IF[0, 1], abs=1e-12)

  TEIFL(X, tau=tau, k=k, max_m=3, result_dir=str(tmp_path), multi=True, Thei=thei)
  r = np.load(os.path.join(tmp_path, 'teifl.npz'))
  off = ~np.eye(3, dtype=bool)
  np.testing.assert_allclose(
    r['sTE'][off], transfer_entropy_causal_map(X, np.full(3, tau, dtype=np.int32), k=k, Thei=thei)[off],
    atol=1e-12)
  np.testing.assert_allclose(
    r['IF'][off], information_flow_causal_map(X, tau, k=k, Thei=thei)[off], atol=1e-12)
  m = int(r['mmap'][1, 0])   # TEIFL stores the X_0 -> X_1 estimates at [1, 0]
  assert r['bTE'][1, 0] == pytest.approx(
    backward_transfer_entropy(_c(X[0]), _c(X[1]), tau=tau, m=m, k=k, Thei=thei), abs=1e-12)
