"""LNC mutual information estimator (Gao, Ver Steeg & Galstyan, AISTATS 2015).

Checks:
  1. agreement with an exhaustive-distance numpy reference of Algorithm 1 (KSG type 2,
     Eq. 15, plus the local PCA correction), with and without the correction,
  2. no false positive for independent variables,
  3. the strongly dependent case the estimator is designed for (KSG saturates, LNC does not),
  4. invariance under column permutation, and input validation.
"""
import numpy as np
import pytest
from scipy.special import digamma
from ouxinfo import mutual_info_lnc


def _lnc_ref(X, k, alpha):
  """Brute-force reference: returns (I_LNC, I_KSG)."""
  N, d = X.shape
  D = np.max(np.abs(X[:, None, :] - X[None, :, :]), axis=-1)
  np.fill_diagonal(D, np.inf)
  nn = np.argsort(D, axis=1, kind="stable")[:, :k]
  P = X[nn] - X[:, None, :]                            # (N, k, d) neighbour offsets
  h = np.abs(P).max(axis=1)                            # half widths of the max-norm rectangle
  A = np.abs(X[:, None, :] - X[None, :, :])            # (N, N, d) marginal distances
  n = (A <= h[:, None, :]).sum(axis=1) - 1             # boundary included, self excluded
  ksg = (d - 1) * digamma(N) + digamma(k) - (d - 1) / k - np.mean(digamma(n).sum(axis=1))
  corr = 0.0
  for i in range(N):
    _, V = np.linalg.eigh(P[i].T @ P[i])
    lr = np.log(np.abs(P[i] @ V).max(axis=0)).sum() - np.log(h[i]).sum()
    if lr < np.log(alpha) if alpha > 0 else False:
      corr += lr
  return ksg - corr / N, ksg


def _functional(n, d, sigma, rng, quad=False):
  x = rng.uniform(0, 1, (n, d - 1))
  s = (x**2).sum(1) if quad else x.sum(1)
  return np.ascontiguousarray(np.column_stack([x, s + rng.uniform(-sigma / 2, sigma / 2, n)]))


@pytest.mark.parametrize("d,k,alpha", [(2, 5, 0.37), (2, 3, 0.5), (4, 6, 0.2)])
@pytest.mark.parametrize("sigma", [1e-3, 1.0])
def test_matches_reference(d, k, alpha, sigma):
  rng = np.random.default_rng(d * 10 + k)
  X = _functional(400, d, sigma, rng, quad=True)
  lnc, ksg, frac = mutual_info_lnc(X, alpha, k=k, return_parts=True)
  ref_lnc, ref_ksg = _lnc_ref(X, k, alpha)
  assert ksg == pytest.approx(ref_ksg, abs=1e-10)
  assert lnc == pytest.approx(ref_lnc, abs=1e-10)
  assert 0.0 <= frac <= 1.0
  # alpha = 0 switches the correction off: KSG type 2 (Eq. 15)
  assert mutual_info_lnc(X, 0.0, k=k) == pytest.approx(ref_ksg, abs=1e-10)


@pytest.mark.parametrize("d,k,alpha,tol", [(2, 5, 0.37, 0.02), (5, 8, 0.12, 0.06)])
def test_independent_variables_bias_is_small(d, k, alpha, tol):
  """The paper's alpha values: only ~1 % of the points are corrected, and the positive
  bias they cause stays at the 0.01 (d = 2) to 0.03 (d = 5) nat level."""
  rng = np.random.default_rng(d)
  out = np.array([mutual_info_lnc(rng.standard_normal((3000, d)), alpha, k=k, return_parts=True)
                  for _ in range(5)])
  assert abs(out[:, 0].mean()) < tol, out
  assert abs(out[:, 1].mean()) < 0.02, out       # KSG itself is unbiased here
  assert out[:, 2].max() < 0.03, out


def test_strong_dependence_is_not_saturated():
  """Y = X + U(-s/2, s/2), s = 3^-8: I = s/2 - log s = 8.79 nats (Fig. 4 of the paper)."""
  s = 3.0**-8
  true = s / 2 - np.log(s)
  X = _functional(1000, 2, s, np.random.default_rng(0))
  lnc, ksg, frac = mutual_info_lnc(X, 0.37, k=5, return_parts=True)
  assert lnc == pytest.approx(true, rel=0.05)
  assert ksg < true - 2.0        # KSG is bounded by about log N
  assert frac > 0.9


def test_column_permutation_invariance():
  X = _functional(1500, 4, 0.01, np.random.default_rng(5))
  a = mutual_info_lnc(X, 0.2, k=6)
  b = mutual_info_lnc(np.ascontiguousarray(X[:, [3, 1, 0, 2]]), 0.2, k=6)
  assert a == pytest.approx(b, abs=1e-10)


def test_too_few_samples_is_nan():
  X = np.random.default_rng(0).standard_normal((5, 2))
  assert np.isnan(mutual_info_lnc(X, 0.37, k=5))


def test_invalid_arguments_raise():
  rng = np.random.default_rng(0)
  X = rng.standard_normal((100, 3))
  bad = X.copy(); bad[3, 1] = np.nan
  for call in (lambda: mutual_info_lnc(X, 0.37, k=2),          # k < d
               lambda: mutual_info_lnc(X, -0.1),
               lambda: mutual_info_lnc(X, 1.5),
               lambda: mutual_info_lnc(X, np.nan),
               lambda: mutual_info_lnc(X, 0.37, k=0),
               lambda: mutual_info_lnc(X[:, :1].copy(), 0.37),   # one variable
               lambda: mutual_info_lnc(bad, 0.37)):
    with pytest.raises((ValueError, RuntimeError)):
      call()
  with pytest.raises((ValueError, RuntimeError, TypeError)):
    mutual_info_lnc(X[:, 0].copy(), 0.37)                     # 1-D array
