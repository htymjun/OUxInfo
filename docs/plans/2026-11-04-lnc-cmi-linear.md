# CMI under linearity without Gaussianity (pre-registered, 2026-11-04)

User assumptions: strongly correlated data may be taken as linear; Gaussianity must not be assumed.
Low dimension: X, Y, Z are 1D. False positives must be avoided.

## Reduction

Model: X = aZ + U, Y = bZ + V with (U, V) independent of Z and non-Gaussian. Then
I(X;Y|Z) = I(U;V|Z) = I(U;V) exactly. OLS removes aZ and bZ with one global linear map: no
per-point jitter, and no strong Z coupling is left. The problem becomes 2D MI between the residuals,
which is the setting of the original LNC paper. Under the null U ⟂ V, a global permutation of the
OLS residuals is an exact surrogate (up to the O(1/sqrt N) slope error).
Caveat: if the noise scale depends on Z (heteroscedastic, still linear in the mean), the residuals are
dependent even under X ⟂ Y | Z, and I(U;V) > 0. Methods that keep Z in the conditioning set do
not have this problem.

## Families (exact truth by numerical convolution)

Z ~ Laplace (unit variance). U, W i.i.d. unit-variance noise of one type: uniform, Laplace,
t(3), centred Gamma(2) (skewed), bimodal Gaussian mixture.
- Non-null: X = Z + sU, Y = Z + s(U + sigma W). I = h(U + sigma W) - h(sigma W), computed on a grid
  (FFT convolution, dx <= sigma/25). sigma in {3, 1, 0.3, 0.1, 0.03, 0.01}.
- Null: X = Z + sU, Y = Z + sW.
- Heteroscedastic null (stress test of the shortcut): X = Z + s e^{Z/2} U, Y = Z + s e^{-Z/2} W.
s in {1, 0.01}; N = 1e3, 5e3; 20 replicates for null families, 10 otherwise; k = 5.

## Estimators

KSG-CMI (raw), OLS+KSG-CMI (keeps Z), OLS+KSG-MI (drops Z), OLS+LNC-MI (Gao et al., 2D),
OLS+LNC-MI+GP (correction minus its mean over 2 global permutations of the U residual),
OLS+LNC-all+NR (CMI with Z kept, local-permutation reference), Gauss partial correlation
(reference only; it assumes Gaussianity).

## Decision rule (fixed before the run)

- S1: every homoscedastic null setting has mean <= +0.02 nats.
- S1h: the same on the heteroscedastic nulls. Reported separately; a Z-dropping method that fails
  S1h may only be used when homoscedasticity is justified.
- S2: settings with I <= 0.5: mean error <= +0.03.
- D1: settings with I >= 2 at N = 1e3: RMSE <= 0.5 x reference in at least half of them, where
  reference = best of {KSG-CMI, OLS+KSG-CMI, OLS+KSG-MI}.
- Recommend for C++ the simplest estimator that passes S1, S2 and D1 (plus S1h if it keeps Z).

## Outcome (results/eval_linear.csv, `python summarize_linear.py --tables`)

- S1 (homoscedastic null): all pass except OLS+LNC-MI (1/20, +0.021); the global-permutation
  reference fixes it (OLS+LNC-MI+GP max +0.008). OLS+KSG-MI max +0.004.
- S1h (heteroscedastic null): every Z-dropping method fails (OLS+KSG-MI up to +0.128,
  OLS+LNC-MI+GP up to +0.137, worst for bimodal and uniform noise). Z-keeping methods pass
  (OLS+KSG-CMI +0.007, OLS+LNC-all+NR +0.010).
- S2: OLS+LNC-MI fails (2/40, +0.039); all others pass.
- D1: no non-Gaussian method passes (OLS+LNC-MI 0.27, +GP 0.23 at N = 1e3). The reference now
  contains OLS+KSG-MI, which already removes most of the bias: mean RMSE at I >= 2, N = 1e3:
  KSG-CMI 2.19, OLS+KSG-CMI 1.22, OLS+KSG-MI 0.175, OLS+LNC-MI+GP 0.112. LNC helps most at
  sigma = 0.01 (I = 4.6: 0.350 -> 0.177); the tested range stays below the KSG-MI ceiling
  log(N/k) = 5.3, so larger CMI was not tested.
- Gauss(ref) passes D1 (0.57) only because U and W share one distribution, so h(U) = h(W) and the
  Gaussian formula is exact as sigma -> 0; it is biased at moderate I (down to -0.15). Design
  artifact, not a competitor; it is excluded by the user's assumptions anyway.
- By the rule, no estimator passes S1, S2 and D1, so nothing qualifies for C++ on accuracy grounds.
  Practical reading: OLS+KSG-MI is null-safe and accurate when the noise is homoscedastic;
  heteroscedastic noise makes it give false positives, so homoscedasticity must be checked or Z kept.
