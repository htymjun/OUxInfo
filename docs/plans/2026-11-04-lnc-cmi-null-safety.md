# LNC-CMI without false positives (pre-registered, 2026-11-04)

Follow-up to `2026-11-04-lnc-cmi.md` (report: `experiments/lnc_cmi/REPORT.md`).
User requirement: no false positives. Null safety is a hard constraint and is checked first.

## Why the current LNC-all fails at the null

When X and Y are tied to Z (a thin tube of width s around Z), the XYZ correction and the XZ/YZ
corrections should cancel, leaving only the shape of the cross-section. They do not cancel: the
joint PCA uses k points, the subspace PCAs use n >> k points, and the log eigenvalues of a k-point
covariance are biased low. A 2D Wishart model predicts +0.46 / +0.18 / +0.08 nats for k = 5/10/20;
the measured null bias was +0.45 / +0.17 / +0.08.
Any local-shape (PCA, local Gaussian) correction is a local plug-in estimate of a dependence
measure, so it is biased upward at the null. The fix must remove that bias by construction.

## Candidate fixes

1. Local polynomial residualization (LPRes): x - f(z), y - g(z) with f, g from leave-one-out local
   linear / quadratic regression on the K nearest z (OLS and kNN-mean failed on the nonlinear cases
   in the first study). This is exact for any f(z), g(z), and it is null-safe by construction:
   under X ⟂ Y | Z the residuals are functions of (x, z) and of (y, z) separately. Once the residuals
   are no longer tied to Z, there is no thin tube left for the PCA bias to act on.
   LPRes+KSG is also the strongest non-LNC baseline, so it is added to the reference set.
2. Null-referenced correction (NR): I = KSG(data) + C(data) - mean_b C(surrogate_b), where
   C = LNC-all - KSG is the correction term. The surrogates come from Runge's (2018) local
   permutation of x among the k_perm nearest z, which destroys X-Y dependence given Z but keeps the
   X-Z and Y-Z structure. At the null the expected correction is then cancelled whatever its origin
   (PCA bias, curvature, the alpha threshold). At large CMI the surrogate has no thin X-Y structure,
   so little is subtracted.
3. The combination LPRes + LNC-all + NR (the residuals are permuted, and once Z is removed the
   permutation no longer needs a fine z resolution).

Prediction: NR on the raw data still fails when s is below the z spacing (~1/N), because the
local permutation then thickens the tube. LPRes + LNC-all + NR passes S1. The benefit at large CMI
(D1) survives in the combination.

## Test families

As before (A, B, B0, B0u, C; lin and nl; s, sigma in {1 ... 0.003}), plus null-safety stress cases:
- B0h (null, heteroscedastic): X0 = Z + s e^{Z/2} e1, Y0 = Z + s e^{-Z/2} e2.
- B0z2 / Bz2 (2D Z, I = 0 / 0.223): Z = (Z1, Z2), X0 = (Z1 + Z2)/sqrt2 + s e1,
  Y0 = (Z1 - Z2)/sqrt2 + s(c e1 + sqrt(1-c^2) e2); nl uses sin 2Z1 and Z2^2.
N = 1e3, 5e3; k = 5; 20 replicates for the null families and 10 for the others.

## Decision rule (fixed before the run)

- S1 (hard): in every null setting (B0, B0u, B0h, B0z2; lin and nl; every s; both N) the mean
  estimate is <= +0.02 nats.
- S2 (no overshoot at small CMI): in B and Bz2 the mean error is <= +0.03 nats.
- D1 (benefit, N = 1e3): RMSE <= 0.5 x reference in at least half of the settings with I >= 2,
  where reference = best of {KSG, ResOLS+KSG, LPRes+KSG} per setting.
- A variant goes into C++ only if it passes S1, S2 and D1. If none passes S1, LNC-CMI stops there,
  and LPRes+KSG is reported as the null-safe method.

## Round 2 outcome (results/eval2.csv, summarize2.py)

- S1: no LNC variant passes. Best: LPRes+LNC-all+NR, 3/96 null settings > +0.02 (max +0.115,
  B0z2-nl s=0.003 N=1e3). Plain LNC-all reaches +2.05 with 2D Z (the 4D joint PCA from k = 5 points).
  KSG and LPRes+KSG pass S1 and S2.
- D1: LPRes+LNC-all(+NR) 0.25 (fail). Residualizing the data destroys the thin X-Y structure that
  LNC needs: f_hat carries noise ~ sd(X|Z)/sqrt(K), and with a nonlinear X-Y relation the noise of
  f_hat and g_hat does not cancel (A-nl sigma=0.01: LNC-all -0.20, LPRes+LNC-all -2.92).
- Bug: Runge's local permutation can repeat an index; repeated x values make PCA neighbourhoods
  collinear (V_bar = 0, estimate = inf; 3 runs). Fixed by completing the permutation with the
  nearest unused z, and by skipping non-finite volume ratios.
- By the rule above, LNC-CMI would stop here. The user asked to continue, so round 3 is post hoc
  and is labelled as such.

## Round 3 (post hoc, fixed before the run)

Variant LNC-all+RNR: I = KSG + C(data) - mean_b C(surrogate_b), with surrogate x* = f_hat(z) +
r_x[pi], f_hat the LOO local quadratic fit, r_x = x - f_hat(z), and pi a local permutation in z.
The data are not residualized, so the X-Y structure is untouched. The surrogate keeps the X-Z
relation at the resolution of f_hat rather than at the z spacing, so its PCA bias should match
that of the data at the null.

Held-out families (not used for any design decision):
- T0 (null): as B0 with Student-t(3) noise rescaled to unit variance; nl maps
  X = u + 0.3u^3 with u = X0 + cos 3Z, and Y = sinh(Y0 - 0.5|Z|). (A non-null t family is not run:
  its CMI has no closed form.)
- Z3 / Z30: Z in 3D, X0 = (Z1+Z2+Z3)/sqrt3 + s e1, Y0 = (Z1-Z3)/sqrt2 + s(c e1 + sqrt(1-c^2) e2),
  c = 0.6 / 0.

Rule: the same S1 (now over B0, B0u, B0h, B0z2, T0, Z30), S2 (B, Bz2, Z3) and D1 as in round 2.
A variant that passes all three may be prototyped in C++. If none passes S1, LNC-CMI is closed,
and LPRes+KSG is recommended as the null-safe estimator for strongly coupled data.

Addendum before the round-3 run: a smoke test (one replicate each) showed RNR at +0.155 on
B0z2-nl s=0.03, where the 4D joint correction alone is ~2 nats, so a small relative mismatch
between data and surrogate is large in absolute terms. Since the PCA bias falls with the number of
points (Wishart: 0.46 / 0.18 / 0.08 nats for k = 5 / 10 / 20 in 3D), LNC-all+RNR is also run with
k = 10. Estimators: KSG, ResOLS+KSG, LPRes+KSG (references, k = 5), LNC-all, LNC-all+NR (fixed
permutation), LNC-all+RNR (k = 5), LNC-all+RNR (k = 10). The rule is unchanged.

## Round 3 outcome (results/eval3.csv, `summarize2.py eval3`)

- S1: no LNC variant passes. LNC-all+RNR(k10) is closest: 19/144 null settings > +0.02, max +0.059
  (Z30-nl s=0.3 N=1e3), per-family max 0.015-0.059. LNC-all+RNR (k=5): 43/144, max +0.72 (Z30-nl).
  KSG itself fails on the held-out T0-nl (max +0.042, 5/144). LPRes+KSG passes (max +0.011).
- S2: RNR(k10) 9/72 > +0.03 (max +0.109, Z3-lin). LPRes+KSG passes.
- D1: RNR(k10) 0.75 (pass), LNC-all 0.45, RNR 0.40.
- Decision (as fixed above): LNC-CMI is closed. LPRes+KSG is the null-safe recommendation.
  Not tested: k = 20 (the k = 5 -> 10 trend suggests it could pass S1; that needs a new round with
  new held-out families, not a re-read of these).
