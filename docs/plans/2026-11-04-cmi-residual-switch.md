# Residualization switch: linearity check + coupling gate for LPRes (pre-registered, 2026-11-04)

Question (user): can a rule that applies OLS only under linearity, and the local polynomial
residualization (LPRes) only under strong coupling, be at least as accurate as KSG-CMI everywhere?
X, Y, Z are 1D. False positives matter most. LNC is not used.

## Evidence that motivated the rule (post hoc, from results/summary3.csv)

- OLS+KSG vs KSG on linear families: better in 105/132 settings, never worse by > 0.010 nat RMSE.
  On nonlinear families: worse by > 0.01 in 37/132 (max +0.117), null bias +0.004 -> +0.05, all
  at strong coupling (s <= 0.03). A correlation gate would switch OLS on exactly there.
- LPRes+KSG on nonlinear families: better in 74/132, null worst +0.012; 9 of its 12 losses
  (up to +0.36 nat) are in family A (weak Z coupling), where the noise of f_hat breaks the
  X-Y structure. So LPRes should be gated by coupling strength.

## Estimator SW (decided per variable v in {X, Y}, using only (v, Z))

1. Linearity check by leave-one-out prediction error:
   MSE_ols = mean((e_i / (1 - h_ii))^2) with e the OLS residual and h_ii the leverage of [1, z];
   MSE_lp  = mean of the squared LOO local quadratic residuals (K = 15 nearest z).
   If MSE_ols <= MSE_lp: residualize v by OLS.
2. Otherwise (nonlinear mean), coupling gate: R2_lp = 1 - MSE_lp / var(v).
   If R2_lp >= 0.9: residualize v by LPRes. Otherwise leave v unchanged.
3. Standardize, then KSG-CMI on (v_x, v_y, Z) with Z kept.
The choice for X uses only (X, Z), and the choice for Y only (Y, Z). Under X ⟂ Y | Z, the
transformed X and Y therefore stay conditionally independent given the Z sample.
The threshold 0.9 was read off the earlier results (B: R2 = 0.5 at s = 1, 0.92 at s = 0.3), so it is
validated on held-out families only. Sensitivity at 0.8 and 0.95 is reported but not used for the decision.

Ablations: SW-noGate (OLS if linear, else LPRes) and Gate-LP (LPRes if R2_lp >= 0.9, else none).

## Families

Development families (seen before): round-3 1D families A, B, B0, B0u, B0h, C, T0, lin and nl.
Held-out families (new maps, Z ~ Uniform(-sqrt3, sqrt3) with bounded support, Laplace noise, new seeds):
X0, Y0 as in A / B / B0 / C, with Laplace noise replaced by Gaussian where the truth needs it
(A, B, C: Gaussian e1, e2; B0: Laplace e1, e2, truth 0).
- lin: X = X0, Y = Y0.
- nl:  X = g1(X0 + 0.8 cos 1.5Z), Y = g2(Y0 + 0.5 Z|Z|), g1(u) = u + 0.5 tanh 3u, g2(u) = exp(u/2).
  Conditional shifts and invertible marginal maps keep the truth exact.
Families HA, HB, HB0, HC; levels {1, 0.3, 0.1, 0.03, 0.01, 0.003}; N = 1e3, 5e3; 20 replicates for
null families and 10 otherwise; k = 5.

## Decision rule (fixed before the run; evaluated on held-out families, development reported too)

- S1: null settings, mean estimate <= +0.02 nat.
- W1 (never meaningfully worse than KSG): in every setting RMSE(SW) <= RMSE(KSG) + 0.02 nat.
- W2 (useful): median RMSE gain over KSG > 0 across the Z-coupled settings (B, C families) with s <= 0.1.
- SW is recommended for implementation if it passes S1, W1 and W2 on the held-out families.
  If W1 fails, the report names the settings and the mechanism, and nothing goes into C++.

## Outcome (results/eval_switch.csv, `python summarize_switch.py --detail`)

Held-out families (96 settings, 24 null), the basis of the decision:
- S1: SW max null mean +0.009 (pass). OLS+KSG fails 4 null settings (max +0.178, nonlinear).
- W1: SW worst RMSE(SW) - RMSE(KSG) = +0.016, no setting > +0.02 (pass). LPRes+KSG worst +0.946,
  SW-noGate +1.449: the coupling gate is what removes the losses.
- W2: median gain +0.286 nat in coupled settings with s <= 0.1 (pass). SW beats KSG in 72/96.
- Gate 0.8 / 0.9 / 0.95 give identical S1 and W1 on held-out families.
- Decision: SW passes S1, W1, W2 and qualifies for implementation.

Development families (168 settings), reported for completeness:
- S1 pass (max +0.009; KSG itself +0.045 on T0-nl, SW removes it).
- W1 fails in 3 settings, all underestimates of a large CMI at weak coupling: A-nl s=0.03 N=5e3
  (+0.027), C-nl s=1 N=1e3 (+0.081), C-nl s=1 N=5e3 (+0.050). The linearity check picked OLS
  for X only (OLS/none); the nonlinearity is below the noise level there, so OLS wins the LOO
  comparison while the joint X-Y geometry changes slightly. Gate 0.8 is worse on dev (7 failures).
- Not changed after seeing this (no post-hoc tuning). A candidate refinement for a later round: also
  gate OLS by coupling strength.
