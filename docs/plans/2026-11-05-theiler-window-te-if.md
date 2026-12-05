# Theiler window for transfer entropy and information flow

Status: implemented on branch `fix-knn-chebyshev-exactness` (2026-11-05), not yet committed.

## Goal

Add the Theiler window that `mutual_info` already had (`Thei`) to every transfer entropy and
information flow function, so that temporally adjacent samples of a densely sampled series are
not counted as neighbours of each other.

Functions with a new `Thei=0` argument (default keeps the previous results):

- C++ (`_core`): `transfer_entropy`, `transfer_entropy_causal_map`, `information_flow`
  (with and without `Z`), `information_flow_causal_map` (all paths: mask / no mask, `full`,
  2-D / 3-D X, conditional).
- Python: `backward_transfer_entropy`, `TEIFL`, `information_flow_1d`, `information_flow_2d`.

## Definition

For sample i (time index t of the rows of the estimator), samples j with |j - i| <= Thei are
excluded from

1. the k-NN search in the joint space (the k-th neighbour is the k-th one outside the window),
2. every marginal radius count.

KSG MI: psi(N) becomes the mean over i of psi(M_i + 1), with M_i = number of samples outside
the window of i (as in the existing `mutual_info_Thei`; M_i = N - 1 for Thei = 0). The
Frenzel–Pompe CMI used for TE and conditional IF has no sample-size term, so only 1 and 2 apply.

The window acts on the row index of the samples handed to the estimator: (X_t, Y_t, Y_{t+tau})
for IF, (X_t, Y_{t+tau}, Y_t^(m)) for TE. Consecutive rows are consecutive times in every case.
Surrogate TE uses the same window.

Minimum size: every sample needs k admissible neighbours, so the estimators return NaN when the
number of usable samples is below k + 2 Thei + 1 (the existing rule of `mutual_info`).

## Implementation

`ouxinfo/mutual_information.hpp`

- `check_theiler`, `in_theiler_window`, `theiler_too_few`, `theiler_admissible`.
- `StrictRadiusCountSet` takes `thei` (default 0; thei = 0 tests `j != i` exactly as before).
- `TheilerKNNResultSet`: wraps `KNNResultSet` and skips window points, so `worstDist()` stays
  at +max until k admissible points are found and the Chebyshev kd-tree pruning stays exact.
- `kth_neighbor_dist`: Thei = 0 runs the previous search (k + 1 points including i).
- `SortedArray1D::count` dispatches to `countStrict` / `countTheiler`.
- `conditional_mutual_info(..., thei = 0)`.

`ouxinfo/information_flow.cpp`: `mi_with_prebuilt_x`, `CountSpace::count`, `cmi_with_prebuilt`,
`information_flow`, `conditional_information_flow`, all causal-map wrappers and the dispatcher
take `thei`. The dx > 1 map paths call `mutual_info_auto` (= `mutual_info` or the existing
`mutual_info_Thei`).

`ouxinfo/ouxinfo.cpp`: `Thei` argument, validation (negative raises ValueError) and docstrings.

## Verification

1. Thei = 0 unchanged: 239 outputs (TE with surrogates, IF, conditional IF, every map path)
   are bit-identical to a build of HEAD (171b65d) with `OMP_NUM_THREADS=1`. With several
   threads the single-pair functions differ by ~1e-16 from run to run in HEAD as well
   (OpenMP reduction order); this is pre-existing.
2. `tests/test_theiler.py` (38 tests):
   - exhaustive-distance reference with the window for single-pair TE (m, lag embedding,
     dx, dy in {1, 2}), IF, conditional IF, every IF map path (2-D/3-D X, mask/no mask/sparse
     mask, `full`, 1 and 3 threads, conditional), TE map: agreement < 1e-12;
   - IF equals the difference of two calls of the separate `mutual_info(Thei)` implementation;
   - conditional IF with Z = Y equals TE (two separate CMI implementations);
   - NaN exactly below k + 2 Thei + 1 usable samples, huge Thei gives NaN (no overflow),
     negative Thei raises, Thei is not ignored on any path, Python wrappers pass it on.
3. Mutation check (11 injected faults, `tests/test_theiler.py` only): caught were k-NN search
   ignoring the window, kd-tree count ignoring it, 1-D count ignoring it, window off by one,
   minimum size off by one, and Thei dropped in the 1-D map dI, the mask IF-only map, the
   dx > 1 map, the conditional map dI and the TE map. Not caught: replacing mean psi(M_i + 1)
   by psi(N). This mutant is equivalent for the public API: IF and dI are differences of two
   MIs on the same samples and window, so the term cancels exactly.
4. Not covered by a test: the surrogate path of TE uses the window (one argument at each of
   two call sites, checked by reading). The shuffle RNG cannot be reproduced in Python and a
   statistical check (40 surrogates, N = 400) could not separate Thei = 0 from Thei = 5.

## Statistical behaviour (Gaussian VAR(1), closed-form values, k = 5)

X_{t+1} = phi X_t + e, Y_{t+1} = phi Y_t + c X_t + e'. Mean ± standard error over seeds.

N = 50000, phi = 0.99 (correlation time 100 samples), 6 seeds:

| c    | Thei | MI              | TE              | IF              |
|------|------|-----------------|-----------------|-----------------|
| 0    | 0    | +0.0211 ± 0.0015 | -0.0014 ± 0.0008 | +0.0018 ± 0.0018 |
| 0    | 10   | -0.0048 ± 0.0011 | -0.0036 ± 0.0006 | +0.0014 ± 0.0018 |
| 0    | 100  | -0.0171 ± 0.0015 | -0.0042 ± 0.0006 | +0.0010 ± 0.0017 |
| 0    | exact | 0               | 0               | 0               |
| 0.02 | 0    | +0.2145 ± 0.0069 | +0.0097 ± 0.0008 | +0.0051 ± 0.0011 |
| 0.02 | 10   | +0.1815 ± 0.0064 | +0.0068 ± 0.0012 | +0.0054 ± 0.0010 |
| 0.02 | 100  | +0.1735 ± 0.0066 | +0.0062 ± 0.0011 | +0.0052 ± 0.0011 |
| 0.02 | exact | 0.2002          | 0.0067          | 0.0050          |

phi = 0.98, c = 0.05 (exact TE 0.0195, IF 0.0123), 8 seeds:

| N     | TE, Thei = 0 | TE, Thei = 50 | IF, Thei = 0 | IF, Thei = 50 |
|-------|--------------|---------------|--------------|---------------|
| 2000  | 0.0305 ± 0.0037 | 0.0006 ± 0.0030 | 0.0072 ± 0.0039 | 0.0151 ± 0.0035 |
| 8000  | 0.0206 ± 0.0019 | 0.0120 ± 0.0023 | 0.0121 ± 0.0016 | 0.0141 ± 0.0015 |
| 32000 | 0.0189 ± 0.0011 | 0.0163 ± 0.0011 | 0.0114 ± 0.0012 | 0.0114 ± 0.0012 |

Observations:

- The window removes the upward bias of TE from temporal neighbours (0.0097 -> 0.0062–0.0068
  against 0.0067 in the first table).
- With few correlation times in the record the windowed estimates are biased downward (TE and
  MI); the bias shrinks with N (second table). The existing `mutual_info(Thei)` behaves the
  same way. For phi = 0.999 with N = 5000 (about 5 correlation times) every setting is far from
  the true value (MI 0.72 at Thei = 0, -0.60 at Thei = 500); such records are too short.
- IF hardly depends on Thei: the bias of the two mutual informations cancels in the difference.
- The window is therefore useful when the record spans many correlation times and Thei is of
  the order of the correlation time; it is not a remedy for short records.

## Re-verification before commit (2026-12-05)

1. Rebuilt with g++-13 (`build_ext --inplace --force`); `tests/test_theiler.py` passes, and the
   whole suite passes (181 passed, 1 skipped).
2. Thei = 0 unchanged: 61 outputs (431 values: MI, CMI, TE for m in {1, 3}, lag in {1, 2},
   dx = dy = 2, TE with surrogates, backward TE, IF, 2-D IF, conditional IF, TE maps with and
   without surrogates, IF maps 2-D/3-D X, mask / no mask, full, conditional map,
   information_flow_1d) are bit-identical to a build of HEAD 171b65d (`OMP_NUM_THREADS=1`).
3. Gaussian VAR(1) (a = 0.9, b = 0.8, c = 0.5; exact TE 0.2371, MI 0.3870, IF 0.1601), k = 5,
   20 seeds: for N in {1000, 4000, 16000} and Thei in {0, 10, 30} every mean error is within
   0.02 nat, and Thei > 0 matches Thei = 0 within the standard error.
4. No spurious NaN: all paths (single pair, TE with tau, lag and surrogates, 2-D inputs,
   conditional IF, every IF map path incl. 3-D X, mask, IF-only, conditional; TE maps;
   information_flow_1d/2d; TEIFL) were scanned on i.i.d., slowly varying (phi up to 0.99),
   quantized (3 and 8 levels, many ties) and sine data with Thei up to the limit. Every
   off-diagonal value is finite whenever the usable sample count is >= k + 2 Thei + 1, and
   NaN exactly one sample below (k in {1, 3, 10}). New regression test
   `test_no_spurious_nan` (slowly varying and quantized data, Thei = 5 and 60, N = 150).
