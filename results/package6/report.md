# Computational Package 6, items 1 to 5 and Addendum 1: first report

**To:** R. Younis. **From:** G. Awojinrin. **Date:** 9 December 2026.
**Refers to:** the Package 6 instructions (7 December 2026) and Addendum 1 (8 December 2026).

**Code:** `awojinrin/lilq-pinn`, branch `v3-dev` at a2db6b6. These are the 14 commits after b9b0701, the last Addendum 3 commit, which was already pushed:

| commit | what | DECISIONS.md entry |
|---|---|---|
| e376e3b | Addendum 3's last stage (a3f), built before Package 6 replaced it; not used | Addendum 3, batch 5d |
| 2e21cea | the Bratu-type problem (source by sympy), the gravity step as an argument, K1 and K2 | Package 6, batch 1 |
| ec9d44f | item 1 | batch 2 |
| 0d4f734 | item 2 | batch 3 |
| b7e7311, b52a60a, 34d93c1 | item 3: `lilq/estimate.py`, the configurations, the runner; K3 | batches 4a to 4c |
| 42fc13e | items 4 and 5; K4 | batch 5 |
| e1a1dd2 | the Grace jobs | batch 6 |
| 61e44f6, 67977d2 | fixes from two reviews of the code before the runs | the scans for implicit state |
| 7096b2f, 18ac56a | Addendum 1; every job records its OpenMP library first | Addendum 1 |
| a2db6b6 | the assembly of this report | the assembly |

Every run ran at 18ac56a, under the source lock. a2db6b6 adds the assembly only.

**Results:** branch `package6-results`, under `results/package6/`, one folder per item. The branch holds `v3-dev` at a2db6b6; its README says what is where.

- **Expected values:** each table gives ours beside yours, wherever your files or your text give a value.
- **Times:** Grace's, on whole nodes (48 threads); median of three after a warm-up, logging off.
- **Norms:** the tables give relative errors. `reference_norms.json` gives each reference's norm (Section 2), so every absolute value can be formed. Item 3's and item 4's records also hold the absolute values.

## Summary

Items 1 to 5 and Addendum 1 are done. Item 6 is next.
- **Checks:** K1, K2 and K3 pass. K4 passes on 14 of the 15 ladders. On the third Poisson-Boltzmann Chebyshev ladder (seed 2), the ladder's error is 6% below the direct solve's at P = 900 and 3% below at P = 1,156 (Section 6).
- **Cost:** 236.8 SU by the jobs' records; Grace charged 244.27. Your projection was about 300. **Balances now:** 712.45 SU on the old account, which items 1 to 5 used (956.72 before); 15,000 SU on the FY2027 account, not yet used.
- **Item 1:** 25 of 26 runs agree with yours to two figures: H2 errors within 2e-5 relative, L2 errors within 5e-4. The 26th is weight 10 at p = 5: H2 error 2.204 against your 2.222 (0.8%), L2 error 1.351 against your 1.215 (11%). At weight 10^4 the H2 ratio is 1.00 to 1.02.
- **Addendum 1:** all eight sizes agree with your table, with 5 Newton steps each; H2 within 0.33%, L2 within 0.31%. The square solve takes 0.0002 to 0.12 s; LiL-Q in the same job takes 0.001 to 3.7 s, with errors of the same size (Section 3.2).
- **Item 2:** the eight H^{2,1} errors are within 0.51% of your indicative values. The fine references at p = 88 and 80 differ by 1.4e-5 in H^{2,1}; you expected about 5e-6. No gravity run is left out by the factor-of-three rule. Two viscous runs are: tensor Chebyshev at p = 40 and 48.
- **Item 3:** every row of your file that is in our table agrees to two figures, but one: 0.884 against your 0.888 (gravity, Chebyshev, P = 64, + 8). On Darcy, q is 1.2 to 2.5.
- **Item 4:** all 15 ladders ran to their last level. Of 40 levels in your files, 39 agree to two figures. The level chosen meets the tolerance in all 95 cases where a level is chosen. Two Buckley-Leverett ladders choose no level at any tolerance in their range.
- **Item 5:** all 43 decisions equal yours. None is unsafe; 7 of the 27 Poisson-Boltzmann decisions are conservative, as in your runs.

**For your reply:**
1. **The three tests of item 6's Levenberg-Marquardt.** Item 6 names "the three tests of SciPy's `least_squares` at 1e-8 (reply of 20 November, Section 2)". The message we received on 20 November was a two-line hold, and the longer reply never reached us. SciPy defines the three tests differently for `method='lm'` and for `method='trf'`, and Section 2 would say which. The options:
   - **(a) `method='lm'`'s, MINPACK's definitions** (my reading). `gtol`: the largest cosine between the residual and a column of the Jacobian. `ftol`: the actual and predicted relative reductions of the sum of squares. `xtol`: the step relative to the scaled parameters. Argument: these are SciPy's own tests for Levenberg-Marquardt.
   - **(b) `method='trf'`'s.** `gtol`: the largest component of the scaled gradient. `ftol`: the change of the cost relative to the cost. `xtol`: the step relative to the parameters. Argument: the library cross-check of the networks uses `trf`, so both would stop by the same tests.
   - **(c) Section 2 itself.** If it says something else, please send it.

   Item 6 starts with (a). Its Levenberg-Marquardt runs are on the A100, after the CPU runs, so a change in your reply reaches them before they run.

## 1. What ran

**Eight jobs on Grace, partition medium, 8 December 2026, on the old account:**

| Job | Class | Node | Time | SU | What |
|---|---|---|---|---|---|
| preflight | 24 cores, 96 GB | c058 | 13 min | 5.4 | versions (sympy 1.14.0), inputs, the test suite (1,198 passed), K1 to K3 |
| ref-item2 | 24 cores | c058 | 37 min | 14.9 | item 2's references: finite differences, p = 88 and 80 |
| ref-item5 | 24 cores | c149 | 30 min | 11.8 | item 5's five changed Buckley-Leverett cases: finite differences, p = 64 and 56 |
| untimed | 24 cores | c031 | 51 min | 20.2 | item 1's other weights and ratios, item 2's other weights, item 5 |
| timed-a | whole node, 48 threads | c062 | 1.3 h | 62.9 | items 1 and 2 at weight 10^4, Addendum 1, item 3 |
| timed-b | whole node, 48 threads | c306 | 57 min | 45.3 | item 4: every ladder, every direct solve |
| beltrami | whole node | c020 | 1.5 h | 71.7 | item 3's Beltrami steps, B1 to B2 and B2 to B3 |
| report | 24 cores | | 11 min | 4.6 | summaries, the tarball |

**The software:** numpy 1.26.4 and scipy 1.13.1; OpenBLAS 0.3.27 through FlexiBLAS 3.4.4; PyTorch 2.10.0; sympy 1.14.0, as in your `ref_bratu_type.py`. Both timed nodes are Intel Xeon Gold 6248R (`environment.txt`, `hardware.json`).

**Your expected files** were not on the cluster. The comparisons were written at the assembly, on Grace's files. Grace's tables are kept; rewritten, they agree with Grace's, δ_P to round-off of 1.7e-7 (`table_rerun_differences.json`).

**Item 2's summary** was stopped on Grace by the report job's time limit. I set that limit at 5 minutes per summary; item 2's computes δ_X by least squares for 40 runs, and takes 33 minutes. Every run had finished and written its records. Its tables were written at the assembly from those records.

**Addendum 1's expected file** (`expected_square_bratu_type.json`) is not in the folder you sent. The comparison uses the table printed in the addendum, transcribed. If the file differs from the table, send it; the comparison reruns in seconds.

## 2. Checks

| Check | Result | Numbers |
|---|---|---|
| K1: the Bratu-type rows with u* in place of the trial function | pass | 17 configurations (item 1's sizes, item 5's data): interior residual 0 relative to the source (asked: 1e-10); u* on the boundary points at most 2.4e-16 of its maximum (sin π is 1.2e-16 in floating point). The source is built from the same sympy derivatives, as in your script. The network half of K1 comes with item 6. |
| K2: two delivered runs made again | pass | Package 5 item 1, viscous, P = 576, weight 10^4, both spaces: the same rule step and returned iterate, every number within 2.5e-13 relative. Package 4 item 2a, p = 18, seed 0: identical. |
| K3: `lilq/estimate.py` | pass | Bratu-type P = 169, Burgers P = 289, Poisson-Boltzmann P = 196, each + 4 on its own points: error, estimate and q within 3.1e-6 relative of `expected_estimate.json`. Elasticity: the enriched step equals the difference of the two solutions at every size and enrichment, to 0 relative. |
| K4: the ladder against the direct solve, 1% | 14 of 15 ladders | Section 6.2. |

## 3. Item 1: the Bratu-type problem

### 3.1 The runs

**Weight 10^4, N/P = 10.** δ_P with gelsy and gelsd agree to the digits shown at every size. Our solves are the returned iterate's; yours are from your update test.

| p | P | rule step | solves (yours) | stall level | δ_H2 | H2 error (yours) | ratio H2 | δ_L2 | L2 error (yours) | ratio L2 | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 25 | 3 | 4 (7) | 5.54 | 0.572 | 0.581 (0.581) | 1.02 | 0.0699 | 0.249 (0.249) | 3.56 | 0.0011 |
| 9 | 81 | 3 | 4 (5) | 1.02 | 0.0965 | 0.0975 (0.0975) | 1.01 | 0.00334 | 0.00731 (0.00731) | 2.19 | 0.027 |
| 13 | 169 | 2 | 3 (4) | 0.12 | 0.0112 | 0.0113 (0.0113) | 1.00 | 1.79e-4 | 3.28e-4 (3.28e-4) | 1.83 | 0.097 |
| 17 | 289 | 3 | 4 (4) | 0.0113 | 1.06e-3 | 1.06e-3 (1.06e-3) | 1.00 | 9.69e-6 | 1.72e-5 (1.72e-5) | 1.78 | 0.28 |
| 21 | 441 | 3 | 4 (4) | 9.46e-4 | 8.84e-5 | 8.85e-5 (8.85e-5) | 1.00 | 5.24e-7 | 9.18e-7 (9.18e-7) | 1.75 | 0.48 |
| 25 | 625 | 3 | 4 (4) | 7.34e-5 | 6.85e-6 | 6.87e-6 (6.87e-6) | 1.00 | 2.85e-8 | 4.94e-8 (4.94e-8) | 1.73 | 0.85 |
| 29 | 841 | 4 | 5 (4) | 5.41e-6 | 5.05e-7 | 5.06e-7 (5.06e-7) | 1.00 | 1.55e-9 | 2.67e-9 (2.67e-9) | 1.72 | 2.1 |
| 33 | 1,089 | 4 | 5 (4) | 3.84e-7 | 3.58e-8 | 3.59e-8 (3.59e-8) | 1.00 | 8.46e-11 | 1.45e-10 (1.45e-10) | 1.71 | 3.7 |

**The other weights, p = 5 to 25:** the H2 ratio, ours (yours).

| weight | p = 5 | 9 | 13 | 17 | 21 | 25 |
|---|---|---|---|---|---|---|
| 10 | 3.86 (3.89) | 5.19 (5.19) | 6.04 (6.04) | 5.34 (5.34) | 2.89 (2.89) | 1.73 (1.73) |
| 10^3 | 1.07 (1.07) | 1.11 (1.11) | 1.12 (1.12) | 1.02 (1.02) | 1.00 (1.00) | 1.00 (1.00) |
| 10^6 | 1.01 (1.01) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |

Weight 10 at p = 5 is the only run outside two figures of yours: the rule returns iterate 4, where your update test took 21 solves; the H2 error differs by 0.84% and the L2 error by 11% (1.351 against 1.215).

**The constants (P2-16, weight 10^4):** at N/P = 10, c2/c1 is 1.011 to 1.041; at N/P = 20, 1.000. At N/P = 5 they are not computable at P = 25, 81 and 169, and c2/c1 is 3.7 to 4.1 at P = 289 to 625. The realized ratio along the iterates is 1.000 to 1.0016 at N/P = 5 and 1.000 at N/P = 10 and 20 (`constants.csv`, `rho_r.csv`).

**For the figures:** u* and the solution at p = 17 on the 201 x 201 grid (`solution_plot.npz`).

### 3.2 Addendum 1: square collocation beside LiL-Q

The same job, the same node. Square collocation: Package 2's `SQ-CGL`, Newton from zero to a relative change below 1e-9; its time is assembly and solve to the stop, and the setup (the basis at the points) is apart. LiL-Q: item 1 at weight 10^4, N/P = 10, the returned iterate. Errors relative to the norm of u*, on item 1's quadrature.

| p | unknowns | Newton steps (yours) | H2 error (yours) | L2 error (yours) | time (s) | setup (s) | LiL-Q P | LiL-Q H2 error | LiL-Q L2 error | LiL-Q time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 9 | 5 (5) | 0.587 (0.587) | 0.232 (0.232) | 0.00025 | 0.0014 | 25 | 0.581 | 0.249 | 0.0011 |
| 9 | 49 | 5 (5) | 0.101 (0.101) | 6.90e-3 (6.90e-3) | 0.00061 | 0.0033 | 81 | 0.0975 | 7.31e-3 | 0.027 |
| 13 | 121 | 5 (5) | 0.0123 (0.0123) | 3.18e-4 (3.18e-4) | 0.0058 | 0.0074 | 169 | 0.0113 | 3.28e-4 | 0.097 |
| 17 | 225 | 5 (5) | 1.21e-3 (1.21e-3) | 1.67e-5 (1.67e-5) | 0.011 | 0.012 | 289 | 1.06e-3 | 1.72e-5 | 0.28 |
| 21 | 361 | 5 (5) | 1.05e-4 (1.05e-4) | 9.01e-7 (9.01e-7) | 0.021 | 0.017 | 441 | 8.85e-5 | 9.18e-7 | 0.48 |
| 25 | 529 | 5 (5) | 8.34e-6 (8.34e-6) | 4.90e-8 (4.90e-8) | 0.041 | 0.024 | 625 | 6.87e-6 | 4.94e-8 | 0.85 |
| 29 | 729 | 5 (5) | 6.26e-7 (6.26e-7) | 2.68e-9 (2.68e-9) | 0.072 | 0.035 | 841 | 5.06e-7 | 2.67e-9 | 2.1 |
| 33 | 961 | 5 (5) | 4.51e-8 (4.51e-8) | 1.46e-10 (1.46e-10) | 0.12 | 0.049 | 1,089 | 3.59e-8 | 1.45e-10 | 3.7 |

At each p the two methods' errors are of the same size; square collocation is 4 to 44 times faster in this job. The solution values at the collocation points, boundary included, are stored at every size (`square/p<p>/solution.npz`).

## 4. Item 2: gravity Buckley-Leverett with the gentler step

**References.**
- **L2:** the finite-difference reference at 8,000 intervals (refined by doubling from 4,000 until two solutions agree to 1e-6: 2.3e-7).
- **Norm of X:** the lifted sine x Chebyshev space at p = 88 and 80, weight 10^4. Both stopped by the rule at step 5; no fallback was needed. Their difference in H^{2,1}: **1.38e-5**. The L2 difference of p = 88 from the finite-difference reference: 9.4e-8 overall, 7.8e-8 for t > 0.
- **The factor-of-three rule:** the smallest gravity δ_X is 1.14e-3, 83 times the difference, so no gravity run is left out. The viscous case uses Package 5's references (p = 88 and 80, difference 2.84e-3). Its two new Chebyshev runs, p = 40 and 48 (δ_X 5.4e-3 and 3.2e-3), are below three times that, and their ratios are left out. The lifted sine runs at p = 40 and 48 are kept (δ_X 0.0156 and 0.0114).

**Weight 10^4, both spaces.** Each cell: rule step; δ_X; H^{2,1} error (yours, from `expected_bl_gravity30.json`); ratio in the norm of X; ratio in L2; time (s).

| P | lifted sine x Chebyshev | tensor Chebyshev |
|---|---|---|
| 64 | 4; 0.521; 0.566 (0.564); 1.09; 2.84; 0.030 | 5; 0.817; 0.957 (0.961); 1.17; 2.11; 0.039 |
| 256 | 5; 0.171; 0.179 (0.179); 1.05; 3.62; 0.35 | 7; 0.446; 0.507 (0.508); 1.14; 4.22; 0.46 |
| 576 | 5; 0.0500; 0.0506 (0.0506); 1.01; 1.95; 1.2 | 6; 0.228; 0.244 (0.244); 1.07; 4.39; 1.5 |
| 1,024 | 5; 0.0139; 0.0140 (0.0139); 1.01; 1.21; 4.5 | 6; 0.106; 0.109 (0.109); 1.03; 3.49; 6.0 |
| 1,600 | 4; 3.90e-3; 3.91e-3; 1.00; 1.05; 12.7 | 6; 0.0500; 0.0511; 1.02; 2.32; 18.9 |
| 2,304 | 4; 1.14e-3; 1.14e-3; 1.00; 1.03; 43.3 | 6; 0.0220; 0.0223; 1.02; 1.72; 64.4 |

Our solves (the returned iterate) at P = 64 to 1,024: lifted sine 5, 6, 6, 6 (yours 12, 9, 6, 6); Chebyshev 6, 8, 7, 7 (yours 12, 13, 9, 7). δ_X with gelsd gives the same ratios to three figures.

**The other weights, P = 64 to 1,024:** the ratio in the norm of X.

| weight | lifted sine | tensor Chebyshev |
|---|---|---|
| 10 | 1.59, 3.48, 4.27, 4.66 | 1.32, 2.43, 3.15, 4.01 |
| 10^3 | 1.11, 1.13, 1.09, 1.10 | 1.18, 1.17, 1.18, 1.12 |
| 10^6 | 1.10, 1.05, 1.01, 1.00 | 1.13, 1.31, 1.25, 1.05 |

**The viscous case, p = 40 and 48, weight 10^4:** lifted sine: rule step 5 at both; ratio in the norm of X 1.00 at both; times 15.8 and 51.3 s. Tensor Chebyshev: rule step 5 at both; H^{2,1} errors 7.5e-3 and 5.8e-3 (ratios left out, above); times 15.7 and 53.0 s.

**For the figures:** the reference at t = 0, T/2 and T on 401 points and on the 201 x 201 grid (`reference_plot.npz`).

## 5. Item 3: the two-level estimate

Every row of Section 5.4's table: 269 estimates, own and same points as the table says (`estimate.csv`; per estimate, every quantity of 5.1, absolute and relative, in `P6_3_estimate/<problem>/*.json`). The estimate over the error, and q:

| Problem | Enrichment | Own points: estimate / error (yours) | q (yours) | Same points: estimate / error |
|---|---|---|---|---|
| Bratu-type, p = 5 to 29 | + 4 | 0.980 to 0.998 (0.98 to 1.00) | 0.071 to 0.19 (0.19 falling to 0.07) | equal to own, to two figures |
| | + 8 | 0.992 to 1.000 (0.99 to 1.00) | 0.0049 to 0.022 (0.02 to 0.01) | equal to own |
| Burgers, p = 5 to 25 | + 4 | 0.78 to 0.92 (p = 17, 25: 0.87, 0.92) | 0.06 to 0.50 | equal to own |
| | + 8 | 0.95 to 0.99 (0.98, 0.99) | 0.012 to 0.16 | 0.95 to 0.99 |
| Buckley-Leverett viscous, Chebyshev, p = 8 to 40 | + 4 | 0.47 to 0.82 (p = 16, 24: 0.75, 0.82) | 0.59 to 0.94 (about 0.6) | equal to own |
| | + 8 | 0.60 to 0.95 (0.93, 0.94) | 0.27 to 0.61 | equal to own |
| Buckley-Leverett viscous, lifted sine | + 4; + 8 | 0.53 to 0.84; 0.69 to 0.97 | 0.44 to 1.29; 0.20 to 0.83 | 0.53 to 0.84; 0.69 to 0.98 |
| Buckley-Leverett gravity, lifted sine, p = 8 to 40 | + 8 | 0.923 to 0.950 (0.92 to 0.95) | 0.23 to 0.30 (0.23 to 0.29) | 0.94 to 0.95 |
| Buckley-Leverett gravity, Chebyshev, p = 8 to 40 | + 8 | 0.83 to 0.89 (0.83 to 0.89) | 0.23 to 0.54 (0.23 to 0.54) | 0.83 to 0.89 |
| Buckley-Leverett gravity, both spaces | + 4 | 0.66 to 0.83 | 0.49 to 0.95 | 0.66 to 0.83 |
| Poisson-Boltzmann, Chebyshev, seeds 0 to 2 | + 4 | 0.96 to 1.01 (p = 14, 22: 1.01, 0.99) | 0.006 to 0.15 | 0.98 to 1.00 |
| | + 8 | 0.999 to 1.00 (1.00, 1.00) | 1e-4 to 0.017 | 0.98 to 1.04 |
| Poisson-Boltzmann, random features, P = 100 to 800 | + 50% | 0.94 to 1.02 (P = 225, 505: 0.97, 1.00) | 0.009 to 0.34 | 0.93 to 1.02 |
| Kovasznay, N = 10 to 20 | N + 5 | 0.999 to 1.01, per field | 1e-5 to 0.0073 | |
| Beltrami | B1 to B2 | 0.978 (u, v, w), 0.935 (p); your B1 run, velocity enriched only: 0.92 to 0.94 | 0.092 | |
| | B2 to B3 | 1.10 (u, v, w), 1.12 (p) | 0.105 | |
| Elasticity, N = 5 to 20 | N + 2; N + 5 | 0.86 to 0.96; 0.985 to 1.000 (0.99 to 1.00) | 0.055 to 0.21; 1e-4 to 0.030 | |
| Darcy, the four permeability fields (S1, S2, S3, SPE10), pressure, order 32 | + 4 | estimate / difference from the finite-volume solution 0.14 to 0.42 | 1.16 to 2.54 | |

- **Against `expected_estimate.json`:** your file has 40 rows; 34 are at item 3's sizes, and 33 of those agree to two figures in the estimate over the error and all 34 in q. The 34th: gravity, Chebyshev, P = 64, + 8: 0.884 against your 0.888 (0.4%), q equal to 0.04%. The other six (Poisson-Boltzmann Chebyshev P = 36; random features P = 150, 225, 337, 505, 757) are ladder sizes; item 4's comparison has them.
- **Darcy:** q is above 1 for all four fields. By Section 9 it is reported, not a failure.
- **The time of the estimate over the time of the solve** (own points): Buckley-Leverett 0.24 to 0.77 at + 4 and 0.44 to 1.7 at + 8; Poisson-Boltzmann 0.37 to 1.4 at + 4, 0.67 to 2.7 at + 8, 0.38 to 0.87 with random features; Kovasznay 0.59 to 0.71; Darcy 1.5 to 1.8; elasticity 1.4 to 2.6 at N + 2 and 2.5 to 11 at N + 5; Bratu-type and Burgers up to 3.7 at + 4 and 11 at + 8, the largest on the smallest sizes, where the solve takes milliseconds. On the same points the ratios are lower (the rows are already assembled). Your figure was 0.3 to 1.2 for the smaller enrichments, on two shared cores. Beltrami's solve time was not measured clean (its runs are Package 5's).

## 6. Item 4: the ladders

### 6.1 The ladders

All 15 ran to their last level (`levels.csv` per ladder; the tolerance table in `decisions.csv`). Solves: per level after level 0, warm start / direct solve.

| Ladder | Levels (P) | Estimate / error | q | Solves, warm / direct | Tolerances with a level chosen | Cost, ladder / direct |
|---|---|---|---|---|---|---|
| Bratu-type | 25 to 1,089 | 0.98 to 1.00 | 0.07 to 0.19 | 3 / 3 to 5 | 11 of 13 | 1.77 to 2.36 |
| Burgers, + 4 | 25 to 841 | 0.78 to 0.92 | 0.06 to 0.50 | 3 to 4 / 5 | 2 of 3 | 1.84 |
| Burgers, + 8 | 25, 169, 441, 841 | 0.95 to 0.99 | 0.012 to 0.16 | 3 to 4 / 5 | 1 of 3 | 1.94 |
| Buckley-Leverett viscous, Chebyshev | 64 to 2,304 | 0.60 to 0.94 | 0.27 to 0.61 | 3 to 4 / 6 to 9 | 2 of 3 | 1.27 to 1.36 |
| Buckley-Leverett viscous, lifted sine | 64 to 2,304 | 0.69 to 0.97 | 0.20 to 0.83 | 3 / 6 | 0 of 2 | |
| Buckley-Leverett gravity, Chebyshev | 64 to 2,304 | 0.83 to 0.89 | 0.23 to 0.53 | 3 / 7 to 8 | 0 of 2 | |
| Buckley-Leverett gravity, lifted sine | 64 to 2,304 | 0.92 to 0.95 | 0.23 to 0.30 | 3 to 4 / 5 to 6 | 3 of 4 | 1.29 to 1.52 |
| Poisson-Boltzmann, Chebyshev, seeds 0, 1, 2 | 36 to 1,156 | 0.96 to 1.01 | 0.006 to 0.25 | 3 / 3 to 5 | 12 of 16 each | 1.50 to 2.70 |
| Poisson-Boltzmann, random features, draws 0, 1, 2 | 100 to 1,135 | 0.95 to 1.07 | 0.007 to 0.34 | 3 / 4 to 8 | 9 of 13 or 14 each | 1.74 to 2.48 |
| Kovasznay | 75 to 1,875 | 0.98 to 1.12, per field | 1e-5 to 0.093 | 3 to 5 / 5 to 7 | 13 of 23 | 1.33 to 1.84 |

- **The level chosen meets the tolerance** in all 95 cases where a level is chosen. In 18 of them it is one level above the smallest level that meets it: 3 on Bratu-type, 10 on Poisson-Boltzmann Chebyshev, 5 on random features.
- **No level is chosen** at the tolerances below the last level's error, and at any tolerance of the two Buckley-Leverett ladders marked 0. There, q or 1.5 times the estimate stays above the test at every level that would meet the tolerance.
- **Random features, draw 0, P = 1,135:** the rule does not fire within K_max = 60, in the ladder or in the direct solve. Both return the 60th iterate and report that status (Section 9); their errors are 4.89e-8 and 4.88e-8, 0.25% apart.
- **Against your files:** 39 of 40 levels agree to two figures in the estimate over the error. The 40th is the gravity Chebyshev level P = 64 of item 3 above. Your ranges: Poisson-Boltzmann 0.97 to 1.01 (ours 0.96 to 1.07, with random features); Burgers + 4 0.78 to 0.92 (ours 0.78 to 0.92); viscous Chebyshev + 8 0.86 to 0.94 (ours, at your levels, 0.86 to 0.95). With the warm start the finer levels take 3 solves against 3 to 9 for the direct solve (yours: 2 to 3 against 4 to 6). The ladder costs 1.27 to 2.70 times the direct solve at the level it selects (yours: 1.3 to 2.1).

### 6.2 K4

| Ladder | largest difference from the direct solve | |
|---|---|---|
| 14 ladders | 2.4e-7 to 6.2e-3 | pass |
| Poisson-Boltzmann Chebyshev, seed 2 | 5.95e-2 at P = 900; 3.4e-2 at P = 1,156 | fail |

At P = 900 the ladder returns an error of 1.099e-6 and the direct solve 1.168e-6; at P = 1,156, 1.500e-8 and 1.552e-8. In both cases the ladder's error is the smaller. The ladder stops by the rule after 3 solves; the direct solve after 5. Seeds 0 and 1 pass (largest differences 0.34% and 0.62%). Section 9 does not make K4 a stopping point, and nothing was changed.

## 7. Item 5: reuse on changed data

| Problem | Data sets | Decisions equal to yours | Unsafe | Conservative | Estimate / error (yours) | Solves |
|---|---|---|---|---|---|---|
| Poisson-Boltzmann (Chebyshev p = 22, 26; random features P = 505) | 27 | 27 | 0 | 7 (7) | 0.971 to 1.002 (0.97 to 1.00) | 3 to 5 |
| Bratu-type, p = 21 | 10 | 10 | 0 | 0 | 0.957 to 1.002 (0.96 to 1.00) | 3 to 6 |
| Buckley-Leverett gravity, lifted sine p = 24 | 6 | 6 | 0 | 0 | 0.824 to 0.974 (0.87 to 0.98) | 4 to 6 |

- **Your three Poisson-Boltzmann cases** with the sharper sources that did not meet your inner test in 30 solves: here every case returned by the rule, in 3 to 5 solves.
- **The changed Buckley-Leverett references,** p = 64 against p = 56, in H^{2,1}: step at 0.5: 1.1e-3; at 0.3: 3.9e-4; steepness 20: 7.0e-4; 45: 3.4e-3; 60: 1.2e-2. Each p = 64 solution is within 4e-6 of its finite-difference reference in L2. Our errors are within 0.6% of yours except steepness 45 (1.9%) and 60 (4.9%). Your errors are against p = 40, ours against p = 64, so on the steepest data ours are the larger and the ratio the smaller (0.82 against your 0.87).

Every case's error, estimate, q, decision and whether the error meets the tolerance: `pb.csv`, `bratu_type.csv`, `bl.csv`; the comparison with your files in `summary.json`.

## 8. Cost and balance

- **Items 1 to 5:** 236.8 SU by the jobs' records (`su.csv`, Grace's rates); `myproject` shows 244.27 charged. Your projection: about 300, cap 500.
- **Balances (9 December):** the old account: 712.45 SU. The FY2027 account: 15,000 SU.
- **Item 6** goes on the FY2027 account. Its seed-0 stage is at most about 6,000 SU by your estimate, which the balance covers. Item 6 without the gravity case is about 18,500 SU, so the balance will fall below 3,000 SU during item 6. I will write when it does, as Section 10 asks, and send the seed-0 stage's SUs with the second report.

## 9. Notes

- **The viscous Chebyshev ratios at p = 40 and 48** are left out by the factor-of-three rule against Package 5's references (difference 2.84e-3). A viscous reference at p = 96 would decide them: one 24-core job, by my estimate of the order of the item 2 reference job (14.9 SU for p = 88, 80 and the finite differences). Not run; your instructions do not ask for it.
- **The gravity references** differ by 1.38e-5 between p = 88 and 80, about three times your 5e-6. The rule is met with a factor of 83.
- **A warning in the reference job:** SciPy's BDF integrator printed "invalid value encountered in subtract" during the finite-difference reference of the steepness-45 case. The integrator reported success, and all six finite-difference references are finite (checked on Grace); that reference refined to 1e-6 like the others.

## Files

Under `results/package6/` on `package6-results`:

| File | What |
|---|---|
| `report.md` | this memo |
| `P6_1_bratu_type/` | `terminal.csv` (every run of item 1), `compare_expected.csv`, `constants.csv`, `rho_r.csv`, `solution_plot.npz`; `square_vs_lilq.csv`, `compare_square_expected.csv` (Addendum 1); `runs/`, `square/`, `timing/` (per run: coefficients of every iterate, records) |
| `P6_2_bl_gravity30/` | `terminal.csv`, `compare_expected.csv`, `references.json`, `reference_plot.npz`; `P5_1_weights/` (the runs and the references, per run every iterate's coefficients), `reference/` (finite differences), `timing/` |
| `P6_3_estimate/` | `estimate.csv`, `compare_expected.json`; per problem, every estimate's record with the coefficients before and after the step |
| `P6_4_ladders/` | `summary.json` (K4, the comparison with your files); per ladder `levels.csv`, `decisions.csv`, `ladder.json`, the coefficients of every level |
| `P6_5_reuse/` | `pb.csv`, `bratu_type.csv`, `bl.csv` and their JSON, `summary.json`, `bl_references.json` |
| `P6_checks/` | `k1_lil.json`, `k2.json`, `k3.json` (as Grace wrote it), `k3_compared.json` (with your values) |
| `checks.json` | K1 to K4 |
| `reference_norms.json` | the norm of every reference (Section 2) |
| `su.csv`, `sacct.txt`, `su_per_job.csv` | the SUs per job |
| `hardware.json`, `environment.txt`, `provenance/` | nodes, processors, threads, libraries, per job |
| `table_rerun_differences.json` | the summaries rerun at the assembly against Grace's |
| `provenance.json`, `DECISIONS_package6.md`, `assembly_log.txt` | commits, decisions, the assembly's record |
| `slurm_logs/`, `report_log.txt` | the job logs |
