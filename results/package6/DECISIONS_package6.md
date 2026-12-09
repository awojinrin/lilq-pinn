# DECISIONS.md: the Package 6 entries

Copied from the repository's `DECISIONS.md` at the assembly's commit (a2db6b6), newest first.

---

## 2026-12-09 -- Package 6, items 1 to 5: the assembly (`experiments/p6_assemble.py`)

**What ran.** The eight Grace jobs of 8 December 2026, at 18ac56a under the source lock (the old account):
preflight 13 min (1,198 tests passed), the two reference jobs, untimed, timed-a, timed-b, beltrami,
report. 236.8 SU at Grace's rates (`su.csv`, the report job from its sacct line); `myproject` shows
244.27 charged (956.72 before, 712.45 after). The advisor projected about 300.

**The assembly** follows Package 5's (`assemble_common.py`): Grace's folders copied as written; the five
summaries rerun on them with the advisor's files; Grace's tables must hold (every column within 1e-8
relative but delta_P's round-off, recorded in `table_rerun_differences.json`), and so must Grace's JSON
summaries on the keys they share with the rerun (the rerun's, which add the comparisons, are kept).

**Item 2's summary did not finish on Grace.** The report job gives each summary 5 minutes; item 2's
computes delta_X by least squares (gelsy and gelsd) on the 176 x 176 rule of the p = 88 reference for 40
runs, 33 minutes on the laptop (wall-clock). The runs all finished and wrote their records. **The user's
decision (8 December):** item 2's tables (`terminal.csv`, `references.json`) are the assembly's, from
Grace's run records, and the report says so. The 5-minute limit was my estimate, not measured on item 2.

**K3 is completed here.** Grace had not his `expected_estimate.json`, so `P6_checks/k3.json` holds our
three rows without his values (and the linear half, passed). The assembly compares them
(`P6_checks/k3_compared.json`, Grace's file kept): within 3e-6 relative (cutoff 5 %). K1 to K3 pass; the
exit code is theirs. K4 (reported, Section 9) fails on one ladder, Poisson-Boltzmann seed 2 at P = 900:
1.0989e-6 against the direct solve's 1.1684e-6 (6 %), at the plateau the laptop rehearsal showed.

**The reference norms (Section 2: every norm absolute, with the reference's).** Items 1, 2 and 5 record
relative errors only; item 4 records absolute errors; item 3 records both. `reference_norms.json` gives
each reference's norm from the object its runs measured with (item 1's `Norms`, item 2's `context`,
item 5's configurations' `reference_norm()`), and item 4's from its own records. Where they overlap they
agree (Bratu-type H2 9.7334; gravity H^{2,1} 12.300; viscous 7.0767). Found at the assembly: the gap
should have been closed when the tables were designed.

**Addendum 1's expected file** is still missing; the comparison uses the addendum's printed table,
transcribed (`--expected-square`; its SHA-256 in `provenance.json`).

**How to revisit.** Everything here is recomputed from Grace's files: `python experiments/p6_assemble.py`
with the arguments in its docstring. A later `expected_square_bratu_type.json` goes in `--expected-square`.

---

## 2026-12-08 -- Package 6, Addendum 1: square collocation on the Bratu-type problem

**What he asked (Addendum 1, 8 December 2026).** P2-3's square Chebyshev collocation (`SQ-CGL`: Newton
from zero, stopped when the relative change of the unknowns is below 1e-9) on item 1's Bratu-type
problem at p = 5, 9, ..., 33 ((p - 2)^2 unknowns); H2 and L2 errors with item 1's quadrature and norms,
relative to the norm of u*; times as in Package 2, on the CPU node, in the same job as item 1's timed
LiL-Q runs at weight 10^4; one table with LiL-Q beside it; the solution values at the collocation points
stored at every size; in the first report.

**How it is built.** Nothing in the method changes: no tolerance, step cap or layout.
- `baselines/square_chebyshev.py`: `Rows`, `newton` take an optional `problem` (its lambda and its
  source s, so the rows read Lap u + lambda e^u - s = 0). Without it, the classical branch is the code
  as it was; a test checks that a problem with s = 0 and the classical lambda gives the classical
  solution. The basis is item 1's: tensor Chebyshev T_i(2x - 1) T_j(2y - 1), x index outer, so item 1's
  `Norms` applies to the coefficients unchanged.
- `experiments/p6_1_bratu_type.py square`: one diagnostic run (kappa, rank, residuals), then
  `p2_3_classical.timed` (Package 2's protocol: one warm-up, the median of three clean runs; assembly
  and solve summed to the stop; the setup, the basis at the rows, apart and recorded). Errors from
  `Norms(PAPER).errors(p)`. Stored per size under `square/p<p>/`: `solution.npz` (the p x p CGL grid,
  boundary included, and the coefficients), `history.csv`, `run.json` last (the resume marker).
- `summarize` writes `square_vs_lilq.csv` (his table, with LiL-Q at N/P = 10, weight 10^4 beside it: the
  returned iterate's errors and its clean time) and, given `--expected-square`, `compare_square_expected.csv`.
- The job: step `item1_square` in `p6_timed_a`, right after item 1's `time`, so both are timed on the
  same whole node in one job. Laptop 38 s (wall-clock of the whole stage, 8 December); the requested SUs
  stay 486 (the walltime rounds to the same 15 min), about 301 expected.

**His expected file is not in the folder.** The addendum names `expected_square_bratu_type.json`; the
CP6 directory does not have it. The comparison uses the table printed in the addendum, transcribed at
the assembly (outside the repo, as his other files). The first report says so.

**Laptop check (8 December, not a result).** All eight sizes: 5 Newton steps as his table; H2 within
0.33 %, L2 within 0.31 % of his values (two figures expected: 5 %). kappa up to 1.6e6 at p = 33; the
stored boundary values below 4e-14.

**How to revisit.** If his json arrives, pass it as `--expected-square` at the assembly; nothing reruns.

---

## 2026-12-08 -- Package 6, items 1 to 5: the scans for implicit state and missed bugs (the user's rule: before Grace, again after the rehearsals)

**Record of the two scans.** The scan before the rehearsal was started but its findings were not written
down, and the one after the rehearsal covered only concurrent writes and resumption (it found the torn
`save_provenance`, fixed in 61e44f6). Neither looked at the OpenMP library, which the rule has included
since Package 5 (17 November). Both were therefore redone over everything Package 6 changed (e376e3b..61e44f6:
27 code files, about 3,400 lines) before any hand-off. Found and changed:

1. **Hardware record for every job** (Section 1: "For every job: node, processor or GPU model, thread count
   and library versions in `hardware.json`"). Only the three timed jobs wrote one; the preflight, both
   reference jobs, the untimed job (whose item 5 processes write none of their own) and the report did not.
   Every job now writes `provenance/<job>` (the untimed one after its 3-thread setting, so it records 3).
2. **The OpenMP library, checked before any run.** Package 5's check (`openmp_check`, now a function of
   that generator, its output byte-for-byte unchanged) in every Package 6 compute job: each of the six
   drivers is imported as its runs import it and the job stops unless it loaded the GCC module's
   library, the one every LiL run on Grace since Package 1 loaded. Every driver imports numpy before
   torch (checked by recording the import order of each), so the check is expected to pass.
3. **Resume markers whole or absent.** A resubmitted job skips the work whose marker exists (`run.json`,
   item 3's row file, `ladder.json`, item 5's file); a process stopped by `timeout` while writing one
   would leave a torn marker, skipped on resubmission and failing the summary. `write_run_json`, the
   Package 6 markers and `save_provenance` now all write through `lilq.references.write_text_atomic`
   (one copy of the logic; the provenance fix of 61e44f6 now uses it). The files' contents are unchanged.
4. **Inputs.** The preflight also checks Package 5's Halton points (`data/package5`), which items 3 to 5
   read (they were bundled and tracked; the check was missing).

**One more scan after these changes and a passing suite** (the user's request), over the changes above and
the decision logic of K1 to K3, item 3's runner, item 4's ladder, decisions and K4, and item 5's decisions:
5. Item 5 wrote its resume marker (`<problem>.json`) before its CSV; a stop between the two would skip the
   problem with the CSV missing. The marker is now written last.
6. Items 1 and 2's clean timings resume on `timing/<...>/run.json`, written in place by Package 5's
   `p5_3_lil._save`; now through `write_text_atomic` too (contents unchanged).
Checked and unchanged: K1 to K3's cutoffs are Section 9's (K1 1e-10 relative to the source and a zero
boundary residual, to 1e-14 of max |u*| since sin(pi) is not 0 in floating point; K2 the rule's step and
the returned iterate equal, the rest to three figures; K3 two figures and 1e-10); K3's rows match his file
by size, and each of his lists has one row per size; item 4's smallest level meeting a tolerance never
falls back to level 0 by default (tolerances outside the ladder's errors are skipped); level 0 of a ladder
is the direct solve itself; the Beltrami folders item 3 reads are the preflight's inputs.

**Looked at, not acting:**
- The two `lru_cache`s (`bratu_type._lambdified`, `buckley_leverett._reference_cached`) are keyed on
  every datum and return functions or arrays the callers do not change. The sympy build is cached once per
  process, so a timed solve evaluates the source but does not build it; the warm-up absorbs the build, as
  the advisor's `ref_bratu_type.py` builds it once at import.
- The problem configurations' dictionaries (`_m`, `_bases`) hold only the matrices for norms and errors,
  off the clock; `system()` builds new rows on every call, so each timed repetition does the full work.
- Every random draw has its seed in the call (scrambled Halton with its seed, `default_rng(100 + draw)`);
  no module attribute is set at run time (Poisson-Boltzmann's data are arguments).
- The eight untimed processes write separate folders; the only shared files are the provenance records
  (atomic). No process reads another's output before the wait.
- Threads: torch, OpenMP and BLAS follow `OMP_NUM_THREADS` (3 in the untimed lanes, 48 on the timed nodes).

**The rehearsal's `hardware.json` diff** against Package 5's Grace records is not informative on the
laptop (Windows/WSL loads the wheel's OpenMP library in either order, as in Package 5); the check in item 2
does that on Grace, before the first run.

---

## 2026-12-08 -- Package 6, batch 6: the Grace jobs for items 1 to 5 (stage p6), the measured cost, the rehearsal

**Jobs** (`scripts/cluster/package6/_generate_jobs.py`, `submit_p6.sh`; results/package6 under one commit lock).
Package 5's layout: untimed work on `cpu-mem` (24 cores, billed 24, checked by the preflight), every clean time
on a whole node (`timed-cpu`), as Section 2 requires.
- `p6_preflight`: sympy == 1.14.0 (the version checked here against `ref_bratu_type.py`; the user's decision to
  follow his construction), the billing, every input (Package 2's references, Package 5 item 1's viscous
  references and terminal.csv, the two Beltrami runs, Package 4's row for K2, the Halton points), the suite,
  then K1, K2, K3. Every other job waits on it (afterok): a failed check stops the stage (Section 9).
- `p6_ref_item2` (fd, p = 80 then 88 with Package 5's limits, the choice with its fallback, the figure's fields);
  `p6_ref_item5` (the five changed cases, p = 64 and 56).
- `p6_untimed`: eight processes at 3 threads (item 1 in two, item 2 one per family, item 5 in two), then item
  1's constants (they read both item 1 processes' runs) at 24 threads; after both reference jobs (afterany).
- `p6_timed_a` (items 1 and 2 timed, item 3 but Beltrami), `p6_timed_b` (item 4), both after item 2's
  references; `p6_beltrami` (B1 -> B2, B2 -> B3; B3 about 80 GB); `p6_report` (summaries, tarball).

**K3 on Grace without his file.** His files are not in the bundle (as in Package 5). `k3` without `--expected`
decides the linear half and records our three rows; `k3_compare` fills in his values at the assembly. All of K3
passed on the laptop with his file (batch 4a).

**Section 2's warm-up, added.** Item 3's solve times (`_median_time`) and item 4's ladder and direct solves took
the median of three with no warm-up; each now runs one untimed call or pass first. The estimate's own steps
already followed an identical untimed step. Cost: about a third more on those solves (in the plan below).

**K4's measure** (`k4_rel_diff`): a direct error of exactly 0 gave a division by zero (laptop only: the
rehearsal's gravity30 reference is p = 48, the ladder's last level). Now 0 if both are 0, else infinity (fails).

**Item 3's comparison** records q to two figures and both relative differences beside the two-figure verdict.

**The cost** (laptop wall-clock of every step, 7-8 December, 24 threads, one step at a time; `LAPTOP_S`).
Grace over laptop 1.5 (Package 5's timed job: about 25 min on the laptop, 35 min on Grace); side-by-side lanes
1.2 more (Package 5 item 1: six lanes of about 8 laptop-minutes each took 14 min). Beltrami from Package 5's
Grace B3 iteration (1,133 s; four assembly + solve passes plus B1 -> B2). Walltimes 1.35 x expected, rounded up
to 15 min: the largest margin that keeps the request under his cap of 500.

| job | class | expected h | walltime | SU expected | SU requested |
|---|---|---|---|---|---|
| preflight | cpu-mem | 0.25 | 1:00 | 6 | 24 |
| ref-item2 | cpu-mem | 0.62 | 2:00 | 15 | 48 |
| ref-item5 | cpu-mem | 1.19 | 1:45 | 29 | 42 |
| untimed | cpu-mem | 1.65 | 2:15 | 40 | 54 |
| timed-a | timed-cpu | 1.68 | 2:30 | 81 | 120 |
| timed-b | timed-cpu | 1.24 | 1:45 | 59 | 84 |
| beltrami | timed-cpu | 1.43 | 2:00 | 68 | 96 |
| report | cpu | 0.10 | 0:45 | 2 | 18 |
| total | | | | about 300 | 486 |

His projection: about 300, cap 500. The 25% rule (Section 10) would be crossed above 375 SU used.

**The laptop rehearsal against his files** (full protocol; references at the rehearsal's sizes):
- Item 1: 25 of 26 rows to two figures. p = 5, weight 10: H2 error 0.8%, L2 11% from his; his run has 21
  iterations, the rule returns iterate 4. Reported as both (Section 9's rule).
- Item 3: 34 rows in both, every q to two figures, est/err to two figures but one (gravity30 Chebyshev P = 64:
  0.884 against 0.888, 0.4%). His file has Poisson-Boltzmann P = 36 and the random-feature ladder's sizes, which
  are not in Section 5.4's table: compared in item 4.
- Item 4: the Bratu-type ladder to four figures; K4 holds on every ladder but the Poisson-Boltzmann Chebyshev
  ones at their finest levels (seed 0 p = 34: 1.2%; seed 1 p = 34: 3.4%; seed 2 p = 30: 4.8%), levels beyond
  his file (it stops at p = 26). The cause, shown: past the stall the error wanders from iterate to iterate while
  the residual is flat (seed 2 p = 30: 1.10e-6 to 1.22e-6 over steps 2 to 9 of the direct route, residual
  3.05e-6 throughout; seed 1 p = 34: 1.388e-8 to 1.432e-8), and the rule stops the two routes at different points
  of that plateau (3 and 5 solves). The 1% margin is below that spread there. Not a stop (K1 to K3 only); reported
  with both values and the plateau's spread, recomputed from Grace's coefficients at the assembly.
- Item 5: all 43 decisions his (27 Poisson-Boltzmann, 10 Bratu-type, 6 Buckley-Leverett); 0 unsafe; 7 conservative
  on Poisson-Boltzmann, his count. Buckley-Leverett errors 0.3% to 4.9% above his (steepness 60: 0.1683 against
  0.1605), with our p = 64 references by item 2's procedure; reported as both.

**Grace setup:** `pip install sympy==1.14.0` in the venv before the preflight.

---

## 2026-12-07 -- Package 6, batch 5: items 4 (ladders, K4) and 5 (reuse on changed data)

- **The warm start** (6.1, step 4): `iterate_to_rule(first_step=(c+, ||r0||))` continues Algorithm 1 in
  V_{j+1} from the enriched step as its step 0. It returns exactly what iterating from the embedded c
  returns (same step, same coefficients; tested), without repeating the step.
- **The stop rule's estimate** is relative to the norm of X of the function after the step, as Section
  6.1 says. His `ref_ladder.py` / `ref_reuse_*.py` divide by the reference's norm and decide on
  `1.5 x estimate <= tol` without q. Both are recorded (`estimate_relative_after`,
  `estimate_relative_reference`; item 5 also `decision_ref_script`); the tables use the text's rule.
- **Every level, the last included.** Each ladder runs to its last level (6.2); the last level is
  iterated from its warm start too (its error and solves, no estimate), so K4 covers it.
- **Clean times:** the whole ladder three times; per level the median cumulative time through that
  level's enriched step (off the clock: errors, norms, q). The direct solve per level, median of three
  (building the rows + iterating). The passes' coefficients are compared and the difference recorded.
- **Systems (Kovasznay):** the rule and the tables use the largest relative value over the fields
  (every delivered field meets the tolerance); every field is in `levels.csv`.
- **K4** (1%, per level, per field) is reported, not a stop (Section 9 stops only on K1-K3).
- **Poisson-Boltzmann data as arguments:** `poisson_boltzmann.Data` (amplitudes, kappa^2, width),
  through `exact`, `u_exact`, `rho`, `Norms`, `System`, `lilq_system`; None = the module's values
  (`delivered()`, read at call time, so the network code's use of the module values is unchanged). The
  delivered results are bit-for-bit unchanged (coefficients, errors, residuals, rho hashed before and
  after). His scripts set module attributes instead; that is not done here (no module state changes).
- **Item 5's Buckley-Leverett references** by item 2's procedure, now taking the case as an argument
  (`fd_reference`, `fine`, `choose`, `reference_record`; default item 2's case): the finite-difference
  reference, the lifted sine space at p = 64 and 56 (`choose` with p_ref = 64), their difference. They
  sit beside item 2's (one place for every named gravity case's references); the unchanged case uses
  item 2's. If 64 or 56 does not stop by the rule, `choose`'s fallback is the same pair (no other size
  is named), so the record says the reference failed and the row is reported without it.
- **Item 5's random-feature space** is item 4's draw-0 ladder level P = 505, enriched to its next level
  (757), i.e. `RandomFeatures(252, 4, 54)` appended (Section 7: "of the ladder of item 4").

---

## 2026-12-07 -- Package 6, batch 4b: item 3's system configurations (Kovasznay, Beltrami, Darcy)

- **One assembly per problem, shared.** The estimate needs each system's rows at any size on any point
  set, so the delivered solves' assembly is now a callable they share: `kovasznay.KovasznayRows`
  (`assemble`, `assemble_split`, and `residual` from the independently derived residual function),
  `darcy.assemble_darcy`, `elasticity.assemble_elasticity` (batch 4a). Beltrami already had one
  (`p3_1.System`). Each refactor is bit-for-bit: the coefficients, errors and every logged
  `iterations.csv` value except timings hash the same before and after (Kovasznay at N = 6, 7, 8,
  including the CGL / Clenshaw-Curtis and lambda_cont = 2 variants; Darcy S1 order 10 and SPE10 order 14).
- **Kovasznay** (the paper configuration): space N (Chebyshev, N per direction, u, v, p); Algorithm 1
  from zero by `iterate_to_rule`; norms per field u, v, p, root mean square on the 200 x 200 grid, the
  pressure as solved (the delivered rel_l2_u/v/p). Laptop: est/err 1.00-1.01 at N = 10 and 15, + 5.
- **Beltrami:** the coefficients are Package 5 item 1's (`B1_L1_lam1e4`, `B2_L1_lam1e4`), no new
  solve. The returned iterate is Algorithm 1's: beta^(k) with k the rule's step + 1, recomputed from
  `iterations.csv` (P3-1's `k_rule` column; its `returned_iterate` column is the paper's 1e-9
  criterion, not used). Own points: the level-1 grid of the enriched size (B2: M = 15, B3: M = 16),
  pins at pin_scale 1, lambda_bc = lambda_ic = 10^4. Norms per field u, v, w, p on the 21^3 x 11 grid
  in `p3_1.field_errors`' metric, the pressure (of the error and of the step) with its mean removed per
  time level. The B1 -> B2 and B2 -> B3 steps need ~7 GB and ~20+ GB for A+ alone: Grace only.
- **Darcy** (S1, S2, S3, SPE10; order 32 -> 36): the collocation set is the cell centres for every
  order, so own = same. The bases nest with the order (the augmented cosine factor has its linear
  function first), so the embedding is the leading block per tensor factor (`embed_block`). The only
  delivered error is delta_FV, so the estimate is reported in its norm: the pressure increment
  dP h~ of the step at the cell centres over ||p_FV - p_bot||; the error before and after the step is
  delta_FV. Velocities have no delivered error and are not estimated (stated in the report). Laptop S1:
  step = difference of the two solves exactly; delta_FV 1.37e-4 -> 1.13e-4, est/delta_FV 0.40, q 1.43
  (delta_FV is a distance to another discretization, not an error, so the ratio need not be near 1).

---

## 2026-12-07 -- Package 6, batch 4a: item 3's estimate (`lilq/estimate.py`, `experiments/p6_problems.py`) and check K3

- **One entry point, problem-agnostic** (`lilq.estimate.estimate`): embed c in V+, assemble the
  linearized rows of V+ at the embedded c on the chosen point set, one gelsy solve (rcond = eps, the
  iteration's solver), estimate = norm of X of the step, q = ||A+ c+ - f+|| / ||A+ d||. The problem
  knowledge sits in a configuration object (`system`, `embed`, `norm`, `error`, `reference_norm`);
  norms may be per field (a dict) for the systems.
- **Configurations** (`p6_problems`) wrap the delivered systems with no new operator: Bratu-type
  (item 1's rows), Burgers and Buckley-Leverett (Package 5 item 1's rows, `bl_setup`, any named case),
  Poisson-Boltzmann (Package 4's LiL-Q set; Halton points from `data/package5`, 16,000 per seed, whose
  first 8,000 are Package 4's: p > 31 needs more than 8,000), and elasticity.
- **The "same" point set** is the point set of the solve in V with the basis of V+: the row builders
  take the size of their point set separately (`points_P` in `p5_1.ScalarRows`/`bl_setup`; the
  Poisson-Boltzmann ratio is set so the point count is V's, as `ref_estimate.py` does).
- **Random features:** `pb.Features` (explicit draws) and `pb.append_features`; the enrichment is
  `RandomFeatures(P // 2, sigma, 50 + draw)` appended (Section 5.4).
- **Elasticity** (P2-10's compatible manufactured solution): the solve's assembly is now one function,
  `problems.elasticity.assemble_elasticity`, called by `solve_elasticity` and by the estimate. The
  solve is bit-for-bit unchanged (coefficients' sha256 and errors equal before and after, both
  solutions, both boundary modes, N = 5 and 10). Norms per field (u_x, u_y): root mean square on P2-10's
  200 x 200 grid, so the relative values are P2-10's rel_l2 (the norms its errors were delivered in).
- **K3** (set before running): three rows of `expected_estimate.json` (Bratu-type P = 169, Burgers
  P = 289, Poisson-Boltzmann Chebyshev seed 0 P = 196; + 4, own points) to two figures; the linear half
  on elasticity, N = 5, 10, 15, 20 with N + 2 and N + 5: the step from the solution in V against the
  difference of the two solutions from the delivered route (`solve_elasticity`), max |difference| /
  max |theta_V+| <= 1e-10. On own points they agree exactly (same rows, same solver), which is what the
  check asks; the tests' negative control on the "same" set differs by 3e-3 and fails it.
- **Laptop:** the three rows reproduce to four figures; elasticity est/err at N + 5 0.98 to 1.00 per
  field (his 0.99 to 1.00), q 0.03 to 1.2e-4.

---

## 2026-12-07 -- Package 6, batch 3: item 2, gravity Buckley-Leverett with steepness 30 (`experiments/p6_2_bl_gravity30.py`)

- **A gravity case named by its step** (`p3_2.case_info`): `gravity30` (item 2), and for item 5
  `gravity<k>` / `gravity<k>c<x0>`. The name carries the data, so the finite-difference reference
  (`bl_fd_ref_gravity30_nu0.1.npz`), the fine references (`bl_reference/gravity30_p88`) and the run
  folders (`bl_sine_gravity30/...`) follow from it through Package 5 item 1's code unchanged. The two
  delivered cases are untouched (`CASES`); `CASES[case]` lookups on these paths go through `case_info`.
  `p5_1.chosen_record` now reads every `chosen_*.json` (it read only the delivered case names, and
  would have dropped a named case's record).
- **Folders.** Package 5 item 1's code takes `results/package6/P6_2_bl_gravity30` as its results
  root, so its usual layout (`P5_1_weights/...`) sits inside the item's folder. No code path is
  duplicated, and no module constant is overridden.
- **The finite-difference reference** by our procedure (`p2_2.refine`): 4,000 intervals doubled until
  two solutions agree to 1e-6; the 8,000-interval solution is the check and the field stored, as for
  the delivered gravity file (Section 4 says "4,000 intervals, with the 8,000-interval solution as
  its check"; the two differ by ~1e-7 relative on the delivered case, and both figures are recorded).
- **Fine references** p = 88 and 80, sine space, weight 10^4, from zero; Package 5 item 1's `choose`
  keeps its recorded fallback (64 with 56) if p = 88 or 80 does not stop by the rule. Reported:
  their H^{2,1} difference, and p = 88's L2 difference from the finite-difference reference overall
  and for t > 0 (`references.json`). H^{2,1} ratios only where delta_X > 3 x that difference.
- **Viscous p = 40, 48** against the delivered viscous references (`--package5`), weight 10^4.
- **Clean timings** through `p5_3_lil.Problem('bl', bl_variant=, bl_case=)` (defaults: item 3's).
- **Laptop rehearsal** with fine references at p = 48 and 40 (the advisor's own reference size):
  their H^{2,1} difference 3.71e-3 (his "3.7e-3"); p = 48 against the finite-difference reference
  8.7e-7 in L2 (8.6e-7 for t > 0); the 4,000- and 8,000-interval solutions differ by 2.3e-7. H^{2,1}
  errors at P = 64 to 1,024, weight 10^4, both spaces: two to three figures of
  `expected_bl_gravity30.json` (0.957 / 0.961 ... 0.0139 / 0.0139).

---

## 2026-12-07 -- Package 6, batch 2: item 1, the Bratu-type runs (`experiments/p6_1_bratu_type.py`)

- **Runs** as Section 3: p = 5..33 at weight 10^4; weights 10, 10^3, 10^6 at p = 5..25; N/P = 5 and 20
  at weight 10^4, p = 5..25 (the realized ratio along the iterates needs those iterates). 38 logged runs,
  K_max = 60, termination off, the rule read from the log (Package 5 item 1's `logged_run`).
- **Clean timings** by Package 5 item 3's protocol: `p5_3_lil.Problem('bratu_type', ...)`, added once
  there, so item 6's LiL runs of this problem use the same system and clock.
- **L2 reported two ways.** The advisor's `errL2` is on the 96 x 96 Gauss-Legendre rule of the norm of
  X (`ref_screen_bratu.py`); the delivered Bratu runs report L2 on the 201 x 201 grid. Both are in
  `terminal.csv` (`eL2_quad`, `eL2`), each with its delta_P. Costs nothing; keeps both comparisons.
- **The realized ratio's quadrature** carries the run's boundary weight (10^4) and the source at its
  nodes. P2-16 defines that quadrature "weighted as the collocation norm"; there both weights were 10
  (`p2_16_certified.quadrature(lam_aux=)`, default unchanged).
- **Laptop rehearsal, weight 10^4, N/P = 10:** H2 error, H2 delta_P and L2 error agree with
  `expected_bratu_type.json` to three figures at all eight sizes; the rule fires at every size and
  returns one iterate fewer than the advisor's update test at most sizes (as Section 3 anticipates).

---

## 2026-12-07 -- Package 6, batch 1: the Bratu-type problem, the gravity case's step as an argument, checks K1 and K2

Computational Package 6 (the advisor's instructions of 7 December 2026) replaces Addendum 3 and the
memo of 19 November. The Addendum 3 code stays (item 6 builds on it); its Grace stages a3e and a3f
never ran and will not. `v3-dev` was pushed up to `b9b0701` first, as Section 2 asks (scanned: no
account, scratch path, user name or laptop path in the diff, the messages or the tree).

- **Bratu-type problem** (`problems/bratu_type.py`). u* = A sin(pi x) sin(pi y)(1 + tanh(k(x + y - c))),
  paper data A = 0.5, k = 4, c = 1, lambda = 6.2. **The derivatives and the source are computed with
  sympy** (diff and lambdify), as item 1 says and `ref_bratu_type.py` does; the data enter as exact
  rationals of their decimals, as there. A closed-form NumPy version was written first and replaced
  the same day: the user's decision is to follow the advisor's construction where it costs little
  (here: sympy becomes a dependency, `requirements.txt` 1.14.0, and is installed on Grace,
  `scripts/cluster/README.md`).
- **The rows.** `p2_16_certified.Rows(..., problem=None)`: a manufactured problem's source enters the
  interior right-hand side (f = e(u - 1) + s; R = lap u + lambda e^u - s) and its lambda replaces
  `LAM_BRATU`. One expression (`bratu_residual`) for the rows, the torch twin and K1. Default None:
  the classical rows, unchanged (K2; no module constant is mutated, unlike the advisor's script for
  item 5's lambda = 3 and 10). `p5_1_weights.ScalarRows` passes `problem` and the ratio through.
- **Gravity step.** `BLConfig.ic_steepness` (100) and `ic_center` (0.4); `p3_2.physics_for(case, nu,
  ic=(k, x0))` and `p5_1.bl_setup(..., ic=)`; the finite-difference reference's cache key includes
  both. The defaults are the delivered runs. The advisor's scripts patch the class instead.
- **K1 (LiL rows).** At p = 5..33 and the nine changed data sets of item 5 (p = 21): interior
  residual of u* <= 1e-10 relative to max |s|, boundary values <= 1e-14 relative to max |u*|. Laptop:
  the interior residual is exactly 0 (the source and the derivatives are the same sympy expressions,
  so they cancel in floating point; the check still catches a wrong lambda, sign or row, see the
  test), boundary 2.4e-16. The network half of K1 comes with item 6.
- **K2.** Delivered runs made again with this code: Package 5 item 1 viscous Buckley-Leverett P = 576,
  weight 10^4, **both spaces** (the text names neither; both cost minutes), and Package 4 item 2a
  p = 18, seed 0. Rule step and returned iterate equal; other numbers within 1e-3 relative, set
  before running from the tables' three figures and above Package 4's recorded cross-machine spread.
  Laptop: steps equal in all three, largest difference 6.4e-8 (PB eH2). Passed.
- **Item 1 check against the advisor's values** (test): H2 error at p = 9 and 13, weight 10^4,
  his update test: within 5% of 9.75e-2 and 1.13e-2.
