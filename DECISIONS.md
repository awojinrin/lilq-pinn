# Decisions affecting results

A running log of implementation decisions in this codebase that could change
*computed* results -- hyperparameters, tolerances, grid densities, precision,
stopping criteria -- as distinct from ordinary bug fixes with a single
unambiguous correct behavior. Each entry says what was decided, why, exactly
what it affects, and how to revisit it later if circumstances change.

Cross-references `Post-JCP/Codebase_v3_Proposal.md` for the fuller
investigation behind each entry, and Section 10 (Q1-Q10) of
`Post-JCP/reponse_Package1_v2.md` for the original forensic findings.

Format: newest first.

See also `Phase0_Empirical_Verification.md` for the full pre-v2 / GitHub /
v3-dev three-way comparison run.

---

## 2026-12-15 -- Package 6, item 6: the second report's assembly (`experiments/p6_6_assemble.py`)

Section 11's second report, assembled on the laptop from Grace's stage folders. They are copied unchanged
under `results/package6/P6_6/stages/<stage>`: seed 0 with its repeats, `rest1` (FY2027), `rest2` (the
second account), and later the one-hidden-layer set and the gravity case. Each keeps its own `P6_6/` tree.

**Rows** (`P6_6/exits.csv`, `p6_6_post.EXITS_COLUMNS`):
- every network run;
- every LiL run of 8.3 (`trf`, LiL-N);
- LiL-Q's reused rows. These are the delivered runs 8.3 names, measured from their delivered returned
  iterate on this item's system, with the delivered rule step and the delivered time of the paper protocol
  (median of three to the rule, setup not timed). The sources:
  - item 1, weight 10^4, N/P = 10;
  - Package 5 item 3 (viscous BL, P = 64 to 1,024);
  - item 2 (P = 1,600, 2,304);
  - Package 4 item 2a, seed 0.
- The measures of 8.6 (`post.json` in each run's folder) are computed here: Grace computed none. They take
  under a second a run.

**Tables** (`tables.md`, `tables.json`): per problem and weight (8.5), the medians of time, solver time, L2
error and the error in the norm of X. LiL rows carry the LiL weight.

**K5** (`checks.json`):
- S1, on every row;
- S2, viscous BL at weight 10;
- S3, Grace's per stage;
- S5, the seed-0 stage's repeats;
- S6, the reused rows;
- K1 for the networks, Grace's.

**S6's system test.** It compares this item's residual norm at the delivered returned iterate with the
delivered log's at that iterate (`iterations.csv`, or `history.csv` for Package 5 item 3). The cutoff is
`TABLE_RTOL` of the delivered residual at the start. Residual evaluation is well conditioned.
- `p6_6_lil.same_system` (one LiL-Q step from iterate 0) is kept beside it as information.
- On Poisson-Boltzmann that step is a solve with condition number up to 1e18 (Package 4's `kappa_raw`).
  Laptop and Grace differ there by 3e-8 at P = 196 and up to 0.5 at P >= 484. Package 4's residual at the
  returned iterate agrees within 5e-11 of the start's.

**The validation RMS overflowed** on one run: Bratu-type, P = 25, LiL weight, seed 4, A100. L-BFGS ended by
its test at a loss of 11.6; the other nine seeds ended at 0.05 to 0.65. The network reaches u = 579 between
its points, so exp(u) ~ 1e251 and its square overflows float64.
- `p6_6_post.rms` now scales by the largest |r| before squaring, and the value is finite (3.5e250).
- No other value changed: the measures were all computed again (`--recompute`).

**Outcome on seed 0 and the remaining seeds** (1,128 rows: 1,068 network runs, 40 LiL runs, 20 reused):
- K1, S1, S2, S3, S5 and S6 pass.
- S1: 984 runs ended by a test and 144 by the safeguard; every test is named.
- S2: 84 runs, the worst difference 9.2e-16.
- S5: 7 pairs, the same iterations and loss.
- S6: 20 rows, the errors within 6.4e-6.
- `trf` beside LiL-Q (8.3, `trf_beside_lilq.json`): within 0.35% in the norm of X everywhere but
  Poisson-Boltzmann P = 484, 676 and 900. There `trf`'s error is 0.70, 0.84 and 0.98 of LiL-Q's. It ended
  by `gtol` after 4 or 5 iterations, at a loss 1% to 7% above LiL-Q's returned iterate; the L2 errors are
  within 5% of each other. These systems' condition numbers at the rule are 3e15 to 1e18 (Package 4).

## 2026-12-14 -- Package 6, item 6: bundle 03780aa verified for the remaining seeds (p6r1, p6r2)

`lilq-pinn-03780aa.tar.gz` (sha256 ea83767b...).

**Suites:**
- repository: 1,365 passed, 71 skipped;
- the bundle without git: 1,315 passed, 121 skipped;
- WSL bash tests: 59/59 in each of the three modes, three times.

**The steps files** (`Grace_steps_package6_item6_rest1.md`, Hongchao's Part B) were run block by block in WSL
on a fake Grace, with stub `module`, `myproject` and `sbatch`:
- the dry runs and submissions put every job on the account set in the environment line, chained as
  generated;
- `resubmit_job.sh` sends the one job and a new report after it;
- Hongchao's B5 line gives the right message for no log, a gate stop, and a later successful run.

**The rehearsal** (laptop, 3 s safeguard, the unpacked bundle):
- p6r2 whole; p6r1's preflight, its CPU and A100 Bratu-type nominal jobs, and its report;
- 228 network runs (152 + 76, as planned), no `error.json`.
- Two nonzero exits per A100 job, both from the rehearsal script:
  - `affinity-check` got the unexpanded `$c0`/`$c1`;
  - the gate command was cut with the `;` of its `if` (`--attempt 1;`).
- Run by hand:
  - the gate with `--attempt 1` passes (+0.26%);
  - with `--attempt 2` it refuses attempt 1's records;
  - every attempt's row is kept;
  - `affinity-check` passes on the CPU lists Grace printed in the affinity job (comma lists, 24 + 24, no
    overlap) and fails on an overlap.

## 2026-12-14 -- Package 6, item 6: the pairing gate is tried up to three times (the user's decision)

The user (14 December 2026): "add the automatic gate retry. Make it two retries", and Hongchao's part must
be as frictionless as possible. In seed 0, 4 of 10 gate attempts failed (unpinned). Even pinned, the
affinity diagnostic had 1 of 4 readings over 5%.

**The gate block** (`_generate_jobs.pair_block`, `retries`):
- The A100 jobs of p6r1, p6r2, p6h and p6g repeat the solo check and the gate up to 2 more times in the same
  job, and stop before any timed run only if all three attempts fail.
- The gate itself is unchanged: GPU 0's paired run against the solo, within 5%.
- Each attempt's records carry `--attempt k` (`gate_attempt`). `a3_networks.gate` treats records of another
  attempt as stale (passed None), so a crashed window cannot reuse an earlier attempt's record. It keeps
  every attempt's row as `gate_<configuration>_attempt<k>.json` for the report.
- The seed-0 and affinity scripts are unchanged (retries 0).

**Walltime:** 420 s per retry (`RETRY_S`). The longest seed-0 job that stopped at its gate ran 6:50, start
included. The requests are now:

| Stage | Requested | Estimated |
|---|---|---|
| p6r1 | 11,718 | 10,504 |
| p6r2 | 2,058 | 1,842 |
| p6h | 2,094 | |
| p6g | 3,114 | 2,649 worst case |

The jobs' split between the accounts is unchanged (FY2027 balance 11,789.68).

**If all three attempts fail:** `resubmit_job.sh <job>` (generated by `_generate_jobs.py`) sends one network
job of p6r1, p6r2 or p6h again, and a new report of its stage after it (afterany).
- It runs the same shell checks as the stage's submit script (the second account's for p6r2).
- It refuses anything but a network job of those stages.
- p6g is not covered: its Adam-large jobs depend on its network jobs.
- Hongchao's Part B: B5 is one line that either backs up the tarball or says to run B5a (the one resubmit
  line). No contact is needed unless something else fails.

**Tests:**
- the retry passes at attempt 3, and the job goes on;
- three failures stop the job before its runs;
- the gate reads only the current attempt's records;
- the helper: refusals, the second account's check, and the job plus report chain.

A gravity test's order-dependent assertion on two concurrent processes' log lines failed once in WSL; it
now compares the lines without their order.

## 2026-12-14 -- Package 6, item 6: the remaining seeds' stages, memo basis (the user's decisions)

**The user's decisions (14 December 2026):**
- **"Go with memo basis":** the remaining seeds are sized by the rules his projection used. Runs below
  1,024 parameters (not the LM) take their seed-0 `time_s` on the same device; the LM and every large run
  take the 1,200 s safeguard. A job that runs past its walltime is stopped by its guard, and a resubmission
  makes the rest.
- **"Keep the gate as designed":** the gate compares GPU 0's paired run with the solo. GPU 1's gate reading
  is reported next to it at the assembly, for every pair (laptop, no SUs).

**The stages** (`_generate_rest.py --basis memo --first-account-su 11789.68`, the FY2027 balance after
seed 0):
- **p6r1, FY2027:** 13 jobs, 11,478 SU requested, 10,280 estimated. They are the preflight, six CPU jobs
  (2.75 to 5.5 h), five A100 pairs (9.75 to 12 h) and the report.
- **p6r2, the second account:** 3 jobs, 2,010 SU requested, 1,798 estimated. They are the preflight,
  Poisson-Boltzmann's A100 pair at the LiL weight (10.25 h) and the report.
- 800 runs, 12,078 SU estimated in all.

**The advisor's balance rule** (Section 10): "write to us as soon as the balance falls below 3,000 SU, or
below the cost of the stage you are about to submit, whichever comes first". The second condition holds now
(11,790 against about 12,000). No note is sent (the user, 14 December 2026): the rule exists so that SUs are
moved before a stage that cannot finish is started, and his instruction to the user to run the shortfall on
the second account covers that.

## 2026-12-14 -- Package 6, item 6: the seed-0 stage's results (bundle b511a26), checked and frozen

**The tarball.** `package6_item6_seed0.tar.gz` (sha256 cac656c0..., matching Grace's) and the affinity
diagnostic's (51707e6f...) are in `results/package6_results/grace_item6_seed0`.

**Jobs.** Every job COMPLETED except the four that stopped at the pairing gate before any run (20948649,
20948650, 20948673, 20949564). Each was resubmitted and completed. The failure grep printed only those four
gate lines.

**SUs:** 3,518 (Grace's `su_per_job.csv`), against his projection of at most about 6,000.
- The gate stops cost 65 SU.
- 20949848 (BL at the LiL weight, the third try) ran on the old account: 427.6 SU.
- The affinity diagnostic is separate.
- Balances after the stage: FY2027 11,789.68; old account 280.42.

**Runs:** all as planned, none with an error.
- 268 network runs, the planned 256 plus the 12 Adam then L-BFGS runs at the large sizes; 40 LiL runs;
  7 repeats.
- 251 of the 315 ended at their test and 64 at the 1,200 s safeguard (36 CPU, 28 A100).
- The median run took 167 s, the mean 381 s. The submission's 8,049 SU assumed every run at 1,200 s.

**Checks:**
- K1 (networks) and S3 pass.
- S5: all 7 repeats have the same iterations and exit loss (difference 0), times within 0.6%.
- The Adam A100 job's pairing passes (-2.4%; computed on the laptop, see batch 10).
- The network pairing check fails on one row of six: Poisson-Boltzmann at the LiL weight, the timed paired
  run 6.4% FASTER per evaluation than its 60 s solo (13.37 against 14.28 ms). The cause is the solo: the
  same configuration paired on the same GPU ran at 13.68 ms in the gate (-4.2%) and 13.37 ms in the run.
  Pairing did not slow the run. It is the unpinned solo variance the affinity diagnostic measured (13%
  spread).
- **Found:** the gate compares GPU 0 with the solo; GPU 1 is not checked. During two gates GPU 1 ran slower:
  +11.8% (Poisson-Boltzmann, LiL weight) and +38.2% (the Adam A100 job). In the timed runs:
  - The L-BFGS, NiL-Q and Levenberg-Marquardt runs agree with the same run at the other weight within
    about 5% on both GPUs. Buckley-Leverett LM at P = 64 is the one exception (+11%).
  - Adam then L-BFGS cannot be compared across weights: the share of Adam steps changes with the weight.
  - The Adam A100 job's GPU 1 runs have no twin.
  - For the second report: stated as found. The later stages are pinned (the user's decision of
    14 December 2026).

**Device choices** (`freeze-choices`, `data/package6/item6_device_choice.json`): all 12 large
configurations chose the A100. Example: BL P = 2,500 at the LiL weight, 468 s against 971 s on the CPU.
**Seed-0 times** (`freeze-times`): 268 runs, in `data/package6/item6_seed0_times.json`.

**The remaining seeds, costed** (`_generate_rest.py`, laptop, nothing written to the repo): 800 runs.
- **Memo basis** (his projection's rules): 12,047 SU estimated, 13,446 requested. Filling FY2027's
  11,789.68 puts 13 jobs there (11,478 requested, 10,280 estimated) and 3 on the second account
  (2,010 requested, 1,798 estimated).
- **Upper basis** (every run to the safeguard): 22,148 SU estimated, 24,954 requested.

## 2026-12-14 -- Package 6, item 6, batch 10: the gravity case's LiL runs and seed 0 (stage p6g)

Section 10, step 6: "the gravity case of item 6: its LiL runs and seed 0 of its network configurations at
both weights", then send those rows and wait for the advisor's reply before the remaining gravity seeds.
Built now; submitted after the one-hidden-layer set.

**The stage** (`_generate_gravity.py`, results/package6_item6_gravity_seed0) has the seed-0 stage's layout
for `bl_gravity30` alone:
- **The preflight:**
  - the inputs and their sha256s;
  - item 2's reference copied into the stage's root, where the gravity grid and the gravity LiL system read
    it (`p6_6_networks.GRAVITY_REFERENCE`);
  - OpenMP and the test suite;
  - K5's gravity check (`p6_checks.py k5g`);
  - S3 on the gravity networks (`s3 --bench bl_gravity30`, into `checks/s3_bl_gravity30.json`).
- **The runs:**
  - the LiL trf and LiL-N runs at p = 8 to 48;
  - seed 0 on the CPU at both weights (with trf);
  - seed 0 on the A100 at both weights, in pinned pairs behind the solo check and the gate (the user's
    decision of 14 December 2026);
  - Adam then L-BFGS at the large sizes, on the device chosen from gravity's own seed-0 L-BFGS runs (the
    reply's 1.3). The A100 job is pinned, with its gate on gravity at the nominal weight.
- **No S5 repeat:** S5 was made in the seed-0 stage.
- **The report:** the pairing of the network jobs' gates and of the Adam A100 job's gate
  (`P6_6/adam_large`). The seed-0 stage's report checks only the first; its Adam-pair pairing is computed at
  the assembly on the laptop with the same command.

**The builders** `lil_job`, `cpu_job`, `gpu_job`, `adam_cpu_job` and `adam_gpu_job` (`_generate_jobs.py`)
take the stage, the problems, the gate, the repeat and pinning as arguments. Their defaults are the seed-0
stage's, whose scripts are byte-identical. `list --stage adam-large` and `s3` take `--bench`, defaulting to
the seed-0 stage's three problems.

**The inputs on either account** (`lilq-p6g-inputs.tar.gz` into `results/package6_delivered`, checked
against `data/package6/item6_gravity_inputs.sha256`):
- item 2's `bl_fd_ref_gravity30_nu0.1.npz`;
- Package 1's `bl_gravity_cpu/four_method_tables.csv` (K5's gravity check).
The tarball is scanned: no accounts, names or paths.

**The laptop checks:**
- K5's gravity check and S3 pass.
- The gravity LiL trf and LiL-N runs at P = 64, and the networks at P = 64 (L-BFGS on the CPU and the GPU,
  the Levenberg-Marquardt on the GPU, trf on the CPU, 15 s each), all run. They were given a viscous
  reference folder that does not exist: the gravity runs never read it.

**The SUs:** 9 jobs, 2,970 SU requested; 2,515 SU if every run reaches the 1,200 s safeguard. The
advisor's projection for gravity's seed 0 is about 2,000 SU, and the stop rule is 25% above it (2,500 SU).
The worst case is just over that line; the seed-0 stage's actual SUs, per job, give the expected figure
before submission.

## 2026-12-14 -- Package 6, item 6, batch 9: the one-hidden-layer set's stage (p6h)

Section 10, step 4 ends with the one-hidden-layer set (8.4). Built now, before its turn; submitted after
the remaining seeds.

**The runs** (`p6_6_jobs.rf_runs`):
- 24 on the CPU: L-BFGS and Adam then L-BFGS;
- 36 on the A100: also the Levenberg-Marquardt;
- each at m = 100 to 800 and draws 0 to 2;
- ordered method, width, draw, so that each A100 part gets three runs of each method.

**Beside them:** the 12 item 4b LiL-Q runs, re-timed (`rf-lilq`).

**The jobs** (`_generate_onehidden.py`):
- the preflight: the inputs and their sha256s, OpenMP, the test suite, 8.4's start check on the CPU;
- one timed-cpu job for the re-timing;
- two timed-cpu jobs for the CPU runs, at 4.75 h each;
- two A100 jobs, at 3.75 h each;
- the report.

The A100 jobs are pinned pairs (the user's decision of 14 December 2026, for this set and gravity's seed
0). Each has 8.4's start check on the A100, the solo check and the gate (`rf-solo`, `rf-gate`), and a
check folder of its own (`rf_check_item`). The gate's configuration is the L-BFGS run of the largest width
in the job's first part. `pair_block` (`_generate_jobs.py`) is the gate block that `pair_lines` now uses;
the seed-0 and remaining-seeds scripts are byte-identical. `home_guard` moved to `_generate_jobs.py`, and
the stage's submit script uses it. 1,998 SU requested, with every run to the safeguard. The advisor's
projection is about 600 SU; the report states the SUs used.

**The delivered 4b runs on either account.** The re-timing reads 12 delivered runs (`run.json`,
`iterations.csv`, `betas.npy`) and `terminal_4b.csv`. They ship as `lilq-p6h-inputs.tar.gz` into
`results/package5_delivered`, and the preflight checks them against `data/package6/item6_rf_delivered.sha256`
(the laptop's copies). The stage then reads the same files on the FY2027 account and on the second
account. Scanned: no accounts, names or paths.

**`p6_6_rf` imports torch inside its functions.** The job generator reads the set's widths and draws
without torch. Behaviour is unchanged (its 10 tests pass).

**The laptop smoke test** (every command):
- **Start check:** 12/12 on the CPU and on the GPU.
- **Runs, gate and pairing:** they work.
- **Re-timing:** all 12 rules fired within K_max at the delivered step.
  - At m = 100 to 400 the coefficients are within the 10 kappa eps rule.
  - At m = 800 (kappa about 6e11, four steps) they differ by 0.8 to 2%, 6 to 14 times the rule. The
    returned function is the same: the H2 errors are 1.6800e-6 against 1.6799e-6, 1.5866e-6 against
    1.5883e-6, and 1.5685e-6 against 1.5540e-6. The L2 errors, at the 2e-8 level, differ by up to 15%.
  - The rule stays as fixed in batch 5 (not loosened after seeing the result). The record now also holds
    the re-timed iterate's own eL2 and eH2, off the clock, so that the report can say whether the function
    is the same. On Grace, with the delivered runs' modules, the rule may pass.
  - The job exits 1 if any re-timed run misses the rule. Its records are kept; the report is afterany.
  - **The user's decision (14 December 2026): keep the rule; a run that misses it on Grace is reported as
    missed, beside its eL2 and eH2 and the delivered ones.**

## 2026-12-14 -- Package 6, item 6: the diagnostic's result, and pinning for the remaining seeds (the user's decision)

**The diagnostic** (stage p6a, job 20950677, FY2027) ran the gate's configuration on viscous Buckley-Leverett
at the LiL weight (L-BFGS, P = 2,500, seed 0), in 60 s windows, twice. GPU 0's CPUs were the even cores
0-46 and GPU 1's the odd cores 1-47, 24 each, disjoint. Each paired run against the solo run on GPU 0
(the gate's comparison; it passes within 5%):

| | repeat 1, GPU 0 | repeat 1, GPU 1 | repeat 2, GPU 0 | repeat 2, GPU 1 |
|---|---|---|---|---|
| unpinned, as seed 0 | -10.4% | +9.8% | +32.2% | +0.5% |
| pinned to the GPU's CPUs | -2.8% | -0.2% | +0.9% | +8.3% |

- **Solo runs.** Unpinned they took 12.86 to 14.54 ms per evaluation (mean 13.47, a 13% spread); pinned,
  12.85 to 13.27 ms (mean 13.08, a 3% spread).
- **Which GPU lost when unpinned varied.** It was GPU 1 in repeat 1, so the cause is the two processes'
  threads sharing the node's cores, not one GPU.

**The user's decision (14 December 2026): option 1, pin.** In the remaining seeds' A100 jobs
(`_generate_rest.gpu_job`; `pair_lines(..., pin=True)`), each of the five processes (the solo check, the two
gate runs, the two parts) runs:
- on its GPU, by UUID (`CUDA_VISIBLE_DEVICES`);
- on that GPU's CPUs (`taskset`, from the GPU's PCI record, `gpu_bind`), as in the diagnostic.

The job stops before its runs unless the two lists can pin one process each (`affinity-check`).

**What stays as it was:**
- the seed-0 stage (unpinned; its scripts are unchanged);
- the gate and its 5% limit;
- the runs, seeds, sizes and devices.

**The options not taken:**
- Keep unpinned, as seed 0: 3 of the 4 unpinned windows fail the gate, and there are more than ten A100
  jobs in the remaining seeds.
- One run at a time: twice the A100 node-hours.

**For the second report:**
- Seed 0's A100 times are unpinned; the remaining seeds' are pinned.
- Pinned solo runs averaged about 3% faster, inside the unpinned runs' 13% spread.
- The table above is the reason.

## 2026-12-14 -- Package 6, item 6: the second account's folder, venv and guard

The remaining seeds' jobs that do not fit on the FY2027 account (stage `p6r2`) run on the second
account. Its holder runs other work too, so this work gets a folder, a venv and a shell of its
own (the user's request, 14 December 2026).

- **The venv, exactly.** `scripts/cluster/grace_venv_requirements.txt` is `pip freeze --local` of the
  user's venv on Grace (14 December 2026). Installed with `--no-deps`, it gives the same packages and
  nothing more; everything else comes from the same modules. `pip freeze --local | diff` proves it.
- **The submit scripts check the shell first** (`_generate_rest.home_guard`; both stages). The jobs
  inherit the submitting shell (`--export=ALL`), so before anything reaches `sbatch`:
  - the script must sit in `$LILQ_HOME/lilq-pinn`;
  - `$LILQ_HOME/venv` must be the active venv;
  - no conda environment may be active.

  On the second account LILQ_HOME must also be set, and `PYTHONNOUSERSITE=1` keeps the holder's own
  `~/.local` packages out (a `--system-site-packages` venv reads them). Each script prints the account
  and the run folder before the balance question.
- **Why the account and folder are checked in the script, not only in the steps:** on 14 December 2026
  a resubmission command that did not set `LILQ_ACCOUNT` put one seed-0 job (20949848) on the old
  default account. Its three waiting dependents were moved to FY2027 with `scontrol update`, and their
  dependencies were kept.

## 2026-12-14 -- Package 6, item 6: the seed-0 gates that failed, and the CPU-affinity diagnostic (stage p6a)

**What happened.** The seed-0 stage's preflight passed, and the three LiL jobs ended in 6 to 10 minutes,
every run by its own test. Four of nine pairing gates failed, each before any timed run:

| Job | First try | Second try |
|---|---|---|
| viscous Buckley-Leverett, nominal weight | +10.6% | passed (node g001) |
| viscous Buckley-Leverett, LiL weight | +40.4% | +5.8% (node g002) |
| Poisson-Boltzmann, LiL weight | +6.6% | passed (node g041) |

The limit is 5%. In every failure the paired run on GPU 0 was the slow one; the paired run on GPU 1 was as
fast as the solo run (on GPU 0) or faster. In evaluations per 60 s (GPU 0 paired, GPU 1 paired, solo):
- 3,047, 4,364, 3,369;
- 3,226, 4,654, 4,528;
- 4,056, 4,562, 4,322;
- 3,898, 4,308, 4,122.

Package 5 item 3's gates, at P = 225 to 1,024, passed at -2% to +3%. At P = 2,500 an L-BFGS evaluation
takes about 15 ms and is bound by its host side (Python, kernel launches). The seed-0 jobs do not pin: each
process has 24 threads anywhere on the node's 48 cores.

**Steps taken** (the user's choice, option 1: resubmit as is):
- The three failed jobs were resubmitted. The Adam jobs and the report were cancelled and resubmitted,
  waiting on the new job IDs; the repeat job was kept.
- The Buckley-Leverett job at the LiL weight was resubmitted a third time.

**Option 3, started on the user's request: the CPU-affinity diagnostic** (`_generate_affinity.py`, stage
`p6a`, `results/package6_item6_affinity`). One two-A100 node runs the gate's configuration on viscous
Buckley-Leverett at the LiL weight, in 60 s windows, twice over:
- unpinned, as the seed-0 jobs: alone on GPU 0, alone on GPU 1, then both at once;
- pinned, the same three: each process on its GPU by UUID, and on that GPU's CPUs (`taskset`).

The CPUs come from the GPU's own PCI record (`gpu_bind`, sysfs `local_cpulist`). `affinity-check` skips
the pinned windows unless the two lists are non-empty and disjoint. Each window records its process's CPU
affinity and visible GPU, and the job prints the table of seconds per evaluation at the end of its log.
About 25 min, 144 SU requested.

It runs from its own folder (`LILQ_HOME`), so the seed-0 stage's tree, which its pending jobs will still
start from, is not touched.

**Not decided yet:** pinning for the later stages. That goes to the user with the diagnostic's table,
including how much pinning changes a solo run, since seed 0's A100 times are unpinned.

## 2026-12-14 -- Package 6, item 6, batches 7 and 8: the remaining seeds (stages p6r1, p6r2), built while seed 0 runs

**Context.** The seed-0 stage was submitted on 14 December 2026 on the FY2027 account. The user's instruction of
the same day: Dr. Younis asked them to liaise with Hongchao, who holds the extra SUs. Any item 6 job that would
take the FY2027 account past its 15,000 SU runs on Hongchao's account, with no wait on Dr. Younis. Hongchao
needs a venv kept apart from his own work.

**Batch 7: the run lists** (`experiments/p6_6_jobs.py`, `7b9d192`).
- Run tuples carry their seed.
- `rest_runs` follows the table of 8.4, at both weights, 800 runs in all:
  - up to 1,024 parameters: seeds 1 to 4 of L-BFGS, Adam then L-BFGS and NiL-Q on both devices, and of the
    LM on the A100 (728 runs);
  - at P = 2,500 and the deep network: seeds 1 and 2 of L-BFGS and of Adam then L-BFGS on the device chosen
    at seed 0, and of the LM on the A100 (72 runs);
  - no `trf` (seed 0 only).
- The device choices are frozen after the seed-0 assembly: `freeze-choices` writes them into
  `data/package6/item6_device_choice.json`, which is committed. The jobs on both accounts then read one
  input, and a missing or changed choice raises.

**Batch 8: the jobs** (`scripts/cluster/package6_item6/_generate_rest.py`).
- Seed 0's layout: CPU runs one at a time on a whole node; A100 runs in pairs behind the solo check and the
  pairing gate.
- Each problem, weight and device is cut into the fewest jobs whose estimates stay within 12 h.
- **The gate's configuration:** a run of the job's own first part, the L-BFGS run of the largest size,
  lowest seed first (`gate_config`). Each A100 job has its own check folder, `P6_6/rest/<job>`. The report
  job runs the pairing check for each folder.
- **The run estimates** (`--basis`): `memo`, the rules his projection used ("small L-BFGS-type runs at your
  estimate; Levenberg-Marquardt and every large run to the safeguard"). The small runs take the seed-0 run's
  `time_s` on the same device, from `data/package6/item6_seed0_times.json` (`freeze-times`). The other
  option, `upper`, takes every run to the safeguard. The choice goes to the user with both SU figures,
  after seed 0.
- **The accounts:** jobs go in turn to the FY2027 account (stage `p6r1`, `results/package6_item6_rest1`)
  while that stage's requested SUs stay within a given balance. The rest go to the second account (stage
  `p6r2`, `results/package6_item6_rest2`). Each stage has its own preflight and report. The stages are
  numbered, not named after the account holder, so no person's name appears in published results.
- **Preflight:**
  - the inputs, including the frozen choices, and `list --stage rest`;
  - a sha256 check that the viscous reference is the laptop's copy, so a wrong file on the second account
    stops the stage;
  - the OpenMP library, the test suite, K1 for the networks and S3, on that account's setup.
- **The run folder:** `env.sh` reads `LILQ_HOME`, `$SCRATCH/lilq-run` unless set. The second account keeps
  this work in its own folder; `sbatch.sh` passes the variable to the jobs (`--export=ALL`).
- `size_label` moved to `p4_common` (torch-free), like `part_of`, so the generator and its tests load
  without torch.

**Tests:** `tests/test_p6r_submission.py`, which generates the stages from made-up seed-0 results into a
copy of `scripts/cluster`. The checks:
- every remaining run is in one job, once;
- the estimates, walltimes and account split;
- the memo rules;
- each A100 gate's configuration is a run of its own part, with its pairing check;
- the preflights;
- the OpenMP check and LF endings;
- the stage registration;
- the dry run and the job chain in bash.

The seed-0 job scripts regenerate byte-identical.

**Not yet made:** the job scripts themselves, the SU figures and the split. They need the seed-0 times and
choices.

## 2026-12-09 -- Package 6, item 6, batch 6: the Grace seed-0 stage (stage p6s)

**What the stage runs** (Section 10, step 4, first half; the gravity case apart):
- the LiL runs of 8.3: trf and LiL-N, 40 runs;
- seed 0 of every network configuration of 8.4 at both weights (8.5), with the trf cross-check: 128 CPU runs
  and 128 A100 runs;
- Adam then L-BFGS at P = 2,500 and on the deep network, on the device chosen for L-BFGS (12 runs);
- S5's repeats.

The run lists and commands are in `experiments/p6_6_jobs.py`; the jobs are in `scripts/cluster/package6_item6/`
(generated by `_generate_jobs.py`, LF). They write to `results/package6_item6_seed0`, locked to one commit,
on the FY2027 account.

**Layout: Package 5 item 3's** (the user's decision of 16 November 2026):
- each timed CPU run alone on a whole CPU node (`timed-cpu`, 48 threads, one run at a time);
- the A100 runs two at a time on a whole two-A100 node (`gpu-pair`, 24 threads each), behind the solo
  check and the pairing gate.
- Addendum 3's solo, gate and pairing (`a3_networks`, seconds per evaluation, within 5 %) are reused, now
  taking a check folder (`item`), the weight and item 6's solver arguments. The gate's configuration is
  L-BFGS at P = 2,500, seed 0, at the job's weight.

**Jobs** (20):
- `p6s_preflight` (cpu): the inputs, the OpenMP library, the suite, K1 for the networks (`k1n`) and S3 (both
  weights). Every other job waits for it (afterok).
- `p6s_lil_<bench>` (3 jobs).
- `p6s_cpu_<bench>_<weight>` (6 jobs).
- `p6s_gpu_<bench>_<weight>` (6 jobs, each in two parts).
- After every network job (afterany):
  - `p6s_repeat_cpu`: S5 on the CPU;
  - `p6s_adam_cpu` and `p6s_adam_gpu`: each takes the large configurations whose chosen device is its own.
    `p6s_adam_gpu` has its own gate (check folder `P6_6/adam_large`), then runs S5's Levenberg-Marquardt
    repeat. With nothing chosen for the A100 it runs only that repeat, alone.
- `p6s_report` (afterany): the pairing check, sacct, `su_per_job.csv`, the tarball.
- The measures of 8.6, `exits.csv` and the tables are made at the assembly on the laptop, from the saved exit
  states.

**Device choice** (`p6_6_jobs.choose`; the reply's 1.3): the shorter `time_s` of the seed-0 L-BFGS runs,
per weight, written to `P6_6/device_choice/` (atomic: both Adam-large jobs write it). When both runs reached
the safeguard, the rule is applied as written: their `time_s` then differ by setup and pretraining only. The
record flags `both_budget`, and the report says so.

**S5** (repeatability): Addendum 3 repeated Burgers, which item 6 does not run.
- Item 6 repeats viscous Buckley-Leverett, P = 64, seed 0, nominal weight: each method on its own device
  (the Levenberg-Marquardt on the A100, the only device it runs on), and the LiL trf and LiL-N runs at
  P = 64, into `repeat/`.
- This is my choice of configuration. The report names it.

**SUs** (the upper bound: every run to the 1,200 s safeguard, plus 60 s off its clock, plus each
process's warm-up; walltimes x 1.10, rounded up to 15 min):
- 9,366 SU requested; at most 8,049 SU used.
- Of those, the network seed-0 runs with the Adam-large job are about 7,240 SU, against the advisor's "at
  most about 6,000" for the seed-0 stage. That is 21 % over, under his 25 % stop rule.
- There is no measured basis yet for runs ending early by their tests: Package 5 item 3's network runs
  nearly all reached their budget, and Addendum 3's estimate stage has no downloaded records.
- The stage's SUs are that basis (Section 10).
- The FY2027 account held 15,000 SU at the start of item 6.

**Smoke runs on the laptop** (3 s safeguards; a check of the commands, not a result):
- `net` (CPU and CUDA), `lil`, `repeat` and `s3` (passed);
- `adam-large` on each device, each taking only its chosen configuration;
- solo, gate and the gate verdict. On the laptop's one GPU the two gate runs share a device, and the gate
  correctly fails (+119 %).

**Tests:** `tests/test_p6s_submission.py`. The stage registration (`p6s`) is in `env.sh`, `sbatch.sh`,
`submit_lib.sh` and `stage_report.py`; the earlier submission tests' pattern now includes `p6s`.

**Verification before hand-off** (bundle `bd2ad32`):
- Repo suite: 1,328 passed, 55 skipped.
- The bundle as extracted, without git: 1,279 passed, 105 skipped.
- WSL's bash tests: 43 of 43 in each of three modes (clean, a Grace job's and a FASTER job's inherited
  variables).

They caught three faults, fixed in `2ce14dd` to `bd2ad32`:
- The submit loop named its job ID `id`, which is a local variable of `submit()`, so the loop's variable
  stayed unbound. On Grace the script would have stopped after submitting the preflight.
- `p6_6_lil` and the jobs' `part_of` loaded torch at import, so the generator could not load in WSL.
  `part_of` now lives in `p4_common`, imported by Addendum 3's driver and by item 6.
- A test built viscous Buckley-Leverett with no reference wherever the laptop's results tree is absent,
  which would have failed Grace's preflight. It is now split: the check of the shipped file runs anywhere,
  and the problem's start skips without the reference.

The bundles `66c3a1c`, `2ce14dd`, `a32f30f` and `a705ef4` are superseded.

**Rehearsal and the second implicit-state scan** (bundle `b511a26`, superseding `bd2ad32`). Every command of
every job script was run on the laptop in submission order: 3 s safeguards, no OpenMP flag, one GPU. All 94
commands exit cleanly. The stage gave:
- 256 seed-0 network runs and 40 LiL runs;
- 12 device choices;
- 12 Adam then L-BFGS runs, 4 on the A100 and 8 on the CPU;
- the repeat runs.

The assembly path wrote 268 `exits.csv` rows with every measure.

The scan checked the run start. The main and the repeated runs at viscous Buckley-Leverett, P = 64, seed 0,
start from the same loss and pretraining loss, to every printed digit, on both devices, although they ran in
different processes after different earlier runs. So the warm-up and the run order leave no state behind.

It found one gap. A seed-0 L-BFGS run missing at a large size gave no device choice, and both Adam jobs
skipped that configuration but still ended without an error. Now they print `NO DEVICE CHOSEN` with the
configuration and end in failure, and the steps say what to resubmit.

Checks on `b511a26`:
- Repo suite: 1,330 passed, 55 skipped.
- WSL's bash tests: 43 of 43 in each of three modes.
- The bundle copy without git: 1,279 passed, 105 skipped and 1 failed. The failure was
  `test_f1_pinn::test_interrupted_call_logs_its_best_point_inside_the_budget`, a wall-clock test that needs
  20 Adam steps inside 3 s. The laptop was loaded: that suite took 871 s against 542 s for the same suite
  earlier. Run alone in the same copy, the test passed 5 times out of 5, and it and its code are unchanged
  since `98db792`.

---

## 2026-12-09 -- Package 6, item 6, batch 5: one hidden layer on the random features; the 4b runs re-timed

**The set** (`experiments/p6_6_rf.py`, 8.4): Poisson-Boltzmann, m = 100, 200, 400, 800, sigma 4, draws 0 to 2.
- The network is u = sum_j beta_j tanh(a_j x + b_j y + c_j), with no output bias.
- It starts at item 4b's draw (`pb.RandomFeatures(m, 4, draw)`) with beta = 0, and trains a, b, c and beta
  (4 m parameters).
- The objective is r . r of item 4b's LiL system: the same 8 m Halton points of seed 0, 12 round(sqrt(m))
  boundary points, the system's weights (boundary 1,000), rho and g. The derivatives are in closed form.
- Methods: L-BFGS and Adam then L-BFGS on the CPU and the A100; the Levenberg-Marquardt (the advisor's 1.1)
  on the A100.
- Clock, safeguard (1,200 s) and warm-up are item 6's. Building the system is setup.
- Output: `<out>/P6_6/rf_networks/m<m>_draw<d>/<method>_<device>/`, holding `run.json`, `theta.npz` and
  `solution.npz`.
- `measure` writes `post.json`: L2 and H2 by `Norms.errors` of the trained `Features(a, b, c)`, and the
  measures of 8.6.

**Checks:**
- The start check: the loss at the start equals ||N(0)||^2 of the LiL system. At m = 100 and 800 it holds
  to 2e-16 (tolerance 1e-12, his).
- With (a, b, c) at the draw, the network's residual equals `System.residual(beta)` to 1e-12.
- The measures give a delivered 4b run's eH2 to 1e-10. `Measures.lil_fields` takes a Poisson-Boltzmann
  space object.

**The Jacobian for the LM** is built one point at a time (`vmap(jacrev(point))`), as in
`p2_8_lm_networks`, so its memory is N x 4m.
- `jacrev` of the whole residual vector would backpropagate once per row through an N x m tensor, which is
  hundreds of GB at m = 800.
- It equals `jacrev` of the vector to 1e-12, and central differences to 1e-6.
- At m = 800 it takes 0.17 s on the laptop CPU. The LM at m = 100 takes about 6 ms an iteration there.

**LiL-Q beside the set** (`time_lilq`): the 12 item 4b runs at sigma 4, re-timed by Package 4's protocol
(`p4_common.timed`; the system is built inside the timed region).
- Each record says whether the rule fired within K_max (the reply, Section 3), and keeps the delivered errors.
- The re-timed run must reach the delivered rule step, with its returned coefficients within 10 kappa eps of
  the delivered ones (relative). kappa is the delivered `kappa_retained_returned`.
- That rule was fixed before any comparison was made. A least-squares solve moves by about kappa eps
  between machines' roundings; the factor 10 covers the steps before the rule.
- Laptop results:
  - m = 100, draw 0: rule step 3 as delivered, difference 2.0e-12 (tolerance 9.8e-10), median 0.025 s;
  - m = 400: rule step 3 as delivered, difference 5.7e-5 (tolerance 1.7e-3, kappa 7.7e11), median 0.45 s.

**Laptop look** (m = 100, draw 0, 30 s, CPU; a look, not a result): L-BFGS goes from 579 to 1.2e-4 and
Adam-then-L-BFGS to 1.9e-4, both stopped by the clock. The LM on the CPU reaches 2.4e-8 in 30 s.

---

## 2026-12-09 -- Package 6, item 6, batch 4: the LiL runs (trf with the cap lifted, LiL-N) and their measures

**The runs** (`experiments/p6_6_lil.py`, 8.3): the trf and LiL-N runs, both on the CPU, with the 1,200 s
safeguard and Addendum 3's clock and warm-up.
- trf is `least_squares(method='trf')` with the analytic Jacobian, the tolerances at 1e-8 and `max_nfev`
  10^9. `a3_lil.solve_trf` takes `max_nfev`; None keeps Addendum 3's default.
- LiL-N is `a3_lil.solve_lbfgs`, unchanged.
- Folder: `<out>/P6_6/lil/<bench>_P<P>/<method>_cpu/`, holding `run.json`, `beta.npy` and `solution.npz`.
- Sizes:
  - Bratu-type p = 5, 9, ..., 33 (item 1's);
  - viscous Buckley-Leverett P = 64, 256, 576, 1,024, 1,600, 2,304;
  - gravity p = 8, 16, ..., 48;
  - Poisson-Boltzmann p = 10, 14, ..., 30, seed 0.
- LiL-Q is not run: its rows are reused from item 1, Package 5 item 3 with item 2, item 2, and Package 4
  item 2a.

**The systems** are the reused runs' (`p5_3_lil.Problem`): Buckley-Leverett lifted sine x Chebyshev at
10^4; Bratu-type at 10^4; Poisson-Boltzmann on Package 4's seed-0 set.
- `same_system` takes one LiL-Q step (gelsy, rcond = eps) on our rows from a reused run's delivered iterate 0.
  The step must give its iterate 1 within 1e-10, scaled by iterate 1's norm.
- Laptop results: item 1's Bratu-type p = 13, 1.0e-15; item 2's gravity P = 576, 1.5e-15; all six viscous
  sizes, at most 1.7e-15.

**The viscous start (the user's decision, 9 December 2026: "Delivered iterate 0")**:
- Viscous Buckley-Leverett's start is `pretrain_lil`, a least-squares fit of the initial data on a 50 x 50
  grid, computed on each machine. Against the delivered (Grace) starts, the laptop's fit differs by at most
  2.8e-14 up to P = 1,024, but by 3.5e-11 at p = 40 and 1.3e-8 at p = 48 (1.2e-8 as a function, 4.8e-7 in
  the start residual).
- So the viscous trf and LiL-N runs start from the reused runs' iterate 0. The six arrays are shipped in
  `data/package6/bl_viscous_lilq_starts.npz` (47 KB), written by `write_starts` with each source, its
  SHA-256 and the system check.
- The sources: Package 5's published `P5_3_cost/lil/bl_P{64,256,576,1024}/lilq_cpu/betas.npy`, and item 2's
  `bl_sine_viscous/P{1600,2304}_lam10000/betas.npy`.
- Loading the file counts as setup. The gravity, Bratu-type and Poisson-Boltzmann runs start from zero, as
  their LiL-Q runs did.

**The measures of a LiL trial function** (`p6_6_post.Measures.lil_fields` / `of_lil`): the basis components
at the norm's quadrature points and the values at the boundary points, the lifting included.
- They reproduce the published errors in the norm of X: item 1, p = 13: 1.1282e-2 to 1e-13; item 2, gravity
  P = 576 and 2,304 and viscous P = 2,304: to 1e-12.
- The Bratu-type `Problem` gains `values` on the 201 x 201 grid. It reproduces item 1's grid L2, 3.2791e-4.
- Tests: Measures' interior residual equals Poisson-Boltzmann's `System.residual` and Package 3's `Rows`
  (unit weights) at the same points.

**Laptop look at each problem's smallest size** (120 s safeguard; a look, not a result): both methods end by
their tests (trf by `ftol`, LiL-N by the change test), at the same L2 error. Exception: Poisson-Boltzmann
p = 10, where LiL-N takes 5,451 iterations and 9.3 s, against trf's 0.2 s.

---

## 2026-12-09 -- Package 6: the advisor's reply to the first report; the Levenberg-Marquardt as he specifies it

The reply (`Post-JCP/advisor/package6/response to report1/Package6_Reply_to_report1.md`, 9 December 2026):
- Items 1 to 5 and Addendum 1 are accepted as delivered, with nothing to rerun.
- "The reply of 20 November" stays withdrawn. Every mention of it in Package 6 now points to the reply's
  Section 1.

**The Levenberg-Marquardt (his 1.1, "your option (b), not (a)")**: `lilq/damped_lm.run_damped_lm`, rewritten
to his text.
- The tests are SciPy's `check_termination` plus `trf`'s gradient test, at 1e-8:
  - `gtol` before each step, max |J^T r| < 1e-8;
  - `ftol` after an accepted step, F_old - F_new < 1e-8 F_old and ratio > 0.25, where ratio uses his
    denominator -(g . s + s . H s / 2), computed as written;
  - `xtol` after an accepted step, ||s|| < 1e-8 (1e-8 + ||theta||).
- Two changes from batch 2:
  1. `ftol` and `xtol` are tested only after an accepted step. Batch 2 also tested them on rejected trial
     steps.
  2. **The damping overflow keeps Package 2's one restart**: "the damping overflow after one restart is kept
     and flagged `optimizer_stall`". The first overflow resets mu to 1e-3; a second one with no accepted step
     between ends the run.
- **Change 2 reverses the user's decision of the same morning** ("first overflow ends it"). That decision was
  made while his text was ambiguous; his reply now states the restart outright, so his text is followed.
  Flagged to the user.
- **MINPACK's definitions are removed** from the code ("MINPACK's definitions are not used"), with the switch
  that selected them. `a3_networks.solve(..., damped_lm=True)` selects item 6's LM, and
  `p6_6_networks.solver_args` sets it for `lm`.
- **A test pins "everything else is Package 2's"**: with the three tests off (tol = 0), the run and
  `p2_8_lm_networks.lm` (no target, no caps) take the same Jacobians and residual evaluations, restart once,
  and end at identical parameters by `optimizer_stall`.
- **"Discard any run made with MINPACK's definitions"**: none was made. Only laptop looks at P = 25 ran, never
  a package run. The second report says so.
- Laptop look (Bratu-type, P = 25, weight 10): `ftol` after 2,682 Jacobians, loss 0.2001, no restart.

**His other points:**
- "The device that was faster at seed 0" (8.4) is the shorter time at the exit of the seed-0 run, with setup
  and pretraining included: `time_s`, chosen separately for each weight (8.5). For the Grace stage (batch 6).
- K4's Poisson-Boltzmann seed-2 differences are accepted.
- The viscous reference at p = 96 is not run; the two Chebyshev ratios at p = 40 and 48 stay left out.
- His `expected_square_bratu_type.json` agrees with our transcription of Addendum 1's table. Every row has 5
  Newton steps, and the errors agree to the table's three figures (largest difference 0.33 %).
- Item 6 runs on the FY2027 account. Write to him below 3,000 SU.
- **An addition to the second report, no new run**: for each LiL-Q run in the frozen random-feature spaces
  (widths 100 to 800), state whether the rule fired within K_max. This goes with the re-timed 4b runs
  (batch 5).

---

## 2026-12-09 -- Package 6, item 6, batch 3: one run, its folder, the measures after it, `exits.csv`

**One run** (`p6_6_networks.run`): Addendum 3's `a3_networks.run`, given item 6's setup at the weight, item
6's Levenberg-Marquardt (`damped_lm`), the 1,200 s safeguard and its own folder,
`<out>/P6_6/networks/<bench>_P<size>_w<nominal|lil>/<method>_s<seed>_<device>/`. `a3_networks.run` gains
`run_dir`, `setup`, `damped_lm` and `extra`; with none of them it is Addendum 3's.
- `run.json` adds `item`, `weight` and `lambda_bc`.
- `run` refuses what 8.4 does not run: LM on the CPU, trf on the A100 or at seeds other than 0, and NiL-Q at
  P = 2,500 or on the deep network.
- The test grids (`a3_grid.Grid`) gain two problems:
  - `bratu_type`: u* on the 201 x 201 grid;
  - `bl_gravity30`: item 2's finite-difference reference, `P6_2_bl_gravity30/reference` under the same
    results root, the folder item 2 wrote it to on Grace.

**The clock** (8.6, "with and without setup and pretraining"):
- `time_s` is the whole clock;
- `solver_s` is without setup and pretraining, and the Adam steps are in it (`library_stopping.run_lbfgs`
  times them as solver).

A laptop observation: a process's first L-BFGS run passed its deadline by 0.78 s and spent 1.65 s
pretraining; the next run passed it by 0.004 s and spent 0.007 s pretraining. These are start-up costs.
Addendum 3's warm-up before the first timed run removes them, and `p6_6_networks.warm_up` keeps it, with the
LM on the A100.

**The measures after a run** (`experiments/p6_6_post.py`, 8.6 (i) and (ii)):
- They come from the saved `network.pt` and `solution.npz`, off the clock, and are written to `post.json` in
  the run's folder. They can be computed wherever the references are (the laptop assembly holds them all).
- `Measures` is one object per problem, and `of_fields` serves every class: the LiL runs of batch 4 give
  their basis components, the networks give their autograd components.
- **The error in the norm of X**: the norms the first report used. Bratu-type: H2 against u*.
  Buckley-Leverett: H^{2,1} against the case's fine reference (item 2's `context`). Poisson-Boltzmann:
  Package 4's H2.
  - Every error is recorded absolute, beside the reference's norm and the ratio (Section 2).
  - The reference norms equal the first report's `reference_norms.json` exactly: 9.7334, 7.0767 (viscous),
    12.2996 (gravity 30). Poisson-Boltzmann's equals Package 4's `den2`, 10.3902.
- **The derivatives of a network**: autograd at the quadrature points. A test checks them against the
  Taylor-mode ones of `p2_8_lm_networks.Net` (1e-11) and checks the mixed one against central differences.
- **The validation residual** is two numbers:
  - the plain root mean square over the points, sqrt(mean(r^2)), as 8.6 words it ("the root mean square ...
    at those quadrature points"), not quadrature-weighted;
  - the interior residual, computed from the norm's components;
  - the boundary (and initial) residual, u - g at the boundary points of the problem's largest LiL run in 8.3:
    Bratu-type p = 33 (P2-16's four edges, 1,636 points), Buckley-Leverett p = 48 (`certified.bl_grid`:
    1,152 initial and 2 x 576 lateral points), Poisson-Boltzmann p = 30 (Package 4's 12 p set: 359 points).
- **Buckley-Leverett's residual** uses the LiL runs' physics (`p3_2.physics_for`). A test checks that
  Package 1's network physics under item 6's setup is identical for both cases: flux, f', D, initial and
  boundary data. It also checks that the interior residual equals the residual the networks train on
  (`p2_8`'s formula). The same check is made for the Bratu-type problem with its source.
- With u* in place of the network, the error is zero and the residual is at most 1e-10 of the source's RMS
  (Bratu-type) or 1e-12 of rho's (Poisson-Boltzmann).

**`exits.csv`** (`p6_6_post.network_rows`, `write_exits`):
- First come Section 11's columns in its order: problem, method, solver, size, parameters, points, weight
  (with `lambda_bc`), seed, device, exit, test, iterations, evaluations, time with setup (`time_s`), solver
  alone (`solver_s`), loss, L2 error, X-norm error (relative), the two validation residuals, job, commit.
- Then the absolute errors and the reference norms, `setup_s`, `pretrain_s`, the safeguard, the source
  folder and a note.
- `a3_errors.write_exits` takes the columns.
- A `post.json` already present is read, not recomputed.

---

## 2026-12-09 -- Package 6, item 6, batch 2: the Levenberg-Marquardt ended by SciPy's three tests; trf lifted; the networks' trf cross-check

**One damped step** (`lilq/damped_lm.py`, `damped_step`): Package 2's F2 step, moved out of
`p2_8_lm_networks.lm`, which now calls it (its constants are imported from there: one definition). Checked
before committing: the old `lm` (from HEAD) and the new one give identical parameters, stops and logs (but
the wall time) on a nonlinear test residual whose run has rejected steps and a restart.

**Item 6's run** (`run_damped_lm`): the step above, ended by the first of the three tests at 1e-8 (exit
`test`), the first damping overflow (`optimizer_stall`, no restart), a non-finite loss (`failure`) or the
clock (`budget`). No iteration cap, no target, no reference error logged during the run. The definitions
(module docstring) follow the user's decision: MINPACK's (`tests='minpack'`, the default) adapted to the
damped step, i.e.:
- gtol: the largest cosine between r and a column of J;
- ftol: MINPACK's actred and prered with par = mu, both at most 1e-8, ratio at most 2;
- xtol: the trial step's scaled length against 1e-8 ||S theta||, S the current column norms. The damped step
  has no trust radius, so this replaces MINPACK's radius test.

SciPy `trf`'s definitions sit behind `tests='trf'`. A test that fires on a rejected trial ends the run
without taking the step, as both SciPy methods do.

**Where it plugs in**: `a3_networks.solve(..., lm_tests='minpack'|'trf')` makes `lm` this run, on any device
(MINPACK stays CPU-only when `lm_tests` is None, as Addendum 3 had it). `solve(..., setup=...)` takes item
6's `p6_6_networks.setup`; so does `s3_check`.

**trf lifted** (8.2): `library_stopping.run_trf(max_nfev=, x_scale=)`, None keeping SciPy's default;
`LIFTED_NFEV` = 10^9, the value 8.2 gives for the networks' cross-check, used for the LiL runs too. A test
checks equality with SciPy called directly.

**The networks' trf cross-check**: `solve(method='trf')`, i.e. `least_squares(method='trf', x_scale='jac',
max_nfev=10**9)` on the same residual and Jacobian as the LM (so S3 covers both), CPU only.

**A guard**: `p2_8_lm_networks.pde_function` now refuses unknown benchmark names. Before, any name fell
through to Buckley-Leverett. That fall-through is still what gives `bl_gravity30` its residual: gravity and
the steepness come from the config.

**Laptop, Bratu-type P = 25, seed 0, weight 10** (a look, not a result):
- damped LM, MINPACK tests: `ftol` after 2,693 Jacobians, 25 s, loss 0.200;
- damped LM, trf tests: `ftol` after 2,682 Jacobians, loss 0.200;
- the trf cross-check: `ftol` after 1,302 Jacobians, 12.5 s, loss 0.0023.

S3 passes with item 6's setups: Bratu-type at 1e4, gravity 30 at 1e4, Poisson-Boltzmann at 10.

---

## 2026-12-09 -- Package 6, item 6, batch 1: the Bratu-type and gravity-30 networks; K1 (networks) and K5's gravity check

**The user's decisions for item 6 (9 December 2026), before any item 6 code:**
- **The three tests of the Levenberg-Marquardt** (8.2: "your `p2_8_lm_networks.lm` with the three tests of
  SciPy's `least_squares` at 1e-8 (reply of 20 November, Section 2)"; that reply never reached us). Build
  both: MINPACK's definitions (SciPy's `method='lm'`), adapted to our damped LM, as the default (the reading
  the first report states), and SciPy's `trf` definitions behind one argument, so the advisor's answer
  changes a flag before the A100 runs. Built in batch 2.
- **The damping overflow** ("flagged `optimizer_stall`"): the first overflow ends the run. Package 2's
  one restart (F2's stall control) is not used in item 6.
- **LiL-Q beside the one-hidden-layer set** ("the 4b runs, timed by the usual protocol"): Package 5's 4b
  runs recorded no times. They are timed again by the usual protocol, each checked to give the delivered
  iterate count and coefficients; the delivered errors are kept. The second report says why.

**Item 6's settings live in one module**, `experiments/p6_6_networks.py` (`BENCHES`, `SIZES`, `SEEDS`,
`SAFEGUARD_S` = 1,200, `WEIGHTS`, `inner_cap`, `setup`). `setup` is Addendum 3's `_setup` (Package 1's
network, points, weights and start, the network seed) with only item 6's changes: the gravity step, the
inner cap and the boundary (and initial) weight. A test checks that nothing else differs.

**The Bratu-type networks** are Package 1's Bratu networks with item 1's source:
- `problems/bratu.py`: `BratuConfig.manufactured` (default None: the classical problem, unchanged; a test
  checks the residual is identical). When set, `interior_source` gives s at the interior points, and
  NiL-N's residual and NiL-Q's linearized residual subtract it. The LiL routines of that module stay
  classical (item 6's LiL runs use item 1's rows).
- `p2_8_lm_networks`: bench `bratu_type` (Bratu's paper setup with lambda = 6.2 and the source), the same
  residual formula and boundary blocks as Bratu; `interior_source` takes the config.
- Point counts, the 85 % / 15 % split and the start (pretraining to zero) are Bratu's; at P = 400, 625 and
  2,500, sizes Package 1 never ran, they follow the same rules (k_ratio 10).
- **Check S3 at P = 25** (seed 0): `fun . fun` equals the L-BFGS loss to 2e-16; the Jacobian agrees with
  central differences to 4e-11.

**The gravity-30 networks**: bench `bl_gravity` in `p2_8_lm_networks` is Package 1's gravity network setup
(`run_bl.paper_setup(n, True)`); item 6 sets `ic_steepness` = 30 and the viscous inner cap. Package 1 sets
point counts, loss weights and pretraining identically for the two cases, which is what 8.4 asks.

**NiL-Q's inner caps (8.2)**: Buckley-Leverett (both cases) 100, 200, 300, 400 at P = 64 to 1,024 and 400
above; Poisson-Boltzmann 400 everywhere; Bratu-type 300, 400, 400 at P = 25, 100, 225 and 400 above. The deep
network takes the cap at its point counts' P (3,025): 400. Tested.

**K1, the network half** (`p6_checks.py k1n`): u* in place of the network on the Bratu-type networks' own
points, at all six sizes and the deep network's points. Two residuals, the ones the solvers use: Package 1's
autograd residual with u* as a torch module, and the Taylor-mode residual with u*'s sympy derivatives. Laptop:
interior at most 7.4e-16 relative to the source (limit 1e-10); u* on the boundary points at most 1.6e-16 of
max |u*| (limit 1e-14, as the rows').

**K5's gravity check** (`p6_checks.py k5g`): at steepness 100, the start loss of item 6's gravity setup
against Package 1's CPU run at P = 1,024, seed 0 (the first entry of `loss_history_every_10` in its
`four_method_tables.csv`). Laptop: 14.230733079065242 against 14.230733079065248, 3.7e-16 relative (limit
1e-12). The run and the device were chosen before running: the only Package 1 gravity runs on the CPU are at
P = 1,024.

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

---

## 2026-11-19 -- Package 5, Addendum 3, batch 5d: the remaining runs (stage a3f), built before the estimate

**What the stage runs** (results/package5_a3_full, its own commit lock):
- every network run the first stage does not do: seeds 1 to 4 of Levenberg-Marquardt and of L-BFGS on both
  devices, and all five seeds of Adam then L-BFGS and of NiL-Q on both devices (704 runs);
- check S5's repeats (`a3_checks.py repeat`, one whole CPU node, as the first runs).

Together with the first stage that is Section 3.2's 770 network runs, each once (a test checks it). The report job
writes the stage's pairing check and `exits.csv`. The addendum's tables and S1 to S6 are assembled on the laptop
from both stages (`a3_checks.py assemble --roots`), where item 3's and Packages 4 and 5's published folders
already are.

**Layout:** item 3's, as the first stage.
- One driver call per (problem, size, method, device), with all its seeds.
- A CPU job runs its calls one at a time. An A100 job runs two processes, one per GPU.
- Each A100 job does its own solo check and pairing gate on its longest planned run, on the GPU whose process
  runs it.
- The gate's result is now written per configuration (`gate_<configuration>.json`, not `gate_<problem>.json`),
  since several jobs may gate the same problem.
- Each call has its own tag, so its provenance and warm-up records are its own.

**Packing.** Planned seconds per run:
- measured: twice the first stage's estimate (`A3/estimate.json`, copied to
  `scripts/cluster/package5/a3e_estimate.json`), at most the worst case;
- worst case: every run to the safeguard, until that file exists.

Next fit, in a fixed order, at most 20 h of planned runs per job (x 1.1 and the start, under the 24 h limit).
A run that overruns its job is stopped by `until_end` and run again by a resubmission; finished runs are skipped.

**Section 7's order is enforced.** While the plan is the worst case (now: 35 jobs, 58,080 SU requested), the
generated `submit_a3_full.sh` refuses to submit. The remaining runs go only after the estimate.

**Not built:** the advisor's answers to questions 1, 4 and 5 of the pre-Grace memo
(`Post-JCP/reports/Package5_A3_before_grace.md`).
- Q1 (NiL-Q's optimizer) is the existing `--fresh` setting.
- Q4 (the inner cap) is a constant.
- Q5's options (a shorter safeguard at the large configurations, three seeds, Levenberg-Marquardt packed per
  node, no A100 at the large configurations) change the stage. They are made once he has chosen.

---

## 2026-11-19 -- Package 5, Addendum 3, batch 5d: the Grace jobs, the estimate, two stages

**Two stages, two results folders.** `a3e` (`results/package5_a3_estimate`) is Section 7's steps 1 and 2:
checks S3 and S4, the LiL runs of 3.1, then seed 0 of every network configuration (Levenberg-Marquardt on the CPU,
L-BFGS on the CPU and the A100). `a3f` (`results/package5_a3_full`) is the remaining runs (step 4) and S5's repeats.
Its jobs are generated after `a3e`, with walltimes from the measured seed-0 times. Each stage has its own commit
lock, as every earlier stage. The final assembly reads both folders: `a3_checks.py assemble --roots`.
- `exits.csv`'s `source` names the stage folder: `<folder>/A3/networks/...`.
- A run found under both roots raises an error: no stage repeats another's run.

**Layout:** item 3's (the user's decision, 16 November).
- A CPU run gets one whole node, one run at a time, 48 threads.
- An A100 run shares one whole two-A100 node: two processes, 24 threads each.
- The A100 runs start only after the solo check and the pairing gate (5%, seconds per evaluation).
- The solo runs on the GPU whose process holds the largest network (P = 4,900).

**S3 and S4 stop the stage.** Section 7 lists S3/S4 and the LiL runs before the seed-0 runs and says to stop if a
check fails.
- `a3_checks.py s3s4` exits 1 unless both pass. The checks job then stops.
- The nine run jobs wait for the checks job (`afterok`), so a failed check spends no network SU.
- Cost: about one hour more before the run jobs start; no extra SU.
- The user confirmed this reading on 19 November 2026. The alternative was to start the run jobs beside the
  checks: about an hour sooner, but up to about 2,000 SU spent if a check fails.

**Walltimes are the worst case.** Every run is assumed to reach the 3,600 s safeguard. On top of that:
- 120 s per run fixed: start, pretraining, setup, the test-grid solution, saving;
- for Levenberg-Marquardt, one more Jacobian, since MINPACK's QR cannot be stopped mid-iteration: 170 s at
  P = 2,500, 1,250 s at P = 4,900, 300 s for 8x20;
- 600 s per job: provenance, warm-up, and `until_end`'s last 5 min;
- times 1.1.

That comes to 12 jobs and 5,544 SU requested. Grace charges the time used, not the walltime.

**The estimate (`experiments/a3_estimate.py`, step 3).** Its rules are stated, not fitted:
- A run costs its `time_s` plus 60 s.
- Every seed costs what seed 0 cost.
- Adam then L-BFGS costs L-BFGS's cost plus 10,000 evaluations at L-BFGS's measured seconds per evaluation, capped
  at the safeguard.
- NiL-Q costs what L-BFGS costs. This is an assumption: it matched on the laptop.
- A CPU run is billed at 48 SU per hour, an A100 run at 96 (half a 192 SU/h node).
- A configuration with no seed-0 run is costed at the safeguard.

It reports the total, the part already spent, the 12,000 SU cap and Section 7's 25% line. The LiL runs and the
checks are the estimate stage's own measured SUs (sacct).

**Laptop probe (CPU, 120 s safeguard):** L-BFGS had not ended by a test at P = 2,500 or 4,900.
- Seconds per evaluation: Burgers 0.028 and 0.095; Buckley-Leverett 0.050 at 2,500.
- So the large configurations are expected to reach the 3,600 s safeguard. The whole addendum is then likely
  above 12,000 SU: step 3's "send it and wait" applies.
- This is a projection. The estimate stage measures it.

---

## 2026-11-19 -- Package 5, Addendum 3, batch 5a/5b: the exit state, the errors afterwards, `exits.csv`

**Saving (Sections 4 and 8).** Every run writes, after its clock stops, its exit parameters (networks:
`network.pt` by `lilq.saved_models.save_network`; LiL: `beta.npy`) and its solution on the problem's test grid
(`solution.npz`). `run.json` is written last; a resubmitted job skips a run this commit finished
(`p5_3_networks.finished`, as item 3). The grids (`experiments/a3_grid.py`) are item 3's and item 2's:
Burgers' Cole-Hopf 201 x 201, Buckley-Leverett's finite-difference reference (viscous), and Poisson-Boltzmann's
70 x 420 fine quadrature, weighted. The error is the relative L2 error of items 2 and 3; tests show the grid route
gives item 3's error for LiL solutions and item 3's network error (`eps_ref_function`) for networks, both to
1e-12 relative (summation order only). The values come from one place per problem: `Problem.values`
(`p5_3_lil`), `p3_2_bl_certified.values_fn` (which `error_fn` now uses) and `Norms.values`.

**`exits.csv`** (`experiments/a3_errors.py`): Section 8's columns plus `source` and `note`.
- Rows for this addendum's runs take their error from `solution.npz`.
- **The reused LiL-Q rows are the published rows** (S6: "the LiL-Q rows equal those of items 2 and 3"): item 3's
  record (`final_error`, `time_s`, `setup_s`), and Package 4 2a's and 5 4a's terminal tables (`eL2`,
  `median_time_s`, `norm_N_returned`^2).
- **Packages 4 and 5 (4a) never timed the system's construction** on Poisson-Boltzmann, only the solves to the
  rule. Their "time with setup" is empty and the solver time is the published median. To be stated in the report.
  (Item 3's rows have both.)
- **S6's recomputation.** Recomputing the reused errors on the laptop from the saved returned iterates gives the
  published values to within 2e-5 relative, not bit for bit: evaluation round-off on another machine, with
  coefficient norms up to about 1e10 at large p and errors down to 6e-14. S6 therefore compares the recomputed
  error with a cutoff set by the decision the number feeds: the tables print three significant figures, so
  5e-4 relative (half a unit of the third figure). This cutoff is not tuned to the observed 2e-5: it is 25 times
  larger, and it follows from the table's precision alone.

---

## 2026-11-19 -- Package 5, Addendum 3, updated (19 November): NiL-Q ends by Algorithm 1's rule; Poisson-Boltzmann's LiL-Q reused

**The update** (`Post-JCP/advisor/package5/Package5_Addendum_3_standard_stopping_tests_updated.md`; a line-by-line
diff against the 18 November text) changes four things:
1. NiL-Q's outer loop ends by the manuscript's termination rule, not by a loss-change test (2.3).
2. NiL-Q's inner cap is "the inner cap of item 3" (2.3).
3. Poisson-Boltzmann's LiL-Q reuses Package 4 item 2a (p = 10 to 30, three seeds) and Package 5 item 4a (p = 34,
   38, 42) with no new runs. trf and LiL-N run at p = 10, 14, ..., 30 on seed 0 of the same point sets (3.1).
4. The cap is 12,000 SU (Section 7).
Everything else is unchanged word for word, so batches 2 and 3 (LM, S3, PB networks, S4) stand as built.

**NiL-Q's rule** (`lilq.library_stopping.run_nil_q`; it replaces the loss-change test of batch 1):
- **The two vectors:** N^(k+1) is item 3's weighted residual vector, `p2_8_lm_networks.Residual.vector`, whose
  squared norm is the nonlinear loss (check S3). r^(k) is N with its interior rows replaced by the problem's
  linearized residual (`lin_fn`, frozen at the step's start) times the same weight. The boundary and initial rows are
  linear, so they are the same in both. Tests: ||N||^2 is Package 1's loss at the start, ||r||^2 is the linearized
  loss, and r = N at the frozen network (to 1e-12 relative), on Burgers, BL and PB. Building `Residual` is setup,
  as for LM.
- **The rule** reuses `lilq.instrumentation` (`phase_indicator`, `stall_flag`, `EPS_MACH`, `DEFAULT_TAU_CHI`,
  `DEFAULT_TAU_R`, `DEFAULT_N_S`). The tests run in Algorithm 1's order: `converged` first
  (||N^(k+1)|| <= sqrt(eps_mach) ||N^(0)||), then `stalled` (the detector at two successive steps, the first
  possible at k = 2, as `p4_common.iterate_to_rule`), then `optimizer_stall` (an outer step that leaves the
  parameters bitwise unchanged). Each step records chi_k, ||r^(k)||, ||N^(k+1)||, the flag and the inner iterations
  (`nil_q_outer_steps` in the run record).
- **The inner cap** is what Package 1's runner passes, which at item 3's sizes is item 3's (read from its records:
  Burgers 100, 250, 375, 500, 750 at P = 25 to 625; BL 100, 200, 300, 400 at P = 64 to 1,024). Item 3 has no cap at
  P = 2,500, 4,900, the deep network or Poisson-Boltzmann, so the question to the advisor stands for those.

**A finding: with L-BFGS's default tolerances, `converged` is out of reach at unit scale.** On the test problem
(start loss about 1.6), the inner solves stop moving once the loss is near 1e-12: its gradient is then below
`tolerance_grad = 1e-7`, so L-BFGS's first test ends the inner call before any step. The run then ends by
`optimizer_stall`. `converged` would need a loss near 2e-16 times the start. A test keeps both cases: a problem
scaled by 1e6 ends `converged`, the unit-scale one ends `optimizer_stall`.

**One optimizer (A) or one per linearization (B), under the rule** (laptop, seed 0, safeguard 600 s). This replaces
the batch 1 table, which was under the old change test:

| problem | P | A: exit, outer, inner at the cap, solver s, loss at exit | B: the same |
|---|---|---|---|
| Burgers | 100 | stalled, 20, 18 of 20, 14.6, 2.62e-4 | stalled, 12, 10 of 12, 8.6, 1.63e-4 |
| Burgers | 225 | stalled, 13, 10 of 13, 16.1, 4.40e-5 | stalled, 8, 6 of 8, 9.1, 1.20e-4 |
| BL | 64 | stalled, 28, 27 of 28, 7.9, 1.03e-3 | stalled, 29, 29 of 29, 6.3, 1.94e-3 |
| BL | 256 | stalled, 38, 38 of 38, 33.5, 2.97e-4 | stalled, 17, 14 of 17, 11.8, 5.82e-4 |
| PB | 100 | stalled, 15, 13 of 15, 15.8, 1.93e-3 | stalled, 16, 14 of 16, 16.6, 2.12e-3 |

Every run ended `stalled`. A ended at the lower loss in four of five, and B was faster in four of five. **Most inner
solves end at the inner cap, not at L-BFGS's own test**, so the cap shapes NiL-Q's time and loss. That is why the
cap at the sizes item 3 never ran (the open question) matters.

**Poisson-Boltzmann's LiL runs** (`experiments/a3_lil.py`): sizes p = 10, 14, 18, 22, 26, 30; no new LiL-Q runs.
A test checks that the system is the seed-0 set of Package 4 item 2a, at p = 14 and 30.

---

## 2026-11-19 -- Package 5, Addendum 3, batch 4: the LiL runs (`experiments/a3_lil.py`)

**The systems are item 3's** (`p5_3_lil.Problem`): Burgers (Package 4's Gauss-Legendre set) and
Buckley-Leverett, viscous (Package 3's lifted set, weight 10^4). **Poisson-Boltzmann is item 2's**, added to
`Problem`: Package 4's LiL-Q set of seed 0 on the shipped points (`data/package4`), lambda = 1,000, from zero. Its
error is item 2's relative L2 error, as 3.3 names for the networks. A test checks that its residual and Jacobian
are item 2's bit for bit. Its torch residual (`p5_3_lil.pb_torch_residual`, for LiL-N) matches the NumPy one
to 3e-16.

**Methods** (Sections 2 and 3.1):
- **LiL-Q** runs only at the new sizes: BL p = 40, 48 and PB p = 26, 30, by item 3's protocol (`run_lilq`, with
  a new `run_dir` argument so that the runs land under `A3/`). The other sizes reuse items 2 and 3 (check S6,
  in the assembly).
- **The library trust region**: `scipy.optimize.least_squares(method='trf')` at its defaults
  (`lilq.library_stopping.run_trf`), with item 3's analytic Jacobian A(beta). `run_minpack_lm` and `run_trf` now
  share one driver, `run_least_squares`. **`max_nfev` stays at SciPy's default (100 n) here too**, with status 0
  recorded as `limit`, as for the network LM (the question to the advisor covers both). No laptop trf run came
  near it (at most 18 iterations).
- **LiL-N**: PyTorch L-BFGS, one `step` call (`run_lbfgs`), on item 3's loss ||N(beta)||^2 with its autograd
  gradient, no cap. A test checks that its start loss equals item 3's NumPy loss (relative 1e-12).

**The clock** (Section 4): `setup_s` is item 3's (the system and the initial coefficients), plus building the
torch residual for LiL-N. `solver_s` is the solver; `time_s` is both. LiL-Q's `time_s` is setup plus item 3's
protocol time, which is kept as `protocol_time_s`. The safeguard counts from the start of the setup. Each
process first runs every method once at the bench's smallest size, untimed (`warm_up`).

**Laptop runs** (safeguard 300 or 600 s; Grace's times will differ):

| problem | P | method | exit (test) | iterations | solver s | loss at exit |
|---|---|---|---|---|---|---|
| Burgers | 36 | trf / LiL-N | `ftol` / `change` | 8 / 24 | 0.009 / 0.016 | 1.7063e-2 / 1.7063e-2 |
| Burgers | 100 | trf / LiL-N | `ftol` / `change` | 6 / 53 | 0.10 / 0.04 | 1.0464e-3 / 1.0464e-3 |
| BL | 64 | trf / LiL-N | `ftol` / `change` | 18 / 83 | 0.18 / 0.11 | 0.35166 / 0.35166 |
| PB | 100 | trf / LiL-N | `ftol` / `change` | 13 / 5,451 | 0.34 / 8.1 | 7.227 / 7.297 |
| PB | 676 | LiL-Q / trf / LiL-N | rule / `gtol` / `change` | 5 / 4 / 4,024 | 1.7 / 2.2 / 21.8 | 1.6e-8 / 1.7e-8 / 1.7e-5 |
| PB | 900 | LiL-Q / trf / LiL-N | rule / `gtol` / `change` | 5 / 5 / 6,099 | 3.7 / 5.4 / 40.9 | 9.4e-12 / 9.5e-12 / 1.7e-5 |
| BL | 1,600 | LiL-Q / trf | rule / `gtol` | 6 / 11 | 18.1 / 44.2 | 1.38e-4 / 1.38e-4 |
| BL | 2,304 | LiL-Q / trf | rule / `gtol` | 6 / 11 | 56.6 / 94.1 | 5.63e-5 / 5.63e-5 |

LiL-Q's protocol checks passed at all four new sizes: every timed pass gave the logged pass's iterate count and
coefficients. On Poisson-Boltzmann, L-BFGS ends by its change test at a loss 1e3 to 1e6 times LiL-Q's. That is
a result to report, not a defect: it is the library's own test at its default tolerance.

---

## 2026-11-19 -- Package 5, Addendum 3, batch 3: Poisson-Boltzmann networks (`problems/poisson_boltzmann_nn.py`) and check S4

**Where the code lives:** a new module, `problems/poisson_boltzmann_nn.py`. The LiL module
(`problems/poisson_boltzmann.py`), whose code produced the Package 4 and 5 results, is unchanged; the network
module imports its equation, manufactured solution and point generators. `p2_8_lm_networks` gains the `'pb'`
entries of `setup`, `pde_function` and `boundary_blocks`, and `Residual` gains an optional `source` term that is
subtracted from the interior residual. Poisson-Boltzmann's rho depends on the point, unlike the other problems'
right-hand sides. The other callers pass no source and are unchanged.

**What 3.3 fixes, and how it is built:**
- **The network and its start follow the other problems' runners** (Bratu's in particular, the problem PB
  replaces): `lilq.nn.MLP`, two hidden tanh layers with the width matched to P = p^2, the network seed via
  `nn_init_seed`. It is pretrained to zero (the LiL runs' initial guess) on the 50 x 50 grid of the bounding box
  [-1.32, 1.32]^2 with `pretrain_nn`: 1,000 epochs as Bratu and BL (Burgers uses 500), tolerance 1e-4 for all
  three. **This settles the earlier question about pretraining** ("the same procedure as the other problems, from
  the initial guess of the LiL runs (zero)"): Bratu, Burgers and BL all start from zero this way. It is no longer
  a question for the advisor.
- **Interior points: 10 P** (3.3: "ten per parameter"; the width-matched networks have about P parameters, e.g.
  105 at P = 100 and 4,965 at P = 4,900). They are the first ones in Omega of the scrambled Halton sequence of the
  collocation seed 42, from the LiL runs' generator. The deep network takes those of P = 3,025 (30,250), as 3.2
  says.
- **The points are shipped** (`data/addendum3/halton_seed42.npz`, 49,000 points, drawn on the laptop with SciPy
  1.17.0), as Packages 4 and 5 did. Every set is a prefix; a test checks the first 2,000 against a fresh draw.
- **The loss** is the mean squared interior residual plus 10 times the mean squared boundary residual, one mean
  over all boundary points, as 3.3 says. The residual has the sign of the LiL systems: -Lap u + 4 sinh(u) - rho.

**What 3.3 does not fix; built as below, and put to the advisor with the alternatives:**
- **How many boundary points.** Built: 15% of all points, as the other network problems (Bratu: 85% interior,
  15% boundary). That gives 176 at P = 100 and 8,647 at P = 4,900 (the user's decision of 19 November 2026). The
  alternative is the LiL runs' boundary set, 12 p points (120 at P = 100, 840 at P = 4,900). One field,
  `boundary_share`, switches it.
- **NiL-Q's inner cap.** Package 1 never ran Poisson-Boltzmann networks. Built: Bratu's schedule
  (`MAX_LBFGS_PER_QUASI_ITER`: 400 at p = 10 and 15, 300 otherwise). The same question arises for Burgers and BL
  at P = 2,500 and 4,900, sizes Package 1 never ran. There Package 1's code falls back to 300 (Burgers) and
  200 (BL), below its caps at its own largest sizes (750 at N = 25, 400 at N = 32).

**Check S4** (`a3_networks.s4_check`): the manufactured solution and its exact derivatives in place of the
network's, on the network's own points. The interior residual of `pde_function('pb')` minus rho, relative to rho,
is at most 1.65e-16 (largest value) and 3.4e-17 (2-norm) at every size: P = 100, 225, 400, 625, 2,500, 4,900 and
the deep network's 3,025. The limit is 1e-10. The boundary residual is exactly 0.

**Check S3 on Poisson-Boltzmann** (P = 100, seed 0): `fun . fun` equals the L-BFGS loss (relative difference 0),
and `jac` agrees with central differences to 1.2e-10 (worst column 7.6e-9).

**First runs** (laptop, P = 100, seed 0, safeguard 300 s; the start loss is 121.2 for all):

| method | exit | iterations | solver s | loss at exit |
|---|---|---|---|---|
| L-BFGS | `test` (`change`) | 8,641 | 24.6 | 6.9e-4 |
| NiL-Q, one optimizer | `test` (outer change), 15 linearizations, cap 400 | 5,243 | 14.6 | 1.9e-3 |
| NiL-Q, fresh optimizer | `test` (outer change), 15 linearizations | 5,601 | 14.7 | 2.1e-3 |
| Levenberg-Marquardt | `test` (`ftol`) | 636 Jacobians | 7.7 | 3.6e-3 |

---

## 2026-11-18 -- Package 5, Addendum 3, batch 2: MINPACK Levenberg-Marquardt for the networks, and check S3

**The driver** (`lilq.library_stopping.run_minpack_lm`, 2.4): `scipy.optimize.least_squares(fun, theta0, jac=jac,
method='lm', x_scale='jac')`, every other argument at its default. `fun` and `jac` are item 3's
`p2_8_lm_networks.Residual.vector` / `.jacobian` as float64 NumPy arrays (`a3_networks._numpy_pair`). A test checks
that the driver equals `least_squares` used directly: the same `x`, `nfev` and `njev`.
- **The clock** is read before every `fun` and `jac` evaluation (Section 4: "the closure (or `fun`) raises"). A
  budget or failure exit ends at the point of the last completed Jacobian evaluation. **A budget run can pass the
  safeguard by up to one iteration**, because MINPACK's QR runs between evaluations and cannot be interrupted.
  Burgers P = 2,500 on the laptop with a 240 s safeguard stopped at 297 s (74 s per iteration).
- **SciPy 1.17 evaluates `fun` and `jac` once at the start before MINPACK, and `jac` once more at the end.**
  These calls belong to the library call and stay on the clock. Our own counts (`evaluations`, `lm_jacobians`)
  include them, and `lm_nfev` / `lm_njev` are MINPACK's. `iterations` is the Jacobian count.
- **Building the residual is setup** (`setup_s`). `solver_s` is the `least_squares` call alone.
- **NumPy is imported inside the driver**, not at the top of `lilq.library_stopping`, so that `lilq.blas_threads`
  still loads first from any entry point.
- **SciPy's status 0** ("The maximum number of function evaluations is exceeded.") is recorded as exit `limit`,
  with the message, so it is not counted with the tolerance tests (statuses 1 to 4, exit `test`). Whether `max_nfev`
  stays at the default (100 times the number of parameters) is OPEN: see below.

**Check S3** (`a3_networks.s3_check`, and in every LM run's record as `s3_rel_diff`). At the start, `fun . fun`
is compared with the L-BFGS loss (relative, limit 1e-12). `jac` is compared with central differences of `fun`:
relative Frobenius norm, limit 1e-6, step `eps**(1/3) * max(1, |theta_j|)` for each parameter (truncation error
about 1e-11, rounding about 1e-11, both far below the limit). Laptop, seed 0:

| problem | P | parameters | fun . fun vs L-BFGS loss | jac vs central differences (worst column) |
|---|---|---|---|---|
| Burgers | 100 | 105 | 1.6e-16 | 2.2e-11 (3.4e-9) |
| BL | 64 | 67 | 1.9e-16 | 2.2e-10 (3.2e-9) |

Every LM run also records its own `fun . fun` against the L-BFGS loss at the start, off the clock (Burgers 25, 100,
625, 2,500 and BL 64, 1,024: all at most 2.3e-16). Poisson-Boltzmann's S3 comes with its networks (batch 3).

**What the first LM runs showed** (laptop, seed 0; the addendum's runs are on Grace):

| problem | P | exit | evaluations / Jacobians | solver s | loss at exit |
|---|---|---|---|---|---|
| Burgers | 25 | `limit` (status 0) | 3,700 / 3,586 | 21.9 | 7.3e-3 |
| Burgers | 100 | `limit` (status 0) | 10,500 / 9,694 | 133.8 | 6.8e-7 |
| BL | 64 | `test` (`ftol`, status 2) | 6,310 / 5,663 | 62.3 | 3.1e-5 |
| Burgers | 625 | `budget` at 240 s | 298 / 274 | 237 | 3.3e-9 |
| BL | 1,024 | `budget` at 240 s | 69 / 54 | 240 | 4.0e-4 |
| Burgers | 2,500 | `budget` at 240 s | 7 / 4 | 297 | 3.3 |

Time per Jacobian on the laptop: 0.9 s at P = 625, 4.5 s at P = 1,024 and 74 s at P = 2,500. The cost grows with
the cube of the size: MINPACK's own single-threaded QR. At P = 4,900 and on the deep network (3,021 parameters), a
run gets only a few iterations in 3,600 s, so those runs will very likely end at the safeguard. This goes into the
seed-0 estimate.

**`max_nfev`: the default, and the question goes to the advisor** (the user's decision, 19 November 2026). 2.4 says "All other arguments stay at their defaults", and SciPy's
default caps the evaluations at 100 times the number of parameters. 2.1 removes the caps for L-BFGS ("The only
safeguard is the clock"). Two of the three small runs ended at that cap, not at a tolerance.
The default is kept, as 2.4 says. The exits are labelled `limit` with SciPy's message, and the question goes into the
single message to the advisor before Grace. If he wants the cap lifted, the change is one argument
(`max_nfev`), made before any run.

---

## 2026-11-18 -- Package 5, Addendum 3, batch 1: the library-stopped network solvers (`lilq.library_stopping`, `experiments/a3_networks.py`)

**What the addendum asks** (Post-JCP/advisor/package5/Package5_Addendum_3_standard_stopping_tests.md, Sections 2 and 4):
each method ends by its library's own test, at default tolerances. The safeguard is 3,600 s from the starting data,
and a non-finite loss is a failure. No error is computed during a run.

**Decisions in this batch:**
- **Depth and width are config fields** (54fce13; the user's choice "Config fields"). `nn_hidden_layers` (default 2)
  and `nn_hidden_dim` (default `None`, meaning the published width rule) were added to the Burgers, BL and Bratu
  `OptConfig`s and read by `lilq.nn.network_shape`. The defaults build the published networks; the deep network of
  3.2 is `nn_hidden_layers=8, nn_hidden_dim=20` (3,021 parameters) at the points of P = 3,025. A config saved
  before the fields existed falls back to the defaults.
- **One loss for every solver** (b8fc01d): `lilq.solvers.weighted_loss` is the weighted loss of NiL-N's evaluate
  and of NiL-Q's full and linearized losses. Loss histories were bit-identical before and after on Burgers and BL
  NiL-N and NiL-Q.
- **One `step` call, the library's settings** (2.1): `ls.LBFGS_SETTINGS`. A test checks that the run equals
  `torch.optim.LBFGS` used directly, parameters and function-evaluation count included.
- **The line search is effectively uncapped. This differs from item 3 and it is the addendum's setting.**
  PyTorch 2.10 caps each strong-Wolfe search at `max_eval - current_evals` evaluations. Item 3's `max_eval=15`
  per one-iteration call gave 14; the addendum's `max_eval=10**9` gives no practical cap. A test shows the two
  forms take the same path (bit for bit) on a problem whose searches never needed 14 evaluations.
- **The exit's gradient is read with one more evaluation, off the clock.** PyTorch keeps no gradient of the
  point it stops at. `exit_state` evaluates the loss and gradient at the returned parameters after the clock
  stops, and names the test `gradient` if max|g| <= 1e-7, otherwise `change` (the addendum's two names; the
  "not a descent direction", step-size and loss-change tests are all `change`).
- **Budget and failure exits end at the smallest loss evaluated** (Section 4; the closure checks the clock before
  each evaluation). A non-finite loss stops the run at once: PyTorch's strong-Wolfe search cannot recover from
  one, since every comparison with NaN is false. For NiL-Q the budget exit is the outer iterate with the smallest
  nonlinear loss: the closure sees linearized losses, which do not compare across linearizations.
- **The clock** runs from the runner's start (the starting data): setup, pretraining, Adam and the solver.
  The record has `time_s` (all of it) and its parts: `setup_s`, `pretrain_s`, `solver_s`.
- **NiL-Q's inner cap is Package 1's, as its runner passes it** (2.3), i.e. `MAX_LBFGS_PER_QUASI[N]` from the
  paper setups (e.g. Burgers 250 at P = 100, 375 at P = 225; BL 100 at P = 64, 200 at P = 256), not the
  dataclass default of 100. A test checks it equals what Package 1's runner hands its solver.
- **The runner replaces only the solver** (`experiments/a3_networks.py`, as item 3's `p5_3_networks`). Each
  problem's own `run_nil_n` / `run_nil_q` builds the network, pretrains it, draws the points and sets the weights.
  Tests check that the replacement starts from Package 1's exact parameters and loss, with the same point count.

**NiL-Q, one optimizer per run (A) or one per linearization (B)** (the user's decision, 18 November: build A, B
available as `fresh=True`, the question goes to the advisor). The addendum says "one L-BFGS call as in 2.1 for each
linearized problem" but not whether the optimizer object, and so its curvature pairs, carries over. Package 1 and
item 3 kept one. On a small test problem A stopped early: the first pair after a relinearization mixes two
different objectives, the inner call made one iteration without progress, and the outer change test fired (loss
4.7e-4 against 2.3e-11 for B). On the real problems, one seed each, laptop CPU, safeguard 300 s, this did NOT
happen. Every run ended by the outer change test:

| problem | P | A: outer, loss at exit, solver s | B: outer, loss at exit, solver s | NiL-N L-BFGS: loss, solver s |
|---|---|---|---|---|
| Burgers | 100 | 31, 1.54e-4, 21.6 | 12, 1.63e-4, 7.9 | 1.28e-4, 11.3 |
| Burgers | 225 | 13, 4.4e-5, 16.3 | 8, 1.2e-4, 9.9 | 3.4e-5, 20.6 |
| BL | 64 | 29, 1.03e-3, 8.7 | 42, 1.41e-3, 10.2 | 5.9e-3, 3.2 |
| BL | 256 | 43, 2.8e-4, 39.8 | 16, 5.8e-4, 13.1 | 5.0e-4, 20.5 |

A ended at a lower loss in all four and took longer in three. The losses are the training losses, not errors.
The question to the advisor stands, with this table as the evidence.
**Superseded on 19 November 2026:** the updated addendum replaces this outer test with Algorithm 1's rule; the
comparison under the rule is in the entry "Addendum 3, updated".

**How to revisit:** `fresh=True` in `a3_networks.solve`; `ls.LBFGS_SETTINGS` holds the settings.

---

## 2026-11-18 -- Package 5, item 3: the assembly (`experiments/p5_assemble.py --item3-*`) and the table's headline

**What the assembly does with item 3** (commit a61de73; run at a61de73 with every Grace tarball and the
user's sacct rows for p5o, p5k and the four report jobs):
- **Six stages, each with its own records folder** (`package5_item3_<stage>/`: COMMIT, provenance,
  sacct, Slurm logs). The run folders go to `P5_3_cost/`, from the stage whose runs the table uses:
  - the LiL runs on the CPU and C3 from the CPU set (p5c, 0f74bdf);
  - the network runs on the CPU, C2 and C4 from the rerun (p5r, 3df7b7b);
  - every A100 run, the solo and gate runs and the pairing check from the A100 set (p5g, 1a88feb);
  - the three diagnostics (p5o, p5k, p5e) into `openmp/`, `openmp_kovasznay/`, `c4_diagnostic/`.
  The CPU set's network runs stay in its records folder, as the record of the cost check. They are
  not in the table.
- **Every run the table needs is there** (275), and every process record of those runs loaded the
  GCC module's OpenMP library (46 records).
- **The table is rebuilt from the histories and must equal each stage's own table** (the one its
  report job wrote on Grace): 50, 45 and 60 rows, all equal. 0 runs flagged.
- **C1 is run again at the assembly** against Package 1 (`package1_local/package1`), now also on the
  A100 runs: 90 runs, every difference 0.0 (the A100 runs against Package 1's GPU runs, bit for bit).
  The p5o runs are compared too: numpy first exact, torch first up to 0.37.
- **The diagnostics' summaries are rerun on the downloaded data** (C4 diagnostic: groups equal
  Grace's; Component A: against Package 1's A_calibration).
- **Items 1, 2, 4 and Addendum 2 are untouched:** a checksum of the results tree before and after
  shows only `su.csv`, `provenance.json`, `hardware.json` (first run only), `assembly_log.txt` and
  `DECISIONS_package5.md` changed outside item 3.
- **The assembly ends with an error code because item 3's C4 failed** (Bratu NiL-N +5.25%,
  Buckley-Leverett LM +18.1%). The failure is reported as it is, not rerun (Section 7).

**The table's headline is now the time with setup and pretraining** (`with_setup_s`), the advisor's
reply of 17 November ("Pretraining is on the clock for every method"). The optimizer's time is
given beside it in every cell ("optimizer only"), with its size when another size gives its smallest.
For the LiL methods on Buckley-Leverett, `setup_s` holds the system's build and the fit of the initial
profile together (0.015 to 0.50 s); the report says so, as the reply asks.

**SU:** item 3 3,785.0 (p5c 938.9, p5o 14.4, p5r 875.3, p5k 20.9, p5e 67.0, p5g 1,868.5); Package 5
3,938.5 of the 4,400 cap, 37 jobs.

**What is published for the checks** (the user's decisions of 18 November): the runs' histories and
records, not their per-iteration logs (1.4 GB). So that C1 and the Component A comparison can be
checked from the branch alone:
- `P5_3_cost/package1_reference/` holds the Package 1 files they read, in Package 1's own layout: the
  90 histories C1 compares against, and `A_calibration/full_cpu/{F1_18,F2_05}_s0..4/{log.csv,run.json}`
  (the run records' scratch path redacted). The rest of Package 1 stays for the release.
- Each C1 run folder holds `metrics_iterations_0_100.csv` (`C1_EXTRACT`): the header and rows 0 to
  100 of its `metrics.csv`, byte for byte (`write_c1_extract`). `c1` reads it when `metrics.csv` is
  absent; tested to give the same result.
- Checked on the published copy: C1 (90 runs), the OpenMP diagnostic's C1 (6 runs) and the
  Component A summary give exactly the assembled values.

**The report** (`results/package5/report_item3.md`) asks the advisor one question: whether the C4
diagnostic is enough for the two CPU pairs outside 5%, or C4 on the CPU should use the median of
several pairs (about 50 SU, not recommended).

---

## 2026-11-17 -- Package 5, item 3: the rerun's result, C4 on Buckley-Leverett LM, and the C4 diagnostic (stage p5e)

**The rerun (p5r)** passed the advisor's stop check: 874 SU (his line: 1,000), every job COMPLETED, no
process stopped, every process loaded the GCC module's OpenMP library. C1 18 of 18 against Package 1
(exact), 108 runs, C2 6 of 6. **C4 failed on two of six:**
- Bratu NiL-N +5.25% (within the ~7% spread the CPU set showed on Grace for that pair).
- **Buckley-Leverett LM +18.1%**: 28.17 s without the error log, 33.28 s with it, 213 iterations
  (the pilot's size on that node); the log's own 2.97 s is off the clock. In the CPU set (the wheel's
  library, 128 iterations) the same pair was +2.5%. The Buckley-Leverett NiL-N pair, the one the advisor
  asked about, timed three times as he asked: reported at the assembly with its spread.

The A100 set's LM runs log the error at every iteration, so if the off-clock log puts time on the clock
(a leak), it does so in every A100 LM run. **The user's decision (option 2):** hold the A100 set until
the cause is shown; then **"CPU + mechanism + A100"**, about 45 SU.

**The hypothesis** (not assumed; this tests it): between LM iterations the error evaluation runs off
the clock; the OpenMP threads idle through part of it, go to sleep (libgomp's default wait policy spins a
while, then sleeps), and the next on-clock step pays their wake-up, or the evaluation evicts the step's
data from cache. Either would depend on the library and the thread count.

**The diagnostic** (`experiments/p5_3_c4_diagnostic.py`; stage p5e, results/package5_item3_c4_diagnostic):
each process imports in its kind's order, records its OpenMP library and its environment, runs the
warm-up of the rerun's checks process (NiL-N, then LM), then times the Buckley-Leverett LM pair at P =
1,024 three times (`p5_3_networks.c2_c4(..., repeats=3)`, which now takes the folder to write into: one
per process). Kinds: `numpy` (the module's library, as the rerun), `torch` (the wheel's, as the CPU
set), `active` (the module's, with `OMP_WAIT_POLICY=ACTIVE` set by the job: the threads spin instead of
sleeping; every other process must run with it unset, checked before any import).
- **CPU** (p5e_cpu, timed-cpu, 1 h walltime): nine processes, three rounds, each kind once in each
  position (a Latin square, against drift over the job). Each pair is the rerun's length, 213
  iterations, so the times compare with the rerun's directly. 9 pairs per kind.
- **A100** (p5e_gpu, gpu-pair, 20 min): two processes side by side, one per A100, 24 threads each, the
  module's library: as the A100 set runs. The length from C4's pilot (about 30 s), as the A100 set's
  check would size it. 6 pairs.
- **Report** (p5e_report, afterany): the summary, then the tarball. 118 SU requested, about 60
  expected (a change from the 45 given to the user: the A100 part runs on a whole two-A100 node, 192
  SU/h, to match the A100 set's threads and pairing; one A100 with 8 cores would cost about 13 SU less
  but would not test the A100 set's layout).

**Decided before the job.** For each group, the median over its pairs of the signed relative difference
(with the log against without):
- **leaks** if the median is above 5% (C4's cutoff); **clean** if within 5%; more than 5% faster with
  the log is not foreseen and is reported to be explained.
- cpu numpy leaks, cpu torch clean: the leak depends on the library. Both leak: it leaks with either.
- cpu numpy clean: the rerun's +18% was not reproduced (reported as such, with the 9 pairs).
- cpu numpy leaks and cpu active clean: the threads going to sleep are the cause; active leaks too:
  not the sleeping threads.
- **The A100 set's gate is the A100 group alone:** both processes' 6 pairs present, each with the
  module's library and no wait policy, and clean: the A100 set goes (step 7 of the steps file).
  Leaks: stop; a fix is brought to the user before the A100 set. C2 (the log does not change the
  iterates) and the CPU groups are reported beside the gate, not part of it: C2 has not been run on
  CUDA before, and a GPU run that is not bit-for-bit repeatable would fail it without any leak.

**Differences from the rerun's process, stated:** the rerun's Buckley-Leverett checks process ran the
NiL-N pair three times (about 3 min) and LM's 10-iteration pilot before the LM pair; these processes go
from the warm-up to the LM pair. The CPU set's process (which passed) also ran NiL-N first, so that
history is common to the pass and the fail; leaving it out saves about 22 SU.

**The scan before the rehearsal** (the user's rule: before Grace, again after the rehearsals): torch's
threads are pinned through `lilq.utils` as in the rerun's process (`pin_torch`, OMP_NUM_THREADS: 48 on
the CPU node, 24 per process on the A100 node); `solve` sets float64; the kind's import order comes
first (`p5_3_openmp.start_process`), and the wait policy is checked before any import (libgomp reads it
at load). Found and changed: the summary first gated the A100 set on every group and on C2; now on the
A100 group alone (above).

**The laptop rehearsal** (code as committed in 1a88feb; BL LM at P = 1,024, the real lengths): the
torch kind 213 iterations, pairs +0.0%, -2.0%, -0.3%; the active kind (OMP_WAIT_POLICY=ACTIVE
recorded) -1.6%, +1.5%, +0.1%; CUDA (one GPU) 441 iterations from the pilot, -0.1%, -0.1%, +1.0%, **C2
passed on CUDA** (the first time it ran there). About 3.5 min per process. The summary said NO, as it
should on the laptop: Windows loads the wheel's library in either order, so the numpy kinds' library is
not the module's, and one GPU gives 3 of the 6 A100 pairs.

**The scan after the rehearsal:** a resubmitted job's process could leave an earlier attempt's
`result.json` beside its own new records if it stopped before writing its own; each process now removes
it first (tested). No CRLF in the changed files. Repo suite 1,058 passed; no-git bundle (1a88feb) 1,027;
WSL bash tests 39 of 39 in each of three modes.

**The result** (jobs 20590230/31/33, 18 November 2026; sha256 66097fcc...; 66 SU: CPU 40.9, A100 25.3).
Every process loaded its kind's library and wait policy; C2 passed in all 11, on CUDA too. As fixed
before the job: **cpu numpy clean (median -1.9%): the rerun's +18% was not reproduced**; cpu torch
clean (-1.4%); cpu active "faster with the log" (-6.1%); **A100 clean (-0.0%): the A100 set may go.**
What the numbers show (read after the verdicts, which stand as fixed):
- No leak with either library. The spread is the clock's: on the CPU node a run of the same 213
  iterations took 29.3 to 34.7 s with the module's library in this job, so the rerun's pair (28.17 s
  without, 33.28 s with) is one fast run and one ordinary one. A single pair on that node cannot
  resolve 5%: for the item 3 report.
- The wheel's library is about 65% slower on this pair (about 51 s against 31 s), as p5o found (+61%).
- The active kind's negative median comes from its first pair: in all three active processes the first
  run without the log took 41 to 51 s against about 31 s afterwards (only that kind shows it). Without
  log runs always go first, so a one-time cost lands on "without". Its other six pairs have a median
  near -1.5%. Not foreseen; reported as such.
- A100: five of six pairs within 0.3%. The +12.3% pair is a slow stretch on GPU 1 (with the log
  31.01 s), and the next run, without the log, was as slow (31.02 s): the node, not the log. It
  bears on the A100 set's pairing gate (5%), not on C4.

**The A100 set (p5g)** ran on bundle 1a88feb (jobs 20592822-25, 18 November 2026; sha256 825ab4b6...):
all four jobs COMPLETED, **1,866 SU** (expected about 2,270: preflight 5.6, Bratu 445.5, Burgers 758.5,
Buckley-Leverett 656.6). The failure, gate and library greps printed nothing. Pairing gates passed
(Buckley-Leverett +3.1%, Bratu +0.5%, Burgers +2.1%) and the report's pairing check too (+2.8%, -2.1%,
+1.8%). 108 network budget runs plus the 9 solo and gate runs, all at 1a88feb; 14 LiL-N L-BFGS runs;
24 hardware.json, all the module's OpenMP library; nothing flagged. Runs that stopped before the budget
stopped on an optimizer stall (11 of 108; the CPU rerun had 13). Package 5 so far: about 3,934 SU of
the 4,400 cap.

---

## 2026-11-17 -- Package 5, item 3: the advisor's reply to the cost check; C4's three timings; Component A's OpenMP library (stage p5k)

**The advisor's reply** (17 November 2026; `Post-JCP/Computational Package 5/Package5_Reply_to_item3_cost_check.md`):
- The rerun of all five CPU network jobs, then the A100 set. The cap of Package 5 is now 4,400 SU. If
  the rerun uses more than 1,000 SU, or a job fails, stop and tell him before the A100 set; otherwise go
  on without asking. The LiL runs, the protocol runs and their checks stay as they ran.
- Pretraining on the clock, for every method: the time to an error is from the starting data to the
  iterate, including what computes the starting point (a network's pretraining; the LiL methods'
  least-squares fit of the initial profile on Buckley-Leverett), excluding what is paid once per
  session (imports, device start-up, compilation, the warm-up run). Both columns kept.
- C4 on Buckley-Leverett NiL-N: rerun the pair; if again outside 5% either way, report both times and
  the spread of the three timings.
- For the release: the library check and the import order go in `REPRODUCE.md`, with the names and
  versions of the two OpenMP libraries.

**Pretraining on the clock: no code or runs needed.** `p5_3_table.py` already writes both columns:
`time_s` (the optimizer's clock) and `with_setup_s` (that plus `setup_s` and `pretrain_s`). Every
record's `setup_s` is per solve, measured after the warm-up, imports and device start-up (the drivers'
clocks start at the solve), so `with_setup_s` is his rule. For the LiL methods on Buckley-Leverett,
`setup_s` holds the system's construction and the initial-profile fit together (`p5_3_lil.Problem`),
not split: the report says so. CPU set values: up to 0.39 s at P = 1,024, against LiL-Q's 4.6 s
solve. The networks' `pretrain_s` is under 1 s everywhere. The assembly makes `with_setup_s` the
headline column.

**C4's three timings (the user's decision, 17 November 2026: three timings always).**
`p5_3_networks.c2_c4(..., repeats=N)` times the pair N times in all, the same length each time, and
records every timing (`timings`: both times and the signed difference, with the log against without),
their spread and how many fall outside 5%. The verdicts stay the first pair's, as fixed before.
`checks --c4-repeats nil_n=3`. In `p5r_checks` only Buckley-Leverett carries it. About 2 min more,
inside the job's walltime. Not chosen: repeating only after a failure (that reruns on a failure);
three timings for all six pairs (about 10 SU, more than asked).

**Component A's OpenMP library (the user's decision, 17 November 2026: measure it).** Package 1's
Component A processes imported torch first and loaded the wheel's library. Their CPU runs
(`A_calibration/full_cpu/`, the representatives F1_18 and F2_05, seeds 0-4, 3,600 s each) are timed
against LiL-Q's CPU runs, which loaded the module's (`kovasznay_comparison.py`). A budget run that is
slower per iteration reaches less in its hour, so the library could make the baselines look worse.
- `experiments/p5_3_openmp_kovasznay.py`, as p5o: three rounds, the two orders alternating, each
  process checking its library (`p5_3_openmp.start_process`, now shared by both drivers). Each process
  runs F1_18 (seed 0; 201 Adam iterations, then L-BFGS, 140 s) and F2_05 (seed 0; 90 s), on the CPU,
  as `component_a.run_one` runs them (`pin_torch` at `component_a`'s import; float64; `test_every=1`,
  test errors off the clock; `component_a.lm_args`, factored out of `run_one`).
- Measures: F1's seconds per Adam iteration (log rows 100 to 200), per L-BFGS iteration (second to last
  L-BFGS row), F2's seconds per evaluation (second to last row). The first row of each phase carries
  set-up and is left out.
- **Criteria, fixed before the job:** the library changes a measure if the medians over the rounds
  differ by more than 5% and the two orders' rounds do not overlap (p5o's). The torch-first runs
  reproduce Package 1's seed-0 run if the loss on every shared log row agrees within 1e-6 (C1's
  tolerance; F1 compares only its three Adam rows, F2 every LM step, so this checks the setting more
  weakly than C1 did: on the laptop the F1 rows agree with Grace's to 7.5e-13 even with another machine
  and library). The summary also gives Package 1's own values of the three measures (all five seeds,
  whole logs: Adam 0.327 s, L-BFGS 0.353 s per iteration, F2 5.86 s per evaluation, medians) and the
  thread counts (Package 1: 48).
- **What follows is not decided here.** If the library changes a measure, the effect on the Kovasznay
  CPU comparison is estimated from these numbers and put to the user before anything else. Rerunning
  the ten CPU runs would cost about 10 node-hours, about 480 SU: more than the cap leaves (below).
- Stage p5k (`results/package5_item3_openmp_kovasznay`; `p5k_openmp_kovasznay.slurm`, timed-cpu, 40
  min; `submit_p5_item3_openmp_kovasznay.sh`): 32 SU requested, about 22 expected. It runs beside the
  rerun. It is not part of the rerun's 1,000 SU line.

**The cap.** Used: 153.5 (items 1, 2, 4 and Addendum 2) + 938.3 (the CPU set) + about 15 (p5o) =
about 1,107. Left of 4,400: about 3,293. Expected: the rerun about 925, p5k about 22, the A100 set
about 2,270 = about 3,217, which leaves about 76.

**The Grace steps** (`Post-JCP/Grace_steps_item3_rerun_and_gpu.md`): p5r and p5k first; dry runs of
all three stages before; then the check of his stop rule (the rerun's `report_log.txt` total, the logs'
failure lines, every job `COMPLETED`); only then p5g.

**Tests:** `tests/test_p5_3_openmp_kovasznay.py` (the measures; a whole process with small networks;
the check stops before any run; the summary's criteria, reproduction, Package 1 values and threads; a
missing order or reference); `tests/test_p5_3_networks.py` (the repeats keep the first pair's verdicts
and record six timed solves; `--c4-repeats` reaches its method only and rejects bad values);
`tests/test_p5_submission.py` (p5k's job, wiring, dry run and submission; p5r's checks job with the
repeats on Buckley-Leverett NiL-N only; the checks loops expanded per job).
- One failure in 13 runs of the new tests, explained before going on: the whole-process test gave F1 an
  8 s budget; with the rehearsal loading the laptop, Adam ran at 0.038 s per iteration instead of
  0.022, so its 201 iterations used 7.7 s and L-BFGS logged too few rows to measure (the failing
  assertion: the L-BFGS value empty). The test now ends F1 by one L-BFGS call
  (`F1_MAX_LBFGS_CALLS`, None on Grace; `f1_train`'s test cap) under a 300 s budget, so its rows no
  longer depend on the load; 3 of 3 passes with the rehearsal running.

**The laptop rehearsal** (bundle at decae59; the check run with 'torch' in p5r_checks, as before):
- p5r_checks rc 0 (513 s). C2 6 of 6. The Buckley-Leverett NiL-N pair three times: C4 1.2%, the
  timings -1.2%, +0.04%, -1.3% (spread 1.4%).
- **C4 5 of 6: Buckley-Leverett LM at 7.9% (with the log 32.0 s, without 29.7 s).** Cause shown, not
  assumed: the same pair three times on the laptop at this commit (`c2_c4(..., repeats=3)`) gave
  -0.7%, +0.6%, -0.4%, every run 28.9 to 29.8 s. The 32.0 s run was a slow stretch of the laptop;
  the log puts no time on the clock (its 1.5 to 1.7 s are off it). On Grace the CPU set's pair was
  +2.5%.
- p5k as written, rc 0 (745 s): the three numpy-first processes stopped at the check (Windows loads
  the wheel's library in either order), the three torch-first ones ran (16 threads on the laptop;
  Package 1's runs: 48); their losses match Package 1's Grace runs within 1.6e-8 (F2) and 1.5e-12
  (F1); the tarball written. An earlier run without the check (bundle de4df64): all six processes;
  with one library on both sides the medians differed by 7 to 8% (laptop noise) but the rounds
  overlapped, so the criterion says no change, as it should.
- Repo suite 1,037 passed; no-git 1,006; WSL bash tests 37 of 37 in each of three modes.

**The scan after the rehearsal** (the user's rule: before Grace, again after the rehearsals), over the
code changed since bundle 03bd5ab:
- **Found and fixed:** `component_a.py` had been saved with CRLF line endings by an edit (the repo is
  LF), so the bundle carried a whole-file rewrite for a 16-line change. Python reads both the same;
  converted back, and the diff against 03bd5ab is the 16 lines again. Earlier in this round (before the
  rehearsal): p5k's provenance was written before `pin_torch` (now after); the summary had no thread
  check (now both runs' and Package 1's); a missing Package 1 reference crashed the summary (now
  reported).
- **Implicit state looked at, none acting:** the C4 repeats build a fresh seed-0 network each time
  (C2 shows the solves are deterministic); they run after the first pair, so warmer, which affects only
  the spread beside the fixed verdict; an interrupted checks job leaves no `result.json` and reruns the
  pair whole. The default `repeats=1` path is the old code, so the budget jobs of p5r and p5g are
  unchanged. In p5k each process imports in its own order before anything else, then
  `component_a` (`pin_torch`: OMP_NUM_THREADS, 48 on a whole node, as Package 1); F1 sets its dtype
  per run and F2 sets float64 after F1 has run; each run seeds itself; F2 runs second in its process
  (in Package 1 it ran first in its own), the same for both orders, so it does not bias the
  comparison. A process that fails its check is caught by `until_end`, the job goes on, and the
  summary says "not measured" for that order (p5o's design).
- **Native libraries:** every Grace process checks its OpenMP library itself (p5r, p5g: 'module';
  p5k: the one its first import should give).

**The p5k result** (job 20581996 on 17 November 2026, bundle 3df7b7b; tarball sha256 688e646c...,
matches Grace; sacct: COMPLETED, 26 min 9 s on 48 cores = 20.9 SU, expected about 22; no 'STOPPED OR
FAILED' or 'NOT RUN' in its log. The report ran inside the job and left it out, so the row is the
user's sacct, as for p5o). Every process loaded the library its first import should give; 48 threads in every
run, as Package 1. Judged by the criteria fixed before the job:
- **F1: the library changes it, and the module's library is the slower one.** Seconds per Adam
  iteration, medians over the three rounds: wheel's 0.336, module's 0.458 (wheel/module 0.73); per
  L-BFGS iteration 0.360 against 0.450 (0.80). The rounds do not overlap. The torch-first values are
  Package 1's own (0.327 and 0.353, all five seeds), within 3%.
- **F2: no change beyond the cutoff** (seconds per evaluation, wheel/module 0.89, the rounds overlap).
- **So Package 1's Kovasznay CPU baselines ran with the faster library for F1.** LiL-Q's CPU times
  (Part B) loaded the module's. Under the module's library F1 would have been about 25 to 36% slower
  per iteration. The mixed libraries favour the baselines, so the same-hardware comparison is, if
  anything, conservative for LiL-Q. Rerunning them under the module's library would only slow the
  baselines down (about 480 SU, more than the cap leaves). What to tell the advisor: put to the user.
- **The reproduction check fails on its letter, cause shown.** Its rule compares every log row that
  Package 1's seed-0 run also has. In rounds 0 and 2 of torch first, F2's time ran out inside step 10;
  that row is the rejected try (accepted 0), logged with the step-9 loss under iteration 10, while
  Package 1's row 10 is the accepted step (13% apart). On every accepted step the torch-first F2 losses
  equal Package 1's exactly (0.0), and F1's Adam rows too (0.0). The numpy-first runs differ from
  Package 1 by up to 1e-12 (F1) and 4e-7 (F2): the library changes the round-off, as in item 3. The
  rule should have left out rows with accepted 0; not changed after the job, reported as is.
- **F2's measure is weaker than F1's.** Its seconds per evaluation are not constant over a run:
  Package 1's whole-log value (5.86) mixes cheap rejected tries late in the run, so it cannot be set
  beside these 90 s runs. Per accepted step over rows 2 to 8 (not a criterion, for the record): wheel
  9.34, module 10.50 (the rounds overlap), Package 1 10.97 (five seeds, same rows). So this job's F2
  was about 15% faster than Package 1's own runs with the same library: F2 ran second in a process
  that had run F1, where Package 1's F2 ran first in its own. The same for both orders, so the
  comparison stands; its absolute values do not reproduce Package 1's.

---

## 2026-11-17 -- Package 5, item 3: the diagnostic's result; numpy first, the OpenMP library check, and the CPU network runs again (stage p5r)

**The diagnostic** (job on 17 November, about 18 min, about 15 SU; tarball sha256 5aa68002...). Every
process loaded the library its first import should give. Judged by the criteria fixed before the job
(the entry below):
- **The library is the cause of C1's failure.** With numpy first, the three C1 runs (NiL-N, seed 0, each
  problem's largest size) equal Package 1's losses over iterations 0 to 100 exactly (difference 0.0).
  With torch first, they equal the CPU set's runs exactly.
- **It changes the timing on Buckley-Leverett, not on Bratu.** The median time per iteration over the
  three rounds, wheel's library against the module's: Bratu P = 225, NiL-N +3.9% and LM +1.0% (under
  the 5% cutoff); Buckley-Leverett P = 1,024, NiL-N +73.5% and LM +60.6% (over it; the rounds do not
  overlap). Burgers was not in the diagnostic.

**Decided (the user, 17 November 2026):** the network runs import numpy first, every Grace job checks
the library, and the CPU set's five network jobs run again, with checks C2 and C4 for the networks:
about 925 SU expected (the CPU set's own SU less its LiL runs), 1,128 requested. The A100 set gets the
same order and check. Both wait for the advisor's approval in the item 3 cost check
(`Post-JCP/Package5_item3_cost_check.md`): item 3 then costs about 4,150 SU against the 3,146 left in
his cap.
- **The CPU set stays as it ran** (`results/package5_item3_cpu`, its scripts unchanged). Its LiL runs
  loaded the module's library (`p5_3_lil.py` imports numpy first) and are kept; its network runs and
  their C2/C4 are replaced by stage p5r's at the assembly.
- **Not chosen:** rerunning only Buckley-Leverett (Burgers was not measured), or keeping Bratu (within
  5%, saves about 220 SU, but its C1 stays failed and the table would mix two libraries). The second is
  offered to the advisor as the cheaper alternative.

**The code.**
- `p5_3_networks.py` imports numpy before torch, as Package 1's `four_method_tables.py` and `p5_3_lil.py`.
- `lilq.provenance`: `openmp_libraries`, `openmp_library_kind` ('torch' if the wheel's library is
  loaded, 'module' if only another), `require_openmp(kind)`, which stops the process (SystemExit,
  "OPENMP LIBRARY CHECK FAILED") otherwise. `p5_3_openmp.py` uses them instead of its own copies.
- `--require-openmp {module,torch}` on `p5_3_networks.py run | solo | checks` and `p5_3_lil.py run`:
  the check before any run or record.
- In the job scripts of p5r and p5g (`OPENMP_CHECK`, `_generate_jobs.py`): before the first run of every
  job, each driver is imported in a fresh process and `require_openmp('module')` must pass, or the job
  ends (`set -e`). In the preflights this stops the whole stage (afterok). Every driver call also
  carries `--require-openmp module`. The check runs in each process because the library is chosen
  per process, by its first import.
- On the laptop (Windows) both orders load the wheel's library (numpy's wheel brings no OpenMP), so the
  laptop rehearsal runs the check with 'torch' in place of 'module'.

**Stage p5r** (`results/package5_item3_cpu_rerun`, its own commit lock; `submit_p5_item3_rerun.sh`):
the preflight (cpu: the library, the inputs, the test suite); then on whole CPU nodes the checks job
(C2/C4 for NiL-N and LM) and the five budget jobs in the CPU set's parts, network runs only; then the
report (afterany). Walltimes from the same model as p5c.

**Tests:** `tests/test_p5_3_openmp.py` (the classification; `require_openmp` on each library; a driver
with `--require-openmp` stops before any record; in a fresh process, numpy is loaded before torch by
every item 3 entry point: the two drivers, the table, `p4_checks.py`, `lilq.provenance`; with the old
order the networks case fails); `tests/test_p5_submission.py` (p5r's runs, records, classes,
walltimes, SU requested, dry run and chain; the check in every p5r and p5g job before its first run;
p5c's scripts without it).

**The scans before each hand-off** now also diff the OpenMP and BLAS libraries in the rehearsal's
`hardware.json` against the reference package's.

**The laptop rehearsal** (bundle at 710f49c; 5 s budgets, one GPU; the check run with 'torch', since
the laptop loads the wheel's library in either order):
- p5r: every job rc 0; 108 network runs; the resubmitted job skipped its 18 runs; the tarball written.
- p5g: the pair jobs rc 0 (108 network and 14 LiL runs); the gate stopped the BL job as written (one
  GPU); the tarball written.
- Run as written (with 'module'), the check stopped p5r_bl_b and the p5g preflight before any run
  ("OPENMP LIBRARY CHECK FAILED").
- C2 6 of 6. **C4 5 of 6: Bratu NiL-N at 5.4%.** Cause shown, not assumed: the same pair repeated three
  times on the laptop at this commit gave +3.3%, -2.5% and +2.4%. Both signs, and the run without the
  log alone ranged 33.9 to 34.8 s, against 35.9 s in the rehearsal. So it is the laptop's clock spread
  during a slow stretch. On Grace the same pair gave 1.6% (CPU set).
- Repo suite 1,028 passed; no-git 997; WSL bash tests 35 of 35 in each of three modes.

**The first such diff, over every Grace record** (`hardware.json`, grouped by loaded libraries and
versions):
- Every record has the same BLAS (FlexiBLAS 3.4.4 over OpenBLAS 0.3.27, the GCC 13.3.0 modules) and the
  same numpy 1.26.4, scipy 1.13.1 and torch 2.10.0+cu126. Only the OpenMP library differs.
- Package 1: Parts B (the four-method runs among them) and C loaded the module's library (313 records).
  **Component A, the Kovasznay calibration, loaded the torch wheel's (116 records: screening 48, full
  45, full_cpu 20, float32 2, checks 1).** These are the tuned network baselines, timed against LiL-Q;
  the 20 `full_cpu` records are CPU runs. How much the library changed their CPU times is not known
  (in item 3 it was +1 to +4% on Bratu and +61 to +74% on Buckley-Leverett). Open; put to the user.
- Packages 2 to 5 on Grace: the module's library in every record. The only others are laptop previews
  (Windows) and laptop assembly records with no OpenMP library.
- The CPU set: the LiL processes loaded the module's library, the network processes the wheel's.

---

## 2026-11-17 -- Package 5, item 3: the CPU set's checks, C1's failure, and the OpenMP library diagnostic (stage p5o)

**The CPU set** (bundle 0f74bdf, jobs 20564295-20564302). All seven compute jobs completed, about
938 SU used against about 1,110 expected. There are 108 network runs, 14 LiL-N L-BFGS budget runs
and 31 protocol runs, all with `timing_matches`. No job was stopped early.
- C2: 6 of 6 pass.
- C3 (LiL-Q on Burgers against Package 4): 7 of 7 pass, to 1e-11 or better, with every rule step equal.
- C4: 5 of 6 pass. BL NiL-N failed at 5.9%: the run *with* the error log was the faster one, which the
  log cannot cause. It is reported and not rerun.
- **C1 failed on 15 of the 18 runs it compares** (cutoff 1e-6, fixed on 15 November and not moved).
  - The losses agree to round-off at first (about 1e-16 at iterations 0 to 10). The gap then grows
    about tenfold every few iterations: about 1e-12 by iteration 20, 1e-8 by 50, and 1e-4 to 0.66 by
    100.
  - BL differs by 2e-9 already at iteration 0, through its pretraining.
  - This is the same algorithm from the same start, with arithmetic that differs in the last digit
    from the first step.
- `p5_3_networks.py c1` (`c1_all`) now runs C1 on every run that has a Package 1 counterpart; it was
  added at this assembly.

**The likely cause, missed by the three implicit-state reviews: which OpenMP library a process loads.**
- `p5_3_networks.py` imports torch before numpy, so its processes loaded the PyTorch wheel's own
  OpenMP library (`torch/lib/libgomp.so.1`).
- Package 1's four-method runs (`four_method_tables.py`, numpy first) loaded the GCC module's
  (`GCCcore/13.3.0/lib64/libgomp.so.1.0.0`). So did every Grace job recorded since, including the LiL
  driver of this item, which imports numpy first.
- The thread counts were the same (48, one pool). The reviews checked counts, not libraries.
- If the two libraries also differ in speed, the network times are not on Package 1's footing, nor
  on the LiL runs'.

**The diagnostic** (the user's decision, 17 November 2026): stage p5o, `results/package5_item3_openmp`
under its own commit lock. It is one timed-cpu job, 30 min, 24 SU requested and about 16 expected.
- Six processes of `experiments/p5_3_openmp.py`, three rounds, alternating which package is imported
  first.
- Each process checks which library it loaded and stops if it is not the expected one
  (`--require-library`).
- In round 0, the C1 runs: NiL-N, seed 0, at each problem's largest size, 110 iterations.
- In every round, NiL-N and LM at Bratu P = 225 and BL P = 1,024, 30 s each, without the error log.

**Decided before the job:**
- The library is the cause if the numpy-first C1 runs pass C1 against Package 1 and the torch-first
  ones reproduce the CPU set's own runs (C1's comparison, against those runs).
- The library changes a method's timing on a problem if the medians over the rounds of the time per
  iteration differ by more than 5% (C4's and the pairing cutoff) and the two orders' rounds do not
  overlap.
- What follows from each outcome (keep the CPU set or rerun its network jobs; the import order of the
  A100 set) is the user's decision, with these numbers. The A100 set and the cost-check memo wait
  for it.

---

## 2026-11-16 -- Package 5, item 3: the job layout (batch 5; stages p5c and p5g)

**Two stages**, each with its own results folder under its own commit lock: `p5c`, the CPU set
(`results/package5_item3_cpu`), and `p5g`, the A100 set (`results/package5_item3_gpu`). The A100 set is
submitted only after the cost check has told the advisor its class and cost (his rule 3).

**The CPU set** (`submit_p5_item3_cpu.sh`, 8 jobs):
- `p5c_preflight` (cpu): the three references, the test suite. The others wait for it.
- `p5c_protocol` (timed-cpu): LiL-Q, `trf` and the square collocation by the usual protocol on the three
  problems, then C2 and C4 (NiL-N and LM at the largest size, about 30 s each; see the review below).
- Five budget jobs (timed-cpu, 48 threads, one run at a time): `p5c_bratu` (27 network runs and LiL-N
  L-BFGS at the 3 sizes), `p5c_burgers_a` / `_b` (23 + 3, 22 + 4), `p5c_bl_a` / `_b` (18 + 2 each). The
  network runs are split round robin (`--part i/n`) over the list sorted by size, so each job gets about
  the same mix of sizes, methods and seeds.
- `p5c_report` (afterany): the time-to-error table, then the tarball.

**The A100 set** (`submit_p5_item3_gpu.sh`, 5 jobs):
- `p5g_preflight` (shared-gpu, one A100): the references, and the item 3 tests with CUDA visible (the torch
  residuals and the off-clock timer on the GPU; the CPU preflight skips them).
- One `gpu-pair` job per problem (both A100s, 48 cores, 360 GB, 192 SU/h): first stops unless it sees two
  GPUs. Then two processes side by side, process i on GPU i (`CUDA_VISIBLE_DEVICES`), 24 threads each,
  network part i/2 and then its share of the LiL-N L-BFGS sizes.
- **The solo check** (the plan's paired-against-solo check): per problem, NiL-N seed 0 at the largest size
  (the run with the most work on the GPU), run alone for 60 s before the pair starts, on the GPU its paired
  run uses. The report compares the clock at the last iteration both logged; within 5% (cutoff set before
  any run). Three solo runs cost about 15 SU.
- **No CPU pinning.** Each process has 24 threads and the operating system places them. If the pairing
  check fails, binding each process to its GPU's socket is the first thing to try.
- `p5g_report` (afterany): the pairing check, the table, the tarball.

**Every process has its own tag** (`--tag`, e.g. `cpu-burgers-a`, `gpu-bl-1`): it names the process's
warm-up and provenance records and is kept in each `run.json`, so no two processes write the same file.
Each run's folder is fixed by problem, size, method, seed and device, and the tests check that every run
is in exactly one job per stage.

**Plan changes (flagged to the user):**
- **C1 and C3 run at the assembly on the laptop**, not on Grace. C1 compares with the Package 1 histories
  and C3 with the delivered Package 4 logs, which are not on Grace. Items 1, 2 and 4 did the same.
- **Report steps under their own time limits** (table 10 min, tarball 15 min, pairing 5 min): the
  weakness found in Addendum 2's lost hour.

**Walltimes and cost, from a laptop probe** (16 November 2026, 30 s budgets at each problem's largest
size, CPU and CUDA). The error log is off the clock but not off the walltime:
- LM logs the error at every iteration: 7 to 21% of the budget (Bratu 21% CPU / 15% CUDA, Burgers
  12% / 11%, BL 7% / 5%).
- The L-BFGS methods log every 10 iterations: under 2%. Pretraining is under 2 s.
- Each run is costed at 600 s x (1 + its share, rounded up: 0.22, 0.13, 0.08; 0.02) + 30 s fixed, and
  LiL-N L-BFGS as a full budget run. Walltime = expected x 1.10, rounded up to 15 min.
- **CPU set: 1,260 SU requested, about 1,110 expected. A100 set: 2,535 requested, about 2,220 expected.**
  Both are upper bounds: LiL-N L-BFGS stalls early at the small sizes, and the fixed part was 2 to 5 s on
  the laptop. Against the plan's 1,070 and 2,040, the difference is the LM error log. With both sets, the
  upper bound is about 3,330 against the 3,177 left in the advisor's cap. The cost check gives him the
  A100 figure after the CPU set has run, when its real charge is known.
- The probe's BL NiL-N CUDA run took 1,498 s for a 30 s budget: the laptop slept from 19:34:58 to
  19:59:22 (Windows Kernel-Power events 42 and 107) during one iteration. Not the code: the budget is
  checked after each iteration, and an iteration cannot be interrupted.

**The second review for implicit state and missed bugs** (the user's request, after the rehearsal):
- Fixed: `pairing()` stopped the report if a solo or paired run had been cut before its `run.json`; such
  a row now has no verdict and says why. Each row also records both runs' evaluation counts at the
  compared iteration, so a different iterate path is visible.
- Fixed, a missed plan item: C2 and C4 were still 300 NiL-N and 30 LM iterations (2 to 10 s), not the
  "tens of seconds" the 15 November entry asked for. Fixed counts did not work either: in the rehearsal
  1,000 NiL-N iterations took 5 to 7 s on the laptop (the probe's rates had predicted 17 to 33 s), and C4
  failed on two such runs (12.8% and 5.7%; one overlapped a test run). **Both runs now have the count
  that takes about 30 s at the rate of an untimed pilot on the same node** (NiL-N 100 iterations, LM 10).
  The 5% cutoff is unchanged. A wall-clock budget for the first run was rejected: it can end an LM
  iteration in the middle of its rejected steps, so a run capped at the same count would not repeat it.
  With the pilot, the laptop's six C2/C4 runs took 27 to 36 s; C2 passed in all six, C4 in four (Bratu LM
  +7.7%, Burgers NiL-N +8.2%). Repeated three times each on a quiet laptop, those two gave -2.9, +2.6,
  -2.8% and +0.6, +0.3, -0.8%: noise on the laptop, not a cost of the log that the clock misses. On
  Grace C4 is one run per method and problem, as planned; a failure is reported, never rerun to a pass.
- Fixed: the pair jobs wrote `hardware.json` before setting their 24 threads.
- **The rehearsal** (laptop, 5 s budgets, both stages, every job script's own body): every job ended
  with rc 0; 108 network and 14 LiL-N L-BFGS runs per device, each in one job; one warm-up and one
  provenance record per process; the 31 protocol runs all timed with `timing_matches`; tables with no
  run flagged; both tarballs (12.6 and 3.2 MB at 5 s budgets). The pairing check failed (paired runs
  70 to 124% slower) because both processes shared the laptop's one GPU: the check tells the cases
  apart, and the evaluation counts at the compared iterations were equal (the same path).
- Checked, by design: each run calls `set_seed` and draws its collocation set from its own seed, and the
  weights are built on the CPU, so a run's result does not depend on the runs before it in its process
  (the parts give each process a different sequence). The network driver sets torch's default dtype to
  float64 for the whole process, as P2-8 and the four-method runs do; every run in it wants float64.
- Checked: the table reads `networks/*_P*/*/run.json`, so the solo runs under `checks/` never enter it.

**The third review: implicit state in everything the CPU set touches** (the user's request, "I don't have
SUs to waste"). Read: the job scripts, `env.sh`, the resource classes, `lilq/blas_threads.py`, both
drivers, P2-8's `setup` and `lm`, the four-method runners and the solver path.
- Fixed, the costliest: **a resubmitted job ran every run again.** Nothing looked at what `$PKG`
  already held, so a job resubmitted after a node failure 4 h in would have repeated 4 h of runs
  (about 190 SU on a whole CPU node). Each driver now skips a run whose `run.json` is from this commit
  with the same settings (`finished()`: the networks' budget; LiL-N L-BFGS's budget; the protocol runs'
  timed/untimed). It skips the warm-up when nothing is left. A run stopped part way has no `run.json`,
  because it is written last, so it runs again from the start. C2 and C4 skip a `result.json` of this
  commit. This is the rule `experiments/component_a.py` already uses.
- Fixed: a resubmitted job overwrote the first job's `hardware.json`, the record of the node its
  finished runs ran on. `lilq.provenance.job_dir` now writes a second job's record beside the first
  (`<name>_job<SLURM_JOB_ID>`), in both drivers and in `p4_checks.py provenance`. Every `run.json` and
  C2/C4 result records its `slurm_job_id`, so each run points to its node.
- Fixed, wording: the item 3 jobs' `until_end` comment said a stop keeps every iterate. That is true of
  items 1 and 2's drivers, but not of these, which write a run's files when it ends. The item 3 jobs now
  say that a stop keeps only the finished runs. The scripts of items 1, 2 and Addendum 2, which have
  run, are unchanged.
- Checked, by design: threads. `env.sh` sets OMP/OPENBLAS/MKL to `SLURM_CPUS_PER_TASK` (48 on a
  timed-cpu node) before Python starts. `lilq.utils` sets torch's threads to the same count, and every
  `run.json` records both (`thread_env`, `torch_threads`).
- Checked, by design: the budget is training time with the error log off the clock, in both L-BFGS
  (`RunProbe`) and LM (`lm`'s `excluded`). LM checks it after each iteration and inside the rejected
  steps. One LM iteration at the largest sizes took 0.06 to 0.25 s on the laptop, so a run overshoots
  600 s by well under the walltime model's 30 s fixed allowance.
- Checked, by design: no file is written outside `$PKG`. The warm-up's scratch log is under `$PKG`,
  named per tag, and deleted afterwards. The four-method runners and the solver path write nothing.
  Matplotlib is not used.
- Checked, by design: C2 compares bit for bit. Grace has reproduced runs bit for bit across jobs before
  (entry of 2026-10-05, Package 2 Stage 2, check C8). A failure is reported, never
  rerun.
- Checked: the preflight (class `cpu`, 24 cores, 32 GB) ran Package 4's suite in 10 min 33 s. The suite
  takes 10.5 min on the laptop now, inside the 30 min walltime.
- To resubmit one job after a failure: `LILQ_WAVE=p5c bash scripts/cluster/sbatch.sh <job>.slurm`, then the
  report job again. The commit lock refuses a different bundle.
- The CPU set was submitted on 17 November 2026 from bundle 0f74bdf (jobs 20564295-20564302).

**The pairing gate (the user's decision, 16 November 2026).** Before, the paired-against-solo check
ran only in the report, after all three A100 jobs. A failure would have been found after about
2,220 SU, with every A100 time in the table biased. Now each pair job checks first:
- **How.** After the solo check, the same run (NiL-N, seed 0, largest size, 60 s) runs on both GPUs at
  once (`solo --gate 0` and `--gate 1`). `p5_3_networks.py gate` compares the run on the solo's GPU with
  the solo by `compare_clocks`, which the report's `pairing` now shares: the clock at the last
  iteration both logged, within 5% either way. The cutoff is the plan's (`PAIR_RTOL`), not a new one.
- **The job goes on only if `passed` is True.** It stops before any budget run (exit 1) if the clock
  is off by more than 5%, or if there is no verdict: a gate run that did not finish (the run on the
  other GPU is the load, so it must finish too), or a record from an earlier job (each record's
  `slurm_job_id` must be this job's). The report still runs (afterany) and packs what there is.
- **Recorded:** `checks/gate_<bench>.json` with both clocks, the evaluation counts and
  `overlap_fraction`. That is the share of the judged run's solve during which the other GPU was
  solving too, from the solve windows (`solver_window_epoch_s`, now in every network `run.json`). It
  is recorded, not judged.
- **Cost:** `GATE_EXTRA_S` = 300 s per job in the walltime model. Bratu's walltime goes from 3:15 to
  3:30; the other two are unchanged after rounding. The A100 set is now 2,583 SU requested and about
  2,270 expected, up from 2,535 and 2,220. The model counts 5 min per job; the gate itself should take
  about 2 (warm-up, pretraining, 60 s). If the gate fails, a job costs about 5 min (about 16 SU)
  instead of 3 to 5 h.
- **Rehearsal** (laptop, `rehearse_item3_v2.sh`; solo and gate at their 60 s, budget runs at 5 s):
  - With the gate as written, `p5g_bl` stopped before its budget runs, rc 1. On one GPU the two gate
    runs share it, so the clock was +107%, with an overlap of 0.999: the stop works.
  - With the stop made non-fatal, all three pair jobs and the report ended with rc 0.
  - The CPU stage, rehearsed on bundle 0f74bdf itself, ended with rc 0 in every job. A resubmitted
    `p5c_bl_a` took 9 s and `p5c_protocol` 22 s, every run and C2/C4 result skipped as held.
- **Scan after the rehearsal:**
  - The gate and solo folders are under `networks/checks/`, which the table's glob
    (`networks/*_P*/*/run.json`) and `pairing`'s (`checks/solo_*`) do not reach.
  - Both gate processes exit before the pair starts, so their GPU memory is free.
  - `until_end` hides a gate run's failure, but the missing record then gives no verdict, and the job
    stops.
  - The gate command has its own 5 min `timeout`.
  - On a resubmission the solo and gate runs are redone on the new node; the job-id check refuses
    the old records.

---

## 2026-11-16 -- Package 5, Addendum 2: the Grace run, a lost hour, and the assembly (`experiments/p5_assemble.py --a2`)

**The first job (20549881, node c224, 11:27-12:28) produced nothing.** All six processes were stopped by
the 55-minute guard (exit 124) and none created its run folder. The job used 26 s of CPU in all, and
2.2 GB at most for the six. So they were idle right after starting, not computing. The same start takes
8 s on the laptop with Grace's own item 1 files (7.8 GiB peak). It ran on the day Grace's Slurm was
timing out. A login-node check after the outage read the five input files in 80 s wall-clock for
3.6 s of CPU, and in 7.7 s at the next try. **Reading: a stall of the scratch filesystem, not the
code.** It cost 24.5 SU (the full hour). The second job (20553982, node c119, the same bundle and
lock) ran in 954 s: every part done, K1 and K2 pass with zero difference.
- Weakness found: the summary and the tarball steps of the job script have no time guard, so a stall
  there also ends without a tarball. Item 3's jobs get one; the Addendum 2 script is not changed (its
  rerun used the bundle as is).

**The assembly** (`--a2 <extracted>/package5_a2 [--a2-logs <job log>]`), as items 1, 2 and 4:
- The 18 runs, `terminal.csv`, `stretches.csv`, the checks and K1's runs go to `P5_A2_initial_profile/`,
  the advisor's Section 6 path. The stage's own records (`COMMIT`, `provenance/a2`, `slurm_logs`,
  `sacct.txt`, `su_per_job.csv`) go to `package5_a2/`. The second job's log is added there: the
  tarball is written before its own job ends.
- Every run must have `run.json`, `iterations.csv`, `betas.npy`, `errors_by_iterate.csv` and
  `updates_by_iterate.csv`, or the assembly stops.
- The summary is rerun on Grace's stored iterates. Its tables and JSON files must equal Grace's within
  1e-8 relative but delta_P's (round-off, recorded in `package5_a2_rerun_differences.json`), or the
  assembly stops. Grace's are kept. K1 and K2 (Grace's verdicts) join the exit code.
- Section 3a's update histories are written at the assembly (they are post-processing of delivered
  coefficients). They match the advisor's two hand values to the figures he quoted.
- Both Addendum 2 jobs go into `su.csv` through `--sacct-extra`, the lost hour included.

**The delivered packages the assembly reads (found at this assembly).** The 14 November assembly was
given Grace's raw trees for Packages 2, 3 and 4 (`.../grace/...`). This one is given the delivered
folders (`package2_results`, `package3_results`, `package4_results`). Every Grace table, `checks.json`
and C1 to C3 come out the same either way. One file differs:
`P3_1_beltrami_certified/beside_delivered.csv`, whose ratios use the delivered delta_P of each field.
Package 3's delivered pressure delta_P is the value re-evaluated after the advisor's reply of
10 October (`delta_P_reevaluated.json`, 1e-4 to 2e-4 below Grace's first value). Grace's raw tree has
the first value. **Decided:** the delivered folders, as the column's name says. The p and combined
ratios move by at most 2e-4 relative. One figure printed in the 14 November memo changes: B2 at weight
10^3, p (pin gauge) / delta_P, 169 -> 170. The memo as sent stays as it is; the next memo says so in
one line.

---

## 2026-11-16 -- Package 5, item 3: the A100 class -- two runs side by side on a whole two-A100 node (the user's decision)

The A100 set (the three network methods and LiL-N L-BFGS: 122 runs of up to 600 s) runs two at a time on a whole two-A100 node, one run per GPU: 192 SU/h for the node, 96 SU/h per run, about 2,040 SU as an upper bound; with the CPU set (about 1,070 SU) about 3,110 against the 3,177 left in the advisor's cap. The node holds only our runs, as every timed GPU run so far. The alternatives were one A100 with 8 cores on a shared node (80 SU/h, about 1,700 SU; other users' jobs on the node and 8 cores put its timings on another footing) and a whole node per run (192 SU/h, about 4,070 SU; over the cap and the account's balance).
- **Check:** on a few runs, a paired run's time is within 5% of the same run alone on the node (batch 5 sets which runs, before any comparison).
- **The advisor's rule 3 still holds:** the CPU set first, then the cost check tells him this class and its cost before the A100 set. The cost check's remaining question is whether pretraining belongs on the clock.

## 2026-11-16 -- Package 5, item 3: review of batches 3 and 4 for implicit state and missed bugs (the user's request, before any Grace job)

Fixed (each with a test):
1. **`setup_s` counted the reference.** `Problem` timed the loading of the reference and the error evaluator with the system, so `with_setup_s` would have charged every LiL method for reading a file. It now covers the system and the initial coefficients only (for Buckley-Leverett the fit of the initial condition is part of it).
2. **A global left behind.** `solve_lbfgs` set torch's default dtype to float64 for the rest of the process. The residuals do not depend on it (every tensor is made from float64 arrays), but later code in the same process would have. It is now set for the run and restored.
3. **The L-BFGS coefficients were read through a side channel.** The error is read from the parameter tensor the loss was last called with (`TorchLoss.param`), which is the optimizer's own tensor at the accepted point. That holds by how `LBFGSObjective` calls the loss, so each run now records `last_logged_is_returned` (the last logged coefficients equal the returned ones).
4. **`trf`'s `evaluations` column was the iterate index.** It now counts the residual evaluations up to each accepted iterate (rejected steps included), as the network runs' column counts evaluations.
5. **numpy numbers became strings in `run.json`** (`default=str`). They are now written as numbers.
6. **The square collocation assumed its reference grid.** It reads the p = 48 field and compares it on P2-3's 201 x 201 axis; it now checks that the file's axes are that grid.
7. **C3 crashed on a missing Package 4 log.** It now writes a failed row with the reason.
8. **An untimed LiL run could enter the table.** A `--no-timing` run has times from its logged pass. Every LiL record now says `timed`, and the table leaves out and lists a run with `timed` false.

Implicit state kept, by design, and recorded:
- **Threads.** numpy's BLAS and torch take their thread counts from `OMP_NUM_THREADS` and the other variables, which `lilq.blas_threads` sets (by `setdefault`) before numpy loads; the job script sets them explicitly. Every record carries `thread_env`, and L-BFGS also `torch_threads`.
- **Determinism of the protocol.** A timed pass must give the logged pass's iterate count and coefficients. If gelsy with many threads ever gave a different rule step, the run is kept with no times and flagged in the table, rather than timed on another path.
- **Output paths.** A run's folder is fixed by problem, size, method and device; two jobs that run the same combination into one results folder would overwrite each other. The job layout (batch 5) must give each combination to one job.
- **Device names** become folder names (`lbfgs_cuda`); the jobs pass `cuda`, not `cuda:0`.
- **Size of `betas_logged.npy`.** One vector per 10 L-BFGS iterations. A fast run that does not stall could keep tens of thousands (Burgers P = 900 on the CPU ran 35,000 iterations in 52 s before stalling: 3,500 vectors, 25 MB). It is measured in the rehearsal before deciding what goes on the results branch.

## 2026-11-16 -- Package 5, item 3: the time-to-error table (`experiments/p5_3_table.py`)

Section 6's table, from every history file under `P5_3_cost/` (network and LiL runs alike), at the errors 1e-2 to 1e-6.
- **Per run:** the clock time of the first logged iterate whose error is at most the level ("at" counts). L-BFGS logs every 10 iterations, so its time has that resolution; LM, `trf`, LiL-Q and the square collocation log every iterate.
- **Per size:** the median over the seeds, a seed that never reaches the level counting as infinitely late. So the median exists only when two of three seeds reach it (the plan's reading 7). The LiL methods have one run per size.
- **Per method, problem, device and level:** the smallest over the sizes, with the size that gives it; a dash where none reaches the level.
- **Setup and pretraining beside the clock** (`with_setup_s`): the same time plus the run's `setup_s` and `pretrain_s`, taken through the same median and minimum (which may then pick another size). The question of what the clock covers goes to the advisor; either answer is then in the table without a rerun.
- **Left out and listed in `flagged.csv`:** a run with no time in its history (a timed pass that did not reproduce the logged pass). A run that ended in `failure` is listed too, but its history up to the failure counts.
- **Fixed on the way:** the square collocation's timestamps were numpy floats, which numpy 2 writes as `np.float64(...)` in `history.csv`; they are now plain floats, and `write_history` converts any float to a plain one.

## 2026-11-16 -- Package 5, item 3: the LiL runs (`experiments/p5_3_lil.py`; torch residuals in `p2_16_certified`, `p4_1_burgers_gauss`, `p3_2_bl_certified`)

**The methods on LiL-Q's trial space** (Section 6): LiL-Q, LiL-N by `trf`, LiL-N by L-BFGS, and, for Bratu, the square collocation of P2-3. **The systems** are item 1's at the weight 10^4 (the advisor's reply of 15 November 2026, answer 1): Bratu P2-16 tensor Chebyshev on the CGL set, N/P = 10, P = 25, 100, 225; viscous Buckley-Leverett, the lifted sine x Chebyshev of Package 3 (its split), P = 64 to 1,024. Burgers is Package 4's sine x Chebyshev on the Gauss-Legendre set, p = 6 to 30, its weight 10 on the initial rows (his answer: "as in Package 4"). **The error** is the network runs' (one reference per problem, the entry of 15 November below).

**LiL-N by L-BFGS on the A100: one torch residual per system, the same code on both devices** (the user's decision, 16 November 2026). Item 2's LiL-N evaluates N(beta) and 2 A^T N in numpy, which runs on the processor only; on the A100 the GPU would sit idle. Each system's `Rows` now has a torch form (`torch_residual(device)`; for P2-16 the module function `torch_residual(rows, device)`): the same matrices, moved to the device once, and the same pointwise nonlinearity. The gradient is autograd's. The alternatives were torch on the A100 with item 2's numpy on the CPU (the two devices' times would then mix code and hardware, and the numpy path forms the M x P Jacobian at every evaluation) and the numpy path inside the A100 job (the run would be labelled A100 without using it). For Buckley-Leverett, f'(S) is the physics' `flux_derivative_differentiable`, so the gradient carries the f''(S) S_x term; the detached `flux_derivative` drops it (the entry on LiL-N's plateau). Without a graph the detached form is used, under `enable_grad`, for the same values.
- **Checks** (cutoffs set before any comparison): the torch residual and the autograd gradient of ||N||^2 against numpy's N and 2 A(beta)^T N, at beta0 plus a perturbation, on the CPU and CUDA, within 1e-10 relative: measured 1e-16 to 8e-16 for all three systems.
- **The run check, changed after it failed (the user's decision, 16 November 2026).** The planned check, the first 100 L-BFGS losses against item 2's numpy path on Burgers p = 10 within 1e-6, failed at 2.2e-5. Two numpy runs agree exactly. The torch and numpy runs agree within 3e-12 through iteration 30, while the loss falls from 5 to 2.3e-3. Near the minimum (1.0464e-3) L-BFGS amplifies the 1e-16 difference of the gradients: 1e-8 at iteration 40, 2.2e-6 at 50, then back to 1e-12 by iteration 100. Both stop by the stall rule (at 106 and 132 iterations) at the same minimum, final losses 4e-14 apart. A window short enough to pass would be chosen from this answer, so the check is now what does not depend on the path: both runs stop by the stall rule, and their final losses agree within 1e-8 relative.

**Starting point.** LiL-N (`trf` and L-BFGS) starts where LiL-Q starts, since it minimizes the same objective: zero for Bratu and Burgers, Package 3's fit of the initial condition for Buckley-Leverett (`p3_2_bl_certified.initial_guess(..., 'ic')`).

**`trf` as in item 2:** tolerances 1e-12, at most 200 evaluations, the analytic Jacobian. Section 6 says the trust-region runs "end by their own criteria", and scipy refuses tolerances that are all zero. Its iterates are logged at the Jacobian's evaluations, which scipy 1.13 makes at the start and at every accepted iterate; the final `x` is the last logged one (checked per run, `final_x_is_last_logged`).

**The clocks start at the solver.** For every method the collocation set, the basis matrices and, for L-BFGS, their move to the device are built before the clock and timed beside it (`setup_s`), as item 2's clocks. Package 4's LiL-Q timings included the construction of the matrices; C3 compares values (errors and the rule step), not times.
- **LiL-Q, `trf`, square collocation: "the usual protocol", per iterate.** One logged pass keeps every iterate and serves as the warm-up (as item 2's protocol runs). Then three timed passes record a timestamp at every iterate and nothing else, each the median of five if a pass is under 1 s (Package 4's protocol). An iterate's time is the median of its timestamps. Every timed pass must give the logged pass's iterate count and final coefficients within 1e-10 relative (`timing_matches`); the laptop runs give a difference of 0. The square collocation keeps P2-3's measure: the assembly and solve times summed over the Newton steps before the iterate, its settings (K_max 20, tolerance 1e-9) unchanged, SQ-CGL at p = 7, 12, 17 ((p - 2)^2 = 25, 100, 225 free coefficients).
- **LiL-N by L-BFGS:** one logged pass carries the timing (Section 6), the error every 10 iterations off the clock (`RunProbe`), the 600 s budget, tolerances 0 (`stall_rule='f1'`), no target, no cap.
- **The Bratu residual alone.** `p2_16_certified.assemble(rows, beta, system=False)` returns the residual without building A and f. Item 1's `ScalarRows.residual` built the whole system to return it; on a timed run that would put an unneeded matrix on LiL-Q's and `trf`'s clocks. The arithmetic of R is unchanged (the same expressions; tested equal to the full assembly's within 1e-14).

**Stored coefficients.** LiL-Q and `trf`: every iterate (`betas.npy`), as Section 2 asks of the LiL runs. L-BFGS: the coefficients at every logged iterate (`betas_logged.npy`, the ones its errors come from) and the last. Every iterate of a 600 s L-BFGS run would be up to some 10^5 vectors.

**C3** (LiL-Q values of Burgers equal Package 4): at every p, the same rule step as Package 4's item 1a log, and the error of every iterate up to the returned one within 1e-8 relative of that log's `eps_ref` (the cutoff of Addendum 2's K1, set before the runs).

**First laptop look (untimed, smallest sizes).** LiL-N L-BFGS stalls at the minimum within a fraction of a second (Bratu P = 25: 20 iterations; Burgers P = 36: 47; Buckley-Leverett P = 64: 113 on the CPU, 114 on CUDA), and `trf` and L-BFGS end at the same error (Buckley-Leverett P = 64: 1.510e-2; LiL-Q returns 1.396e-2 by its rule). **At the largest sizes** (laptop, logged passes untimed, L-BFGS to a 120 s budget): LiL-Q 0.18 s (Bratu 225), 2.8 s (Burgers 900), 4.6 s (Buckley-Leverett 1,024); `trf` 0.44 s, 5.0 s, 14.7 s (19 evaluations), at LiL-Q's error to 4 figures; L-BFGS on the CPU stalls at 2.7 s and 52 s on Bratu and Burgers and reaches the budget on Buckley-Leverett (4.85e-5 against `trf`'s 4.844e-5); on the laptop GPU it stalls at 72 s on Bratu (8,361 iterations against the CPU's 1,347: another round-off path) and reaches the budget on Burgers and Buckley-Leverett. So the 14 L-BFGS runs per device are costed at 600 s as an upper bound that the larger sizes reach, and the protocol runs of LiL-Q and `trf` are a few minutes in all.

## 2026-11-16 -- Package 5, Addendum 2, Sections 2 and 3: the 18 runs and their summary (`experiments/p5_a2_plateau.py run | k1 | summarize`)

The addendum asks for 18 runs of gravity Buckley-Leverett, every one from the least-squares fit of the initial profile held constant in time, K_max = 60, the rule read from the log. Item 1's convention throughout: k_s is the rule's step and the returned iterate is k_s + 1.
- **A:** item 1's configuration, both of its trial spaces, P = 256, 576, 1,024, weight 10^4.
- **B:** P = 576 and 1,024 at diffusion 0.05 and 0.02.
- **C:** P = 1,024 at weight 10.
- **D:** the paper's run (cosine x Fourier, random tensor grid seed 42) at weights 10 and 10^4, every iterate stored.

**The initial profile.** For A to C this is the guess item 1 already uses for viscous Buckley-Leverett: Package 3's `'ic'`, the initial saturation minus the lifting, fitted by `pretrain_lil`. Part D uses the delivered run's own `initial_guess='ic'`. Its iterate 0 is captured by wrapping `pretrain_lil`; every later iterate comes from the solver's `diagnostics_callback`. Check: the stored coefficients must match the log, the same count and each iterate's L2 error equal to the log's `eps_ref` within 1e-8. Otherwise the run raises.

**Diffusion.** `p3_2.physics_for(case, nu)` and `p5_1.bl_setup(..., nu)` take the diffusion; 0.1 is the default, so nothing that existed changes. The references for 0.05 and 0.02 are Package 2's finite-difference refinements. **The reference error** (his rule: errors are reported only if the reference's error is below a third of the run's) is the relative difference of each reference's last refinement step: 3.4e-7, 7.3e-7 and 5.7e-7 for diffusion 0.1, 0.05 and 0.02.

**The norm of X** is used only at diffusion 0.1, against item 1's fine reference (p_ref from item 1's `chosen_gravity.json`, on its quadrature, gated as item 1 is). Item 1 has no fine reference at 0.05 or 0.02, so part B reports eL2 and delta_L2 only. Section 3 asks for the error and its ratio to delta_P, which L2 gives.
- Part D's eX is on the same quadrature, with the paper space's derivatives.
- Its delta_P is given in L2 (the reference's grid) and in H^{2,1}, each by gelsy and by gelsd at rcond = eps, with the ranks. The cosine x Fourier space may be rank-deficient; the ranks say whether the two drivers agree.

**The stretch** (Section 3): "the longest stretch of consecutive steps before the stop over which the nonlinear residual changes by less than 5% per step".
- Steps k -> k + 1 with k + 1 <= k_s, judged on `norm_R_h`. With no stop, all 60 steps count.
- On his own run this gives two stretches of two steps: 4..6 (the plateau) and 11..13 (the rule's approach). His plateau, k = 4 to 8, is not a single stretch, because the step 6 -> 7 changes the residual by 8.4%.
- So `terminal.csv` reports the longest stretch (the earliest on a tie) and the number tied (`n_longest`). `stretches.csv` lists every stretch of two or more steps, so the plateau and the approach to the stop are both visible.
- Errors are withheld wherever the one-third rule withholds them.

**Threads.** Parts A to C and K1 run with item 1's 4 BLAS threads, and part D with the delivered run's 24. That way K1 and K2 compare like with like (item 1's C1 compared runs on the same configuration). This is why the script has separate steps (`run --part`, `k1`, `summarize`): the thread count is fixed when BLAS loads.

**The Grace stage** is `p5a` (`results/package5_a2`, its own commit lock): one cpu-mem job, 1 h, 24 SU requested and about 10 expected (`scripts/cluster/package5/p5_a2.slurm`, generated by `_generate_jobs.py`; submitted by `submit_p5_a2.sh`).
- Every input is checked first.
- Then five processes (A and B by trial space, C) and K1 run side by side at 4 threads each; each process holds about 8 GB while it builds item 1's norm of X (measured).
- Then part D runs at 24 threads, followed by the summary and the tarball.
- A failed process does not stop part D, the summary or the tarball.

**The checks.**
- **K1:** item 1's two gravity runs at P = 1,024, weight 10^4 (zero start), rerun in the stage. It requires the same rule step, and eps_ref and eX at iterates 0..k_s + 1 within 1e-8 relative of the delivered runs.
- **K2:** part D at weight 10 against the delivered `P2_9_bases/bl_gravity_paper_P1024_ic`: norm_R_h, norm_Rlin_h and eps_ref at every iterate within 1e-8. The largest difference up to the delivered first stall is reported too.
- The tolerance is item 1's C1 (`p5_checks.py`). If K2 fails beyond the stall only, the memo says so: the plateau lies before it.

**Tests:** `tests/test_p5_a2_plateau.py`.
- The 18 runs; the stretches.
- The summary on the delivered run's own first 16 iterates: rule step 13, returned iterate 14, 0.0116, the tie 4..6 and 11..13.
- The one-third rule withholding errors; the gate on the X ratio; K2 passing on a copy and failing at the iterate that was moved.

## 2026-11-16 -- Package 5, Addendum 2, Section 3a: the update histories of delivered runs (`experiments/p5_a2_plateau.py updates`, `lilq.xnorm.relative_updates`)

The advisor's Addendum 2 of 15 November 2026 asks for the relative update of the function per iterate, ||u^(k+1) - u^(k)|| / ||u^(k+1)||, in L2 and in the norm of X, from the stored coefficients of 168 delivered runs: item 1 (96), the Poisson-Boltzmann runs with the Chebyshev space (Package 4 item 2a, 18; item 4a, 9), and the random-feature runs of item 4b (45). Post-processing only.

**The definition** (checked against his two values before anything was built on it). Each item's own norm and quadrature:
- item 1: H2 (Bratu) or H^{2,1} (Burgers, Buckley-Leverett) on item 1's Gauss-Legendre rule, `n_gl` from each run;
- Poisson-Boltzmann and random features: H2 on `Norms`'s fine quadrature, the one their errors used.

Row k of `updates_by_iterate.csv` is the update into iterate k (k = 1..K). For the lifted sine space the lifting is part of u: it cancels in the difference and stays in the denominator. His values agree to every figure he gives: Poisson-Boltzmann p = 22, seed 0, H2 1.0, 0.063, 2.3e-5, 1.4e-6, then 1.2e-6 (his "near 1e-6"); viscous Buckley-Leverett, tensor Chebyshev, P = 64, weight 10^4, H^{2,1} 0.99, 2.2, 0.38, 0.25, 0.15, 0.093.

**Where the files go.** The 150 Package 5 runs get the file in their own run folders (on `package5-results`), as he asks. Package 4's 18 runs get it on `package5-results` too, under `P5_A2_initial_profile/updates_package4/<their Package 4 path>/`. That way the delivered `package4-results` branch stays as delivered. Our call; the note says so.

**Tests:** `tests/test_p5_a2_plateau.py` (the function by hand and against a direct sum, the folder names of the Poisson-Boltzmann spaces, item 1's runs in place).

## 2026-11-15 -- Package 5, item 3: the network runs to the 600 s budget (`experiments/p5_3_networks.py`)

Section 6 of the instructions: NiL-N (L-BFGS), NiL-Q (L-BFGS) and NiL-N (Levenberg-Marquardt), "as in the four-method runs" and "as in P2-8", seeds 0, 1, 2; "Optimizer tolerances zero. No target loss. Each optimizer run ends at a wall-clock budget of 600 s."

**The same runs, by construction** (as P2-8). The driver calls each benchmark's own `run_nil_n` / `run_nil_q` with `paper_setup`'s configuration and the seed. It replaces only the solver by a wrapper, so the network, pretraining, collocation set, data and loss weights are the Package 1 code. The wrapper sets:
- `R_tol = 0` and `stall_rule='f1'` (tolerances 0, one restart, then `optimizer_stall`);
- no iteration, evaluation or outer-iteration cap (10^9). The budget (`RunProbe`) is the only limit.
- **NiL-Q keeps its inner cap per linearization** (Bratu 300/400, Burgers and BL as in `paper_setup`). It sets how many L-BFGS steps NiL-Q takes before it relinearizes, so it is part of the method. The outer cap (25 and so on) only stopped the run, so the budget replaces it. This is my reading of "ends at a wall-clock budget"; it does not need the advisor.

LM is P2-8's `lm()` with target 0, no iteration cap and its wall-clock cap set to the budget. `lm()` now also returns `off_clock_s`, the time of its error log; it changes nothing else in P2-8.

**The short runs** (the warm-up, checks C2 and C4) stop at a number of L-BFGS iterations through the probe (`RunProbe(max_iterations=...)`, added here). For NiL-Q that counts its inner iterations over the run, so the cap means the same for every method; the solvers' own caps stay at 10^9.

**The error** is `eps_ref`, the four-method runs' relative L2 error on the test grid against the Section 6.2 reference (BL: the finite-difference reference), through P2-8's `eps_ref_function`. **One reference per problem for every method of item 3.** Bratu and Burgers: the p = 48 spectral reference and Cole-Hopf. The networks and item 1's LiL runs already share them, on the same 201 x 201 grid. BL: the stored `bl_fd_ref_viscous_nu0.1.npz` of Packages 2 and 3, which the LiL runs use. The four-method network runs computed theirs (`reference_solution`): the same physics (nu = 0.1, M = 0.5, T = 0.4), the same grid, and a relative difference of 1.5e-7, which would matter only near the 1e-6 level. The error is logged off the clock at iteration 0, every 10 L-BFGS iterations (every LM iteration), and at the last iterate. **The clock** starts at the first optimizer iteration, as `training_time`. Pretraining (`pretrain_s`) and setup (`setup_s`) are timed beside it, not on it. Whether pretraining belongs on the clock is a question for the advisor, asked once in the cost check.

**Warm-up.** Each job runs every method for 5 iterations at the smallest size, untimed, before its first run. On the laptop the first of these passes in a fresh process (NiL-N, 5 iterations at Burgers P = 25) took 5 s, against 3.5 ms per iteration in the budget run that followed (2,830 iterations in 10 s). Item 2's re-time saw a one-time cost of about 29 s on Grace.

**C1** (one run per problem against its v2.0.0 run, first 100 iterations).
- **Which runs.** Package 1 (`results/package1_v2.0.0`) ran on the CPU node only at each problem's largest size (Bratu 225, Burgers 625, BL 1,024), and on the A100 at every size. C1 is NiL-N, seed 0, at that size on the CPU node. Every other run that has a Package 1 counterpart is compared too, and reported beside it.
- **The comparison.** The loss at iterations 0 to 100, relative difference, cutoff **1e-6**. This was set before any comparison, from what separates "the same run" from "another run":
  - A different setup changes the loss at iteration 0 by 1e-3 or more.
  - Package 1's 54 stall-rule controls, each a separate Grace job, matched their original runs from iteration 0 with no departure over thousands of iterations, on the CPU and on the A100.
  - On different hardware, round-off grows through L-BFGS. The laptop against Grace CPU: 1e-16 at iteration 0 and 1e-13 at iteration 10, but 1e-2 by iteration 100 (Bratu, Burgers).
  - BL's pretraining fit amplifies round-off across hardware: Package 1's own BL P = 1,024 seed 0 starts at 23.21 on the CPU node and 22.06 on the A100, and the laptop gives 22.68. So C1 is meaningful only on the same device class, which is how it is run.

**C2 and C4** (`c2_c4`): NiL-N (300 iterations) and LM (30 iterations), seed 0, at the largest size, each without and then with the error log, after the warm-up.
- C2: the same parameters and the same loss history, bit for bit.
- C4: the clocks within 5% (the instructions).

The laptop rehearsal at Burgers P = 100 gave identical iterates for both methods. Its runs were under 1 s, too short to judge 5%, so the Grace runs are sized to tens of seconds (batch 5).

**Stalls before 600 s** (what the cost depends on): Package 1's 54 controls with tolerances 0 ran to 10,000 to 20,000 iterations (100 to 950 s on Grace) and none stalled. So the cost estimate keeps every budget run at its full 600 s.

**Tests:** `tests/test_p5_3_networks.py` (9) and `tests/test_run_probe.py` (11).

## 2026-11-15 -- Package 5, item 3: the error along a run and the wall-clock budget, in the shared L-BFGS loops (`lilq/metrics.py` `RunProbe`, `lilq/solvers.py`)

Item 3 runs every method for a fixed wall-clock budget and reads off the time at which each run first reaches a common accuracy. So the network and LiL-N runs need two things they did not have: the error of the current iterate logged along the run, and a stop when the run's clock reaches the budget. Both go into the existing loops as one optional argument, `probe`. There is no copy of a loop.

**What changed.**
- `MetricsTracker` gains a pausable clock. `off_clock(fn)` runs `fn` and adds its time to `off_clock_s`. `elapsed()` and `wall_time` exclude that time. On a GPU the queued work is synchronized before and after, so the solver's own work stays on the clock and the evaluation's work does not.
- `RunProbe(error_fn, every=10, budget_s=None)` logs a row `(iteration, evaluations, time_s, loss, error)` at iteration 0, every `every` iterations, and at the last iterate. `time_s` is the `wall_time` the run recorded for that iterate. The error is evaluated off the clock. Once the clock reaches `budget_s`, the probe says so and the loop stops after that iteration. The iteration that crosses the budget completes and is logged.
- `_lbfgs_loop`, `solve_nil_n`, `solve_lil_n` and `solve_nil_q` take `probe=None`. NiL-Q checks the budget in its inner loop and stops its outer loop too. The summaries gain `budget_reached` (False without a probe).
- The budget is checked after the converged test, so a run that meets its own stopping rule in the same iteration reports converged, not the budget.

**What does not change.** Without a probe every loop is as before: same iterates, same records, same summaries apart from the new `budget_reached` field. With a probe the iterates are the same bit for bit (check C2 of the item 3 plan), because `error_fn` must not touch the parameters or their gradients.

**Tests** (`tests/test_run_probe.py`, 10):
- C2 on small NiL-N, NiL-Q and LiL-N problems: identical parameters and loss histories with and without a probe;
- the cadence of the rows;
- the error time excluded from `wall_time`, the rows' times and the budget;
- the budget ending NiL-N and NiL-Q's outer loop;
- `off_clock` waiting for queued GPU work (skipped without CUDA).

**Revisit if** an error evaluation must see the gradients, or a method outside these loops needs the same log: LM for networks and trust-region LiL-N log from their own drivers (later batches).

## 2026-11-14 -- Package 5, item 2: the one-pass timings get an untimed warm-up; one run re-timed on Grace (`experiments/p5_2_nlls.py`, stage `p5t`)

**Found at the assembly.** In Grace's timed job, Burgers p = 10 with the PyTorch L-BFGS took 30.9 s
(224 ms per iteration); on the laptop it takes 1.4 s (10 ms per iteration). Every other Grace run of
item 2 is 1-2x its laptop time, including the same solver at Burgers p = 14 to 30. That run was the
job's first PyTorch L-BFGS pass, and the solvers timed by one logged pass (his answer 2: the L-BFGS
solvers) had no warm-up, so a one-time cost of about 29 s fell inside its only timed pass.

**Not the import.** The first diagnosis (PyTorch imported lazily inside the first call) was wrong:
torch and `lilq.solvers` are loaded when the driver is imported, before any clock. What the 29 s is
(a first-call initialization in torch or the thread pools on that node) is not known; the fix does not
need to know it.

**Decided:**
- `prepare(name, prob)`: before the clock, each one-pass solver (the ONE_PASS names) runs the same
  solve for 5 iterations (`WARMUP_IT`), untimed; its seconds are kept as `warmup_s` in `result.json`.
  The timed pass is unchanged (same solver, same start, same cap) and its iterates do not depend on
  the warm-up (tested). The timing note says "after an untimed warm-up of 5 iterations".
- **Re-time (the user's decision):** the one run, Burgers p = 10 PyTorch L-BFGS, rerun on a whole
  node (timed-cpu, as the timed job) in its own stage `p5t` -> `results/package5_retime`, under its
  own commit lock (`scripts/cluster/package5/submit_p5_retime.sh`, `p5_retime.slurm`; 12 SU requested,
  about 5 expected). The other item 2 runs are not rerun: their times sit at 1-2x the laptop's.
- The report shows the original 30.9 s beside the re-timed value and its `warmup_s`. The assembly
  (`p5_assemble.py --retime`) copies `package5_retime/` as Grace wrote it, stops unless its run is the
  timed job's (same counts and status; errors and coefficients within 1e-8 of their scale), and
  writes `P5_2_nlls/retime.csv`; Grace's own tables keep the timed job's 30.9 s.
- **Result (job 20534654, node c057, 3.9 SU):** 0.372 s (2.7 ms per iteration) against 30.9 s
  (224 ms); the same 138 iterations and identical coefficients. The warm-up itself took 59.7 s for 5
  iterations: the one-time cost is real and was larger on this node.
- Item 3's one-pass optimizer timings will use the same warm-up.

**Affects:** item 2's `time_s` for that one run (and `warmup_s` added for the one-pass solvers in
later runs). No iterate, error or iteration count changes.

**Revisit:** if a warm-up of 5 iterations is ever comparable to the timed pass itself (it is not
here: the cap is 2,000 iterations).

## 2026-11-14 -- Package 5, items 1, 2 and 4: the assembly (`experiments/p5_assemble.py`)

As Package 4's: Grace's run folders copied as they are; the summaries rerun on them with the advisor's
files (which Grace had not) to write the comparisons; Grace's tables kept, and the assembly stops if a
rewritten number differs from Grace's by more than 1e-8 relative, but for delta_P's columns (recorded).
The table comparison moved from `p4_assemble.py` to `assemble_common.py` (`compare_tables`), unchanged.

- **Item 1's `references.json`** is compared the same way. One quantity in it is round-off: the Burgers
  PDE check's residual (Grace 2.46e-12, the assembly 2.37e-12; 5e-13 of the equation's terms against the
  check's 1e-8). It differs between machines in its first digits, so its two values are recorded in
  `table_rerun_differences.json`; its verdict and every other number must be Grace's (they agree to 2e-12).
- **On the Grace runs (60c2d8c):** every table outside delta_P's columns equals Grace's exactly; delta_P's
  columns differ by up to 1e-12. C1, C2 and C3 pass.
- **`su.csv`** takes the report job's own row from `--sacct-extra` (its tarball was written before it ended).

---

## 2026-11-14 -- Package 5, item 1: how the runs are set beside the advisor's values and the delivered Beltrami rows

Assembly of the Grace runs (commit 60c2d8c). Two comparisons the summaries did not yet write
(`experiments/p5_1_weights.py`: `compare_expected`, `beltrami_beside_delivered`).

- **Bratu and viscous Buckley-Leverett beside `expected_weight_*.json`** (Section 3: his runs on
  Gauss-Legendre grids, "agreement to one figure is expected"). Rows where both ran the same size and
  weight: Bratu at 10, 10^3, 10^6 (and his p^4 = 10^4 at p = 10, the same weight as our 10^4);
  Buckley-Leverett at 10 and 10^3 (his other weights are p^3 and 10^5). His p^3 = 10^3 at p = 10 repeats
  his 10^3 row: matched once. His `solves` is our returned iterate (the rule's step + 1), as in item 4.
  Ratios ours / his are given; no verdict is drawn (the margin is "one figure"). Buckley-Leverett at
  weight 10 differs by up to 2.2 times: his script splits the weight as initial lambda, sides lambda / 2,
  while Package 3's split, which item 1 keeps, is by |line| / |dOmega| (the advisor's reply, answer 3:
  report his values and the check, no rerun).
- **Beltrami beside the delivered rows** (Section 3: errors of u, v, w and p in the pin gauge, their
  ratios to the delivered delta_P of each field, the rule step and the stall level). The ratios use the
  DELIVERED delta_P (Package 5's recomputation differs by about 1e-4 in delta_P_p, round-off). p is given
  in the pin gauge, as asked, and gauge-corrected, as in the delivered `error_over_delta_P_p`. The errors
  are at the delivered convention's returned iterate (the 1e-9 criterion's, else the last), with the
  combined error at the rule's iterate beside them. The delivered table has no stall level: it is read
  from the delivered log at the rule's step, as for the new rows. The stall level is the weighted
  ||R_lin||, so it grows with the weight and is not compared across weights.

---

## 2026-11-14 -- Package 5, items 1, 2 and 4: the advisor's reply to the cost check, and the Grace jobs (`scripts/cluster/package5/`)

**The reply** (`Computational Package 5/Package5_Reply_to_cost_check.md`, 14 November 2026). The runs as implemented match the intent; submit them with three answers. About 135 SU expected, up to about 170 if Beltrami is slower on 24 cores; both approved. All other choices accepted.
1. **The fine reference: p = 88 with 80.** The viscous tensor Chebyshev P = 1,024 ratio must be reported and settled. Report both cases' L2 difference from the finite-difference reference and the H^{2,1} difference between 88 and 80 (`references.json`, `l2_vs_fd` and `h21_diff_neighbour`). **Fallback:** if the p = 88 solve fails or does not stop by the rule, use p = 64 with 56, apply the factor-of-three rule, and say which runs are left out.
2. **Item 2's L-BFGS times: one logged pass.** The least-squares solvers and LiL-Q keep the protocol.
3. **The weight split: the Package 3 rule** (no rerun); his indicative values and our check go beside our results.

**How the fallback is implemented** (`p5_1_weights`; the user approved per case and the 60-minute limit, 14 November 2026):
- **Per case.** Each case has its own reference, so a failure in one does not discard the other's p = 88. `choose` writes `bl_reference/chosen_<case>.json` with each case's size and the reason (one file per case, written whole: the two cases' jobs run side by side), and every later stage (`Context`, `summarize`, `run_all`) reads each case's size from it. On Grace, item 1's runs stop with the reason if a case has no usable reference; the summary records that case and goes on with the others.
- **"Fails or does not stop by the rule":** no `run.json` (the job stopped the solve at its time limit, or it failed), or a rule step of None (60 iterations without the rule).
- **Time limits:** p = 88 has 60 min (expected 25 to 32 min). Its neighbour p = 80 has 40 min (expected 15 to 18 min). An iteration at p = 88 costs about 4.5 min, so K_max = 60 without the rule would take about 4.5 h.
- **The neighbour gets the same treatment.** If p = 80 does not stop by the rule, p = 88 is not run and the case falls back: the pair needs both. This goes slightly beyond the reply's wording, which names p = 88 only, and the report says so.
- **The new stages:**
  - `ref-ok` (exit 0 if a reference stopped by the rule);
  - `choose` (keeps the pair, or runs and checks 64 and 56);
  - `runs` (the families without running a reference or writing the summary, so six processes can run side by side).

**Item 2** (`p5_2_nlls.ONE_PASS`): `lbfgs` and `lbfgs_scipy` take the time of their one logged pass; the others keep `p4_common.timed`.

**Item 4:** `rf --sigma` splits 4b among processes. `compare-points` records Grace's scipy against the shipped 16,000 points: a record only, as in Package 4.

**The jobs** (`_generate_jobs.py`; 330 SU requested, about 145 expected):
- **Classes.**
  - A new `cpu-mem` class (24 cores, 96 GB) for everything untimed. The p = 88 reference needs about 38 GB: measured 2.5 GB at p = 40 and 7.0 GB at p = 56, fitted as a + b p^4. Beltrami B2 needs about 18 GB.
  - Items 1 and 4 run six processes at 4 threads each.
  - 96 GB is under 24 cores' share of a node (180 GB), so the class should bill as 24 cores. The preflight (itself `cpu-mem`) reads `billing=` from `scontrol` and stops everything if it is above 24.
  - `wave_report.su_rate` now takes `billing` when it exceeds the cores, so the SU record would show such a charge.
- **Jobs and dependencies:**
  - Both references come after the preflight.
  - The item 1 sweep runs after the preflight and after both references, whatever their outcome. A failed case's families then fail, and Bratu and Burgers still run.
  - Beltrami, the timed job (4a's timings, then item 2) and item 4 each run after the preflight.
  - The report runs after all of them (afterany): summaries, sacct, `su_per_job.csv`, tarball.
- **Inputs.**
  - Item 1 reads Package 2 stage 2's references: P2-16's, and P3-2's finite-difference ones.
  - Item 2 reads stage 1's Cole-Hopf, as Package 4 did.
  - The checks C1 to C3 and the comparisons with the advisor's expected values run at the assembly.

## 2026-11-14 -- Package 5, items 1, 2 and 4: the checks against the delivered runs (`experiments/p5_checks.py`)

Reading 7 of the plan entry, made concrete. Each check compares a Package 5 run from Grace with a delivered Grace run of the same configuration. The checks are evaluated at the assembly on the laptop, where the delivered results are. `checks.json` holds the rows and the verdicts.

- **C1: item 1 at weight 10 against Packages 2 and 3.**
  - The pairs: Bratu and Burgers against P2-16 at N/P = 10 (Package 2, stage 2); Buckley-Leverett against P3-2a and P3-2b at N/P = 10 with the delivered guess.
  - Compared up to the delivered run's first stall: ||N|| and the L2 error at every iterate, and the linearized residual of every step before the stall step.
  - The linearized residual's difference is taken relative to its step's ||f||. Burgers' first step solves its system to round-off (||r|| about 1e-15), where a relative difference means nothing: 60% between the laptop and Grace at P = 625.
  - Tolerance 1e-8: far above round-off, far below the figures any table quotes.
  - The rule step and the stall level are recorded beside the delivered ones, with no verdict. After the stall the values are round-off, as in Package 4's M5.
- **C2: item 2's LiL-Q against Package 4** (1a: Burgers p = 10, 18, 26, 30; 2a: Poisson-Boltzmann seed 0, p = 10, 18, 22).
  - The solves must equal Package 4's returned iterate.
  - The errors must agree to 5e-3 relative, the same cutoff as C3, set by the two figures to which the ratios are quoted.
  - ||N|| is recorded.
  - I first set 1e-6. The laptop run gives 5e-5 in L2 at Poisson-Boltzmann p = 22: there the space is rank deficient and the error at the stall carries round-off in its fourth figure, as delta_P does (Package 4). So 1e-6 did not separate a code change from round-off. The cutoff now comes from the quoted figures, not from that value.
- **C3: delta_P of Package 4 by gelsy.** Item 4's delta_P for p = 10 to 30 against Package 4's, to 5e-3 relative.

**On the laptop data** (laptop runs against the delivered Grace runs):
- C1: worst 3.1e-12 (Bratu, Burgers) and 9.1e-13 (Buckley-Leverett, 16 runs); every rule step equal.
- C2: Burgers within 1e-10; Poisson-Boltzmann within 5e-5; solves equal.
- C3: within 1.4e-3 (L2, p = 30).
- All three pass.

## 2026-11-14 -- Package 5, items 1, 2 and 4: the cost, firmed before the Grace runs; three questions to the advisor

**This entry replaces the cost figures of the four entries below** (item 1, its fine reference, item 2 and item 4). Nothing here changes a computed result.

**Job sizes, from the Package 3 and 4 Grace logs** (median gelsy rate per iterate, about 2NP^2 flops per solve):
- one process at 24 threads: 19 to 43 GFLOP/s (P = 484 to 900, N/P about 8 to 10);
- one process at 48 threads: 19 to 40 GFLOP/s (P = 576 to 7,984; Beltrami B2 level 1: 36);
- six processes at 4 threads each in one 24-core job (Package 3, Buckley-Leverett): 10 to 16 GFLOP/s each, about 1.7 times the throughput of one 24-thread process.

So a whole node is no faster than 24 cores for these solves. The untimed runs (item 1, item 4's logged runs, delta_P) go on 24-core jobs, several runs to a job where there are many small ones. The thread count changes only the order of the arithmetic, so results change only by round-off. The timed runs (item 2, item 4a's timings) keep a whole node, as Section 2 asks.

The laptop (a hybrid CPU with performance and efficiency cores) is no guide to thread scaling: there, gelsy stops gaining at about 8 threads. Only its single-process times are used, as the Grace 24-core time.

**Expected SU:**

| Part | As planned | With the cheaper choices of questions 1 and 2 |
|---|---|---|
| Item 1, the six Beltrami runs (24 cores; Package 3's B1 and B2 level-1 times, 398 s and 1,301 s per run) | 35 | 35 |
| Item 1, Bratu, Burgers and the Buckley-Leverett weight runs (packed) | 12 | 12 |
| Item 1, the fine Buckley-Leverett references (laptop ladder to p = 64, scaled as p^6) | 35 (p = 88, 80) | 6 (p = 64, 56) |
| Item 2 (one whole node; laptop pass 913 s, of which L-BFGS 835 s) | 50 (full protocol) | 15 (one pass for the L-BFGS solvers) |
| Item 4 (packed), with the 4a timings (about 10) | 37 | 37 |
| **Total** | **about 170** | **about 105** |

**Questions to the advisor** (the memo `Package5_items124_cost_check.md`, sent with these commits), to settle before any SU are spent:
1. **The fine Buckley-Leverett reference:** p = 88 with 80, or p = 64 with 56.
   - With p = 64, Section 3's factor-of-three rule leaves out the H^{2,1} ratios of viscous tensor Chebyshev at P = 1,024 (all four weights). That ratio is still moving with the reference: 1.61, 1.47, 1.38 at weight 10^6 against references at p = 48, 56, 64. The other ratios move by less than 1%.
2. **Item 2's L-BFGS times:** may they come from one logged pass, as Section 6 allows for item 3's optimizer runs?
   - In Package 4's 16 timed Grace runs, the three timings typically differed by 0.8% (the median spread), but one differed by 23%.
3. **The Buckley-Leverett weight split:** the Package 3 rule (run as planned) or the split of `ref_weight_bl.py`. No cost either way.

Until he answers, the plan stands as decided in the entries below.

## 2026-11-13 -- Package 5, item 4: the irregular domain (`experiments/p5_4_pb.py`)

The user approved these readings before the code.
- **More Halton points** (forced by the sizes, not stated): 4a at p = 42 needs 8P = 14,112 interior points per seed, and 4b at P = 1,600 needs 12,800. Package 4 shipped 8,000.
  - The `points` stage drew 16,000 per seed on the laptop (`pb.halton`, scipy 1.17.0) into `data/package5`.
  - Its first 8,000 are Package 4's `data/package4` points bit for bit (checked when drawn, and by a test), so every Package 4 set is unchanged.
- **4a** is Package 4's own `run_lilq`, `run_under` and `run_timing`, at p = 34, 38, 42 with seeds 0 to 2. Their new `item` argument names the results folder; its default is unchanged. Everything else is as delivered: 2a logged with K_max = 60 and every iterate stored; the timing by the paper's protocol (Section 2); 2c with N = P/2 rows and Newton steps by gelsd.
- **4b:** `pb.RandomFeatures(P, sigma, draw)`, drawn as `ref_rf_pb.py` does (test).
  - `pb.System`, `pb.lilq_system` and `pb.Norms` accept such a space in place of p. With an int p the behaviour is unchanged (test).
  - Boundary points: 12 round(sqrt(P)), his script's reading of "about 12 sqrt(P)".
  - Logged as 2a: K_max = 60, every iterate stored, the rule read from the log. Untimed.
- **delta_P two ways:** `pb.Norms.best(space, driver)`, gelsy (the default, as delivered) or gelsd, both at rcond = eps. It is computed for p = 10..30 of Package 4, p = 34, 38, 42, and the 45 spaces of 4b. The record has both values and |gelsy - gelsd| / gelsd.
- **Every iterate (Section 2)** is stored for 4a and 4b (`betas.npy`), with `beta_returned.npy`.
- `p4_2_pb_inclusions.run_row` is now `rule_row` (the values at the rule) plus the run's identity. 4b reads `rule_row`, and Package 4's rows are unchanged.

**Laptop run** (16 threads):
- **4a seed 0 against Section 5's indicative values**, all within the stated factor of two:

  | p | rule step | stall level | H2 error | rank |
  |---|---|---|---|---|
  | 34 | 4 | 4.14e-8 | 1.67e-8 | 1,099 |
  | 38 | 4 | 6.59e-10 | 1.88e-10 | 1,347 |
  | 42 | 5 | 1.52e-11 | 5.01e-12 | 1,599 |

  His values: 4.1e-8 / 6.6e-10 / 1.5e-11; 1.7e-8 / 1.8e-10 / 5.0e-12; about 1,098 / 1,340 / 1,594. His text gives rule step 4; his own script, rerun in Batch 0, gives 4, 4, 5. H2 ratios to delta_H2 (gelsy): 3.6, 2.8, 3.2.
- **2c at p = 34 to 42:** Newton stops at the 30-step budget each time, with H2 errors of 380 to 1,000.
- **4b against `expected_rf_pb.json`** (24 runs: P up to 800, draws 0 and 1):
  - Ranks are identical. Stall levels agree to 3 figures, H2 ratios to 2, delta_H2 to 3e-3 or better.
  - The step count agrees in 22 of 24 runs. The two others are at P = 800, sigma = 2, where the stall is near round-off and chi stays within 10% of tau_chi on the plateau: draw 0 gives 5 solves (his 6), draw 1 gives 20 (his 10). In Batch 0 his own script on the laptop gave 5 and 7 there. Reported beside his, as Section 7 asks.
- **4b at P = 1,600, sigma = 2, draw 0 (one laptop run):** the rule does not fire within 60 iterations.
  - The iteration reaches its plateau at step 2: ||r|| about 4.8e-11, H2 error 2.7e-11, rank 968 of 1,600.
  - On the plateau chi stays between 0.21 and 0.25, above tau_chi = 0.1. The run is reported as logged (the last iterate), as in Package 4.
  - Its H2 ratio is 37 against delta_H2 by gelsy (7.4e-13), or 9 against gelsd (3.0e-12).
- **delta_P two ways** (|gelsy - gelsd| / gelsd):
  - **Well-conditioned spaces: round-off.** Chebyshev p <= 18: up to 2.5e-10 in H2, 3e-8 in L2. Random features P <= 200: up to 1e-8. H2 at P = 400, sigma = 4 and 8: up to 1e-10.
  - **The difference grows with the rank deficiency.**
    - Chebyshev H2: 1e-5 (p = 22) to 2.8e-3 (p = 42). L2 at p = 42: 8.5e-2.
    - Random features H2: 6e-3 and 3e-2 at P = 400, sigma = 2; 0.18 to 0.86 at P = 800 for sigma = 2 and 4; 0.76 at P = 1,600.
    - Random features L2: from 1e-2 at P = 400 to 0.93 at P = 1,600.
  - Where the two differ by more than 1e-3, gelsd's delta is the larger in every case but one, Chebyshev L2 at p = 38 (2.3e-3).
- **Cost** (laptop times, which match a 24-core Grace job for gelsy):
  - 4b: 770 s for the 36 runs up to P = 800, and 314 s per P = 1,600 run, about 1 h in all.
  - 4a logged: 691 s per seed, 35 min for three. 2c: 1.5 min.
  - delta_P: about 17 min.
  - About 2 h of 24-core jobs (about 50 SU), plus the 4a timings in one timed-cpu job of 0.5 h (24 SU requested, about 10 expected).

## 2026-11-13 -- Package 5, item 2: LiL-N by nonlinear least squares (`experiments/p5_2_nlls.py`)

The user approved these readings before the code. Where Section 4 is silent, the advisor's `ref_nlls_liln.py` fills the gap; none of them departs from his text.
- **Problems:** Package 4's own classes, unchanged. Burgers is `p4_1_burgers_gauss.Rows` at p = 10, 18, 26, 30. Poisson-Boltzmann is `p4_2_pb_inclusions.lilq_set`, seed 0, on the shipped Halton points, at p = 10, 18, 22.
- **The error.** Burgers: the relative L2 error on the 201 x 201 grid, against Package 4's delta_P. Poisson-Boltzmann: the H2 error against delta_H2 (his script's), with L2 beside it.
- **least_squares:** `trf`, `lm`, `dogbox`, xtol = ftol = gtol = 1e-12. The analytic Jacobian is A(beta), the linearized collocation matrix (test: equal to the centred differences of N). At most 200 evaluations, from his script; his runs need at most 51.
- **L-BFGS:** Batch 0's reading 4. The four-method runs' `solve_lil_n` runs with `stall_rule='f1'` (its tolerances are 0), no target, and 2,000 iterations, on ||N||^2 with the gradient 2 A^T N. His scipy `L-BFGS-B` (maxcor 100, ftol = gtol = 0, 2,000 iterations) runs beside it as `lbfgs_scipy`.
- **LiL-Q:** Algorithm 1 runs to the rule and returns the iterate after the rule's step, as in Package 4's timings. It is compared with the delivered Package 4 runs (Batch 5).
- **Counts and status:** `nfev` / `njev` for least_squares; iterations and evaluations for L-BFGS; solves for LiL-Q. Each solver's status is recorded as returned (Section 7).
- **Timing:** the protocol of the paper, which Section 2 sets for every timing "unless stated otherwise" (dedicated node, warm-up, median of three: `p4_common.timed`). It applies to all six solvers, in one job on one whole node at 48 threads. The user confirmed the full protocol for the L-BFGS runs too, after weighing a single timing (about 23 SU less).
- **Every iterate (Section 2):** LiL-Q's coefficient run stores beta^(0..K) in `betas.npy` (`iterate_to_rule(..., on_iterate=...)`); the timed runs do not.
  - The clock runs from zero coefficients to the solver's return. The collocation set and the basis matrices are built before it, as in his script; the errors are evaluated after it.
  - The run that gives the coefficients serves as the warm-up (`p4_common.timed(fn, warmup=...)`; the default is unchanged), so each solver runs four times.
  - **Cost, corrected after the laptop run:** one pass of all 42 runs takes 913 s on the laptop (8 threads). The PyTorch L-BFGS takes 625 s of that and the scipy L-BFGS-B 210 s: both run to the 2,000-iteration cap where they do not converge, and every evaluation assembles A. Four passes take about 61 min. That is one timed-cpu job of about 1.5 h: 72 SU requested, about 50 expected, not the 24 / 10 first estimated.

**Laptop run** (one pass each, no timing protocol):
- **The three least-squares solvers reach LiL-Q's point** at every size: ||N|| equal to 1e-14 relative. The error and the ratio match LiL-Q's to every printed figure: Burgers 2.01, 1.04, 1.00, 1.00 x delta_P at p = 10, 18, 26, 30; Poisson-Boltzmann H2 1.45, 1.81, 2.32 x delta_H2 at p = 10, 18, 22.
- **Against `expected_nlls_liln.json`**, the errors agree to 4 figures. Evaluation counts are the same, or differ by one or two (Poisson-Boltzmann `trf` at p = 10: 16 / 14 against his 21 / 13). LiL-Q's solves are identical: 5, 6, 6 on Burgers and 3, 4 on Poisson-Boltzmann.
- **scipy L-BFGS-B, Burgers:** it reaches LiL-Q's point in 78, 287, 620 iterations at p = 10, 18, 26 (his 77, 274, 594), and in 841 at p = 30. On Poisson-Boltzmann it stops at the cap at every size, as in his runs: H2 1.42, 1.67, 6.1 x delta_H2. At p = 10 and 18 that is slightly below LiL-Q's error, with ||N|| above LiL-Q's (2.706 against 2.688; 0.054 against 0.0469).
- **The four-method PyTorch L-BFGS, Burgers:** at p = 10 it stops on the f1 stall at LiL-Q's point, after 132 iterations. At p = 18 it reaches that point by the cap. At p = 26 and 30 it ends at the cap short of it: error 1.27 and 36.6 x delta_P, ||N|| 4.91e-6 against 4.15e-6 at p = 30. On Poisson-Boltzmann it ends at the cap close to the scipy values.

## 2026-11-13 -- Package 5, item 1, Beltrami: `--lambda-bc` / `--lambda-ic` in `p3_1_beltrami_certified.py`

- `config_for(size, lambda_bc=None, lambda_ic=None)` and `run(..., lambda_bc=None, lambda_ic=None)`. None keeps the delivered 10, so the delivered configuration is unchanged (test: same config, same row weights).
- The faces carry `lambda_bc`, the initial slab `lambda_ic`, each with the Package 3 shares (4/40, 8/40), as delivered. The interior rows are unchanged.
- **The pins**, read literally from Section 3 (`pin_scale` = 1): their squared weight stays `pin_scale x lambda_bc / N_p`, so they follow the new `lambda_bc`. They fix the pressure constant only.
- `run.json` records `lambda_bc` and `lambda_ic`. `terminal.csv` gains `lambda_bc`, `lambda_ic` and `stall_level` (||r|| at the rule's step, as in Package 4); delivered runs read as 10.
- Runs: B1 and B2 at level 1, with `lambda_bc = lambda_ic` in {1e3, 1e4, 1e6}, tagged `_lam1e3`, `_lam1e4`, `_lam1e6`, with eight iterates as delivered. Errors stay in L2 against the delivered delta_P.

## 2026-11-13 -- Package 5, item 1: the weight option, the norm of X, the fine Buckley-Leverett reference (`experiments/p5_1_weights.py`, `lilq/xnorm.py`, `lilq/references.cole_hopf_derivatives`)

**New options, old defaults.** `p2_16_certified.grid(..., lam_aux=LAM_AUX)` and `p3_2_bl_certified.collocation_blocks(..., lam_aux=LAM_AUX)` take the weight of the boundary and initial lines; at the default every array is bit-identical (tests). `p2_16_certified.tensor` also returns the mixed derivative (1, 1), which no existing run reads. On the laptop, item 1 at lam = 10 reproduces the delivered P2-16 runs (Bratu P = 100, Burgers P = 225, Grace stage 2) to 1e-13 in ||N||, ||r|| and eps_ref at every iterate; chi on the plateau differs by up to 18%, a ratio of round-off-sized differences, as in Package 4.

**The run** is Package 4's `logged_run`: termination disabled, K_max = 60, the coefficients of every iterate in `betas.npy`, the scaled identity of M3. The termination rule is read from the log.

**The norm of X** (`lilq.xnorm`): a tensor Gauss-Legendre rule, 96 x 96 (Buckley-Leverett: max(96, 2 p_ref) = 176), components weighted equally.
- Bratu: H2 of the p = 48 reference, from the Chebyshev coefficients stored in `bratu_ref_p48.npz` (they reproduce its field to 1e-14).
- Burgers: H^{2,1} by `cole_hopf_derivatives`, which differentiates the Cole-Hopf integrals (u_t from the heat kernel, not from the PDE). Section 3's check u_t + u u_x - nu u_xx = 0 holds to 5e-13 relative to the terms at the nodes (tolerance 1e-8); `references.json` records it.
- Buckley-Leverett: H^{2,1} of the fine LiL-Q solution below.

**The fine Buckley-Leverett reference.** The lifted sine x Chebyshev space at p_ref, weight 10^4, N/P = 10, the Package 3 guess of the case, stopped at the rule's returned iterate.
- **p_ref = 88 (P = 7,744), neighbour p = 80: the user's reading of "the largest size you can afford".** The cost is set by compute, not memory: gelsy runs at about 35 GFLOP/s whether on 16 laptop threads or a whole Grace node (Package 3, Beltrami B2), and a solve grows like p^6. Estimated, as 24-core jobs: p = 64 with 56, about 7 SU; 80 with 88, about 35 SU; 88 with 96, about 60 SU; the memory limit of a node (p about 150), about 1,000 SU or more. The neighbouring size is Section 3's: the H^{2,1} difference between two fine solutions.
- **The laptop ladder** (p = 24 to 64): the L2 difference from the finite-difference reference falls to 8.6e-6 (viscous) and 4.7e-5 (gravity) at p = 64; the H^{2,1} difference from p - 8 is 5.7e-3 (viscous) and 3.8e-2 (gravity), decreasing about like p^-2. Every item-1 run's delta_X exceeds three times the p = 64 figure except viscous tensor Chebyshev at P = 1,024 (delta_X = 0.014), so p = 88 should report every run.
- **Sensitivity:** recomputed against references at p = 48, 56 and 64, the reported H^{2,1} ratios change by less than 1% except at viscous tensor Chebyshev P = 1,024, where they still move by a decreasing amount (weight 10^6: 1.61, 1.47, 1.38). Between references at 88 and 96 the change there is estimated at about 2%.
- **The gate** is Section 3's: an H^{2,1} ratio is reported only where delta_X exceeds three times the neighbour difference (`x_ratio_reported`); the L2 ratio is always reported.

**The laptop runs** (all 96 scalar runs of item 1; Buckley-Leverett against a p = 64 reference):
- Bratu agrees with the advisor's indicative values (Gauss-Legendre grids) to about two figures, e.g. L2 / H2 at weight 10: 71.8 / 1.83, 16.1 / 2.63, 15.0 / 2.64 at p = 5, 10, 15 (his 74 / 1.8, 17 / 2.7, 15 / 2.9).
- Burgers: H^{2,1} ratios 1.01 to 1.13 at every size and weight; L2 ratios 1.3 to 5.
- Buckley-Leverett, viscous, tensor Chebyshev: at weight 10^3 the ratios agree with his to about two figures (4.87 / 1.11 against 4.81 / 1.11 at p = 8). At weight 10 they are about twice his in L2 (45 against 28 at p = 16). The cause is the split of the weight among the lines:
  - Our runs use the Package 3 rule his item 1 asks for ("unchanged except for the weight"): each line's squared weight is lambda x CC weights x |line| / |dOmega|, |dOmega| = 2.8. The initial line therefore gets lambda / 2.8 and each side line 0.4 lambda / 2.8.
  - His `ref_weight_bl.py` gives the initial line lambda and each side line lambda / 2.
  - **Laptop check** (scratch script; the same code with only the shares replaced by his): at weight 10, L2 / H^{2,1} ratios 8.97 / 1.30, 27.1 / 1.60, 32.0 / 1.33, 19.0 / 1.42 at p = 8, 16, 24, 32, against his 9.1 / 1.3, 27.6 / 1.59, 32.5 / 1.3, 19.3 / 1.34. At weight 10^3: 4.75 / 1.11, 10.8 / 1.15, 10.2 / 1.06, 5.8 / 1.15. The split accounts for the difference.
  - The report gives our runs (the Package 3 rule), his values beside them, and this check. No change to the runs.
- The laptop needed 42 minutes for the 64 Buckley-Leverett runs on 16 threads.

## 2026-11-13 -- Package 5, the plan: items 1, 2 and 4 before item 3; the readings of the instructions

The advisor's Package 5 instructions (13 November 2026) have four items: 1, the errors in the norm of X and the boundary weight; 2, LiL-N by nonlinear least squares; 4, the irregular domain at larger sizes and with random features; 3, the cost at a common accuracy. Items 1, 2 and 4 come first and get their own report. Item 3 waits for the advisor's reply to that report, which proposes the Bratu boundary weight item 3 uses.

**His reply to Package 4** (Section 1 of the instructions):
- M5 is judged on the stall levels;
- M3 is judged by the scaled identity, with the plain difference kept in the record;
- the manuscript quotes the ratios to delta_P to two figures;
- the manuscript no longer uses the class of a stall (A or C). The `class` columns stay in the files; no new decision is based on them.

**The advisor's scripts on the laptop** (numpy 2.4.2, scipy 1.17.0), before any code:
- `ref_weight_bratu.py` and `ref_weight_bl.py` reproduce `expected_weight_bratu.json` and `expected_weight_bl.json` to 4e-11 relative;
- `ref_nlls_liln.py`: the errors and residuals of the three least-squares solvers and of LiL-Q agree with `expected_nlls_liln.json` to three figures. The evaluation counts differ by one in places, and the L-BFGS iteration counts by up to 30% (round-off in a long line-search iteration);
- `ref_rf_pb.py` reproduces `expected_rf_pb.json` except at P = 800, sigma = 2, where the space is rank deficient (rank 693 to 695 of 800): 5 and 7 solves against 6 and 10, errors within 1.2% (H2) and 20% (L2);
- `ref_pb_large.py`, seed 0: stall levels 4.1e-8, 6.6e-10, 1.5e-11, H2 errors 1.7e-8, 1.8e-10, 5.0e-12, ranks 1,099, 1,345, 1,598 at p = 34, 38, 42, as Section 5 states; the rule fires at step 4, 4 and 5 (Section 5: 4). delta_L2 at p = 42 is 6e-15, at the level of round-off.
- Section 5's summary of item 4b ("3 to 5 solves", "1.1 to 4.5 times the best approximation") leaves out P = 800, sigma = 2, where his own file has 6 and 10 solves and ratios 13.6 and 8.3. The script decides; the report says so.

**Readings of the instructions (decided here, stated in the report):**
1. **Item 1 is untimed.** The configurations it repeats (P2-16, P3-2, P3-1) were untimed, and Section 3's per-run report has no time; items 2 and 4a ask for times explicitly. Timing the Beltrami runs by the protocol (warm-up and three timings to the returned iterate) would add about 180 SU (Package 3's logs: about 25 s per iterate at B1 level 1, 157 s at B2 level 1, whole node).
2. **The weights of item 1 are those of Section 3:** 10, 10^3, 10^4, 10^6 (Beltrami: 10^3, 10^4, 10^6 beside the delivered 10). The advisor's scripts also try weights that grow with p (p^3, p^4); they are not in the instructions and are not run.
3. **Where the errors are measured.** The L2 error and delta_L2 stay as delivered (the paper's 201 x 201 evaluation grids), so they are comparable with the Package 2 and 3 rows. The norm of X (H2 for Bratu; H^{2,1} = u, u_x, u_xx, u_t for Burgers and Buckley-Leverett) is integrated by a tensor Gauss-Legendre quadrature, as in the advisor's scripts, with the components weighted equally. delta in the norm of X is the least-squares distance in that norm (all components stacked), as `best` in his scripts.
4. **Item 2's L-BFGS** is the four-method runs' (`lilq.solvers.solve_lil_n`: PyTorch L-BFGS, history 100, strong Wolfe line search), with the tolerances zero and 2,000 iterations. The advisor's scipy L-BFGS-B (maxcor 100) is run beside it, since his expected values come from it.
5. **Beltrami's pressure pins:** `pin_scale` = 1, read literally. The pins' squared weight is `lambda_bc / N_p`, so they follow the new boundary weight. They fix the pressure constant only; Package 3's check K3 showed the errors do not depend on their scale (1e-3 to 1e3).
6. **Runs without expected values** (item 2 at Burgers p = 30 and Poisson-Boltzmann p = 22; item 4b's third draw and P = 1,600; item 1 outside the advisor's sizes) are reported as they come out.
7. **Checks.** Section 6 defines checks for item 3 only. For items 1, 2 and 4: every changed driver at its old settings reproduces the delivered rows (the new options default to the old behaviour), and the LiL-Q runs that repeat Package 4 reproduce its values.

## 2026-11-13 -- Package 4, the assembly: Grace's tree, the checks with the advisor's files, the Section 7 records (`experiments/p4_assemble.py`, `experiments/assemble_common.py`)

The *assembly* turns the extracted `package4.tar.gz` of the report job into the results folder of Section 7. It changes no computed number of a run.

**One shared module for every package's assembly.** `experiments/assemble_common.py` holds what Package 3's and Package 4's assemblies share:
- the commit check;
- copying Grace's tree;
- LF writing;
- `su.csv`;
- the per-job table of `hardware.json`;
- the BLAS, preflight and module lines of `environment.txt`;
- the package's `DECISIONS.md` entries;
- `provenance.json`.

`p3_assemble.py` now imports them. Its output is unchanged: `tests/test_p3_assemble.py` passes as before. The published `package3-results` branch records the commit that assembled it.

**The checks with the advisor's files.** The cluster had neither `expected_burgers.json` nor `expected_pb.json`, so it could not evaluate M1, M8, or M6's values at the five points. The assembly reruns both items' summaries on Grace's files with those files, then `p4_checks collect`.
- Grace's `checks.json`, `checks_item1.json` and `checks_item2.json` are kept as `*_grace.json`.
- Every verdict Grace gave must come out the same, or the assembly stops. A check Grace could not evaluate (M6's `null`) may take any verdict.
- The advisor's two files are not copied. `provenance.json` records their SHA-256.

**The tables stay Grace's.** The summaries also rewrite `terminal.csv` and the other tables from Grace's logs. The assembly compares them with Grace's and puts Grace's bytes back. Every column must agree within 1e-8 relative, except the columns of delta_P (the error of the best approximation in the basis) and the ratios to it. On Grace's tree, every other column agreed exactly.

**delta_P of item 2 is reproducible to about three digits at P >= 484.** delta_P is a least-squares projection (gelsy, rcond = eps) onto the basis restricted to the domain with holes, which is ill-conditioned. Its round-off reaches the fourth digit at the larger sizes. Grace, the laptop and the advisor's `expected_pb.json` ("best") give three values:

| P | delta_L2 spread (Grace, laptop, advisor) | delta_H2 spread |
|---|---|---|
| 100 | 2e-14 | 4e-15 |
| 196 | 2e-11 | 9e-13 |
| 324 | 3e-8 | 2e-10 |
| 484 | 9e-5 | 3e-7 |
| 676 | 9e-4 | 5e-6 |
| 900 | 1.4e-3 (Grace and laptop; the advisor gives no value) | 8.5e-5 |

- The assembly records the spread in `delta_P_across_machines.json` instead of stopping on it.
- The report gives the ratios to delta_P at p >= 22 to three significant figures.
- Item 1's delta_P (Burgers) agrees to 4e-11.

**The report job is not in Grace's `su_per_job.csv`.** It ran after the table was written, so its row comes from `sacct` after it ended (`--sacct-extra`), as for Package 3.

**M9 fails as Grace found:** 1b, E1 at tolerance 1e-5, a 22.6% spread of the three timings. Section 6.2's rule applies: the report gives all three timings and the median. It is a deviation recorded in the report, not a failure of the assembly; `p4_assemble.py` exits 0 once the folder is complete.

---

## 2026-11-12 -- Package 4: the Grace submission (`scripts/cluster/package4/`, `data/package4/`)

The p4 stage in `env.sh`, `sbatch.sh`, `submit_lib.sh` and `package2/stage_report.py` (`results/package4`, one commit, one lock), as for Package 3.

**The jobs** (`_generate_jobs.py` writes all six; `submit_p4.sh` submits them).

| Job | Class | Walltime | What | Laptop |
|---|---|---|---|---|
| `p4_preflight` | cpu | 0:30 | versions, inputs, the test suite, the points folder, `compare-points` | |
| `p4_timed` | timed-cpu | 0:20 | M0; the timings of 1a, 1b and 2a | about 5 min |
| `p4_item1` | cpu | 0:40 | 1a logged, 1b, 1c | 21 min |
| `p4_item2` | cpu | 0:20 | 2a logged, 2b, 2c, 2d, 2e, M7, the solution field | 11 min |
| `p4_item2_constants` | cpu | 1:15 | 2f, after `p4_item2` | 66 min one run after another; about 40 min side by side |
| `p4_report` | cpu | 0:15 | summaries, `checks.json`, sacct, the tarball | |

- **88 SU requested** (walltime x rate: 24 SU/h for cpu, 48 SU/h for timed-cpu), under the cap of 100 even if every job ran to its walltime. About 40 expected.
- Walltimes are about 1.5 times the laptop's stage times. Package 3's runs of the same constants recipe took 0.7 to 1.5 times the laptop's time on Grace.
- **M0 and every timing run on one whole node** at 48 threads, as `package1`'s and as Section 2.3 asks. That node's `hardware.json` and `environment.txt` go to `provenance/timed/` (`p4_checks.py provenance`).

**2f runs the three seeds side by side** (one process per seed, 8 BLAS threads each, 24 in all). Each process goes from p = 10 up, and p = 30 is last. Seed 0's process also takes the two extreme 2d sets, before its p = 30.
- **Measured on the laptop at p = 22:** the three seeds side by side took 321 s, against 567 s one after another at 24 threads (1.8 times faster, the same core count).
- **The per-run constants of `constants.csv` are the same either way:** the smallest c1, the largest c2 and the largest rho_r agree within 1e-6.
- **The per-iterate c1 and c2 are not.** At p = 22 the column-pivoted QR drops 12 or 13 near-dependent columns at the 1e-10 cutoff. Which ones it drops at a plateau iterate depends on round-off, so c1 takes 14 to 19 distinct values across the iterates of one run (0.084 to 0.092 for seed 2), whose coefficients agree to round-off. A different BLAS thread count moves an iterate between these values (up to 10% in c1). This is a property of the recipe, reported under Section 6.2's rule for the constants, not a change of the recipe.
- Each p = 30 run is stopped 5 min before the walltime if it is still running (`until_end`). It keeps every iterate it wrote, since `constants_by_iterate.csv` is written after each one. Section 6.2's rule then applies: the sizes up to p = 26 stand.

**The shipped Halton points are in the repository** (`data/package4/halton_seed{0,1,2}.npz`, 129 kB each, with a README). Every Grace job reads them.
- The preflight copies them into the deliverables' `points/` folder (`points --points data/package4`).
- `compare-points` records Grace's scipy draw against them.
- **The tests that need the advisor's point sets build them from these files.** A test that drew with the local scipy would fail on Grace if scipy 1.13.1 draws other points. That would stop the preflight and cancel every job.

**Checks M1, M6 (values at the five points) and M8 are evaluated at the assembly.** They compare with `expected_burgers.json` and `expected_pb.json`, the advisor's files, which are not in the repository or on Grace. The Grace report summarizes everything else.

**Every logged run of item 2 saves `beta_returned.npy`**, the iterate the rule returns (the last one if it never fires), as Section 7 asks for 2a.

**Review before the runs** (13 November; summaries and records only, no computed number changes).
- **A check with no verdict is not a failure.** Without `expected_pb.json`, M6 has no verdict on the cluster (u\* and rho at the five points), and `checks.json` had read it as failed. It now records `pass: null` with a note, and the area's own verdict as `area_pass`. `collect` combines the items as: false if any part failed, null if any part has no verdict, true otherwise.
- **kappa at the returned iterate.** Section 2.2 asks for kappa by SVD at the iterate the rule returns and at the last iterate. The `*_at_rule` columns of `terminal.csv` are the system of the step at which the rule fires (row k_s, as the reference scripts report the rank). `kappa_retained_returned` and `kappa_raw_returned` now add the system at the returned iterate (row k_s + 1). On the laptop rehearsal the two agree to the digits shown.
- `lilq/provenance.py` and `tests/test_provenance.py` had been committed with CRLF line endings by the UTF-8 fix (35ce117); they are LF again. The bundle normalizes line endings, so no cluster file changed.

---

## 2026-11-12 -- Package 4, item 2: Poisson-Boltzmann around three inclusions (`problems/poisson_boltzmann.py`, `experiments/p4_2_pb_inclusions.py`)

The advisor's instructions of 12 November 2026, Section 4. The reference script `ref_pb_inclusions.py` is the specification. Its `halton` and `boundary` are used unchanged, so that the point sets coincide.

**rho and the derivatives of u\* are in closed form, not SymPy** (the user's choice, 12 November).
- u\* is a sum of three Gaussians, so the derivatives are short and exact, and Grace's environment needs no new package.
- Agreement with the advisor's SymPy values (M6): within 6e-16 relative at his five points.
- `tests/test_poisson_boltzmann.py` compares the closed form with a SymPy derivation where SymPy is installed (skipped otherwise) and with finite differences everywhere.

**The Halton points are drawn on the laptop and shipped** (`data/package4/halton_seed{0,1,2}.npz`, the first 8,000 points in Omega).
- The first n points of a draw are the first n of any longer draw (tested), so every set of the package is a prefix of one draw per seed.
- The laptop's scipy 1.17.0 reproduces the advisor's points (his 1.18.1): the reference script's numbers agree within 0.3% for LiL-Q and 1e-10 for underdetermined collocation.
- Grace's scipy 1.13.1 is compared with the shipped points by the `compare-points` stage. It is recorded, never used.
- Grace's numpy and scipy are not changed, which keeps check M0 safe.

**Errors.** Relative L2 and H2 errors at every iterate go to `errors_by_iterate.csv`. `eps_ref` in `iterations.csv` is the L2 error; the logger's columns are not extended.

**2f, the norm of Y.**
- The 70 x 420 rule inside, and `boundary(4000)` with its weights on the boundary.
- Each block carries its total squared weight in the collocation set: 1 inside, lambda_d on the boundary.
- `experiments.p3_2_bl_certified.section6_row` is used unchanged.

**Timed region.** The construction of the collocation matrices from the shipped points, the assemblies, the solves and the residuals of the rule, stopped where the rule fires.

**Laptop rehearsal** (numpy 2.4.2, scipy 1.17.0; p = 14 and 22, seed 0, and all of 2d and 2e).
- 2a: the rule fires at the advisor's step. Stall levels and both errors are within 0.2% (M8 passes).
- 2d and 2e: every rule step matches. The H2 error / delta ratios match within 0.5%, except at P = 484 with 1.5, 2 and 3 interior points per unknown: 134.6, 52.2 and 8.7 against 136.3, 49.7 and 8.8. These systems are the worst conditioned of the sweep.
- 2b: the square-collocation runs that diverge differ from the advisor's run by run, in status, step count and the errors of the diverged iterate. The two runs that converge are the same (P = 100, approximate Fekete points). This is round-off in a diverging Newton iteration (numpy 2.4 against his 2.5); it is reported side by side, as Section 6.2 directs.
- At P = 484 the stall at the rule is classified conditioning-limited (C). Reported.

---

## 2026-11-12 -- Package 4, item 1: Burgers on Gauss points (`experiments/p4_1_burgers_gauss.py`)

The advisor's instructions of 12 November 2026, Section 3. The reference script `ref_burgers_enrichment.py` is the specification.

**Construction.**
- The trial space is the repository's `sin_cheb` (`Fourier1D(mode='sin')` on (-1, 1) times `Chebyshev1D` on (0, 1)), assembled in tensor form with x-major coefficients.
- On the laptop (numpy 2.4.2, scipy 1.17.0), item 1a matches `expected_burgers.json` at every p: the same number of solves, and stall level, error and delta_P within 1e-11 relative (M1 at p = 10 and 22: within 2e-14 and 1e-11).
- Item 1b matches the reference script's levels within 5e-10.

**Check M3 (the identity of Remark 1) is judged by a scaled difference.**
- The measure is ||(A beta - f) - N(beta)|| / || |A||beta| + |f| ||, at every iterate, against P eps. This is the scale at which the two vectors are formed (Section 4.1 of the manuscript).
- Package 3's K4 reading, the plain relative difference at k = 1, is still recorded. At 1a's k = 1 it is at most 1e-15.
- At the levels of 1b that start from an embedded iterate, the first iterate is already on the plateau. There ||N|| is about the stall level (down to 4e-6), and the plain relative difference reaches 1.8e-10 from cancellation alone. The scaled measure is at most 1.3e-16 everywhere.

**Check M5 is judged on the stall levels.**
- The stall levels of 1b's levels agree with 1a's within 3e-8. The errors of a level's returned iterate differ from 1a's by up to 2.3e-6 (variant E1) and 1.6e-4 (E2, p = 10).
- The reason: a level returns a different step of the plateau than the single solve (E2: n_s = 1).
- The reference script gives the same differences (its own enrichment against its own single solves), so the script decides. Section 3.3's "equal those of the single solves" holds to about 3 digits. Reported, not adjusted.

**Timed region.**
- A timing pass of 1a includes the construction of the level's collocation matrices, as 1b's must ("the assembly at each new level"), so that the comparison of 1b with 1a at the final P is like for like.
- The timed run stops when the rule fires, and its number of solves is recorded and compared with the logged pass (M9).

**`lilq/provenance._run` decodes subprocess output as UTF-8.** On Windows the locale's cp1252 failed on a git diff with non-ASCII text, which made `capture_git_info` raise (found when the documentation rewrite was uncommitted). This makes no difference on Grace; there is a test.

---

## 2026-11-12 -- Documentation rewritten; release-time notes on the article moved here

The README, `RELEASE.md` and `REPRODUCE.md` were rewritten to describe the code base, and they no longer track the article's status. The notes below were part of `RELEASE.md` at `v2.0.0`. They concern the article's text, not the code or the result files, so they are kept here unchanged. Their section, table and appendix numbers are those of the article version of 4 October 2026.

#### Numbers in the text

The text quotes many more numbers than these; the following were traced and
checked by hand at the release.

| Where | Numbers | Source |
|---|---|---|
| Section 6.6 | best-approximation errors 3.1e-1 ... 2.3e-14, ratios 1.3, 3.1, 5.7, 4.1, 40, and the field ratios 22 and 40 | MS `delta.py` (its output matches), on the exact solution with the CPU errors of `kovasznay_comparison.csv` |
| Section 6.11 | the held-out evaluation: 192 runs, fires in 69, 76 censored, residual within 0.04%, E_u within 1.75 (median 1.004), 0.98–1.04 of the error at the stop, 26 A-class stalls at P = 1,200 | `experiments/stopping_rule_table.py --oversampling-root` (`stopping_rule/stopping_rule_summary.json`, `stopping_rule_heldout.csv`); all match. The authors' `heldout.py` and `ns_eval.py` compute the same. |
| Table B.2 caption | 48 controls retraced every logged loss; the other six departed within the last 14 iterations | `experiments/stall_control_departures.py` (`stall_control_departures.csv`): matches |
| Appendix B.4 | the identity check: at k = 1, and its maximum over the logged iterations | `b2_check` in each run's `run.json`: `rel_err` of the `*_cpu_paper` runs (BL 1,024: 1.3e-5; gravity 1,024: 3.2e-8), `max_rel_err_over_run` of the `*_cpu_kmax` runs (BL 576: 4.2e-3; BL 1,024: 5.6e-2; Kovasznay 1,875: 1.4e-2): matches |

#### Corrections and notes at the v2.0.0 release

**`kovasznay_comparison.csv`** (Package 2, Section 2, item 4).
- **The change:** the F1 `eps_u` median is now the median of the final
  errors in `run.json`, not of the minimum logged error. The minimum
  logged error uses the exact solution to pick the best step.
  - GPU: 4.11e-5 becomes 4.19e-5.
  - CPU: 5.66e-5 becomes 5.88e-5.
- **Other columns that also changed:** `eps_v` and `eps_p_meanfree` were
  also taken from the final values, and the CPU `eps_p` median moved from
  3.42e-4 to 3.45e-4.
- **Where:** in `package1` (commit ce0afda; `A_calibration/results/`).
  Table 11 of the manuscript already carries the corrected values.
- **The superseded copy:** wave 4's `fixes/option_b/section46` copy of the
  file still holds the old medians. `fig_compA.py` reads that copy, but
  Figure 18 does not change between the two versions.

**Stall controls** (Package 2, Section 2, item 5).
- **The check:** `four_method_controls.csv` confirms the advisor's
  correction: four of the six late-departing controls depart at the
  original's last logged row before the stall, and two depart 13–14
  iterations before it.
- **The two runs:**
  - `bl_P1024_NiL-Q_s2_cuda` departs at iteration 8,140; the original
    stalled at 8,153.
  - `burgers_P400_NiL-Q_s2_cuda` departs at 5,800; the original stalled at
    5,814.
- **Effect:** the manuscript's statement ("retrace their original exactly
  up to the stall") is unaffected, because the departures fall within the
  stall window.

**Table 7** (`tab:bl_reference_errors`): four rounding slips, corrected in
the manuscript of 4 October. The values are the same as in the authors'
`A1_bl_lilq_errors.csv`; four cells had been rounded wrongly:

| Case | P | Column | Value | Printed | Should be |
|---|---|---|---|---|---|
| N_g = 0 | 576 | E_S (stop) | 9.0458e-4 | 9.1e-4 | 9.0e-4 |
| N_g = 0 | 576 | min E_S (k) | 9.0458e-4 (4) | 9.1e-4 (4) | 9.0e-4 (4) |
| N_g = -5 | 1,024 | min E_S (k) | 1.1477e-2 (54) | 1.2e-2 (54) | 1.1e-2 (54) |
| N_g = -5 | 1,024 | E_S (k = 60) | 1.1477e-2 | 1.2e-2 | 1.1e-2 |

**Gravity BL P = 64 in `package1`.**
- **What changed:** wave 4 reran every LiL-Q paper pass with K_max = 60, as
  the advisor's reply to wave 2 asked. `package1` therefore holds wave 4's
  `bl_gravity_P64_cpu_paper`, which reaches the target at k = 43; wave 2's
  had K_max = 20 and did not (`WAVES.json`, overrides).
- **The script:** the manuscript folder's `conv_data.py` asserted wave 2's
  version and built the curve to k = 43 from wave 1's K_max pass, so on
  `package1` it stopped before Figures 4 and 13. The authors' patched copy
  (4 October) accepts wave 4's rerun as it is; with it, all 20 figures
  regenerate pixel for pixel from `package1`.
- **Why the figures are the same either way:** the two curves agree to
  1.1e-16.

**Table 14** (`tab:darcy_training`): corrected in the manuscript of 4
October. Three NiL entries described the pre-GitHub notebook's per-field
recipe, not the network behind the NiL rows of Table 15; the loss weights
were added. `release_tables.py` now checks the table against the saved
networks and `problems/darcy.py`.
- **Why:** before wave 3, the authors decided to use one NiL formulation for
  all four fields (`DECISIONS.md`, Addendum v2.2), so that delta_FV compares
  NiL, LiL and the finite-volume reference on the same problem.
- **The three entries:**

  | Entry | Table 14 | The code that produced Table 15 (`problems/darcy.py`, `DarcyPINN`) |
  |---|---|---|
  | Activation | tanh / SiLU | SiLU |
  | Output (h*) | sigmoid | linear: `P_MID + P_HALF * net_P` |
  | Optimizer | Adam, StepLR | Adam, cosine annealing to 1e-5, gradient clipping |

- **Not listed in the table:** the loss weights (50 for the PDE, 20 for the
  boundaries).
- **Correct as printed:** the network size (2 x 32 per field, 3,555
  parameters), 150,000 iterations and float64.

**Appendix B.5** (`b5_check.md`): one discrepancy and six clarifications.
- **The discrepancy:** the four-method row's P range "25–1,051" mixes
  LiL's smallest P (25) with NiL's largest parameter count. NiL's counts
  are 37–1,051.
- **The code was not changed** to match the table.

---

## 2026-10-10 -- Package 3, after the advisor's reply: item 4's ranks, Beltrami's pressure delta_P, the BLAS

The advisor accepted Package 3 (reply of 10 October). He asked for three corrections for the
release; none needs a rerun.

**1. Item 4's ranks (his item 3.1).** `terminal.csv`'s `rank` is gelsy's (rcond = eps_mach):
full at every size. The paper reports the rank at max(N, P) sigma_1 eps_mach. That is now
beside gelsy's:
- `num_rank_svd`: at the last iterate;
- `num_rank_svd_min`: over the run.

They are 625, 889, 996 and 1,155 at P = 625, 900, 1,024 and 1,225, and every other column is
unchanged. Addendum 1 Section 5 counts this as information, not a failure. Items 1 and 2 are
full rank at both thresholds (kappa at most 3e4), so their statements and K7 stand.

**2. Beltrami's pressure delta_P (his item 3.2).**
- **The cause.** The least squares [pressure basis | 11 time-level columns] has N_p dependent
  columns (5, 6, 8 at B1, B2, B3): the level columns span the basis's modes T_j(t). gelsy at
  rcond = eps_mach kept them, the coefficients grew to 1e8-1e11, and round-off raised
  delta_P_p. On Grace the excess was 1.06e-4 (B1), 2.01e-4 (B2) and 8.1e-7 (B3) relative,
  his figures.
- **The fix.** `delta_P` now truncates the pressure least squares at the paper's threshold,
  max(m, n) eps_mach. An SVD projection and a pivoted-QR projection agree with it to 1e-11.
  The velocity fits have full rank and are unchanged.
- **At the assembly,** item 1's `terminal.csv` takes the new delta_P_p, delta_P_combined and
  their error ratios. Grace's are kept beside them (`*_grace`) and in
  `delta_P_reevaluated.json`. The velocity delta_P, recomputed there, must equal Grace's to
  1e-10, or the assembly stops.

**3. The BLAS (his item 3.3).** The provenance job's thread pools, loaded in the runs'
environment, show FlexiBLAS 3.4.4 dispatching to OpenBLAS 0.3.27
(`libopenblas_skylakexp-r0.3.27.so`) at 48 threads. The manuscript's "OpenBLAS 0.3.27" is
right. `environment.txt` now names both, from that record.

`experiments/p3_assemble.py` re-evaluates items 1 and 4 from Grace's files, as for L1. The
CSVs it rewrites keep Grace's line ending (CRLF), so a diff shows only the changed values.

Tests: `tests/test_p3_beltrami_certified.py` (the pressure delta_P equals the truncated-SVD
projection with N_p dependent columns; the old setting is off by 1.7e-4 there);
`tests/test_p3_burgers_large_P.py`; `tests/test_p3_assemble.py`.

---

## 2026-10-09 -- Package 3, the assembly: Grace's tree, L1 at this commit, the Section 9 records

`experiments/p3_assemble.py` builds `package3_results/` from the last report's tarball. That
tarball is wave 1 and B3 level 2: 11 jobs, all COMPLETED.
- **What is Grace's.** Every run and every summary is Grace's, at the runs' commit (97e463d,
  under the source lock), except L1. L1 reads only the logged CSVs, and is re-evaluated at the
  assembly with the corrected comparison. Grace's verdict is kept beside the new one in
  `checks_item4.json`.
- **`checks.json`** gathers K0-K8, item 3's all-digit re-solves, and L1-L4, each with its
  source file.
- **`su.csv`** is the report's `su_per_job.csv` plus the last report job's own row. That row
  comes from `sacct`, since a job's tarball cannot hold its own charge.
- **`hardware.json` and `environment.txt`** give each job's node, threads and allocation, from
  its log and `sacct.txt`, and the preflight's versions. The run jobs did not call
  `save_provenance`, so a short job did it after the runs.
  - **The job:** `p3_provenance.slurm`, job 20075205, 187 s on c205, 2.5 SU.
  - **Its setting:** the runs' class (timed-cpu, a whole node, partition medium), their
    environment and their source lock (97e463d).
  - **What it wrote:** `provenance_cpu/`, with its script; the CPU in `hardware.json` comes
    from it (Xeon Gold 6248R, 48 cores).

  The first draft of the report asked the advisor whether to run this. It is ours to
  decide, at 2.5 SU, so it was run instead.
- **The laptop's batch 0 K1 and K2** move to `laptop_preview/P3_checks/`. `P3_checks/` is now
  Grace's.

Tests: `tests/test_p3_assemble.py`.

---

## 2026-10-09 -- Package 3, after wave 1: check L1 compares a terminal row like with like

Wave 1 (bundle 97e463d) reported L1 failed, on one value. P2-12's k = 4 `norm_R_h` was
5.91211765423539e-05 against the control's 5.9121176541457504e-05: 9e-16 absolute, round-off
for a residual whose entries are O(1).
- **Every other value at k <= 4 was identical.** That covers norm_R_h and norm_Rlin_h at
  k = 0-3, and eps_ref at k = 0-4.
- **Why k = 4 differed.** P2-12's pass stopped there at the paper's target, so its k = 4 row is
  `LilQDiagnosticsTracker.finish`'s, and its norm_R_h is sqrt(the solver's loss). The control
  goes on to K_max = 60, so its k = 4 row is a solve row, and its norm_R_h is
  ||A^(4) beta^(4) - f^(4)||. The two are algebraically equal, but computed differently.
- **The control's sqrt(loss at iterate 4)** (`losses.csv`) is 5.91211765423539e-05: P2-12's,
  bit for bit.

**The correction (one line):** on a P2-12 terminal row, L1 compares norm_R_h with
sqrt(the control's loss at that iterate). It reads only the logged CSVs. So L1 is re-evaluated
at the assembly on Grace's files, and passes; no rerun is needed.

Also: `submit_p3.sh`'s closing hint now says to run wave 2 when every wave-1 job but the report
has finished, which is what the gate requires. It used to name only B3 level 1 and K0.

---

## 2026-10-09 -- Package 3, batch 4: the Grace submission, checks K0 and K8, B3 level 2's gate

`scripts/cluster/package3/`, `experiments/p3_k0_k8.py`; the p3 stage in `env.sh`, `sbatch.sh`,
`submit_lib.sh` and `package2/stage_report.py` (`results/package3`, one commit, one lock).

**K0** (Section 7). A random 600,000 x 7,984 matrix (4.79e9 entries, above 2^32; 38 GB), with
a consistent right-hand side.
- **The two solvers:** gelsy, and scipy's column-pivoted QR (`qr_multiply`, then the
  triangular solve).
- **Pass:** relative residual and relative error both at most 1e-12.
- **The laptop smoke run,** at a small size, passed at 1.9e-15.

**K8.** It reruns two of the paper's runs:
- the pinned Beltrami run, `solve_beltrami(pinned_config())`;
- the viscous BL run at P = 576, `run_bl.paper_setup(24, False)`.

It compares their iteration counts, and `norm_R_h` and `norm_Rlin_h` as printed strings, with
`package1`'s, at package1's 48 threads. K8 is Grace's: off Grace the digits differ, since the
BL system is rank-deficient.

**The jobs** (`_generate_jobs.py` writes all ten; `su_plan.csv` is unchanged).
- **Each Beltrami run runs under the advisor's own cap** (`timeout`):
  - B1 1 h; B2 2 h;
  - B3 level 1 235 min (inside its 4 h walltime); level 2 415 min (inside 7 h).

  A run stopped by its cap keeps its logged iterates, and its `run.json` status stays
  `running` (Section 8.2). The job goes on to its next run.
- **K5 and K6 of item 2 share item 2's pool** (`--with-checks`). The memory is small: the
  largest B_h is 20,480 x 1,025 (168 MB) and K5's B_Y 36,864 x 1,025 (302 MB). Six workers
  use a few GB of the `cpu` class's 32 GB.
- **The preflight checks all 25 input files** the jobs read before any compute job starts:
  - package1: K8's two runs, the four Darcy fields, the five elasticity sizes;
  - P2-10: compatible and specified, five sizes each;
  - the BL and Burgers references;
  - P2-12's P = 625 run.

  Item 3 would otherwise skip a missing logged residual silently. Run against the downloaded
  Grace trees (symlinked into Grace's layout), all 25 were found, and a missing one stopped it.
- **Job names** are `lilq-p3-<name>`, in lower case. The report and the gate find the logs by
  them.
- **Item 1's summary runs in the report job,** before the tarball. No Beltrami job summarized,
  since B1, B2 and B3 run in separate jobs.
  - It covers every Beltrami run so far, and runs again after B3 level 2.
  - It takes about 3 min and 6.7 GB on the laptop, mostly B3's delta_P.
  - Each report is now about 2 SU (`su_plan.csv`: wave 1 about 376 expected, all about 617).
  - If it fails, the tarball is still packed.

**Runs that stop or fail.** Grace runs everything once, so one run's failure must not cost
the others, and every run stopped by its cap must still be reported.
- **Item 1's summary of a run stopped by its cap** (Section 8.2). It reads the run's ranks from
  its log, since `run.json` records them only at the end. Before this fix it read rank 0, a
  false K7 failure, and K7 is a stop condition.
  - It counts only the iterates whose errors were written. The cap can strike between an
    iterate's log row and its errors.
  - A run with no `errors.csv` yet is not summarized.
- **Item 2.** K5, as long as the largest runs, now starts first. It had been queued after all
  48 runs, which could have ended the job near 112 min of its 120 at the laptop's pace. K6
  (P = 256) goes last.
  - **A run that fails** puts its own error (its stderr) into the job's log, and the other runs
    go on.
  - **The summary is still written,** and the job then exits non-zero naming the failures.
  - **A run that did not finish** is listed in `checks_item2.json` (its
    `constants_by_iterate.csv` is written at every iterate). It is never summarized or
    compared.
- **Item 3,** likewise: a configuration that fails shows its error, the others go on, and the
  summary is written.

**B3 level 2's gate** (`b3l2_gate.py`, run by `submit_p3_b3l2.sh`). It writes nothing. The
order:
1. **Already done (exit 1):** level 2 has a log, or is queued.
2. **Not yet (exit 2):**
   - `squeue` cannot be read;
   - any Package 3 job other than the report is still queued;
   - no Package 3 job has a log yet.
3. **K0 (exit 1 if missing or failed).** A failed K0 is a stop condition (Section 8.1).
4. **B3 level 1 (exit 1 if missing, or if its status is not `complete`;** Section 8.2).
5. **The launch rule** (Section 3.4).
6. **The budget.**
   - **The charge** is from `sacct` over every Package 3 job with a log, at Grace's rates
     (`wave_report.su_rows`). A job cancelled before it started has no log and no charge.
   - **Exit 2** if `sacct` cannot be read, lacks a job, or still shows one running.
   - **The guard:** the charge plus 336 is at most 850. B3 level 2's run stops at 6 h 55 min,
     so with a minute or two to start, its job charges at most about 334 SU. That leaves room
     for the report after it (about 1 SU).

A first draft took the charge from `wave_report.su_per_job`. That function writes
`su_per_job.csv`, and returns no rows when `sacct` fails, which reads as 0 SU charged and
passes the guard. The draft also found pending jobs only by their logs, which a pending job
does not have yet. Both are fixed here.

**Line endings.** Python's `write_text` on Windows writes CRLF. Seven files committed in
batches 0-3 had CRLF blobs:
- `DECISIONS.md`;
- the four `experiments/p3_*.py`;
- `lilq/certified.py`;
- `tests/test_p3_affine_certificates.py`.

They are LF from this commit. Nothing that ran changes, for two reasons:
- **The bundle** writes every text file with LF (`source_lock.normalized_bytes`).
- **The source lock's tree hash** is over the same normalized bytes.

Many older files are CRLF in this working tree only (checked out under the global
`core.autocrlf=true`; their blobs are LF). So the bash tests run on the extracted bundle,
never on a copy of the working tree.

Tests: `tests/test_p3_submission.py`, 29 in all:
- the scripts as generated, LF, their classes, caps and inputs, and the SU plan's 828 and
  1,164;
- the stage registered, and the report's tarball;
- the gate in 17 situations, and how it reads `squeue` and `sacct`;
- six bash tests: wave 1's dry run and chain, and wave 2 submitting, refusing, waiting, and
  its dry run.

Five more tests for the stopped and failed runs:
- item 1's summary of a run stopped by its cap;
- item 2's order, a failure, a failing run's real error, and its unfinished runs;
- item 3's failure.

---

## 2026-10-08 -- Package 3, Addendum 1: item 4, Burgers LiL-Q at larger sizes; the B2 convention

The advisor's addendum of 8 October adds item 4, and leaves the rest of Package 3 as
written.
- **Why.** LM networks reach a Burgers error of 1.6e-5 at P = 625, below LiL-Q's 3.7e-5 at
  the paper's sizes. Methods are compared at matched error, so LiL-Q's cost to reach 1.6e-5
  is needed.
- **The cap** rises from 800 to 850 SU, with 50 for item 4.

`experiments/p3_4_burgers_large_P.py`.

**The logged pass** is `problems.burgers.run_lil_q` (P2-12's driver) with
`run_burgers.paper_setup(N)`, unchanged but for the size. It has R_tol = 0 (for N > 25
`paper_setup` would default it to 1e-4) and K_max = 60, with the Cole-Hopf reference. The
sizes are N = 30, 32 and 35, with the P = 625 control; 40 runs only if no iterate at the
three reaches 1.6e-5.
- **kappa** comes from the tracker's own rule for P <= 3,200: SVD at every iterate, the last
  included. That is more than the addendum's "at the last iterate", and it changes nothing
  in the solve.
- **`iterations.csv`** is written by the unchanged driver at the end of the pass, not after
  every iterate. A pass takes minutes against a 1 h cap.
- **`losses.csv`** is the solver's own record (`QuasilinearMetrics.total_loss`): entry k is
  the loss at iterate k.

**Clean timing** (the paper's protocol, Package 1 wave 4, option B). For each size and
stopping iterate there is one untimed warm-up, then three clean runs (`diagnostics=False`),
reported as their median.
- **k_e:** the first iterate with error <= 1.6e-5.
- **k_r:** the iterate the termination rule returns.
- **The P = 625 control** is timed as the paper pass itself: its target, and max_iter 4.

**Checks:**
- **L1:** compares norm_R_h, norm_Rlin_h and eps_ref for k <= 4 with P2-12's
  `iterations.csv`, as floats. P2-12's terminal row k = 4 has no norm_Rlin_h; its pass stopped
  there at the paper's target.
- **L2:** the control's median against the paper's 1.18 s, within 15%.
- **L4:** every clean run's final loss equals the logged pass's at the same iterate, bit for
  bit, and every clean run takes exactly max_iter iterations.

**The B2 identity: Package 1's convention** (K4 of items 1 and 2, L3 of item 4). The
identity is judged at k = 1, below 1e-10, and the run maximum is reported, not tested.
- **The rule** is Package 1's (the entry "B2 in real runs" below). Near convergence R is a
  small difference of O(1) quantities, so cancellation dominates the relative difference.
  Package 1's K_max runs reached maxima of 5.6e-2 (BL P = 1,024) and 1.4e-2 (Kovasznay
  P = 1,875).
- **Why it matters here.** Item 4's passes run 60 iterates with no target, far past
  convergence: the maximum reaches 2.7e-6 at P = 1,225, while k = 1 is 4.0e-15.
- **The change to items 1 and 2.** Batches 1 and 2 had tested the run maximum. It passed on
  the laptop, but on Grace a converged iterate could have tripped a false K4 failure, which is
  a stop condition.

**Budget** (`package3_results/su_plan.csv`):
- item 4 is one exclusive-node job, 1 h (48 SU requested, about 12 expected);
- wave 1 is 828 SU if every job ran to its cap, under 850;
- B3 level 2's budget guard becomes: SU charged so far + 336 <= 850.

**Laptop rehearsal** (24 threads, 522 s with the timings):

| P | smallest error (k) | k_e | k_r (class) | to k_e (s) | to k_r (s) |
|---|---|---|---|---|---|
| 625 | 3.67e-5 (3), as the paper | none | 6 (A) | -- | 1.48 |
| 900 | 1.11e-6 (4) | 3 | 6 (C) | 1.68 | 3.41 |
| 1,024 | 4.36e-7 (47) | 3 | 6 (C) | 2.42 | 4.84 |
| 1,225 | 3.52e-7 (28) | 3 | 6 (C) | 3.72 | 7.27 |

- **Every size from 900 up reaches 1.6e-5 by iterate 3,** so 40 x 40 does not run.
- **L3 and L4 passed.**
- **L1 differs off Grace:** about 1e-14 relative in the norms, 1e-8 in the 7e-10 linear
  residual. L1 is Grace's.
- **L2:** the laptop's 0.97 s; it is Grace's too.

---

## 2026-10-08 -- Package 3, batch 3: item 3, a posteriori certificates for elasticity and Darcy

`experiments/p3_3_affine_certificates.py`.

**The re-solve is the paper's own run.** `solve_elasticity` and `solve_lilq_darcy` run
unchanged, and the system they pass to `scipy.linalg.lstsq` is captured with its solution
(`captured_solve`). So A_h, b_h and beta_h are the paper's run itself, and its residual is
compared with the logged k = 0 `norm_Rlin_h`:
- **Against Package 1** (the paper's elasticity, and Darcy), wave 2 at 48 threads.
- **Against P2-10** (`compatible`, `specified`), at 24 threads.
- **Both stacks are the same:** numpy 1.26.4, scipy 1.13.1, FlexiBLAS 3.4.4.
- **Each configuration runs in its own process** at its original thread count (`THREADS`),
  so the Grace re-solves can match to all digits. `--threads` overrides it on a laptop.

**The Y-system is built by row builders that follow the paper's code operation for
operation.** At the paper's own points they reproduce the captured system bit for bit, in
all 19 configurations (`assembly_matches_paper_bitwise`).

**Decisions within the instructions:**
- **Darcy's blocks** are the instructions' reading: Darcy-x, Darcy-y and continuity at the
  13,200 cell centres, weight 1, no boundary rows. The sqrt(K*) factors are part of each
  row's operator, not a row weight.
- **Zero rows (Section 6).** A block is left out of both systems when its rows are zero to
  round-off (|A| <= 1e-10 max|A_h|) and its data are zero.
  - In elasticity these are the u_x and u_y Dirichlet blocks on edges where the basis
    vanishes (bottom u_x, top u_x, left u_y, right u_y), and the lateral sigma_xx blocks
    where the lateral traction is zero (paper, compatible).
  - `specified` keeps its lateral sigma_xx blocks: they are zero in A but not in b, P2-10's
    inconsistent rows.
  - Single zero rows inside a kept block (the x = 0 corners) are kept; they add nothing to
    any norm.
- **The Y-norm, block-matched.** Each block carries its total squared weight in the
  collocation set:
  - elasticity: lambda per block, 96 x 96 Gauss-Legendre inside and 96 per edge;
  - Darcy: 4 x 4 Gauss-Legendre per cell with that cell's K*, each cell's weights summing to
    its centre row's 1.
- **Section 6 from the R factor.** B_Y = [A_Y | b_Y] enters only through its R factor,
  accumulated a chunk of cells at a time (`lilq.certified.tsqr`), because each quantity used
  is invariant under B_Y's orthogonal factor:
  - the column norms;
  - the column-pivoted QR of the unit-scaled B_Y (B_Y D P = Q Q' R' when R D P = Q' R');
  - the least-squares minimum and the residual at beta_h;
  - kappa(A_Y), from R's leading block.

  Darcy's B_Y is 633,600 x 3,170 (16 GB) at n_q = 4 and 1.43 M x 3,170 at n_q = 6 (K5); it
  is never held whole. Checks:
  - against the dense steps (item 2's `section6_constants`) on elasticity P = 200, it agrees
    to 1e-10;
  - with one Gauss point per cell (the centre, weight 1) the Y-system is the collocation
    system, and it gives c1 = c2 = rho_r = 1 (`tests/test_p3_affine_certificates.py`).

**Laptop rehearsal** (24 threads; 22 min with K5):
- **The certificates:**
  - elasticity: c2/c1 = 1.59, 1.75, 2.32, 3.00 and 4.14 at P = 50 .. 1,250; the three
    solutions agree to 3 digits (P = 50: 1.5891, and 1.5894 for `specified`);
  - Darcy: c2/c1 = 4.67 (S1), 5.48 (S2), 3.08 (S3) and 1.82 (SPE10); on span{A} alone S1 is
    1.70;
  - rho_r between 1.0003 and 1.024.
- **Where f is numerically in the span,** its column is dropped and rho_r is flagged
  round-off, as the instructions anticipate. That covers the paper's elasticity at every P,
  and `compatible` at P = 1,250.
- **K5 passed:** Darcy SPE10 at n_q = 6 changes c1 by 1.7e-7 and rho_r by 7e-11; elasticity
  at 144 points changes c1 and c2 by 3e-13.
- **The re-solves (laptop, so not to all digits):** `specified` matches P2-10 exactly at
  P = 50, 200, 450 and 1,250. `compatible` differs by up to 1.5e-5 relative where its
  residual is 8e-12. The paper's elasticity residuals are pure round-off (about 1e-14), so
  off Grace they do not match at all. Darcy differs by 5e-16 to 2e-14. The all-digit check
  is Grace's, at each run's thread count.

---

## 2026-10-08 -- Package 3, batch 2: item 2, Buckley-Leverett on CC-CGL grids (2a and 2b)

`experiments/p3_2_bl_certified.py`. It uses the paper's two cases and its flux
derivatives (`BLPhysics`, autograd) and quasilinearization, on `lilq.certified.bl_grid`,
with a weight per row.
- **2a's trial space** is T_i(2x - 1) T_j(2t/T - 1).
- **2b's** is (1 - x) + sin(i pi x) T_j(2t/T - 1). The lifting's terms go to the
  right-hand side.

**The assembly is the paper's.** At the paper's random grid and per-block weights,
`Rows.assemble` reproduces `buckley_leverett._make_lil_q_system_fn`, for both cases and both
spaces:
- A bit for bit;
- b to 1e-15 for 2b, which carries P2-9's lifting column with coefficient 1;
- the Newton identity to 4e-16.

**Decisions within the instructions:**
- **2b's lateral rows.** They are evaluated numerically, sin(i pi) about 1e-16, as P2-9,
  and kept in the solve. They are the zero rows that Section 6 leaves out of both systems.
- **The Y-norm.** Each block of the Gauss-Legendre quadrature carries that block's total
  squared weight in the collocation set, the lateral lines' 1 - w_0 included.
- **The Section 6 constants:**
  - B_Y's columns are scaled to unit norm, and the same scaling is applied to B_h, with a
    guard for a zero column.
  - rho_r's denominator is a `gelsy` least squares.
  - The round-off flag's kappa(A_Y) is sigma_1 / sigma_r over the numerical rank
    (max(m, n) eps sigma_1).
- **kappa of the collocation system** is computed at the last iterate only, by SVD
  (P < 3,200), and the A/C class uses it, as in item 1.
- **"Does not stall by k = 60, or oscillates" (Section 8.2)** is read as: the termination
  rule never fires within the 60 iterates. An oscillating run never meets the stall
  conditions, so the one test covers both. Such a run is run once more from the other guess
  (viscous: zero; gravity: the extended profile; for 2b the lifting is subtracted), and both
  are reported.
- **"At the rule's iterate"** in `terminal.csv` means the Section 6 row linearized at the
  returned iterate beta^(k_rule); it is the last row when the rule never fires. The loss
  target compares the CC-weighted ||R(beta^(k))||_h^2 at each k.
- **`lilq.certified.block_constants`:** a datum that is zero on its block (S = 0 on the right
  line) adds nothing to the span, so it is not a column. Otherwise its zero norm would
  divide.
- **The runs go side by side,** each in its own process with its BLAS thread count fixed
  before numpy loads. A run's numbers then depend on its thread count only, not on what runs
  beside it. K5 and K6 run at the sweep's thread count, so they compare like with like.

**Laptop, single runs:**
- P = 64: 11 s each.
- P = 1,024 at N/P = 20 (viscous, 2a): 755 s, of which 619 s are the Section 6 constants,
  computed at every iterate. It converges by k = 10, with eps_ref 1.1e-3, constants
  1.0000, and rho_r = 1.

**Laptop, the whole sweep** (`all --workers 6 --threads 4`, 8 October): the 48 runs took
67 min; then K5 and K6 took 49 min, K5 being most of it. Results:
- **No Section 8.2 rerun:** the rule fired in every run, all class A.
- **K4:** 1.3e-12 at most. K7 passed.
- **K5:** c1, c2 and rho_r change by 2.4e-13 at most, against 1e-3.
- **K6:** bit for bit.
- **eps_ref / delta_P at the rule's iterate:**
  - 2a viscous: 11-66;
  - 2a gravity: 5-22;
  - 2b viscous: 1.9 at P = 1,024, with eps_ref 9.4e-5 (P2-9's plain sine on the paper's
    grid: 6.9e-5);
  - 2b gravity: 6-28.
- **The Section 6 constants:** c2/c1 is near 1 from N/P = 10 up. The worst are 2b gravity at
  N/P = 5: up to 7.9 at the rule's iterate and 10.8 over a run, with rho_r up to 2.3. They
  are reported as they are (Section 8.2). The smallest c1 over every iterate is 0.163, far
  above Section 8.2's 1e-3.
- **On Grace,** K5 and K6 run alongside the sweep, not after it (batch 4).

**Tests** (`tests/test_p3_bl_certified.py`):
- the assembly against the paper's builder in all four combinations;
- the Newton identity;
- the Y-norm's block totals;
- the Section 6 constants on known cases (equal norms, a dependent column, a halved norm);
- 2b's zero rows;
- 2a's a priori constants (1.0212 at P = 64, N/P = 10; the S = 1 datum dropped; C6 at
  N/P = 5);
- tiny runs end to end (K4, K7, a K6 rerun kept out of the results);
- the other-guess scheduling.

---

## 2026-10-08 -- Package 3, batch 1: item 1, Beltrami on CC-CGL grids

**A separate solver path, not a branch in `solve_beltrami`.**
`experiments/p3_1_beltrami_certified.py` reuses the paper's physics, bases, `gelsy` solve
and error metric. Its own `System` assembles the same quasilinearization with a square-root
weight per row. `problems/beltrami.py` is untouched, so the paper's run cannot change; K8
still runs on Grace (batch 4).
- **The assembly is the paper's linearization.** Given the paper's equispaced points and
  per-block weights, `System.assemble` reproduces `solve_beltrami`'s own A and b on a small
  configuration (N_vel = 3, N_p = 4, 499 coefficients): bit for bit at k = 0, and to 1e-14
  at k = 1.
- **Memory** (Section 3.4, optional): u, v and w share one set of basis matrices, and A is
  preallocated, zeroed and refilled every iteration, with no list of row blocks.

**Decisions within the instructions:**
- **Pins.** The pins keep the paper's squared weight lambda_bc / N_p. K3 multiplies that
  squared weight by 1e-3 and 1e3, reading "pin weight" in Section 2.2's squared-weight
  convention.
- **kappa.** It is computed at the last iterate only (Section 2.4): by SVD for P < 3,200,
  otherwise by the paper's pivoted QR. The tracker's own conditioning is switched off. The
  tracker is not given `n_interior_rows` or `interior_weight`, as Section 2.4 says. The kappa
  time is recorded for B3 level 2's launch rule.
- **The termination rule's class (A/C)** uses that last-iterate kappa, since no kappa exists
  at the rule's own iterate. Class C means the round-off ratio at the rule's iterate is
  below 10 x kappa_retained x eps (`stopping_rule_table.classify`). By then the iteration has
  stalled, so kappa barely moves.
- **"The returned iterate"** in `terminal.csv` is the first iterate whose coefficient change
  is below 1e-9, the paper's criterion; the last iterate if none is. The combined error is
  also given at the rule's iterate and the last one, and `errors.csv` has every iterate (u,
  v, w, p shifted per level, the pin gauge, t = 1, combined).
- **rho_r (B1).** The Y-system has no pins, so its rank is P - N_p (the unpinned gauge modes).
  The denominator is a `gelsy` least squares. The round-off flag's kappa(A_Y) is therefore
  kappa_retained, sigma_1 / sigma_r over the numerical rank.
- **delta_P** is a dense `gelsy` least squares on the 21^3 x 11 grid. For p, 11 columns
  constant on each time level are added (Section 3.5).
- **K6.** `iterations.csv` is compared in every column except the three timings, which no
  rerun reproduces. `errors.csv` and every `beta_<k>.npy` are compared bit for bit.
- **A stopped run.** `run.json` is written at the start with status `running`, then
  completed. `iterations.csv`, `errors.csv`, `rho_r.csv` and `beta_<k>.npy` are written after
  every iterate (Section 2.1).

**Tests** (`tests/test_p3_beltrami_certified.py`):
- the assembly against the paper's solver;
- the Newton identity on a CC grid;
- B1 level 1's 160,386 x 1,393, and the pin weight;
- delta_P's level columns, a pressure varying only in time coming out at 1e-13;
- a run stopped at its second solve keeping its first iterate;
- tiny runs end to end: K3 (2e-15 against 1e-6), K4, K6 and K7 pass.

---

## 2026-10-08 -- Package 3, batch 0: the CC-CGL grids, the constants, checks K1 and K2, the SU plan

Package 3 is the advisor's instructions of 8 October 2026: runs inside the hypotheses of
Section 5.6. Beltrami (item 1) and Buckley-Leverett (items 2a, 2b) run on tensor CGL
grids with Clenshaw-Curtis (CC) weights; elasticity and Darcy (item 3) get a posteriori
constants on the paper's own sets. Cap: 800 Grace SU. There is one report at the end;
anything that is not a stop condition of its Section 8.1 follows the rules of 8.2 and is
recorded here.

**`lilq/certified.py` (new; nothing existing changed):**
- **The grids of items 1 and 2a** (Section 2.2):
  - `beltrami_grid(M)`: the M^4 interior, six faces with M^3 in their free coordinates,
    and the initial slab with M^3. The shares are 4/40 and 8/40; |dOmega| = 40 counts both
    slabs.
  - `bl_grid(P, r, T)`: the P2-16 Burgers rule on [0, 1] x [0, T], with |dOmega| =
    2 (1 + T).
  - A block carries its CC weights (sum 1) and its share. The squared row weight is
    lambda x share x w.
- **The interior constants:**
  - `interior_constants_kronecker`: the advisor's Kronecker shortcut on the repository's
    own nodes and weights (B10's `points_1d(..., 'cgl')` and `clenshaw_curtis_weights`);
  - `interior_constants_direct`: the SVD of the weighted evaluation matrix.
- **`block_constants`:** the advisor's routine (Section 2.3(b)), extended from lines to 3D
  faces and slabs. It uses tensor Gauss-Legendre with max(4M, 32) points per direction on
  faces, and max(4n, 400) on lines.
- **`cc_exactness`:** C4 of P2-16 at any dimension. The test polynomials are sums of
  products of random Legendre series, so the exact values come from the coefficients, and
  the check runs on each rule's own flattened points and weights.

**Check K1 passed** (`experiments/p3_checks.py k1`, run on the laptop with the script):
- **Printed digits.** All 30 printed values of Sections 3.3 and 4.2 match. So do the
  script's P2-16 check and its four Burgers lines.
- **Against the script's own functions:** the largest difference is 9e-14.
- **Direct against Kronecker:** they agree to 1.6e-15 at Beltrami B1 level 1
  (28,561 x 6,561), and to 1.3e-15 for BL P = 64, N/P = 10, in both cases. The tolerance
  is 1e-10.
- **The Burgers initial line:** the datum -sin(pi x) is dropped as numerically in the trace
  space (|R_ii| < 1e-10 |R_11|), as the advisor anticipated.

**Check K2 passed** (`p3_checks.py k2`): 144 rules, worst error 3.8e-14 against the
tolerance of 1e-12. They are:
- Beltrami: 6 grids x (interior, 6 faces, slab);
- BL: 2 cases x 12 grids x (interior, initial, two lateral lines).

**Decisions:**
- **The lateral lines of BL keep P2-16's weights.** A lateral line is the (n + 1)-point rule
  on [0, T] without t = 0. As in P2-16, its weights are kept as they are, summing to
  1 - w_0, not renormalized. Section 2.2 says to follow P2-16, and the difference is
  dropped endpoint weight w_0: 0.79% at P = 64, N/P = 5, and 0.2% or less on every other
  grid. The block constants normalize them
  anyway (Section 2.3(b)). K2 checks the rule the line is cut from, and records the line's
  own sum.
- **The interior lambda of BL is 1,** as P2-16's Burgers. Section 4.1 gives only the
  auxiliary lambda = 10.
- **The budget: by construction, never over 800 SU** (`package3_results/su_plan.csv`). The
  advisor's per-run caps for item 1 alone add up to 816 SU, and the expected total is 583.
  - Wave 1 has every job except B3 level 2. Its walltimes sum to 780 SU: K0 is capped at
    2 h (it needs about 1.25 h) and item 3 at 1.5 h (about 1 h).
  - B3 level 2 (7 h, 336 SU) is launched only if both the advisor's launch rule (Section
    3.4) and a budget guard hold. The guard: the SU charged so far plus 336 is at most 800.
  - So the charged total cannot pass 800, which would be a stop condition (Section 8.1).
  - In a job holding several runs, each run gets its own timeout at the advisor's cap.

Tests: `tests/test_p3_certified.py`:
- the printed values, P2-16's constants, and direct against Kronecker;
- the Burgers lines, and a face with and without a datum;
- the grids' rows and shares (B1 level 1: 160,386 rows; B3: 348,168 and 665,331, as
  Section 3.4);
- K2 failing on wrong weights and beyond its degree, and K2 on every grid.

---

## 2026-10-06 -- Package 2, Stage 2, batch 9b: the assembly as a script, run twice

**What happened.** The first real assembly (`python experiments/p2_assemble.py stage2 ...
--later-commit`, at d697ba3) stopped with `No module named 'experiments'`. Every test, and
both trial assemblies, had imported the module from the repository root. Run as a script,
the root is not on the path. The run stopped after the copies and the GPU merge, before the
summaries. No results were lost: it only copies from the tarballs.

Three faults came to light, all in `p2_assemble.py`, none in a result:
- **Imports.** It now puts the repository on `sys.path`, as `p2_1_scaling.py` does. The
  same gap had been hiding since batch 8: check C8' on the old-environment GPU runs imports
  `experiments.p2_1_scaling` inside a try/except. As a script it would have been logged as
  "failed to run", without stopping the assembly.
- **Assembling twice was not safe.**
  - `stage2_gpu` moved whatever GPU runs `out` held into `old_environment/`. On a second
    assembly those would have been the addendum's. It now copies the old runs from the main
    stage's folder, and the main copy skips the GPU runs when the addendum is given.
  - `stage2_references` compared Stage 2's references with `reference/` itself, which by
    then held Stage 2's files. A second assembly would have recorded every file as
    identical. It now compares with the copy in `reference/stage1/`, and takes "new in
    Stage 2" from the earlier record.
- **Relative paths.** The summary steps run from the repository, so a relative `--out`
  pointed nowhere. `stage2` now makes every path absolute.

**Checks.**
- `tests/test_p2s2_submission.py`:
  - the command line run as a script, from another folder, with relative paths and no
    `PYTHONPATH`;
  - assembling twice, for both the references and the GPU merge.
- Each new check was confirmed to fail on the code before the fix.
- A copy of the real `package2_results`, left as the stopped run left it, was reassembled
  with the command line. It matches a one-pass assembly file by file. The only differences
  are timestamps, the PDFs' creation dates, the commit the C8' checks ran at, and the new
  `FILES_CHANGED_FOR_ASSEMBLY.txt`.

---

## 2026-10-06 -- Package 2, Stage 2, batch 9a: Beltrami 22,288 does not fit on the A100

**What happened.** The GPU addendum (e5eb447) passed its preflight (20030355), including the
cuSOLVER QR probe. Its scaling job (20030356) ran every GPU size except the last: Kovasznay
P = 1,875-7,500, the N series, and Beltrami at 7,984 and 13,764. Kovasznay 3,675 now runs.
Beltrami at 22,288 (75,689 x 22,288) failed after its QR. The failing call was
`cusolverDnDormqr_bufferSize` (the Q^T b step), which returned
`CUSOLVER_STATUS_INVALID_VALUE`.

**Cause: a size limit, not a defect.** The same query on the laptop (RTX 5080, the CUDA 13
build of cuSOLVER) accepts every smaller system of the series and rejects exactly this one.
- ormqr's workspace is about m*k + k^2 + 256*m doubles. At 52,225 x 13,764 the query returns
  921,708,544. At this system it would be about 2.2e9, past cuSOLVER's 32-bit workspace
  size (2,147,483,647).
- **The workspace explains the measured memory.** At 13,764, two copies of A (the
  row-major input and geqrf's column-major copy) plus that workspace come to 18.87 GB. The
  addendum measured a peak of 18.83 GB.
- **At 22,288 the same sum is about 44.6 GB:** 13.5 GB for each copy of A and 17.6 GB of
  workspace. The A100 has 42.4 GB. The system would not fit even if cuSOLVER accepted it.

This is the "size at which it does not fit" that Section 10 asks to be reported. **No rerun.**
A rerun would end in the same place, the error is in the job's log, and the remaining sizes
had all run.

**Recorded as `did_not_fit`.**
- **`p2_1_scaling.does_not_fit`:** an ormqr workspace rejection now counts as `did_not_fit`,
  like out-of-memory. Only that call with that status does; anything else (a NaN in A, say)
  still raises.
- **`p2_assemble.gpu_did_not_fit_from_logs`:** writes the missing run.json from the Slurm
  log. It takes the run's series and size from the failed command line, and the error from
  the child's last line. It sets `recorded_from` and `recorded_by`, and writes nothing over
  an existing run.json.

**`p2_assemble.py stage2 --later-commit`.** The assembly runs the summaries, so it requires
the checkout to be at a locked commit (4f327f7 or e5eb447). The fix above came after the
runs. `--later-commit` accepts a descendant of both. It lists the files changed since the
addendum in `code/FILES_CHANGED_FOR_ASSEMBLY.txt` and records the commit in
`provenance.json`. Without git it still refuses.

**Not changed: the GPU solver.** QR of [A | b] would avoid ormqr altogether. It would bring
the peak to about 27 GB, so 22,288 would fit. But it would be a different GPU path from the
paper's and Package 1's, so it goes to the report as an observation, not into the code.

**Checks.** `tests/test_p2s2_scaling.py` (classification, the record, `run_one` on a CUDA
device) and `tests/test_p2s2_submission.py` (rebuilt from the job's real log lines, plus
`--later-commit`). No cluster bundle: nothing new runs on the clusters.

---

## 2026-10-06 -- Package 2, Stage 2, batch 8: the NVIDIA libraries, and item 7's GPU addendum

**What failed.** Item 7's GPU scaling job (20017337, retried as 20018277) failed at
Kovasznay P = 3,675, inside cuSOLVER's QR (`torch.geqrf`, `CUSOLVER_STATUS_INTERNAL_ERROR`).
P = 1,875 and 2,700 ran first. The GPU solver is byte-identical to v2.0.0. Package 1 never
went above P = 1,875, and the laptop (CUDA 13.0 build) ran every size.

**Diagnosis.** Diagnostic job 20028701 (Grace, A100), run from the review session at
Gbenga's request and read here, ran random float64 matrices through `torch.geqrf`:
- **In the jobs' environment:** the cuSOLVER loaded was the wheel's own (11.7.1). Even so,
  11,036 x 3,675 failed on three matrices, and so did a band around it: rows 11,030-11,100,
  columns 3,670-3,680, and with 4 zero rows padded. Every other shape of the GPU series
  passed.
- **With the wheel's `nvidia/*/lib` folders first on `LD_LIBRARY_PATH`:** the same
  cuSOLVER, and every shape passed.

So it was a mismatch of library versions in our environment, not a defect of cuSOLVER at
one shape (this corrects the reading of the first test, job 20024186). `env.sh` loads the
PyTorch module, which puts CUDA 12.6.0's libraries on `LD_LIBRARY_PATH`, which the loader
searches before the wheel's RUNPATH. Some of cuSOLVER's companions therefore came from the
module; cuBLAS is the likely one, which the new record will show.

**Fixes:**
- **`env.sh`:** after the venv, it puts the wheel's library folders first
  (`python -m lilq.cuda_libraries --ld-path`; no torch import, so CPU-only jobs are
  unaffected). It keeps the module's path in `LILQ_MODULE_LD_LIBRARY_PATH`. This applies on
  Grace and FASTER alike.
- **`lilq/cuda_libraries.py` and the preflight:** the preflight records the NVIDIA
  libraries actually loaded (from `/proc/self/maps`), with the `nvidia-*` wheel versions, in
  both environments (`cuda_libraries.json`, `cuda_libraries_module_first.json`). It requires
  the QR at 11,036 x 3,675 and at 5,564 x 1,875 to pass in the corrected one.
- **Each GPU scaling run** records its `cuda_libraries` and `LD_LIBRARY_PATH`.

**MAGMA was considered and dropped.** PyTorch's MAGMA QR does its panel factorizations on
the CPU, so a "GPU" series run with it would partly time the host's 48 cores.

**The GPU addendum.** `submit_p2s2g.sh` (`LILQ_WAVE=p2s2g`) reruns the whole GPU scaling
series, 1,875 and 2,700 included, so the curve has one environment. It writes
`results/package2_stage2_gpu`, locked to this commit, with the preflight first. It costs
380 SU requested, about 160 expected (`su_plan.csv`). It is the one exception to "one
commit": every other Stage 2 result is from 4f327f7.

`p2_assemble.py stage2 --gpu`:
- moves the main run's GPU runs to `P2_1_scaling/old_environment/`, and puts the
  addendum's in their place;
- runs check C8' twice. On the old-environment 1,875 point it uses Package 1's environment
  (`check_c8prime_old_environment.json`); on the new point, the usual summary, which shows
  whether the corrected libraries change the errors;
- lists the files that differ between the two commits in
  `code/FILES_CHANGED_IN_GPU_ADDENDUM.txt`;
- may run with the addendum's commit checked out.

**Not rerun.** The other GPU work used the old environment but not the failing routine:
item 5 (FASTER) and item 5b (Grace), which train networks with matrix products and LM
steps, and the preflights' GPU tests. All completed; the report says so in one line.

**Checks.** WSL ran the bash tests on a Unix-line-ending copy, under both clusters' job
environments: the addendum chain, `sbatch.sh` accepting `p2s2g`, and the earlier ones. The
`env.sh` lines were tested with and without wheel folders. Tests:
`tests/test_cuda_libraries.py`, and `tests/test_p2s2_submission.py`, which covers the
assembly's `--gpu`.

---

## 2026-10-06 -- Package 2, Stage 2, batch 7: the preflight's failure, and a shared $SCRATCH

**What happened.** Grace's preflight of the 97ec184 submission (job 20016267) failed on one
test, `tests/test_p2s2_darcy_hardbc.py::test_faster_submission_chain`. Its dependents were
cancelled (`--kill-on-invalid-dep`), and only the report (afterany) ran. No compute SU were
spent. The cause was the environment, not the code:
- A cluster job inherits its submission's environment (`sbatch --export=ALL`), which on
  Grace includes `CPU_PARTITION=medium`.
- The FASTER profile honours an inherited `CPU_PARTITION` (`${CPU_PARTITION:-cpu}`), so in
  that test the FASTER report job went to `medium` and the assertion expecting `cpu` failed.
- From a FASTER login shell the variable is unset, and the real FASTER dry run did use `cpu`.

The same leak (`CLUSTER=faster`) would have failed two of FASTER's wave tests
(`test_dry_run_checks_every_job...`, `test_wave_2_dry_run...`). These bash tests skip on
Windows, so the laptop suite never ran them.

**Fix.** An autouse fixture in `tests/conftest.py` clears `CLUSTER`, `CPU_PARTITION`,
`LILQ_WAVE`, `LILQ_MODULES`, `DRY_RUN` and `YES` before every test.

**How it was checked.** WSL (Ubuntu, bash) ran every bash test of the three files, through a
stand-in for pytest, on the 97ec184 bundle as extracted (Unix line endings, as on the
clusters), under a Grace job's and a FASTER job's inherited variables:
- the old code: Grace fails the preflight's test, FASTER fails the two wave tests;
- with the fixture: all pass on both. The one parametrized test (`test_b4_tasks...`) cannot
  run through the stand-in; it passed in Grace's real preflight.

**Grace and FASTER share `$SCRATCH`.** A Grace job's log could be read from FASTER, and the
lock deleted on Grace vanished on FASTER. So both clusters' jobs write into one
`results/package2_stage2`, under one source lock. That is right for one commit, but FASTER's
tarball then also holds a snapshot of Grace's item folders, possibly taken mid-run.
`p2_assemble.py stage2 --faster` now copies only `P2_15_darcy_hardbc` from it (tested: a
stale Grace folder in FASTER's part does not overwrite Grace's).

---

## 2026-10-05 -- Package 2, Stage 2, batch 6: item 5b, the Darcy control (added after the pre-submission note)

**Why.** The advisor requested it in his reply before the Stage-2 submission (5 October,
item 5), after the pre-submission note. Item 5 changes two things at once, the lifting and
the optimizer, so the control separates them:
- item 5 (lifting + LM) against 5b (the paper's rows + LM) isolates the boundary treatment;
- 5b against the paper's NiL run (rows + Adam) isolates the optimizer.

**What.** `p2_15_darcy_hardbc.py run --variant soft` takes the paper's network exactly as it
is (`DarcyPINN`):
- P = NN_h P_HALF + P_MID, with no lifting;
- its Dirichlet rows: (P - P_face) / P_BOTTOM at the 60 cell-centre abscissae of the bottom
  and top faces, each face 20 x a mean square;
- everything else as item 5: the residuals, the lateral rows, the seed, and LM with the
  same cap (2,000 iterations or 30 min) and logging. `log.csv` gains `bc_bot` and `bc_top`.

Check C3: r . r equals the paper's own `_compute_loss` on the paper's network, its Dirichlet
terms included (1.9e-16 on S2 seed 0, 1.7e-16 on S1 seed 0). The Jacobian is tested against
reverse mode, the Dirichlet rows included.

**Outputs:** `P2_15b_darcy_softbc_lm/<field>_seed0/` and `darcy_softbc_lm_rows.csv`. Each
variant's rows carry the other's delta_FV for the same field and seed, beside the paper's NiL
and LiL.

**Where.** Seed 0, the four fields, as an array of 4 on a Grace shared A100
(`p2s2_darcy_softbc_lm.slurm`). It is untimed, and its time is not quoted.
- It is job 18 of `submit_p2s2.sh`, after the references, and the report waits for it.
- It costs 240 SU requested (4 x 0.75 h x 80) and about 176 expected. Stage 2 on Grace
  becomes 1,514 requested and about 794 expected; FASTER is unchanged.
- `p2_assemble.py stage2` summarizes both variants.

**Laptop smoke run** (S1, seed 0, the cap cut to 5 min): 146 iterations, delta_FV 2.88e-3.

| S1, seed 0 | delta_FV |
|---|---|
| Item 5, lifting + LM (also 5-min smoke) | 2.22e-4 |
| The paper's NiL, rows + Adam (150,000 epochs, A100) | 2.14e-2 |
| LiL | 1.37e-4 |

The Grace runs are the result.

**The first submission was cancelled.** Stage 2 had been submitted on both clusters at
ecf8d48 before the reply was read. It was cancelled before any compute job ran, so that
everything comes from one commit with 5b in. The report jobs (`afterany`) started when their
dependencies were cancelled, and locked each `results/package2_stage2` to ecf8d48 (a `COMMIT`
file and nothing else). `scripts/cluster/README.md` now says to cancel the report job first.

---

## 2026-10-05 -- Package 2, Stage 2, batch 5: fixes from a review in another session

A separate session reviewed Stage 2's code at 28eccb6, at Gbenga's request. Each finding was
checked here before acting; what was confirmed is fixed below. The wording changes are made
in the entries they concern (items 4 and 5, below).

**Item 7: the timing is saved before the off-clock SVD.** `p2_1_scaling.run_one` wrote
`run.json` only after the SVD of the final system. For the largest Beltrami run
(`p2s2_scaling_cpu_b`, 6 h):
- the warm-up and the timed run take 3.2-4.4 h, scaled as P^3 to P^3.3;
- the SVD of about 67,000 x 22,288 comes after them;
- a walltime kill there would have lost the timing.

Raising the walltime would take that one job past the 300-SU skip threshold. Instead,
`run.json` is now written with `status: timed` as soon as the timing is measured, and
rewritten with `status: ok` when the errors, kappa and rank are done. A resubmitted series
skips a `timed` run, the summary uses its times, and check C8' skips it (C8' needs the
errors; its points are the paper's sizes, which are small). Test:
`test_the_timing_is_saved_before_the_svd`.

**Item 3: what the paper's loss target is compared with.** `k_target` compares the run's
CC-weighted ||R||_h^2 with the paper's target.
- **Bratu: the same quantity.** Its LiL loss puts all boundary points in one mean square
  (`problems/bratu.py`), the perimeter average the CC weights `|e|/|dOmega|` give.
- **Burgers: not the same quantity.** Its LiL loss sums the per-line mean squares
  (initial, left, right; `problems/burgers.py`), each weighted 1. The CC weights give the
  initial line 2/6 and each lateral line 1/6.

The conclusion does not change: under the paper's weighting the boundary terms weigh more,
so Burgers still never meets its targets. The report says so in one line.

**Not changed, after checking:**
- **Item 8's specified solution.** The advisor asked to "keep the run of the specified
  solution as it is and report it in one row and one sentence". The job keeps its five
  sizes, and the report shows one row.
- **FASTER's PyTorch.** The 2.10.0 requirement (ce4d776, 28 September) came after
  FASTER's venv was built on 2.9.1 (23 September). Only FASTER can tell whether it was
  upgraded since, so Gbenga checks before submitting; the upgrade command is in
  `scripts/cluster/README.md`.

---

## 2026-10-05 -- Package 2, Stage 2, batch 4: item 5 (P2-15), the Darcy network with hard Dirichlet conditions, on FASTER

**What** (Section 8, as the reply of 5 October, Section 1.1, settles it).
`experiments/p2_15_darcy_hardbc.py` takes the paper's Darcy NiL run (`DarcyPINN`, Table 15) and
changes two things only:

1. **The pressure output is lifted.** h* = y* + omega NN_h / 2, with omega = 4 y*(1 - y*), so
   that P = y* DELTA_P + omega NN_h P_HALF + P_BOTTOM. The Dirichlet data then hold exactly,
   and y* is the LiL lifting function. The factor 1/2 is the paper's output gain: its network
   gives P = NN P_HALF + P_MID, that is h* = 1/2 + NN/2. So one unit of NN_h moves the pressure
   by P_HALF in both runs, and the starting correction is at the paper's scale. Read literally,
   the advisor's h* = y* + omega NN_h would double it at mid-height. Gbenga chose the paper's
   gain on 5 October, after a review from another session pointed this out; the first commit
   (28eccb6) used the literal form.
2. **The optimizer is Levenberg-Marquardt** with item 2's F2 damping and stall rule. The
   target is 0 (tolerances 0, one restart). The caps are 2,000 iterations or 30 min of
   training time.

**Everything else is the paper's run:**
- three SiLU networks, 2 x 32 each, 3,555 parameters in float64, built after
  `torch.manual_seed(seed)` in the paper's order. That means the same initial weights for
  seeds 0, 1 and 2 (tested);
- the normalized inputs and output scales (u* and v* times V_SCALE, NN_h times P_HALF);
- the Darcy-x, Darcy-y and continuity residuals at the 60 x 220 cell centres, each 50 x a
  mean square;
- the paper's own lateral rows, U = 0 on each lateral face, each 20 x a mean square. So
  Section 8's -K dh/dn rows are not introduced, as the reply asks.

The paper's top and bottom Dirichlet rows vanish identically under the lifting, so they are
left out.

**How it is checked:**
- **Check C3:** at the start, r . r equals the paper's own `_compute_loss` on the lifted
  network to 1e-12, and that loss's Dirichlet terms are exactly zero. On S1 seed 0 the
  difference is at round-off (1.8e-16).
- **The Jacobian:** `vmap(jacrev)` per point over an explicit forward pass with input
  gradients through the SiLU layers. It is tested against reverse mode on the whole residual.
- **The error:** delta_FV against the finite-volume reference at the cell centres is logged
  every iteration, off the clock.

`experiments.p2_8_lm_networks.lm` gained one hook, a residual's own `log_columns` and
`log_values`, so `log.csv` carries Darcy's loss components. Item 2's logs are unchanged.

**Outputs:**
- per run, `P2_15_darcy_hardbc/<field>_seed<s>/`: `run.json`, `log.csv`,
  `pressure_field.npz`, `network.pt` and `hardware.json`;
- `darcy_hardbc_rows.csv`: Section 8's columns, plus the final loss, C3, and the paper's
  soft-BC Adam NiL and LiL delta_FV of the same field and seed (`--package1`).

**On FASTER:**
- `scripts/cluster/package2/p2s2_darcy_hardbc.slurm` is an array of 12 (field t // 3,
  seed t % 3) on a shared A100, with a 45-min walltime.
- `submit_p2s2_faster.sh` sets `CLUSTER=faster` and submits the preflight, the array
  (afterok) and the report (afterany). Its `--test-only` dry run and its chain were checked
  with a stand-in `sbatch`.
- FASTER's `results/package2_stage2` locks to the same commit as Grace's.
  `stage_report.py` names FASTER's tarball `package2_stage2_faster.tar.gz`, and
  `p2_assemble.py stage2 --faster` merges it and refuses another commit.
- The cost is 1,382 SU requested and about 700 expected, within item 5's 1,500 on FASTER.

**Laptop smoke runs (S1, seed 0, the cap cut to 5 min, RTX 5080):** about 150 LM iterations
each, at about 2 s per iteration in float64, stopped by the shortened cap.

| Run | delta_FV | Max difference |
|---|---|---|
| The paper's output gain (P_HALF; the code now) | 2.22e-4 | 4.5 psi |
| The literal gain (DELTA_P; 28eccb6) | 1.39e-4 | 3.0 psi |
| The paper's soft-BC Adam NiL, same field and seed, 150,000 epochs | 2.14e-2 | 183 psi |
| LiL | 1.37e-4 | -- |

**How to read it.** The run changes two things at once, the boundary treatment and the
optimizer, as the advisor designed it. So the gain over the paper's NiL cannot be credited to
either one alone; the report states the result with both changes named, and attributes it to
neither. A soft-BC + LM control would separate them. It is not in the package, and it is put
to the advisor as a question, with its cost. The A100 runs (2,000 iterations or 30 min) are
the result. The smoke runs are in `package2_results/laptop_preview/P2_15_darcy_hardbc/`.

Tests: `tests/test_p2s2_darcy_hardbc.py` covers:
- the lifting;
- the paper's initialization;
- C3 and the logged components;
- the Jacobian;
- a run and its rows;
- the job, and the FASTER chain and dry run. The bash ones are skipped on Windows and were
  run by hand.

`tests/test_p2s2_submission.py` covers FASTER's tarball name and the assembly's merge.

---

## 2026-10-05 -- Package 2, Stage 2, after the advisor's reply: item 4's normal-equation control, two variants

**Why** (the reply of 5 October, Section 3.1). As first specified, the control was Cholesky
with a shift of 1e-16 tr/P applied only on failure. It failed at the first factorization on
every ELM basis, with kappa(A^T A) about 1e21, which said nothing. He replaced it with two
variants. Each solves A^T A beta = A^T f at every outer iteration, with no penalty
(`problems/kovasznay.py`, `linear_solver`):
- **`normal_shifted`:** Cholesky of A^T A + s I, with s = f tr(A^T A)/P. The factor f is the
  smallest of {1e-16, 1e-14, 1e-12, 1e-10, 1e-8} that factors at the first iteration, then
  fixed. If the fixed factor fails at a later iteration, the run stops (`cholesky_failed`).
- **`normal_eigh`:** the pseudo-inverse through `eigh(A^T A)`, dropping eigenvalues below
  P lambda_max eps_mach, the normal-equation analogue of the QR rank tolerance.

The old `'normal'` setting is gone. The paper's runs (`'gelsy'`) are unchanged.

**What `experiments/p2_14_elm.py kovasznay` runs and records:**
- QR and both variants on the five ELM seeds, and on the surrogate (the paper's Chebyshev
  basis at P = 300). Every run is logged in full.
- For the normal runs, `iterations.csv` gains `kappa_AtA` and `shift_or_rank` per iteration.
- C5 for both variants: agreement with QR at k = 1 to 1e-8 on the surrogate.
- `summary.csv` gains `variant`, `shift_or_rank` and `basis` (`shared` for the ELM, as the
  reply asks under 3.4; `chebyshev` for the surrogate).
- `figures/normal_vs_qr` plots each variant's error history against QR's, one panel per
  basis.

The job's walltime goes from 2 h to 3 h, because the normal runs now take their 60
iterations. Stage 2's totals become 1,274 SU requested and about 618 expected, from 1,250
and 606.

**Result (laptop, sigma = 1 chosen by the sweep):**
- **The surrogate: no difference.** The three solvers give the same error history, ending at
  2.9e-2 after 9 iterations. C5 passes: 3.7e-13 (shifted, f = 1e-16) and 5.2e-13 (eigh, all
  300 eigenvalues kept).
- **The ELM bases: both variants stall.** kappa(A) is about 1e18-1e20 and kappa(A^T A) about
  1e21-1e22.

| Solver | u error, k = 60, five seeds | When it stops changing | Kept |
|---|---|---|---|
| QR (`gelsy`) | 1.8e-10 to 3.3e-10 | about k = 5 | rank 723-734 |
| `normal_shifted` | 2.6e-4 to 6.0e-4 | about k = 3 | f = 1e-12 on every seed |
| `normal_eigh` | 2.8e-3 to 9.3e-3 | about k = 3 | 228-233 of the 1,800 eigenvalues |

**What sets the stall level: the cutoffs.**
- The eigendecomposition drops eigenvalues of A^T A below P lambda_max eps_mach. That is
  singular values of A below sqrt(P eps_mach) sigma_max, about 6.3e-7 sigma_max at P = 1,800.
  It keeps about 230 directions.
- The shift f = 1e-12 tr(A^T A)/P damps singular values below about 1e-6 sigma_max (less,
  since tr/P <= lambda_max). The smaller shifts 1e-16 and 1e-14 do not factor, because
  kappa(A^T A) is about 1e21.
- QR (`gelsy`, rcond = eps_mach) resolves singular values down to about eps_mach sigma_max:
  rank about 730.

So each normal-equation variant stalls at the best approximation its cutoff allows. The
cutoffs are not arbitrary choices: forming A^T A in double precision leaves nothing below
about sqrt(eps_mach) sigma_max, and that is the squaring of kappa the manuscript's Section 7
conjecture names. The report states the cutoffs beside the stall levels (1e-4 to 1e-2, where
QR reaches 1e-10), not the stall alone as proof. The preview is in
`package2_results/laptop_preview/P2_4_elm_kovasznay/all`.

Tests: `tests/test_p2s2_elm.py` covers:
- each variant against `lstsq`;
- the shift chosen and then fixed, with a strict factorization;
- the pseudo-inverse against `pinv` on a rank-deficient system;
- the solver options and the failure path;
- C5;
- the driver at a small size, with the logs, summary and figure.

---

## 2026-10-05 -- Package 2, Stage 2, after the advisor's reply: items 2 and 6b, and Beltrami's CPU path

**Item 2 (reply, Section 2, 3.2): the reference error beside iterations and loss, every size
in the table.** `four_method_lm_medians.csv` gains `eps_ref_min` and `eps_ref_max` over the
seeds, for LM and for L-BFGS. `summarize` also writes `lm_vs_lbfgs.md`, with one row per
benchmark, P and device:
- LM's median iterations (with the markers), median final loss, and median `eps_ref` with
  its range over the seeds;
- the same three for L-BFGS (package1's GPU runs and their Stage-1 errors);
- the target loss.

Every size is there, the small ones included. On the laptop, Bratu P = 25 has LM's median
`eps_ref` 1.04 (0.066 to 1.5) against L-BFGS's 0.085. Times stay in the medians CSV but are
not in the table: the optimizers ran on different devices, so no ratio is formed.

**Item 6b (reply, 3.5): the advisor's labels.** The `basis` column reads `lifted_sine_x(1-x)`
and `lifted_sine_plain`, in place of `lifted_sine` and `lifted_plain_sine`. The run folders
are `bl_<case>_lifted_sine_x1mx_...` and `bl_<case>_lifted_sine_plain_...`, without
parentheses so they are safe in the shell. delta_P is on every row already, the paper's
bases and Bratu included.

**Beltrami (reply, 3.6): the statement and its test.** The GPU path was repaired in batch 4
(`_lstsq`, `gelsd` replaced by the shared GPU QR), and the CPU path is unchanged.
`tests/test_beltrami_release_identity.py` shows it:
- It runs the release tree (`git archive ab0484d`; `problems/beltrami.py` is the same at
  v2.0.0) and this checkout in two subprocesses on the same machine.
- The configuration is the paper's pinned one at a small size: N_vel = 3, N_p = 4, 499
  coefficients, three iterations, with and without the diagnostics.
- It asserts bitwise equality of the coefficients, the coefficient changes, and the logged
  `norm_R_h`, `norm_Rlin_h`, kappa, `gelsy` rank, `eps_u` and ||beta||.

Comparing within one machine keeps the test exact anywhere. It skips where git or the commit
is missing, such as the cluster bundle, so Grace's preflight is unaffected.

**The laptop previews** moved out of the session scratchpad, so the final report can set
them beside the Grace results (reply, Section 5). They are in
`Post-JCP/package2_results/laptop_preview/` (outside the repository), with an index.

---

## 2026-10-05 -- Package 2, Stage 2, after the advisor's reply: check C8 (item 6a), and a correction to batch 1

**What** (the advisor's reply of 5 October, Section 1.2). `check_c8` passes a rerun at Grace's
own run-to-run level:
- the same iterations;
- `norm_R_h` at every k within the level;
- the final loss and the final `eps_u` within the level.

The 1e-10 comparison of Section 12.3 (`passed_at_1e-10`) and the columns `gelsy` keeps, final
and at every k with package1's, are recorded beside it.

**Correction to batch 1 (below), found while writing this.** Batch 1 said package1's two
passes "agree only to 6.3e-5 (P = 576) and 1.1e-4 (P = 1,024)", from different Grace jobs.
From that it concluded that Grace does not reproduce these runs. That was wrong, and the
pre-submission note repeated it to the advisor.

- **Where the difference really is.** The two passes agree exactly (difference 0) at every
  shared k except the paper pass's last row. Their `eps_u` agrees exactly at every shared k,
  that row included, so the iterates themselves are identical.
- **Why that row differs.** It is the final iterate, with no solve after it, and
  `LilQDiagnosticsTracker` takes its `norm_R_h` from the solver's loss (`sqrt(total_loss)`).
  The K_max pass's row at the same k has a solve, so its `norm_R_h` comes from the assembled
  system, `||A^(k) beta^(k) - f^(k)||`. The two are equal in exact arithmetic (the
  quasilinearization identity) but differ by about 1e-4 at kappa about 1e16.
- **What this means.** Grace does reproduce these runs bit for bit across jobs. The 6.3e-5
  and 1.1e-4 compare two different computations of the residual.

**So the level is measured like for like.** It comes from the rows both passes computed from
a solve, and is at least 1e-10. For package1 that is 0, so the level is 1e-10, and the check
is the one Section 12.3 specified. The mixed-row figure is kept in the record
(`package1_paper_vs_kmax_mixed_rows`).

**Machine to machine.** The laptop differs from Grace by 2e-4 to 6e-3 in `norm_R_h` and up
to 1.7e-2 in `eps_u`, with the same iterations. At P = 1,024, `gelsy` keeps 1,008 columns
against Grace's 1,005 and 1,006. This is the cross-machine figure. It is larger than the
"about 1e-4" the advisor proposed to write in the manuscript, which came from the mixed rows.

Tests: `tests/test_p2s2_nu_refinement.py`. A difference on the paper pass's last row leaves
the level at 1e-10. A difference on a row with a solve sets the level. Differences beyond
the level fail, in `norm_R_h` and in `eps_u`.

---

## 2026-10-05 -- Package 2, Stage 2, after the advisor's reply: item 8 (P2-10), a manufactured solution compatible with the bases

**What** (the advisor's reply of 5 October, Section 3.2). The stall of the specified
solution (batch 2a, below) was a defect of the specification, and he replaced the
solution. `problems.elasticity.CompatibleManufacturedElasticityPhysics`:
- the solution u_x = e^{cos(pi x)} e^{cos(2 pi y)} sin(pi y)/10 and
  u_y = sin(pi x) e^{cos(2 pi x)} y e^y/20;
- derivatives in closed form, tested against sympy to 1e-13.

It meets every boundary condition of Section 6.5 with the paper's data types. The lateral
faces are traction-free (sigma_xx = 0 there to 1e-13, tested), so the lateral datum is the
paper's zero. Only the body force and the top traction sigma_yy come from the solution.
It matches the bases' symmetries: u_x is even in x and odd in y about the faces, and u_y is
odd in x. The exponentials keep it outside the span of both bases at every P.

**Also kept, as he asked: the specified solution.** It is reported in one row and one
sentence as the negative result.

`experiments/p2_10_elasticity_manufactured.py` runs both solutions:
- `rows.csv` gains the column `solution` (`compatible`, `specified`);
- run folders are `<solution>/P<P>/`.

The job stays the same (seconds).

**Result (laptop): the compatible solution converges with delta_P, with no stall.**

| P | error u_x | error u_y | delta_P (u_x, u_y) | error / delta_P (u_x, u_y) |
|---|---|---|---|---|
| 50 | 3.8e-2 | 1.1e-1 | 2.4e-2 | 1.6, 4.8 |
| 200 | 4.8e-4 | 2.1e-3 | 3.0e-4 | 1.6, 7.0 |
| 450 | 2.4e-7 | 1.2e-6 | 1.1e-7 | 2.1, 10.8 |
| 800 | 8.8e-10 | 4.5e-9 | 3.2e-10 | 2.8, 14.1 |
| 1,250 | 8.1e-14 | 4.2e-13 | 2.4e-14, 3.3e-14 | 3.4, 12.6 |

Every system has full rank, and kappa runs from 1.1e2 to 4.4e4. The specified solution
reproduces its stall at 0.22 (u_x) and 0.14 (u_y).

**Why delta_P is the same for both fields.** Up to P = 800 the u_x and u_y values agree to
three digits. Each field's slowest-converging factor is the same 1-D function,
e^{cos(2 pi t)} sin(pi t), in the same N-mode sine basis: in y for u_x, in x for u_y. So
the two best-approximation errors coincide until round-off separates them.

Tests: `tests/test_p2s2_elasticity.py`, covering the derivatives of both solutions, the
compatible solution's boundary data, and the rows of both solutions.

---

## 2026-10-05 -- Package 2, Stage 2, batch 6: the submission machinery

**On Grace:** `scripts/cluster/package2/submit_p2s2.sh` (the pattern of `submit_wave<N>.sh`,
through `submit_lib.sh`: the balance, a confirmation, `DRY_RUN=1`, dependency chaining).
- **`p2s2_preflight`** (shared-gpu): PyTorch 2.10.0, the GPU, the test suite with the GPU visible,
  so the GPU tests run, Beltrami's repaired path among them. It is the first job, so `env.sh`
  locks `results/package2_stage2` to the commit there.
- **`p2s2_references`** (cpu), after the preflight: every reference once.
  - Bratu p = 48/64 and C2;
  - Burgers with C4's checks;
  - the BL references of item 6a (C7);
  - the two BL references at nu = 0.1 for item 6b (`p2_9_bases.py --references-only`).

  The compute jobs' make-if-missing lines then do nothing. Item 1's Bratu job now makes its
  references only if missing; before, it always remade them.
- **The 14 compute jobs**, each `afterok` the references.
- **`p2s2_report`** (cpu), `afterany` all of them: `scripts/cluster/package2/stage_report.py`
  writes `sacct.txt` and `su_per_job.csv`, using `wave_report.su_per_job` at Grace's rates (which
  reproduced waves 2-3's charges). It packs `results/package2_stage2.tar.gz`: the whole stage
  folder and the stage's Slurm logs, found by the `lilq-p2s2-` job-name prefix, its own excepted.
- **Not in the chain:**
  - item 2's contingent A100 reruns: by hand, only if `gpu-list` names a configuration;
  - item 5 (FASTER, batch 5).
- **Plan:** 17 jobs, 1,250 SU requested (walltime x rate), about 606 expected; the preflight,
  references and report rows are added to `su_plan.csv`.

`submit_lib.sh` names Package 2's stages correctly ("Package 2, stage 2 (results/package2_stage2)");
the waves' wording is unchanged.

**On the laptop:** `experiments/p2_assemble.py stage2`.
- **The commit.** It refuses unless the local checkout is at the stage's locked commit: the
  summaries it runs are part of the results.
- **Copies:** the `P2_*` item folders, `su_per_job.csv`, sacct, the report log and the Slurm logs.
- **References.** Stage 2's go into `reference/`, since its results used them. A Stage 1 copy that
  differs moves to `reference/stage1/`, and `reference/stage2_vs_stage1.json` records the
  differences. The Stage 1 reference errors were computed against Stage 1's copies, which are
  kept.
- **`code/`:** both commits, and every file changed between `v2.0.0` and the stage's commit
  (Section 12.1, "new scripts").
- **Hardware.** The root `hardware.json` and `environment.txt` are the CPU scaling job's (a whole
  CPU node); each item folder keeps its own job's. `provenance.json` says so.
- **Summaries,** whose inputs (Stage 1's `scalar_reference_errors.csv` and
  `bl_reference_errors_networks.csv`) were made on the laptop and never existed on Grace:
  - item 1's work-precision figure;
  - item 2's rows, medians and figures;
  - item 7's scaling table, exponents and C8';
  - item 2's `gpu-list`.

  Each step is logged in `assembly_log.txt`, and a failure is recorded, not fatal.
- **Rehearsal.** A stand-in Stage 2 assembled from this session's rehearsal outputs (items 1, 2,
  3, 6, 7 and the references) into a scratch copy of `package2_results`. All four summary steps
  ran cleanly. The Bratu and Burgers references were bit-identical to Stage 1's, and Stage 1's
  folders were untouched.

**Tests** (`tests/test_p2s2_submission.py`):
- every Stage 2 job is submitted exactly once, or is the contingent one;
- the job-name prefix and the resource classes;
- the references job's contents;
- with a fake `sbatch`:
  - the dry run checks all 17 jobs with the account and no dependencies;
  - a real submission chains preflight -> references -> the 14 -> report (`afterany` on all
    14), without the contingent job;
- the stage report's tarball (the stage, the stage's logs, not its own or other stages');
- the assembly (references kept and compared, both commits, `code/`), and its refusal at
  another commit.

The bash tests were run under Git Bash, with Package 1's submission tests, which still pass.
`scripts/cluster/README.md` gains Section 4, Stage 2's steps.

---

## 2026-10-05 -- Package 2, Stage 2, batch 4: item 7b (P2-1), Beltrami scaling, and Beltrami's GPU path repaired

**Series** (Section 10): the pinned configuration of Section 6.7 at N_vel = 6, 7, 8 with N_p = 8, 9, 10,
i.e. P = 7,984, 13,764 and 22,288, on interior grids 8^4, 10^4 and 11^4. Same protocol as
Kovasznay (batch 3): its own process, warm-up, one timed run with the diagnostics off, peak
memory, then errors and kappa/rank off the clock.

**Errors** are the paper's: u, v, w, p and the pin-gauge p at each snapshot time (t = 1
included), and the time-averaged relative L2 errors (`rel_l2_*`).

**The rule for the larger sizes.** Section 10 fixes the interior grids and asks for "the boundary
rows and the eight pressure pins generated by the same rule as the paper's run for the respective
grid". The code's collocation table has no clean rule across N_vel (N_bc = 5, 6, 6 for N_vel = 4,
5, 6). The paper's own run gives N_ic = the grid (8) and N_bc = N_t_bc = the grid - 2 (6), and
that relation is applied:

| N_vel | grid | N_bc = N_t_bc | N_ic |
|---|---|---|---|
| 7 | 10 | 8 | 10 |
| 8 | 11 | 9 | 11 |

The pins are one per temporal level, i.e. N_p of them: 8 at the paper size, 9 and 10 above. The
pressure's spatially constant temporal modes T_j(t) x 1, j < N_p, enter only the pin rows: one pin
leaves an (N_p - 1)-dimensional null space (Package 1, Section 3.7), and N_p pins close it. So 8
pins at N_p = 9 would leave the system rank-deficient. "Eight" is read as the paper's count, not
a fixed number. **To state in the report.**

`beltrami_config(6)` equals `run_beltrami_pinned.pinned_config()` exactly (tested). The rows are
`beltrami_rows`: 4 equations per interior point, 3 velocity components on the 6 faces and at
t = 0, and the pins. That count is checked against an assembled system, and gives the paper's
21,816 rows at N_vel = 6.

**Beltrami's GPU path was broken, and is repaired.** `problems.beltrami._lstsq` called
`torch.linalg.lstsq(driver='gelsd')`. PyTorch refuses that on CUDA ("driver other than gels is not
supported on CUDA"), so no Beltrami GPU solve could ever complete. Package 1 ran Beltrami only on
the CPU, so it was never exercised. The branch also fell back to the CPU silently when no GPU was
present.
- **Fix:** the GPU branch now uses Kovasznay's validated GPU solver
  (`problems.kovasznay._lstsq_gpu_qr`: Householder QR, Q^T b from the reflectors, triangular
  solve; the algorithm of LAPACK's `gels`; full rank assumed), with its timing parts and peak
  memory. Section 10's "both devices run identical systems" holds by construction.
- Without a GPU, the branch now raises.
- **The CPU path is unchanged:** the paper's pinned Beltrami run (CPU, diagnostics off) gives
  coefficients and coefficient changes identical bit for bit to ab0484d.
- On the laptop GPU a small Beltrami system agrees with the CPU to 1e-8 (tested).

**Shared code, passive.** `solve_beltrami` keeps per-iteration `t_assemble`, `t_solve`,
`gpu_mem_peak_bytes` and `gpu_parts`, and returns the final system on request
(`return_final_system`), as Kovasznay's does.

**C8' for Beltrami.** The paper point is the pinned run (`beltrami_pinned`, clean CPU time 267 s).
Every snapshot error and the pin-gauge time-averaged pressure error must match to 1e-10, and the
CPU time must be within 15%. There is no paper Beltrami GPU point, so C8' has a GPU part only for
Kovasznay. **Attainable on Grace:** package1's pinned run and its K_max pass (separate jobs), and
the unpinned paper run (wave 2) against its K_max pass (wave 1), agree bit for bit on `norm_R_h`.

**A size that does not fit in 40 GB** is recorded as `did_not_fit`: the error, P, N and the bytes
of A (Section 10). Any other failure still stops the job.

**Jobs:**
- `p2s2_scaling_cpu_a` adds Beltrami N_vel = 6, 7.
- `p2s2_scaling_cpu_b` (new; timed-cpu, 5.5 h) is N_vel = 8 alone, about 1.6 h per run scaled
  as P^3 from 267 s. 5.5 h x 48 SU/h = 264 SU is under Section 1's 300-SU skip threshold, so it
  runs.
- `p2s2_scaling_gpu` adds all three Beltrami sizes.
- Each job writes its provenance to its own folder (`provenance_<device>_<job id>`), since the
  two CPU jobs may run at the same time.

**Laptop rehearsal** (31 GB RAM, RTX 5080 with 17 GB):

| N_vel | Device | N | Timed run | Peak memory | kappa | rank |
|---|---|---|---|---|---|---|
| 6 | CPU | 21,816 | 303 s (solve 295 s) | host 7.1 GB | 3.1e4 | 7,984 |
| 7 | CPU | 52,225 | 2,118 s | host 21 GB | 1.0e5 | 13,764 |
| 6 | GPU | 21,816 | 31 s | device 4.7 GB | | |
| 7 | GPU | 52,225 | 209 s | device 18.9 GB | | |

- Both row counts are the formula's. All four runs converge in 4 iterations.
- **Errors:** at N_vel = 6, u(t=1) 3.43e-4 and p(t=1) 7.51e-3, the paper's. At N_vel = 7, 1.5e-5
  and 8.9e-4. GPU and CPU agree to the printed digits.
- **N_vel = 7 on the CPU** was slowed by swapping: about 12 GB paged out, with 1 GB of RAM free.
  That makes its time, and the two-point exponent of about 3.5, laptop artifacts.
- **The laptop GPU's 18.9 GB exceeds its 17 GB.** Windows' driver lets CUDA spill into shared
  system memory; Linux on Grace does not. Scaled with A (x2.35), N_vel = 8 needs about 44 GB,
  so on the A100 it is expected to be recorded as `did_not_fit`, the case Section 10 asks to
  report. The handling is unit-tested.
- **N_vel = 8 was not run on the laptop:** its host assembly alone needs about 50 GB.
- **C8' on the Beltrami point passes even on the laptop:** all 26 recorded errors within 3.6e-12
  of package1's, and 303 s against 267 s (13.5%).

**Plan:** item 7 requests 696 SU (cap 900):
- `cpu_a` 2.5 h (120 SU);
- `cpu_b` 6 h (288 SU, under the 300-SU skip threshold);
- `gpu` 1.5 h (288 SU).

Tests: `tests/test_p2s2_scaling.py`.

---

## 2026-10-05 -- Package 2, Stage 2, batch 3: item 7a (P2-1), Kovasznay scaling in P and N

**Code** (Section 10): `experiments/p2_1_scaling.py` (stages `one`, `series`, `summarize`), built so
batch 4 adds Beltrami as further series.

**Series:**
- P series: p_d = 25, 30, 35, 40, 50 (P = 1,875-7,500), with the paper's grid formula, stop and
  K_max.
- N series: P = 1,200 at N/P = 3, 5, 10, 20, with the density chosen exactly as Component C
  (`k_for_ratio`, `_config`) on the paper's equispaced grid type.

**Protocol.** Each (series, size, device) runs in a fresh process, since peak host memory is a
per-process maximum:
1. one untimed warm-up;
2. the GPU peak counter reset;
3. one timed run with the diagnostics off (Section 10's single timing, disclosed in `run.json`);
4. the peak host memory (`ru_maxrss` on Linux; it includes the interpreter's baseline, about
   0.9 GB with PyTorch loaded) and the GPU peak (`max_memory_allocated`, Package 1's accounting);
5. off the clock: the errors (`make_test_error_fn`, the function behind package1's `test_eps_*`)
   and kappa and rank of the last system by SVD (`return_final_system`).

A finished run is skipped on resubmission.

**Shared code.** `solve_kovasznay` keeps `history['t_assemble']`, `['t_solve']` and
`['gpu_mem_peak_bytes']` per iteration, with the diagnostics off too. These values were already
measured, now appended; nothing else changes. The paper's Kovasznay runs (P = 75-1,875), two
B10 runs and the elasticity runs give results bit-identical to ab0484d (35 of 35 arrays).

**Check C8'.** At P = 1,875, E_u, E_v, E_p and the mean-free E_p must equal package1's to 10 digits
on each device, and the CPU time must be within 15% of package1's clean time.
- **Attainable on Grace.** Unlike BL (batch 1), package1's own two P = 1,875 passes (waves 1 and
  2, different jobs) agree bit for bit on every `norm_R_h` and on E_u, on both CPU and GPU, at
  kappa about 4e5.
- **On the laptop it fails, as expected:** errors at round-off (7e-13) differ by 8e-3 (CPU) and
  9e-2 (GPU) relative to Grace's, and the laptop time is not Grace's.

**Laptop rehearsal** (CPU 26 min, RTX 5080 GPU 5 min):
- Every run has full rank and converges in 6 iterations.
- **Times:**

  | P | CPU (s) | GPU (s) |
  |---|---|---|
  | 1,875 | 5.8 | 1.6 |
  | 2,700 | 20 | 3.6 |
  | 3,675 | 53 | 7.9 |
  | 4,800 | 105 | 13.8 |
  | 7,500 | 474 | 42 |

- **Exponents:** CPU time ~ P^3.13 and ~ N^1.15; GPU ~ P^2.34 and ~ N^0.99. The A100's lower P
  exponent is expected at these sizes: assembly stays on the CPU, and the QR is not yet in its
  cubic regime.
- **Memory at P = 7,500:** host 7.4 GB, GPU 4.5 GB, far below 40 GB.
- **kappa:** 3.9e5 (P = 1,875) to 4.8e10 (P = 7,500).

Jobs:
- `p2s2_scaling_cpu_a.slurm` (timed-cpu) and `p2s2_scaling_gpu.slurm` (timed) carry the
  Kovasznay series.
- Batch 4 adds Beltrami and sets their walltimes (the SU plan's 2 h and 1.5 h until then).
- `summarize` runs at assembly, after both devices.

Tests: `tests/test_p2s2_scaling.py`.

---

## 2026-10-05 -- Package 2, Stage 2, batch 2: item 6b (P2-9), boundary-conforming bases

**Code** (Section 9.2): `experiments/p2_9_bases.py`. New, plus a small refactor of item 6a's driver
(`write_reference`, one reference at a time; the reference it writes is bit-identical). LiL-Q,
K_max = 60 with the target off; the paper rule's stop is read from the log (the iteration is
deterministic).

**Bratu**, P = 25, 100, 225, from zero:
- `sin_sin`: `create_basis_2d('sin_sin')`, sin(i pi x) sin(j pi y), i, j <= p_d;
- `chebyshev_weak`: T_i(2x-1) T_j(2y-1) with the paper's weak rows (lambda_bc = 10);
- everything else is `run_bratu.paper_setup`, with `eps_ref` against the p = 48 reference.

**BL, both cases**, P = 64-1,024, from both initial guesses:
- `lifted_sine` is the basis as specified: S = (1 - x) + x(1 - x) sum beta_ij sin(i pi x) phi_j(t),
  with phi_j the mixed Fourier set in t (viscous) or the cosine set (gravity).
- **Made without touching shared code.** The lifting is one extra column with its coefficient
  fixed at 1, moved to the right-hand side. The system, loss and residual vector are the paper's
  own builders (`_make_lil_q_system_fn` etc.), so the quasilinearization and weights are
  exactly the paper's. The tracker's B2 check (A beta - b against the residual) is <= 4e-14 on
  every run.
- **Grid:** the paper's (the same call as `run_lil_q`; same counts and weights as the paper rows,
  tested).
- **Guesses:** `zero` is beta = 0 (S = 1 - x); `ic` is the paper's least-squares fit of the
  initial profile minus the lifting.
- **References:** nu = 0.1, refined to 1e-6 as in item 6a; gravity at nu = 0.1 is new here
  (8,000 intervals).

**Additions, labelled as such:**
- the paper's bases on the same references and machine (Bratu from zero; BL both guesses, as B8);
- `lifted_plain_sine`, BL with the same lifting and plain sin(i pi x) phi_j(t);
- `delta_P` on every row (the reference's least-squares distance to the trial space on the test
  grid, the lifting subtracted) and `eps_over_delta`.

**Why the plain-sine variant.** The specified factor x(1 - x) makes the space a sine series of
w / (x(1 - x)), w = S - (1 - x), which does not vanish at x = 0, 1, so it converges slowly. The
plain sine series of w does vanish there, and its odd extension is smooth because
S_xx(0) = S_xx(1) = 0 (f'(1) = f'(0) = 0). Best-approximation distances of the viscous reference:

| P | as specified | plain sine | paper's basis |
|---|---|---|---|
| 64 | 2.4e-2 | 6.1e-3 | 1.3e-2 |
| 256 | 9.2e-3 | 4.1e-4 | 1.0e-3 |
| 576 | 5.2e-3 | 1.0e-4 | 1.2e-4 |
| 1,024 | 3.4e-3 | 4.9e-5 | 2.4e-5 |

For gravity all three are within a factor of about 3 (the front dominates).

**Laptop results** (57 runs, 28 min):
- **Bratu sin_sin is poor:** eps_ref 3.1e-2, 9.5e-3, 3.0e-2, never meeting the target. Its space
  converges slowly (delta_P 5.5e-3 to 5.2e-4). Every sin(i pi x) sin(j pi y) has zero Laplacian
  on the boundary, where the solution has Delta u = -lambda = -6.2, so the collocated residual
  cannot vanish near the boundary.
- **Bratu chebyshev_weak** (6.7e-4 and 1.2e-4 at the stop, P = 100 and 225) is at parity with the
  paper's basis (3.5e-4, 5.8e-5).
- **BL viscous, `lifted_sine` as specified:** 0.11-0.15, never meeting the target.
- **BL viscous, `lifted_plain_sine`, the best basis tested:**
  - errors at the stop of 1.9e-3 (P = 256), 3.6e-4 (P = 576) and 9.9e-5 (P = 1,024) from the
    initial profile, against the paper's 3.8e-2, 9.0e-4 and 1.9e-4;
  - the paper's target met in 3-4 iterations at P >= 256 (2 and 9 at P = 64);
  - kappa 4e5-3e12 against the paper's 4e9-1e17, with rank 576 of 576 at P = 576 (the paper:
    561).
- **BL gravity:** the paper's cosine x Fourier basis is best (1.2e-2 at P = 1,024). The sine
  variants are 3e-2 to 7e-2 and do not meet the targets.
- **Consistency:** the paper-basis rows reproduce Package 1: gravity P = 64 from zero meets the
  target at k = 43, as wave 4; viscous P = 576 from the initial profile gives 9.011e-4, as
  item 6a's nu = 0.1 run.

**For Dr. Younis:** the x(1 - x) factor of Section 9.2 makes the lifted basis a poor
approximation space; the plain-sine lifting confirms Section 7.4's guidance for the viscous case.

Job: `scripts/cluster/package2/p2s2_bases.slurm` (cpu, 1 h). Tests: `tests/test_p2s2_bases.py`.

---

## 2026-10-05 -- Package 2, Stage 2, batch 1: item 6a (P2-2), the Buckley-Leverett nu-refinement

**Code** (Section 9.1): `experiments/p2_2_nu_refinement.py`, with stages `reference` and `runs`.

**Configurations:**
- Each run is `run_bl.paper_setup(N, gravity)` with only D = -nu changed: basis, random tensor
  grid (seed 42, N/P 9.75), weights, initial guess and K_max = 60 are the paper's.
- Viscous: nu in {0.1, 0.05, 0.02, 0.01} at P = 576 and 1,024, plus P = 1,600 at nu <= 0.02.
- Gravity: nu in {0.05, 0.02} at P = 576 and 1,024. It runs: item 6 spends far below the
  220 SU at which its skip rule would apply.
- nu < 0.01 is refused in code.

**Two passes, as Package 1's:**
- `paper`: the paper's loss target, K_max = 60. It gives the stop, its error and its field for
  the overshoot.
- `kmax`: target 0, all 60 iterations. It gives eps_ref at 60, kappa, rank, and the termination
  rule (n_s = 2, tau_chi = 0.1, tau_r = 0.01) with its A/C class (`stopping_rule_table`).
- P = 1,600 has no paper target, so it has the kmax pass only.

**References (C7).** Package 1's finite-difference reference is refined by doubling from 4,000
intervals until two successive solutions agree to 1e-6 on the 201 x 201 grid. Stored as
`reference/bl_fd_ref_<case>_nu<nu>.npz`. On the laptop:

| Case | nu | Intervals | Last difference |
|---|---|---|---|
| viscous | 0.1 | 8,000 | 1.5e-7 |
| viscous | 0.05 | 8,000 | 3.1e-7 |
| viscous | 0.02 | 16,000 | 2.7e-7 |
| viscous | 0.01 | 16,000 | 7.5e-7 |
| gravity | 0.05 | 8,000 | 7.3e-7 |
| gravity | 0.02 | 16,000 | 5.7e-7 |

Each reference takes seconds. SciPy's BDF integrator can warn ("invalid value encountered in
subtract") on a trial step it then rejects. The accepted solutions are finite, in [0, 1], and
identical bit for bit between two runs, and the refinement now refuses any reference that is not.

**Shared code.** `problems.buckley_leverett.run_lil_q` gains `reference_npz`: an `eps_ref` column
against a given reference, beside `eps_u` (the pattern of Bratu and Burgers). Without it nothing
changes: the paper's BL runs (both cases, every P) give coefficients, `norm_R_h` and `eps_u`
identical bit for bit to the released code (ab0484d).

**Check C8 cannot be met at 1e-10 for these two runs, even on Grace.** The nu = 0.1 reruns must
equal package1's `norm_R_h` at every k to 1e-10. On the laptop they differ by 2e-4 to 6e-3,
already 1.6e-10 at k = 0, amplified at kappa 1e16 (P = 576) and 9e16 (P = 1,024); at P = 1,024
gelsy keeps 1,007 columns against Grace's 1,004. The code is not the cause: release and
`v3-dev` give identical bits on the same machine. **Grace does not reproduce these runs to 1e-10
either:**
- package1's two passes share their first rows, but come from different Grace jobs (wave 1 at
  8a3f5f7, wave 2 at 905e58c);
- `solve_lil_q` and the BL code are identical between those commits;
- both ran on 48 threads;
- yet they agree only to 6.3e-5 (P = 576) and 1.1e-4 (P = 1,024).

What was done:
- C8 is implemented exactly as written: pass/fail at 1e-10.
- It also records, per pass: the same stopping iteration (the laptop matches on all four), the
  relative differences of the final loss and `eps_u`, and package1's own paper-vs-kmax agreement,
  the floor any rerun can reach.
- The job runs on a whole 48-thread node, package1's setting, for C8's best chance.

**For Dr. Younis:** C8 at 1e-10 is unattainable for viscous BL at these sizes; propose that it
read as agreement to Grace's own run-to-run level, with the same stopping iteration.

**Laptop results** (for the report; Grace's are the reported ones):
- **nu = 0.1:** target at k = 4; eps_ref 9.0e-4 (P = 576), 1.9e-4 (P = 1,024).
- **nu <= 0.05:** no run meets the paper's target in 60 iterations.
- **Error at the stop:**

  | nu | P = 576 | P = 1,024 |
  |---|---|---|
  | 0.05 | 3.6e-2 | 1.6e-2 |
  | 0.02 | 0.15 | 0.13 |
  | 0.01 | 0.22 | 0.19 |

- **Overshoot (Gibbs onset):** grows as nu falls, to 0.09 at P = 1,024, nu = 0.01.
- **P = 1,600:** the undamped iteration does not converge in 60 steps. The loss goes up and down
  (9.2, 6.7, 0.77, 0.98, ..., 0.24 at nu = 0.01). Errors are 0.25 (nu = 0.02) and 0.79
  (nu = 0.01), with overshoots of 3.4 and 5.1. At nu = 0.01 the termination rule never fires.
  N/P and the grid are the paper's, checked.
- **Gravity:** errors 3.3e-2 to 0.10; classed A everywhere.

Job: `scripts/cluster/package2/p2s2_nu_refinement.slurm` (timed-cpu, 1.5 h; 37 min on the laptop).
`su_plan.csv`: item 6's combined row is split into `p2s2_nu_refinement` and `p2s2_bases`
(batch 2). Tests: `tests/test_p2s2_nu_refinement.py`.

---

## 2026-10-05 -- Package 2, Stage 2, batch 0: item 2's A100 rerun job within the item's cap

The audit of 5 October (`Post-JCP/Package2_Stage2_status.md`, Section 6) found a problem in the
plan:
- The contingent A100 rerun job had 3.25 h of walltime: 624 SU requested at 192 SU/h.
- With the three CPU jobs (120 SU requested), item 2's requested total was 744, against its
  600-SU cap (Section 1).
- It also put the Grace total requested at 1,740, against the 1,548 approved.

**What runs is unchanged.** Billing is by elapsed time, and the job is submitted only if
`gpu-list` names a configuration, which the rehearsal says it will not.

**Fix:**
- Walltime 2.5 h: 480 SU requested, so item 2 requests exactly 600, and the Grace total is 1,596.
- 2.5 h covers 10 reruns of 15 min.
- The job runs `gpu-list`'s sorted order (BL, Bratu, then Burgers by increasing P). If the
  walltime ends first, the largest Burgers reruns are the ones dropped, as Section 5 requires.

Tests: the requested total of item 2's jobs is within the cap, and the `gpu-list` order.

---

## 2026-10-04 -- Package 2, Stage 2, batch 3: item 1's Burgers baseline (Section 4.3)

**Why now.** Section 4.3 runs "only if item 1 ends below 250 SU". Item 1 requests 144 SU and expects
about 52, so it runs. The batch-1 commit had left it out.

**Code:**
- `baselines/square_burgers.py`: square space-time Chebyshev collocation of the Burgers problem of
  Section 6.3 (nu = 0.1, u(x, 0) = -sin(pi x), u(+-1, t) = 0) on the p x p CGL grid.
  - The trial space is T_i(x) T_j(2t - 1), the space of item 3's Burgers runs.
  - Boundary rows at every x = +-1 point, the corners included (the initial datum vanishes
    there).
  - Initial rows at the interior-x points of t = 0.
  - The equation at the remaining (p - 2)(p - 1) points: the free-coefficient count of
    Section 4.3.
  - Newton from zero, LU, and the stop, K_max, history and plateau conventions of
    `square_chebyshev`, whose `solve_linear`, `TOL` and `PLATEAU` it uses.
- `experiments/p2_3_classical.py burgers`, with the 4.1 protocol: a diagnostic run, then one
  warm-up and the median of three clean runs.
- The work-precision figure gains a Burgers panel, and draws only the problems whose stages ran.
- Job `p2s2_classical_burgers.slurm` (timed-cpu, 1 h).

**One reading of the text.** Section 4.3 says the paper's LiL-Q Burgers runs "are not rerun; their
reference errors come from Section 6.2", and also "timing as in 4.1". 4.1 reruns the paper's
LiL-Q in the same job for the same-day time ratio, and takes its errors from elsewhere. Burgers is
done the same way: LiL-Q is rerun for time only (seconds), and its errors are Stage 1's. To state
in the report.

**Laptop rehearsal:**
- Every size has full rank and converges in 5-6 Newton iterations; kappa runs from 2.4e2 to 2.1e4.
- Errors against Cole-Hopf: 1.75e-1, 5.4e-2, 4.8e-3, 9.2e-4 and 1.55e-4 at 30, 110, 240, 420 and
  650 free coefficients.
- Refinement continues spectrally (9.8e-8 at p = 48), so the solver and the reference agree far
  below the reported sizes.
- **Finding:** unlike Bratu, the paper's LiL-Q is the more accurate at matched size on Burgers:
  5.7e-3, 2.2e-3, 1.9e-4 and 4.6e-5 at P = 100, 225, 400 and 625.

**A laptop timing artifact to check in Grace's results.** The square solve's time jumps from
0.013 s at p = 17 to 0.54 s at p = 22. A 484 x 484 LU takes 0.09 s with the laptop's 24 BLAS
threads and 0.002 s with one: thread start-up dominates the mid-size solves. Grace runs at the
paper's 48 threads, as Section 4.1 prescribes, and the same-day LiL-Q runs share the setting.
If Grace shows the same jump, report it beside the times rather than changing the protocol.

Tests: `tests/test_p2s2_classical.py`. They check:
- the row counts and squareness;
- the quasilinearization identity;
- the residual of x(2t - 1) by hand;
- spectral convergence against a fine solution;
- the stage's outputs and the job.

---

## 2026-10-04 -- Package 2, Stage 2: the references are written atomically

Several Stage 2 jobs make the Bratu or Burgers reference in `$PKG/reference` when it is missing:
the certified grids, LM and ELM. Item 1's Bratu job always rewrites the Bratu reference (it needs
p = 48 and 64). Jobs running at the same time could therefore read a reference while another job
was writing it.
- `lilq.references.save_npz_atomic` and `write_text_atomic` now write to a temporary file beside
  the target and rename it, so a reader sees the old file or the new one, never part of one.
- The writers are deterministic, so either is the same reference.
- The values are unchanged; only how the files are written changed.

---

## 2026-10-04 -- Package 2, Stage 2, batch 2d: item 2 (P2-8), NiL-N trained by Levenberg-Marquardt

**Code** (Section 5): `experiments/p2_8_lm_networks.py`. It is new and changes no earlier run.
- **The same runs.** Each benchmark's own `run_nil_n` is called with the four-method configuration
  and seed, and its `solve_nil_n` is swapped for the LM trainer during the call (`mock.patch`).
  So the network, pretraining, collocation set, data, weights and target are Package 1's code,
  not a copy.
- **LM needs the residual as a vector:**
  - every line is weighted by sqrt(lambda / n_line), so that r . r is the NiL loss;
  - the input derivatives come from an explicit Taylor-mode pass through the tanh layers;
  - J comes from `vmap(jacrev)` per point. Batched autograd through the Package 1 residual was
    exact too, but took 51 s per Jacobian at P = 625. A whole LM iteration now takes about
    0.06 s there.
- **C3** compares r . r at iteration 0 with `solve_nil_n`'s objective (the Package 1 residual
  functions) on the same network, to 1e-12. It passed on every rehearsal run: at most 3.8e-16,
  Bratu, Burgers and BL. The Package 1 run's own start is recorded beside it (`package1_start`):
  - Bratu P = 25 seed 0 on the GPU agrees to 4e-15;
  - BL P = 64 to 3e-10, because the pretraining ran on another device.
- **The LiL-normalized boundary term** (`bc_loss_lil`, `loss_lil`) is logged beside the NiL one.
  It differs only for Bratu, where LiL pools the four edges.

**Choices:**
- **The F2 schedule unchanged:**
  - the step equation (J^T J + mu diag(J^T J)) dtheta = -J^T r, with the diagonal floored at
    1e-12;
  - mu0 = 1e-3, x0.2 on an accepted step and x5 on a rejected one;
  - acceptance if and only if the loss decreases.
- **"f1" for LM.** A lost step is mu > 1e16 without an accepted step. The restart resets mu to mu0;
  a second loss in a row is `optimizer_stall`. F2's 20-step stagnation tolerance is off (tolerances 0).
- **Logs:**
  - `loss` is r . r, the quantity tested against the target. It differs from the component sum
    in the last bit.
  - `eps_ref` is computed every iteration, off the clock, as F2's test errors are.
  - BL's `eps_ref` is against `problems.buckley_leverett.reference_solution`: Section 6.2 has
    references only for Bratu and Burgers.
- **Medians** (`four_method_lm_medians.csv`):
  - the tables' markers (`*`, `dagger`, r/3), plus `W` for the wall-time cap;
  - beside each row, the NiL-N (L-BFGS) medians of the tables' own (GPU) runs. Times on two
    devices are not comparable, so the report compares iterations and losses.
- **Resume:** a run whose `run.json` exists is skipped, so a timed-out job can be resubmitted.

**Laptop rehearsal** (Bratu all 9 runs; Burgers and BL seed 0):
- **No run comes near the 15-min cap.** At most 0.06 s per iteration at Burgers P = 625: 2,000
  iterations take about 2 min. The GPU reruns of Section 5 should not be needed.
- **Where L-BFGS stalls, LM reaches the target:**
  - Burgers P = 225, 400, 625: 52, 180 and 443 iterations, final loss 2e-5, 1e-7, 5e-9, eps_ref
    1e-3, 4e-5, 9e-6. NiL-N (L-BFGS) stalls at 2e-5 to 3e-5 at all three sizes.
  - BL meets the target at every size, P = 1,024 in 119 iterations. L-BFGS needs 7,436 there and
    reaches it on 2 of 3 seeds.
  - Bratu P = 100 and 225 end at the 2,000-iteration cap, but 10x and 140x below L-BFGS's
    stalled loss: medians 2.3e-4 and 5.3e-6, against the targets 1e-4 and 2.5e-7.
- **Bratu P = 25: a loose target met by a non-solution.** h = 4, so 37 parameters. Seed 0 meets the
  target (loss 0.16 < 0.25) with a function whose centre value is -0.18, against the solution's
  0.87: eps_ref 1.04. Seed 1 stays at loss 5.3 (a local minimum) for all 2,000 iterations. For
  the report.

Jobs: `scripts/cluster/package2/p2s2_lm_networks_{bratu,burgers,bl}.slurm` (timed-cpu, 0.5, 1 and
1 h). BL runs: it is cheap, so far more than 150 SU remain under the item's cap. Tests:
`tests/test_p2s2_lm_networks.py`.

**Review fixes, same day:**
- **Provenance per job.** The three CPU jobs run at the same time, and each wrote `hardware.json`
  and `environment.txt` into the same folder. Each now writes to
  `P2_8_lm_networks/provenance/<benchmark>_<device>/`.
- **The L-BFGS reference errors.** Only the final L-BFGS models were saved. `summarize
  --lbfgs-errors` reads their final `eps_ref` from the Stage-1 CSVs (`scalar_reference_errors.csv`,
  `bl_reference_errors_networks.csv`, GPU rows). It puts them in the medians
  (`lbfgs_eps_ref_median`) and on the figure, as a marker at the run's final time.
- **What they show:**
  - LM's lower loss gives a lower error at Burgers P = 400 and 625 (4e-5 and 9e-6 against 7e-4
    and 6e-4) and at BL P >= 576.
  - It does not at Burgers P = 225 (1.0e-3 against 9.8e-4).
  - At the smallest sizes LM is worse: Burgers P = 25 0.45 against 0.13, BL P = 64 0.083 against
    0.048, Bratu P = 25 1.04 against 0.085. There, the loose targets are met by functions far
    from the solution.
  - These are rehearsal medians from one seed for Burgers and BL; Grace runs all three.
- **`p2s2_lm_networks_gpu.slurm`** (timed, 3.25 h): the contingent A100 reruns of whatever
  `gpu-list` names, three seeds each. It exits at once if the list is empty, and is submitted
  only if it is not.

---

## 2026-10-04 -- Package 2, Stage 2, batch 2c: item 3 (P2-16), the certified-grid runs

**Code** (Section 6.3): `experiments/p2_16_certified.py`, a self-contained LiL-Q for Bratu and
Burgers on tensor Chebyshev bases with weighted boundary and initial rows (lambda = 10, no
lifting), on CGL grids with Clenshaw-Curtis weights. The nodes and weights are B10's
(`lilq.collocation`), and the weighting is B10's: squared row weight lambda x w x |e|/|dOmega|. It
is new and changes no earlier run. Choices the text leaves open:
- **Burgers' lateral lines on (0, 1]:** the (n+1)-point CGL rule with t = 0 dropped, its weight
  included. Each lateral line's weights then sum to 1 - w_0, where w_0 is about 1/n^2 (0.1% at
  n = 25), and the corner is covered by the initial line.
- **Both start from zero.** That is the paper's start for both benchmarks.
- **k_target** is the first iterate with ||R||_h^2 at or below the paper's target. It reads this
  run's own CC-weighted loss, since these runs have no other.
- **Constants:** the ambient basis is tensor Legendre, orthonormal on the normalized measure, as
  in the S8.5 script. dim >= N_interior is recorded as not computable (C6).

**Check C4, reworded.** The text asks that the weighted collocation norm of a polynomial of degree
<= M - 1 per direction equal its L2 norm to 1e-12. An M-point CC rule is exact for integrands of
degree <= M - 1, and a squared norm of degree M - 1 has degree 2M - 2, so that is false: off by
2e-2 at M = 11 (a test checks it). The check run instead covers:
- integrals of degree <= M - 1, relative to the polynomial's L2 norm (the integral of a random
  polynomial is its constant coefficient alone, so dividing by it measures cancellation);
- squared norms of degree <= floor((M - 1)/2).

Both are exact to 1e-12 on every grid: at most 2e-15 and 3e-13. To report to the advisor.

**Laptop rehearsal** (all 24 runs, 14 min):
- **Convergence:** every run converges in 4-5 iterations. The termination rule returns iterate 5
  everywhere, and its error equals the k = 60 error to 4 digits.
- **rho_r** is 1.000 at the final iterate of every run, and at most 1.37 over the iterations
  (Burgers P = 625, N/P = 5).
- **eps_ref / delta_P at k = 60:**
  - Bratu: 70, 16 and 15 at P = 25, 100, 225;
  - Burgers: 1.6, 3.7, 5.0, 4.4 and 3.0 at P = 25-625;
  - the ratio is independent of N/P to 3 digits.
- **Constants:**
  - m = 2 at N/P = 20 gives c1 = c2 = 1. M >= 2 m p_d + 1 there, so CC computes the Gram
    matrix exactly.
  - m = 2 at N/P = 5 is not computable for Bratu or for Burgers P = 25 (dim = N_interior). For
    Burgers P >= 100 it is computable but small: c1 = 0.28-0.75.
  - Elsewhere c2/c1 <= 1.05.
- **The paper's loss target:** Bratu meets it at k = 2-4. Burgers never does: its final
  CC-weighted loss is 0.27-8e-5 against the targets 6e-2-5e-9. The targets belong to the paper's
  sine-Fourier basis and equal weights, not to this Chebyshev space.

Job: `scripts/cluster/package2/p2s2_certified.slurm` (cpu, 1 h). Tests: `tests/test_p2s2_certified.py`.

---

## 2026-10-04 -- Package 2, Stage 2, batch 2b: item 4 (P2-14, P2-4), the ELM sweep, the ELM basis on Kovasznay, the normal-equation control

**Code** (Section 7). New, opt-in; the defaults change nothing (the paper's Kovasznay coefficients
are bit-identical at P = 75, 300 and 1,875):
- `lilq.basis.ELMBasis2D_Uniform`: weights and biases U(-sigma, sigma), drawn in the order of the
  other ELM classes. sigma = sqrt(6/627) and 1/sqrt(2) reproduce the Xavier and PyTorch-default
  bases exactly.
- `KovasznayConfig`: `basis_type='elm_uniform'` (one basis of `elm_neurons` shared by u, v, p, as in
  Zhou & Zhang: 3 x 600 coefficients), `layout_P` (the collocation set sized as for that P: the
  paper's 1,875 layout, 5,564 rows), and `linear_solver='normal'` (A^T A beta = A^T f by Cholesky;
  the shift 1e-16 tr / P only if it fails).
- `lilq.test_errors.grid_evaluator`: the per-iterate test errors for a non-tensor basis (the
  basis is evaluated on the grid once).
- `experiments/p2_14_elm.py`, with two stages: `sweep` (7.1) and `kovasznay` (C5, the sigma
  sweep, seeds 0-4 by QR and by the normal equations).

**Rehearsal findings (laptop):**
- **C5 passes:** on the Chebyshev basis at P = 300, the normal-equation and QR solves agree at
  k = 1 to 2.9e-14 (1e-8 required); kappa(A^T A) is 1.1e5, so kappa(A) is about 330.
- **The normal-equation control breaks down at the first subproblem on the ELM bases:** Cholesky
  fails even with the prescribed shift at sigma = 0.3, 1 and 3 (kappa(A^T A) as computed: 3e20
  to 1e21; the QR runs have kappa(A) about 5e18). The specification has no step after the shift,
  and a larger shift would be the penalty it excludes. So the run stops there: stopping reason
  `cholesky_failed`, with the status and kappa(A^T A) in `normal_eq.csv`. This is a result for
  the advisor -- as specified, the control produces no iterates, so it cannot show the
  stagnation it was meant to test.
- **QR on the ELM basis is accurate.** At sigma = 1 it reaches E_u 2.2e-10 (seed 0) and 3.3e-10
  (seed 1) at K_max = 60 without meeting the coefficient-change rule. The rank is 723-726 of
  1,800 and kappa(A) about 5e18. Each run takes about 3 min.
- **The Table 3 check runs:** seed 42 reproduces the two ELM rows' ranks (43, 176) and their
  ||R||_h^2 to the printed digits (4.9e-2, 4.4e-4), but not bit for bit on this laptop (0.06%
  and 0.2% apart; kappa about 1e18, rank-deficient, so gelsy's rank decisions follow the BLAS).
  Grace, the original hardware, will show whether it is exact there. Each sweep run takes about
  35 s.

Job: `scripts/cluster/package2/p2s2_elm.slurm` (cpu, 2 h; about 1 h expected). Tests:
`tests/test_p2s2_elm.py`.

---

## 2026-10-04 -- Package 2, Stage 2, batch 2a: item 8 (P2-10), the manufactured elasticity solution -- and why it stalls

**What** (Section 11). `problems.elasticity.ManufacturedElasticityPhysics`:
- the solution u_x = y(1-y)e^{xy}/10, u_y = x(1-x)y e^{x+y}/20;
- its strains, stresses and body forces in closed form (tested against sympy to 1e-13);
- the top traction sigma_yy and the lateral tractions sigma_xx taken from it.

`solve_elasticity` takes `physics=`, and the two traction data terms that were constants
(C11 Q sin(pi x) on top, zero on the lateral faces) are now methods of the physics class. The
paper's case is unchanged: its coefficients are bit-identical at all five sizes, checked
against the code before the change. `experiments/p2_10_elasticity_manufactured.py` writes
`rows.csv` with, per P:
- the errors, delta_P (least-squares fit on the 200 x 200 test grid) and their ratio;
- kappa and the rank;
- `P<P>/{run.json, iterations.csv}`.

**Result (laptop): the errors stall at about 0.22 (u_x) and 0.14 (u_y) at every P, while
delta_P falls from 1.1e-2 to 7.3e-4 (u_x) and from 9.7e-3 to 2.2e-4 (u_y).** The systems have
full rank, and kappa is between 1.1e2 and 4.4e4. Diagnosed:
- **The lateral traction cannot be met.** The paper's bases (u_x: cosine in x, sine in y;
  u_y: sine in x, Chebyshev in y) give d(u_x)/dx = 0 and d(u_y)/dy = 0 on x = 0 and 1 for every
  basis function. So sigma_xx is zero there for every coefficient vector: the lateral
  traction rows are zero rows. The manufactured traction (up to 0.06) cannot be met, and
  setting it to zero changes nothing.
- **The bases cannot resolve the equations near the faces either.** With the displacement
  prescribed on every face, the errors still stall (0.13, 0.04). The bases carry the paper
  solution's parities; the manufactured solution breaks them (d u_x/dx != 0 at x = 0,
  d^2 u_y/dx^2 != 0 at x = 1, d^2 u_x/dy^2 != 0 at y = 0). The series still converge in L2
  (delta_P falls), but not the second derivatives on which the equations are collocated.

Implemented as specified. `rows.csv` records `lateral_sxx_trial_max` (1e-14 to 1e-11) beside
`lateral_sxx_required_max` (0.06). For the advisor: a manufactured solution compatible with
the bases' parities, or other bases, would give the intended error ~ delta_P comparison.
Either is a change of his specification, so it is his decision.

Job: `scripts/cluster/package2/p2s2_elasticity_manufactured.slurm` (cpu, 30 min). Tests:
`tests/test_p2s2_elasticity.py`.

---

## 2026-10-04 -- Package 2, Stage 2, batch 1: item 1 (P2-3), the classical baselines on Bratu and Kovasznay

**What** (Sections 4.1, 4.2 step 2, 4.4; the advisor's Stage-1 reply, Section 4, item 1).
`experiments/p2_3_classical.py` gains three stages:
- `bratu`: every method and size of Section 4.1 (SQ-CGL p = 6..24 and 7, 12, 17;
  LS-hard-CGL-1.5 p = 5..24 and 5, 10, 15; LS-weakMS-CGL-3, lambda_bc = 10, p = 5, 10, 15);
- `kovasznay`: the P_N - P_{N-2} square system, corner pin, p_d = 10, 15, 20, 25, with the
  unknowns split into velocity and pressure (e.g. 450 + 169 at p_d = 15);
- `figures`: the work-precision figure (error against free coefficients and against time).

**Per run:** one diagnostic run (per-iteration error, the plateau iterate -- the first within
5% of the final error -- kappa and rank by SVD), then the timing protocol: one untimed warm-up,
the median of three clean runs with the diagnostics off, assembly and solve timed separately,
time to the plateau and to the stop. The clean runs must stop where the diagnostic run did
(asserted). The paper's LiL-Q is timed the same day under the same protocol (Bratu P = 25, 100,
225; Kovasznay P = 75 .. 1,875, and wave 4's Clenshaw-Curtis runs at N/P = 5), with package1's
clean time and the 15% check (`timing_lilq.csv`). Outputs: `rows.csv` (the columns of Section
4.4), one `history_*.csv` per run, `run.json` with the commit and the thread setting, and the
job's `hardware.json`.

**Rehearsed on the laptop** (the full sizes; 15 s for Bratu, 2 min for Kovasznay): every Bratu
method converges within K_max = 20 (LS-weakMS-CGL-3 at p = 5 takes 13 iterations), LS-hard at
p = 12 gives 1.09e-5 against the reference as in the pilot; Kovasznay is full rank at every
size, E_u 2.3e-2, 1.85e-5, 4.8e-9, 1.9e-13 at p_d = 10, 15, 20, 25 (LiL-Q at the matching P:
2.9e-2, 1.2e-5, 7.4e-9, 7.0e-13). The laptop's times are not the result; the 15% check applies
on the Grace node.

**Jobs:** `scripts/cluster/package2/p2s2_classical_{bratu,kovasznay}.slurm` (timed-cpu,
exclusive, 48 threads, 1 h each, against `results/package1_v2.0.0/package1`).

**Not yet submitted, by design.** `env.sh` locks each stage's folder to the commit of its first
job, and the package requires one commit per stage (Section 12.1). So Stage 2's jobs are
submitted together from one bundle once every item's code is written and rehearsed; item 1
runs in minutes, so nothing is lost by waiting.

Tests: `tests/test_p2s2_classical.py` (the plateau and time sums, warm-up and median, both
stages on small sizes including a size that does not converge, the same-day comparison, the
jobs).

---

## 2026-10-04 -- After the advisor's Stage-1 reply: the release check against the corrected manuscript, 20 of 20 figures on package1

**The reply** (`Computational_Package2/response_stage1/Reply_to_stage1_2026-10-04.md`):
Stage 2 released (Kovasznay included), Zenodo approved, the release accepted, the three
manuscript corrections applied (`response_stage1/main.tex`, which supersedes the snapshot's),
and a patched `figure_scripts/conv_data.py` that accepts wave 4's gravity BL P = 64 rerun.

**Tables.** Against the corrected `main.tex`, `release_tables.py` flags nothing: 19 tables,
2,594 cells. Table 14 gained a row (loss weights), so its builder is now keyed by the row label
and checks 18 cells instead of 2: the network size, precision and iteration budget from the 12
saved float64 networks (`network.pt`: `hidden_dim`, `num_layers`, `dtype`, `max_epochs`), the
LiL modes and coefficients from the paper pass, and the activation and loss weights from
`problems/darcy.py` (`act = nn.SiLU()`, `W_PDE, W_BC = 50.0, 20.0`). The output and optimizer
entries are descriptions and are not checked.

**Figures.** `manuscript_scripts.py --replace <patched conv_data.py> --tex <main.tex>` on
`package1`: all 20 data figures pixel-identical (the two `fig_conv` figures that had stopped also
at 300 dpi with any grey-level change counted), 48 of 48 screening rows. The snapshot itself is
left as the authors sent it; `--replace` substitutes newer copies by file name.

**`RELEASE.md`:** the results against the corrected manuscript, 20 of 20 on `package1`, the
corrections recorded as applied; and "the JCP submission" replaced by "the arXiv version", the
one journal name the release review had missed.

---

## 2026-10-04 -- Package 2, Stage 1, batch 6f: no allocation accounts or machine paths in the repository

**The allocation account** comes from the environment, `LILQ_ACCOUNT`, not from the cluster
profiles (`scripts/cluster/profiles/{grace,faster}.sh` had the two HPRC account numbers):
- `sbatch.sh` and `submit_lib.sh` stop before submitting anything when it is unset;
- `tests/test_cluster_waves.py` runs the submission scripts with a placeholder account and
  checks that it reaches `sbatch`, and that without it nothing is submitted;
- `tests/test_provenance.py` uses a placeholder account;
- on the cluster: `export LILQ_ACCOUNT=<account>` (`scripts/cluster/README.md`, Section 1).

**The notebook** (`examples/lilq_demo.ipynb`) had a saved stderr output, a PyTorch warning
that printed the path of a local Python installation; that output was removed (8 lines; the
code already locates the project by a relative path, and the other outputs stay).

**A guard:** `tests/test_no_local_paths.py` fails if a tracked text file contains a Windows or
Linux home-directory path, a cluster scratch path or an allocation account (checked on the
previous versions of the four files: it catches each).

Both remain in the history of the public branches (the accounts on `v3-dev` since
2026-09-29, the notebook path on `main` since June); removing them from history would mean
rewriting published commits, which is not done here.

---

## 2026-10-04 -- Package 2, Stage 1, batch 6e: the review before the release; no journal in the release's name

**The name.** The release is tagged `v2.0.0` (semantic versioning; `v1.0-manuscript` is the
arXiv version), not after a journal: the package suggested a journal-named tag, but a
repository's releases should not be named for the journal a paper is submitted to. Journal
names were removed from `RELEASE.md`, the README and two docstrings (`lilq/__init__.py`,
`lilq/plotting.py`, from the v2 migration); literature citations stay. `CITATION.cff`: version
2.0.0, released 2026-10-04.

**The review** (the whole tree at this commit, which `main` will fast-forward to):
- **pyflakes over every tracked .py file:** no undefined names. One real defect: an identical
  copy of `test_scheduler_info_records_a_whole_node_held_without_exclusive` in
  `tests/test_provenance.py` (from 55795b6), removed. Left as found: 103 unused imports,
  5 f-strings without placeholders, 7 unused local variables (all from the v2 migration, in
  solver code that produced published results: `f_vals` and two `*_prev` arrays in
  `problems/buckley_leverett.py`, `Phi_p` in `problems/kovasznay.py`; each value is computed
  and then not needed, none is a missing use).
- **A fresh export without `.git`:** two tests failed, because a source archive has no commit
  to record: `test_saved_code_records_the_commit_and_the_source` now skips there, and
  `test_b8_saves_histories` compares with `''`. In a clone both pass, as before.
- **The README:** its structure tree predated `baselines/`, most of `experiments/`,
  `scripts/cluster/`, `tests/`, `RELEASE.md` and `DECISIONS.md`; rewritten. Its quick start,
  its nine experiment commands, its loader example and the five `examples/` scripts were run;
  all work. The CI script (`run_all_dry.py`) passes.
- **`release_tables.py`:** Beltrami's whole-domain E_w was read from the `eps_v` column (the
  eight-pin run logs no `eps_w`); it now comes from the one-pin paper pass's `rel_l2_w`, with
  the two runs' u and v asserted equal to 1e-9. The F1 and F2 parameter counts of Table 11 are
  now checked. 2,578 cells; still only the 4 slips of Table 7.
- **A manuscript finding:** three NiL entries of Table 14 (tanh / SiLU, sigmoid output,
  StepLR) describe the pre-GitHub notebook's per-field recipe, not the single formulation
  (SiLU, linear output, Adam with cosine annealing and clipping, weights 50 / 20) that
  produced Table 15's NiL rows, as decided before wave 3. `RELEASE.md` had said those entries
  were the code's settings; corrected, and listed with the release's notes.
- **Left for the authors:** the HPRC allocation account numbers in `scripts/cluster/profiles/`
  and `tests/test_provenance.py` (public on `v3-dev` since 2026-09-29); the notebook's saved
  output carries a local path (on `main` since June).

---

## 2026-10-04 -- Package 2, Stage 1, batch 6d: RELEASE.md; the permeability figure's script

**`RELEASE.md`** (gate G1, Package 2, Section 2, item 1). It maps every
table and figure of Section 6 and Appendix B, by its printed number (Tables
2-17, B.1-B.6; Figures 3-23), to:
- the script that regenerates it (batches 6b and 6c);
- the files it reads;
- the script of ours that wrote those files.

It also has:
- where the results are;
- the regeneration commands and their result at the tag;
- the text numbers traced by hand (Section 6.6 delta_P, the Section 6.11
  held-out evaluation, the B.2 caption, B.4), all of which match;
- the release's corrections: the `kovasznay_comparison.csv` note (item 4),
  the two stall-control runs (item 5), the four rounding slips of Table 7,
  the gravity BL P = 64 note, and B.5.

**`scripts/plot_permeability_grid.py`** (Figure 20). It is the pre-v2
script (`pre-v2-local-codebase/SPE10/plot_permeability_grid.py`), whose
inputs are byte-identical to `data/spe10/perm_field_*.txt`. As found, it
differed from the manuscript's PNG only in the panel titles: the
manuscript's carry the letters (a)-(d). With the letters, it reproduces the
PNG exactly (no pixel differs). Two other changes:
- the outputs go to `--out`;
- a missing field file is now an error instead of a dummy field.

---

## 2026-10-04 -- Package 2, Stage 1, batch 6c: the manuscript folder's scripts rerun on our results

**What.** The figures, the screening tables (B.3) and the best-approximation
numbers of Section 6.6 come from the advisor's scripts. They are in
`manuscript_snapshot_2026-10-04/our_scripts`, and the snapshot's README maps
them. `experiments/manuscript_scripts.py`:
- copies the scripts;
- points their `/home/claude/...` paths at our files;
- runs them otherwise unchanged;
- compares their output with the manuscript.

Two comparisons:
- **Figures:** each PDF is rendered beside the manuscript's file (PyMuPDF,
  100 dpi), and the share of pixels differing by more than 10 grey levels
  is reported.
- **Screening tables:** compared row by row with `main.tex`.

The images are not compared byte for byte: the files differ in their
metadata only.

**Results:**
- **On the wave folders as published on `wave1..4-results`** (the scripts'
  own inputs), everything is identical:
  - all 20 data figures, pixel for pixel (`fig_compA` also at 300 dpi with
    any grey change counted);
  - all 48 screening rows;
  - `delta.py` prints the numbers of Section 6.6.

  The comparison does detect a real difference: two different figures of
  the manuscript differ in 10.7% of their pixels.
- **On `package1`:** 18 of the 20 figures and all 48 screening rows are
  identical. The two figures of `fig_conv.py` that remain
  (`fig_conv_bl_gravity_by_method`, `fig_conv_bratu_by_size`) are not
  produced, because the script stops at an assertion:
  - `conv_data.lilq_run` asserts that gravity BL P = 64's paper pass is
    wave 2's (K_max = 20, not converged);
  - `package1` holds wave 4's K_max = 60 rerun of it (WAVES.json overrides),
    which reaches the target at k = 43 itself;
  - its `norm_R_h` equals the wave-1 K_max pass that the script uses up to
    k = 43, to 1.1e-16.

  So the figures are the same; the assertion is about which file holds the
  curve.
- **`fig_compA.py`** read wave 4's `fixes/option_b/section46` copy of
  `kovasznay_comparison.csv`. That copy predates the item-4 correction (F1
  medians of the minimum logged errors). On `package1` it is pointed at the
  corrected file, and the figure is unchanged.

Tests: `tests/test_manuscript_scripts.py`.

---

## 2026-10-04 -- Package 2, Stage 1, batch 6b: the manuscript's tables regenerated from package1 and checked against main.tex

**Why.** Gate G1 (Package 2, Section 2, item 1) requires a script for every
table of Section 6 and Appendix B ("do not leave any manuscript number
without a reproducible path"). The advisor's README in the manuscript
snapshot says most tables were typed from our package CSVs. They carry
medians over seeds, stopping-reason markers and ratios, and no script of
ours built them.

**`experiments/release_tables.py`** has two parts:
- **Builders.** One per table, each writing `<label>.csv` in the
  manuscript's layout, at full precision, from `package1` only.
- **A checker.** It reads the same tables out of `main.tex` and compares
  every checked cell:
  - a number agrees when it is within half a unit of its last printed
    digit;
  - markers (`*`, dagger, `r/3`, `a`) must be the same set;
  - text cells must match.

  Published rows (other papers' solvers) are not checked.

19 tables, 2,576 cells (the commit message of a63e38d says 2,601; 2,576 is right). Every cell agrees except 4, all in
`tab:bl_reference_errors`, where the manuscript has a rounding slip:
- viscous, P = 576: E_S (stop) and min E_S are 9.0458e-4, printed 9.1e-4
  (should be 9.0e-4);
- gravity, P = 1,024: min E_S and E_S (k = 60) are 1.1477e-2, printed
  1.2e-2 (should be 1.1e-2).

The advisor's own `A1_bl_lilq_errors.csv` carries the same values as
ours, so the slip is in the typing; it goes in `RELEASE.md` and the Stage 1
report.

**Rules recovered from the data and stated in the code:**
- **Four-method tables:** GPU medians of the iterations and of the time,
  each taken separately.
  - Markers: `r/3` when 1 or 2 of the 3 seeds reached the target; `*` when
    most runs ended at the budget; dagger when most stalled.
  - LiL-Q values are option B's clean times.
- **Beltrami:** the eight-pin run (`beltrami_pinned`), as B.5 states.
- **Darcy NiL:** float64 medians.
- **Conditioning:** final-iterate kappa. The iteration stability is
  max_k kappa / min_k kappa over k >= 1, the largest over P.
- **Termination-rule tables:** `stopping_rule_table.table16` at each
  variant's tolerances.

Tests: `tests/test_release_tables.py`. They check the parser, that a wrong
number or a wrong marker is caught, the marker rule, and matching rows by
key.

---

## 2026-10-04 -- Package 2, Stage 1, batch 6a: the advisor's reply to the Stage-1 note; the Section 12.1 layout

**The reply** (`Package2v2/Reply_to_stage1_note_2026-10-04.md`). It came with a
re-issue of the package, `Package2v2`. Its 19 files are byte-identical to
the first issue. Two things are new:
- the manuscript snapshot (`main.tex`, `main.pdf`, the figures, the
  advisor's figure and table scripts, and a README mapping them);
- the reply itself.

So the instructions are unchanged. The reply's item 2 (saved models):
- final weights are enough;
- `eps_ref_min` and `k_min` of the network rows are written `NA`, in
  `bl_reference_errors_networks.csv` and `scalar_reference_errors.csv`;
- no reruns.

`experiments/network_reference_errors.py` now writes `NA` there. The
LiL-Q rows keep their values: they come from the Stage-1 reruns, which log
`eps_ref` at every iteration.

**The layout.** Section 6.2 asks for
`P2_12_reference_errors/<benchmark>_P<P>/{run.json, iterations.csv}`; the
Grace job wrote `B_instrumentation/<benchmark>_P<P>_cpu_paper/`.
`experiments/p2_assemble.py stage1` copies the downloaded stage into the
Section 12.1 layout. Nothing is recomputed. It also replaces the laptop's
`reference/` with Grace's, which is locked to `750f0b6`; they agree to
1.4e-14.

Regenerated: both tables have the same rows and the same `eps_ref_final`
(no change at all). The LiL-Q rows' `run` column now points to the new
folders.

---

## 2026-10-04 -- Package 2, Stage 1, batch 5 on Grace: check C4 passed; the LiL-Q rows of the scalar reference-error table

**The job** (`p2s1_scalar_reruns`, job 19956475, node c531, exclusive, 48
threads) completed in 2 min 52 s, about 2.3 SU, at commit `750f0b6`
(`results/package2_stage1/COMMIT`).
- **Check C4:** every one of the 8 reruns has the same iterations as
  `package1`, and `norm_R_h` agrees **exactly** (relative difference 0.0) at
  every k. `eps_ref` is logged on every row.
- **The references** written on Grace match the laptop's to 1.4e-14 (Bratu)
  and 7.8e-16 (Burgers). Grace's Bratu reference error is 3.6e-9, and the
  Burgers Basdevant and series checks pass as on the laptop.

**The table.** `experiments/network_reference_errors.py --lilq-runs` adds the
LiL-Q rows to `scalar_reference_errors.csv`, with the final and smallest
`eps_ref` and the k of the smallest, read from the reruns' `iterations.csv`.
The network rows, evaluated against Grace's references, are unchanged
(within 1e-12).

**One thing to report:** at Burgers P = 400 and P = 625, LiL-Q's smallest
`eps_ref` comes one iteration before the last. The last iteration lowers the
residual but raises the error against the reference:
- P = 400: 1.67e-4 to 1.93e-4;
- P = 625: 3.67e-5 to 4.56e-5.

The iterate converges to the discrete collocation solution, whose own error
is the final value. At every other configuration, the final iterate has the
smallest error.

Tests: `tests/test_package2_stage1_release.py::test_lilq_rows_read_eps_ref_from_the_reruns`.

---

## 2026-10-04 -- Package 2, Stage 1, batch 5: the Grace job (references, scalar reruns with eps_ref, check C4) and the stage names

**eps_ref in the scalar solvers.**
- **The option:** `problems.bratu.run_lil_q` and `problems.burgers.run_lil_q`
  take `reference_npz`. When given, the iteration log's test errors gain
  `eps_ref` against that reference (`lilq.references.make_eps_ref_fn`).
- **The solve is unchanged:** it is a diagnostic, off the clock, and the
  solver never sees it. A test checks that the coefficients and `norm_R_h`
  are bit for bit those of a run without it.
- **The driver:** `component_b.py --reference-dir` passes the references to
  the Bratu and Burgers runs. Each summary gains `test_eps_ref`.

**Check C4 for the reruns** (`experiments/p2_c4_check.py`): `norm_R_h` of
each rerun against `package1`'s at every k, to 1e-10 relative, with the
iteration counts and `eps_ref` on every row.
- **Rehearsal on this laptop,** against Grace's wave 2 logs: every run
  passes, with the largest differences 8.2e-11 (Bratu P = 225) and 9.1e-11
  (Burgers P = 625).
- **On Grace,** with the 48-thread setting of the original runs, the
  agreement should be tighter.

**The stage names.** `LILQ_WAVE` also takes `p2s1` and `p2s2`, Package 2's
two stages.
- **Folders:** `env.sh` points them at `results/package2_stage1` and
  `results/package2_stage2`, each locked to its own commit like a wave.
- **`sbatch.sh`** accepts them.
- **The job scripts** are in `scripts/cluster/package2/`. They are not in a
  wave's submit script, so the "every job belongs to a wave" test does not
  apply to them.

**`scripts/cluster/package2/p2s1_scalar_reruns.slurm`** (timed-cpu,
exclusive, 48 threads, 30 min) runs:
- the two references, so that the stage is self-contained and locked;
- the 8 reruns;
- check C4 against `results/wave2/B_instrumentation`.

Requested 24 SU (walltime x 48 SU/h); about 2 SU expected
(`package2_results/su_plan.csv`).

Tests: `tests/test_package2_stage1_grace.py`.

---

## 2026-10-04 -- Package 2, Stage 1, batch 4: the Kovasznay square-system pilot (P_N - P_{N-2})

**The system** (Package 2, Section 4.2, step 1). `baselines/square_kovasznay.py`
is square spectral collocation of steady Navier-Stokes, Re = 40, on [-0.5, 1]
x [-0.5, 1.5], in the code's convective form.
- **Spaces:** velocity in the tensor Chebyshev space of p_d modes per
  direction, pressure in p_d - 2.
- **Rows:** the momentum and continuity equations at the (p_d - 2)^2
  interior CGL points, and the exact velocity at the 4 p_d - 4 boundary CGL
  points. That gives 3 p_d^2 - 4 p_d + 4 unknowns and equations.
- **The pin:** the continuity row at the interior point nearest (-0.5, -0.5)
  is replaced by a pressure pin, either at that corner or, as the fallback,
  at that interior point.
- **Newton:** from zero, stopping at relative coefficient change < 1e-9,
  K_max = 60, solved by LU.
- **Errors:** on the 301 x 401 test grid, as in the paper.
- **Rank and kappa_2:** by SVD of the Jacobian, rank threshold n eps
  sigma_max.

**Results** (`experiments/p2_3_classical.py kovasznay-pilot`;
`P2_3_classical/kovasznay/pilot.md`):

| p_d | unknowns | rank (corner pin) | kappa_2 (corner / interior pin) | Newton | eps_u | eps_v | eps_p, mean-free | eps_p, pin gauge (corner / interior) |
|---|---|---|---|---|---|---|---|---|
| 10 | 264 | 264 | 1.8e4 / 4.4e3 | 10 | 2.3e-2 | 8.8e-2 | 3.8e-2 | 0.92 / 0.18 |
| 15 | 619 | 619 | 3.4e5 / 1.0e5 | 6 | 1.85e-5 | 1.16e-4 | 9.1e-5 | 7.2e-3 / 2.1e-3 |

**Reading:**
- **The system has full rank with the corner pin at both sizes,** so the
  fallback is not needed. It is shown for comparison.
- **The pin changes only the pressure gauge:** the velocity and mean-free
  pressure errors are identical.
- **At p_d = 15** the velocity space has 450 coefficients against LiL-Q's
  675 at P = 675, and eps_u is 1.85e-5 against LiL-Q's 1.23e-5 there.
- **The decision** on the Stage 2 Kovasznay baseline is the advisor's, in
  his Stage-1 reply.

**Tests** (`tests/test_square_kovasznay.py`):
- the counts;
- **the Newton matrix against the finite-difference Jacobian of the
  nonlinear residual**, which checks the linearization itself;
- the boundary data and the pin at the solution;
- convergence with p_d;
- that the pin changes only the gauge.

---

## 2026-10-04 -- Package 2, Stage 1, batch 3: the Burgers reference (Cole-Hopf), the eps_ref column, the scalar network models' reference errors

**The Burgers reference** (Package 2, Section 6.2; check C4).
`lilq/references.py` gives the Cole-Hopf solution of the Section 6.3 problem
by adaptive quadrature of the two Cole-Hopf integrals (`quad_vec`, relative
tolerance 1e-13).
- **Overflow:** the exponent is shifted by its bound 1/(2 pi nu), so nothing
  overflows at small nu.
- **Range:** the integrals run over |eta| <= s sqrt(4c + 60) (s =
  sqrt(4 nu t), c = 1/(2 pi nu)), beyond which the integrands are below
  1e-26 of their peak.
- **Basdevant check:** u_x(0, 1.6037/pi) at nu = 0.01/pi is -152.0051616
  (published: -152.00516).
- **Independent check:** at nu = 0.1, the cosine series of the Cole-Hopf
  transform (modified Bessel coefficients, scaled) agrees to 4.3e-15 on the
  whole test grid. The series cannot check small nu: there its terms cancel
  to about exp(-2c) near x = 0.
- **The tests also show:** u(+-1, t) is 0 to 2e-16, the initial condition
  holds, and the PDE residual is below 1e-5 by central differences.
- **Output:** `experiments/p2_references.py burgers` writes
  `reference/burgers_cole_hopf.npz` (x, t, u on the 201 x 201 test grid of
  `problems.burgers`) and the checks.

**`eps_ref`** is appended to the iteration log's columns, after
`stall_rule_fires`, as Package 2's Section 12.1 asks: empty where there is no
reference. `lilq.references.make_eps_ref_fn(basis, npz)` gives the error for
an iteration logger's `test_error_fn`. The paper runs are wired to it in the
Grace batch that reruns them.

**The scalar network models** (Section 6.2):
`network_reference_errors.py --benchmarks bratu burgers` evaluates the saved
four-method Bratu and Burgers models (70) against the two references, into
`P2_12_reference_errors/scalar_reference_errors.csv`. As before, only final
models exist, so `eps_ref_min` and `k_min` are empty.

**Preview, not the deliverable:** LiL-Q's final reference errors from the
saved paper-pass solutions. The deliverable is the per-iteration `eps_ref`
of the Grace reruns.
- **Bratu:** 1.5e-1, 3.5e-4 and 5.8e-5 at P = 25, 100 and 225.
- **Burgers:** 1.8e-1, 5.7e-3, 2.2e-3, 1.9e-4 and 4.6e-5 at P = 25-625.
- **C2:** every one is far above the references' errors (Bratu 3.6e-9;
  Burgers about 1e-15).

Tests: `tests/test_references.py`, `tests/test_iteration_log.py`.

---

## 2026-10-04 -- Package 2, Stage 1, batch 2: the Bratu classical baseline ported, its reference, checks C1 and C2

**The port** (Package 2, Section 4.1). `baselines/square_chebyshev.py`
ports the advisor's pilot (`bratu_pilot.py`). Every method is one Newton
iteration through one `assemble`, and the methods differ only in:
- **the trial space:** tensor T_i(2x-1)T_j(2y-1), or the same times
  x(1-x)y(1-y);
- **the rows and their weights:**
  - square on the p x p CGL grid (LU);
  - interior CGL rows with Clenshaw-Curtis weights (`hard`);
  - weak boundary rows with equal mean-square weights and lambda_bc
    (`weakMS`), or with Clenshaw-Curtis weights (`weakCC`).

The iteration starts from zero, with K_max = 20, and stops at a relative
coefficient change < 1e-9. It records:
- per iteration: the residual norms, the coefficient change, chi, and the
  error against a reference;
- the assembly and solve times, kept apart and outside the diagnostics, for
  the Stage 2 timing;
- the plateau iterate (the first within 5% of the final error);
- kappa and the rank (SVD).

**The reference** (Section 6.2; check C2).
`experiments/p2_3_classical.py reference` writes
`reference/bratu_ref_p48.npz` and `bratu_ref_p64.npz`: the coefficients,
p, and the field on the 201 x 201 test grid.
- **Its error:** p = 48 against p = 64 is 3.6e-9 relative (max 2.2e-8);
  p = 64 against p = 80 is 6.9e-10.
- **The smallest Bratu error the package will report** is LS-hard at p =
  24, 2.4e-7; SQ-CGL at p = 24 is 5.1e-7.
- **So C2 holds by a factor of about 67** (10 required).

**Check C1** (`check-pilot`; Section 3, item 2). On the pilot's 101 x 101
error grid, against the same p = 48 reference:
- **The pilot's errors are reproduced to 1e-11 relative** (three digits
  required): LS-hard-CGL-1.5 1.0827e-5 (p = 12) and 6.4719e-7 (p = 20);
  SQ-CGL 1.2742e-5 (p = 14) and 8.0343e-7 (p = 22).
- **So are its N, its kappa and its plateau** (k = 4).
- **The sanity run:** LS-hard with N = P on the interior CGL points of the
  12-point grid (p = 10) reproduces SQ-CGL at p = 12 to 1.2e-15.
- The package reports errors on the 201 x 201 test grid. The pilot used
  101 x 101, so C1 is checked on the pilot's grid.

**The pilot's weak-boundary variant used lambda_bc = 1; Section 4.1 says
10.** The instructions win. The difference is small:
- **The errors:** 2.840e-4 against 2.819e-4 (p = 12), and 2.282e-5 against
  2.310e-5 (p = 20).
- **The ratio to SQ-CGL** at matched free coefficients stays 22x and 28x.
- **The port at lambda_bc = 1** reproduces the pilot's values exactly.

Tests: `tests/test_square_chebyshev.py`.

---

## 2026-10-04 -- Package 2, Stage 1, batch 1: the release checks (B.5, stall controls, network reference errors, elasticity counts)

Package 2 (the advisor's instructions of 4 October 2026), Section 2 items 3,
5 and 6, and item 9 (P2-6). Four scripts read the final `package1`. Each is
rerunnable and listed for `RELEASE.md`.

**`experiments/b5_check.py`:** what the runs used, per row of the
manuscript's Table `tab:run_settings` (Appendix B.5), from their records,
written to `b5_actual.csv`.
- **One discrepancy:** the four-method row's P range, "25-1051", mixes
  LiL's smallest P (25) with NiL's largest parameter count (1,051). The
  NiL networks have 37-1,051 parameters (h = 4 to 30, h^2 + 5h >= P).
- **Six clarifications:**
  - Buckley-Leverett's N/P is 9.75-9.81;
  - the random grids use collocation seed 42;
  - the paper passes record K_max 20/25/50 against the code's 60, which
    makes no difference: every one stops on its criterion first, and
    gravity BL P = 64 was rerun at 60;
  - the Beltrami row is the pinned run;
  - B9's NiL also ran in float32;
  - B10 also has equal-weight runs.
- **Report:** `b5_check.md`. The code was not changed.

**`experiments/stall_control_departures.py`:** the six controls whose
history departs from their original's.
- **Four depart at the original's last logged row before the stall.** The
  histories are logged every 10 iterations plus the final row; Burgers P =
  625's departure at 5,240 against its stall at 5,241 counts as at that
  row.
- **Two depart 13-14 iterations before the stall:**
  `bl_P1024_NiL-Q_s2_cuda` (8,140 against 8,153) and
  `burgers_P400_NiL-Q_s2_cuda` (5,800 against 5,814).

**`experiments/network_reference_errors.py`:** the saved four-method
models evaluated against a reference on its test grid.
- **For Buckley-Leverett:** both cases, every P on the GPU and P = 1,024
  on the CPU, NiL seeds 0-2. That is 70 models, against the
  finite-difference reference.
- **Limitation:** only the final models were saved, so `eps_ref_min` and
  `k_min` are left empty, with the reason.
- **Skipped:** the stall controls.
- **Bratu and Burgers** follow, with their references (Section 6.2).

**`experiments/elasticity_counts.py`:** per field, the coefficients above
1e-12 max|beta| in the saved solutions.
- u_x has 1 and u_y has 5 at every P from 50 to 1,250: the exact solution
  is in the span.
- Every system has full rank (`gelsy` and SVD).

**Where the outputs go:** to `Post-JCP/package2_results/`, outside the
repository: `G1_release/` and `P2_6_elasticity_counts.csv`. The final
`package1` assembled on 3 October (`package1-final`) now lives at
`Post-JCP/package1_local/package1`, with its models, rather than in a
temporary folder.

Tests: `tests/test_package2_stage1_release.py`.

---

## 2026-10-03 -- Field data for the solution-field figures, from the saved models (the advisor's reply to wave 4, Section 3)

The manuscript's solution-field figures are images from the superseded
code. `experiments/figure_data.py` evaluates the saved models of the
regenerated runs in a package on each figure's grid. Nothing is retrained
or re-solved.

**The output:** one `.npz` per figure, and `manifest.json`.
- **The figures:**

  | File | Runs |
  |---|---|
  | `bratu.npz` | P = 25 and 225 |
  | `burgers.npz` | P = 625 |
  | `buckley_leverett.npz` | viscous and gravity at P = 1,024, with the finite-difference reference |
  | `kovasznay.npz` | P = 1,875, with the exact solution, on the 301 x 401 evaluation grid |
  | `beltrami.npz` | the pinned run at t = 1, the six faces at 41 x 41, with the exact fields |
  | `darcy.npz` | finite-volume, LiL and NiL (seed 0, float64 and float32), at the cell centres |
  | `elasticity.npz` | P = 50, with the exact solution, 200 x 200 |

- **Every file holds:**
  - the coordinates;
  - each method's field (`[i, j]`, `indexing='ij'`);
  - the exact or reference field where there is one;
  - a `meta` JSON with each model's run folder, device and commit, and
    the checks.

**The runs:**
- **LiL-Q:** the Section 3.3 CPU paper passes.
- **LiL-N and NiL (seed 0):** the CPU four-method runs.
- **Missing CPU models:** where there is none, the GPU run's model is used,
  labelled in its source and listed in the manifest. That is the case only
  for Bratu at P = 25: wave 1's CPU four-method job ran P = 225 only, so
  P = 25's LiL-N, NiL-N and NiL-Q come from the GPU job.
- **Elasticity:** included because its image
  (`elasticity_fields_and_errors_N*.png`) exists only in
  `pre-v2-local-codebase/`, the superseded code.

**Evaluation and its round-off:**
- **How LiL fields are evaluated:** as tensor products
  (`lilq.test_errors.tensor_grid_values`), the code path of the runs'
  logged test errors.
- **What is recorded:** `meta['evaluation_roundoff']` gives each field's
  largest difference from the pointwise evaluation. It is below 1.3e-13
  everywhere except the viscous Buckley-Leverett LiL-Q solution at P =
  1,024.
- **Viscous Buckley-Leverett:** its coefficients reach 2.5e9, and the two
  evaluations differ by up to 1.7e-5. So its eps_u (1.958e-4) reproduces
  only to about 2e-5 relative: laptop against Grace, and tensor-product
  against pointwise evaluation.

**Checks against the logged errors,** on the final package:
- **Darcy:** delta_FV of every LiL and NiL model equals B9's table:
  exactly for LiL and NiL float64, to 1e-7 for float32. The re-evaluated
  LiL pressures equal the stored `P_lil` to 6e-12.
- **Kovasznay:** eps_u, eps_v and the mean-free eps_p agree to 3e-7
  relative.
- **Gravity Buckley-Leverett:** eps_u to 2e-9.
- **Elasticity:** both errors are of order 1e-16 (the basis reproduces the
  exact solution), so an error panel would show round-off only.

Tests: `tests/test_figure_data.py`.

---

## 2026-10-03 -- The final package: option B's clean times, the stall-based rule's tables, status final (the advisor's reply to wave 4, item 1)

The advisor adopted option B of the clean-timing fix: every quoted CPU time
is the median of three independent clean timings. These are wave 4's job
13a and the two replicates of job 14b, run on 3 October at 17b3539 on
exclusive CPU nodes. The package is to be reassembled as final.

**Option B in the code:**
- `clean_timing.compose_median` makes every CPU row of wave 4's table the
  median of its clean time and the replicates'.
  - It records the timings (`clean_time_timings_s`), their spread and the
    rule.
  - It refuses a replicate that lacks the row, failed, or took a different
    number of iterations (not the same solve).
  - GPU rows (13b: all under 1 s, medians of five) stay as they are.
- **`compose_package`** (`clean_timing.py --compose-package`) does this in
  an assembled package:
  - wave 4's table is kept as `clean_timing_single.csv`;
  - the composed table becomes `clean_timing.csv`, which Section 4.6 and
    the four-method LiL-Q rows read;
  - `WAVES.json` gains `clean_timing`: the rule, the replicate tables and
    every run's three timings.
- **`90_finalize` runs it right after the assembly,** before anything reads
  the clean times. The replicates reach the package as `fixes/`, copied
  from `results/wave4/fixes/`.
- **The two job scripts are kept with the code** in
  `scripts/cluster/after_wave4/`. They are not in a wave's submit script:
  they were submitted by hand, from outside the bundle, so that wave 4's
  lock held.

**The rest of the final package:**
- `assemble_package.py --final` (`LILQ_PACKAGE_FINAL=1` in `90_finalize`)
  sets `status` to final.
- `WAVES.json` records the commit of the assembling code
  (`assembled_by_commit`).
- `90_finalize` adds `B_instrumentation/stopping_rule/`, from
  `stopping_rule_table.py`:
  - Table 16 and the held-out evaluation;
  - **`stall_columns.csv`:** for every `iterations.csv` in the package, the
    first stall as logged (tau_r = 0.1), the first at tau_r = 0.01, and the
    n_s = 2 rule's step, returned iterate and censoring. These sit beside
    the tables' `first_stall_iteration` columns, which stay as logged.

**On Grace:** `env.sh` locks `results/wave$LILQ_WAVE` to the code's commit,
so `90_finalize` on code newer than wave 4's (17b3539) would fail the wave
4 lock. This final assembly is run on the downloaded waves, as the advisor
asked for no further Grace jobs. Grace's `package1` stays provisional until
it is reassembled there at the code release, under a lock root of its own.

Tests: `tests/test_wave4_reply.py`.

---

## 2026-10-03 -- The revised stall-based termination rule: tau_r = 0.01, n_s = 2 (the advisor's reply to wave 4, item 2(b))

**The manuscript's rule has changed.** Both conditions of the stall
detector,

    chi_k <= tau_chi   and   | ||R_lin^(k)|| - ||R_lin^(k-1)|| | <= tau_r ||R_lin^(k)||,

must now hold at n_s consecutive steps, with tau_chi = 0.1, tau_r = 0.01
and n_s = 2. The rule returns u^(k+1) at the first step k where this holds.
The code had tau_r = 0.1 and a single step.

**`lilq/instrumentation.py`:**
- `DEFAULT_TAU_R` = 0.01, and the new `DEFAULT_N_S` = 2.
- `stall_flags`: the single-step flag over a solve.
- `stall_rule_index`: the first k at which the flag has held at n_s
  consecutive steps k - n_s + 1, ..., k, all >= 1; `None` if the steps run
  out. n_s = 1 is the earlier rule.

**`lilq/iteration_log.py`:**
- `stall_flag` stays the single-step indicator, now at tau_r = 0.01.
- **New last column `stall_rule_fires`:** the flag has held at n_s
  consecutive steps, this one included. `n_s` is a tracker argument,
  default 2.
- **Logged only:** neither column stops a run, as before.
- **Existing logs keep their columns:** `stall_flag` at tau_r = 0.1, and
  no `stall_rule_fires`.

**`experiments/stopping_rule_table.py`** is new. The `stopping_rule_table.py`
the advisor mentions is his own analysis script, not in this repository.
It recomputes from existing logs, rerunning nothing, and evaluates the
rule on `chi` and `norm_Rlin_h`, not on the logged `stall_flag`.
- **Table 16:** from the 22 kmax passes. For each run and n_s it gives the
  returned iterate, its class (round-off limited or not), R (its
  ||R||_h over the pass's smallest), and E (its eps_u over the eps_u at the
  paper pass's stop). Over the runs it counts early stops (R > 1.02) and
  stops before the error minimum (eps_u > 2x the smallest).
- **The held-out evaluation:** on Component C's 192 runs without the
  paper-grid ones. How many fire, how many are censored (the single-step
  conditions are met only at the last logged step), the largest R, and the
  Kovasznay E statistics.

**It reproduces the advisor's `ns_eval.py`** (his `termfix/`) on the
downloaded data:
- **Row by row:** 66 Table 16 rows (22 runs x n_s = 1, 2, 3) and 576
  held-out rows, with no difference in returned iterate, class, R, E or
  outcome. This holds although this script reads package1's paper passes
  (wave 2's and wave 4's gravity BL P = 64), where `ns_eval.py` reads wave
  1's.
- **Table 16 summary:** early 0 and errstop 0 at every n_s; R max 1.0055,
  1.0023 and 1.0013 for n_s = 1, 2 and 3.
- **Held out, the manuscript's numbers:** for n_s = 2, 69 of 192 fire, 76
  are censored, and R max is 1.00039 (within 0.04% of the smallest). For
  n_s = 1: 145, 0, 1.00320. For n_s = 3: 59, 86, 1.00009.
- **Kovasznay, for n_s = 2:** 55 fire. E against each run's smallest eps_u
  is at most 1.746 (median 1.0039); against its last eps_u, 0.982-1.041.
  At P = 1,200, all 14 are of class C.

**Not changed: columns that read the logged single-step flag.** These
are, in existing results:
- `first_stall_iteration` in the run index, B8, B10, Component C and Table
  3;
- B8's `stall_flag_ever`.

They were computed with tau_r = 0.1 when the runs were logged. They are
left as they are, and a recomputation at tau_r = 0.01 can sit beside them
if the manuscript quotes any.

Tests:
- `tests/test_stopping_rule_table.py`: the rule against a copy of
  `ns_eval.py`'s `fire_ns` on 40 random sequences; persistence and
  censoring; the logged column; Table 16 and the held-out evaluation on
  synthetic logs; the command line.
- `tests/test_instrumentation.py`, `tests/test_iteration_log.py`.

---

## 2026-10-03 -- Section 4.6 reports the final errors (the advisor's reply to wave 4, item 2(a))

**The discrepancy.** For the baselines, `kovasznay_comparison.csv`'s
`eps_*_median`, `_min` and `_max` were "best within the budget" (entry of
2026-09-29, item 2): per seed, the minimum over the log rows with t <=
budget and, if the run did not overrun, its final value. The manuscript
quotes the final errors in each run's `run.json`.
- **F1_18 on the GPU:** two seeds' minimum logged eps_u lies below their
  final one (seed 1: 2.42e-5 against 2.43e-5; seed 3: 4.11e-5 against
  4.19e-5). The table's median was 4.11e-5 where the medians of the final
  errors are 4.19e-5 (GPU) and 5.88e-5 (CPU; the table had 5.66e-5).
- **The README and report note** gave the final values.
- **F2_05:** the minimum and the final coincide in all ten runs.

**The second problem.** The final value was dropped whenever the run's wall
time passed its budget. That happens to every run, by at most 0.2 s for F1
and 10.3 s for F2 (an LM step, or the last F1 evaluation, finishes after the
clock check). It changed no number here, because each overrunning run's last
logged row within the budget equals its final value.

**Now:**
- `eps_*_median`, `_min` and `_max` are of the final errors from `run.json`,
  regardless of the overrun.
- The old quantity is kept beside them, unchanged, as
  `eps_*_best_logged_median`, `_min` and `_max`.
- `n_final_past_budget` and `max_final_overrun_s` say how many seeds'
  final evaluation finished past the budget, and by how much at most.
- Time-to-accuracy is unchanged: it reads the log rows within the budget.

**On wave 4's data:**

| Representative | Device | Final median eps_u | Best logged median eps_u |
|---|---|---|---|
| F1_18 | GPU | 4.19e-5 | 4.11e-5 |
| F1_18 | CPU | 5.88e-5 | 5.66e-5 |
| F2_05 | GPU | 1.66e-10 | 1.66e-10 |
| F2_05 | CPU | 1.99e-9 | 1.99e-9 |

Mean-free eps_p on the CPU moves from 3.42e-4 to 3.45e-4. Every other
median is unchanged.

Tests: `tests/test_kovasznay_comparison.py`.

---

## 2026-10-01 -- The advisor's reply on wave 3, Section 4: the wave 4 report, and package1 provisional

The wave 4 report (`scripts/cluster/wave_report.py`, job 91) adds what the
reply's Section 4 asks for.

**B8's reruns beside wave 3.** `b8_reruns_beside_wave3` writes
`B_instrumentation/b8_kmax60_vs_wave3.csv`: each LiL-Q row rerun with K_max
= 60 (`b8_jobs/lilq_kmax60`) beside wave 3's row of the same case, guess and
P, with K_max (wave 3's from `iterations_cap`), iterations, final loss and
stopping reason. The report log lists them too.

**Clean against logged, every quoted LiL-Q time.** `clean_vs_logged`
writes `B_instrumentation/clean_timing/clean_vs_logged.csv`, one row per row
of `clean_timing.csv`, both Beltrami runs included:
- the clean and logged times, their ratio, and the warm-up run's time;
- both runs' iteration counts (the logged one from the logged run's
  `summary.json`, or the pinned run's `report.json`), whether they match,
  and both K_max.

The report log counts any mismatches and failed clean runs.

**SUs per job.** `su_per_job` writes `su_per_job.csv` from `sacct -P`
(`AllocTRES`, `ElapsedRaw`) at Grace's rates (`su_rate`):
- one SU per core-hour, plus 72 per A100-hour;
- 192 per hour for a job holding a whole A100 node (48 cores), which Grace
  charges for both of the node's A100s;
- 80 for a shared A100 (8 cores); 48 for a timed CPU node; 24 for a 24-core
  job.

These reproduce wave 3's charge exactly (1,019 SU) and wave 2's to 1% (8,402
of 8,498; the rest were jobs outside its `sacct` record). Grace reports only
the account's total (`myproject`), so the per-job figures are computed, and
labelled so. The report job is still running when it reads `sacct`, and the
finalize job comes after it, so neither is complete in the table. No rates
are applied on another cluster (`CLUSTER`).

**Rehearsal** on the audit's rehearsal data: waves 1-3 extracted fresh from
the downloaded results, and wave 4 from this laptop's outputs, including
Component A's whole chain at a budget of seconds.
- **B8:** the three reruns: gravity BL, initial-condition guess, P = 256
  and 576, from 20 iterations (cap) to 23 (target) each; zero guess, P =
  64, from 20 (cap) to 43 (target).
- **Clean against logged:** 42 rows, all iteration counts equal.

**package1 is provisional** (the reply, Section 4: "treat its package as
provisional until we have reviewed the wave 4 report"). `WAVES.json` gains
a `status`, provisional by default. `assemble_package.py --final` marks it
final once the advisor has approved.

Tests: `tests/test_wave3_reply.py`.

---

## 2026-10-01 -- The advisor's reply on wave 3: items 2.2, 2.5, 2.7 and 2.8

**2.2, the four-method LiL-Q rows (`four_method_tables.lilq_rows`).**
- **Iteration check:** each clean run's iteration count must equal its
  logged paper pass's (`summary.json`'s `iterations`). Otherwise they are
  not the same solve, and the function raises after writing the file, with
  every mismatch listed.
- **New columns:** `four_method_lilq.csv` gains `logged_iterations`,
  `logged_K_max` and `logged_summary`, beside the four-method schema. The
  shared schema (`FOUR_METHOD_CSV_COLUMNS`) is unchanged.
- **Warnings:** a missing `summary.json`, a failed clean run and a missing
  clean-timing table each give a warning. The last used to return no rows
  silently.
- **Finalize order:** `90_finalize` now runs this step last, so that a
  mismatch fails the job only after every other step is done.
- **On the rehearsal data** (entry "Wave 4 audit"), all 16 rows match. The
  logged passes' K_max is 20, 25, 50 or 60: wave 2's caps, which no run
  reached except gravity BL P = 64, rerun at 60.

**2.5, robustness and JSON.**
- **Component A validation:**
  - **A failure no longer ends the stage.** In a new run (`run_one`), the
    traceback goes into `run.json` as `val_error`, with no residual stored,
    so the residual is computed again when the runs are ranked.
  - **In the full stage** (`_validation` with a `failures` list), a failure
    ranks the run last (inf). The run's name goes into the representative
    file's `validation_failures`.
  - **If no finalist has a finite median, the stage raises** and writes no
    representative.
  - **The selection still raises on a failure,** so that a broken validation
    cannot silently pick the finalists.
- **Clean timing:**
  - **A failed run gets a row** with its traceback (`error`) and no time,
    and the job continues. It exits non-zero at the end.
  - **A resubmission reruns the failed run** and replaces its row.
  - The readers (`load_clean_times`, `lilq_rows`) skip failed rows.
- **Standard JSON:**
  - `validation.json_safe` writes inf and NaN as `null`, in `run.json`'s and
    `validation.json`'s validation fields, the selection files and the
    representative files.
  - `validation.as_residual` reads `null` back as inf.
  - No file in waves 1-3's downloaded results contains `Infinity` or `NaN`,
    so nothing written earlier needs changing.

**2.7, superseded runs.** `assemble_package.mark_superseded` writes a
`SUPERSEDED.json` (wave and reason) into each earlier-wave Component A run
in `package1` that wave 4's selection replaced, and lists them in
`WAVES.json` (`superseded`). Per family, from wave 4's own files:
- `full/` runs not among the finalists (the selection's `top`);
- `full_cpu/` and `float32/` runs not of the representative.

**Reassembly:** `assemble` now removes an earlier assembly first (an `out`
holding a `WAVES.json`) and builds it again from the waves. It refuses any
other non-empty `out`. Without this, a `package1` assembled by hard links
would have kept its identical files as links, and they would still have
written through to the waves (removing a link leaves the wave's file). It
also clears stale files and markers. On the rehearsal data it marks
F2_03, F2_16 and F2_17's full runs, and F1_04's CPU and float32 runs. F2_16's
CPU runs follow once wave 4 has written its F2 representative. That is the
advisor's list. The wave folders are not touched: the package holds copies
(entry below).

**2.8, B10's boundary weight.**
- **New columns:** `b10.csv` gains `bc_weight_total`, and
  `b10_vs_paper_grid.csv` gains `b10_bc_weight_total` and
  `paper_grid_bc_weight_total`. Each is the total weight of one velocity
  component's boundary rows in units of lambda_bc: 4 with equal weights
  (lambda_bc per edge, as on the paper grid), 1 with Clenshaw-Curtis (over
  the perimeter, Addendum v2.3).
- **Note:** `b10/README.md` says the two variants differ in total boundary
  weight as well as in quadrature.
- **Test:** the totals are checked against `_row_weights`'s assembled
  weights.
- **Incidental fix:** `b10_cgl_cc.main` now closes the table it reads
  before replacing it.

**The wave report** also packs `clean_timing/provenance_*/` and
`b10/README.md`.

Tests: `tests/test_wave3_reply.py`, `tests/test_b10_clenshaw_curtis.py`.

---

## 2026-10-01 -- The advisor's reply on wave 3 and the wave 4 commit: the two required fixes, and the smaller items of a first batch

The advisor approved wave 4 once two fixes are in (his reply on wave 3,
Section 1). Both are here, with some of his Section 2 items.

**1. The clean-timing jobs no longer overwrite each other's table.**
- 13a (CPU) and 13b (GPU) both rewrite
  `B_instrumentation/clean_timing/clean_timing.csv` after every run, and
  both followed only the preflight, so they would have run at once. The CPU
  job's later writes would have dropped the GPU Kovasznay rows, and Section
  4.6 would have fallen back silently to the logged GPU times.
- **The fix:**
  - 13b now waits for 13a (`--dependency=afterok:$pre,afterany:$tcpu`). It
    finishes about an hour later, inside F2's ~15.5 h full stage, at no
    extra cost.
  - `clean_timing.write` also keeps the rows of other runs already in the
    file.
  - Each job's `hardware.json` and `environment.txt` go to
    `clean_timing/provenance_<devices>/`, so neither job overwrites the
    other's.

**2. `package1` can no longer change a wave's files.**
- The advisor found that B9's annotation rewrote its tables in place. Since
  `assemble_package.py` hard-linked the waves' files into `package1`, that
  would have changed wave 3's own tables.
- The problem was wider. `90_finalize` also rewrites `runs_index.csv` and
  `reproduction_check.csv` in place, and both come from the waves. In the
  rehearsal of 1 October (entry "Wave 4 audit"), it changed the scratch
  copy of wave 2's two files; the downloaded originals differ from them.
- **The fix:**
  - `assemble_package.py` now copies (`shutil.copy2`) instead of linking.
    The waves come to under 1 GB (3,252 files in the rehearsal).
  - As the advisor proposed, `annotate` also writes a new file and swaps
    it in (`os.replace`).

**3. A test that would have failed wave 4's preflight.**
- `test_wave_4_submission_copies_component_a_and_chains_the_jobs` runs
  only under Linux, so only in the preflight. Its fixture had no runs of
  F1_15, and `submit_wave4.sh`'s copy loop failed on the unmatched glob.
  The preflight would have failed, and with it every job after it.
- The local rehearsal of the submission had F1_15, which hid it.
- **The fix:**
  - The fixture has F1_15.
  - `submit_wave4.sh` checks that all three finalists have runs, in the
    dry run too, and names any that are missing.
  - The Linux-only tests have now been run under Git Bash on this laptop:
    all pass.

**Section 2 items in this batch:**
- **2.1:** `run_beltrami.py` passes `max_iter=LILQ_PAPER_KMAX`. No paper
  number comes from it.
- **2.3:** `ELMBasis2D`'s sqrt(3 / fan_in) is LeCun uniform, not Kaiming
  with a = 0 (that is sqrt(6 / fan_in)), and Table 3's existing ELM row uses
  `ELMBasis2D_Xavier`. Corrected in `basis.py`'s docstrings, the entry of
  the follow-up items below, and the test comment. The code is unchanged.
- **2.4:** job 35 pins F2_10, F2_05 and F2_14 with `--keep-top`. The
  recomputed validation top three is still recorded (`top_by_validation`),
  with `top_kept_matches_validation`, and a note is printed if they differ.
- **2.6, labels:**
  - The timed class costs 192 SU/h on Grace, not 120 (`sbatch.sh`,
    `provenance.py`, the cluster README).
  - `allocation_label` ends with `, exclusive`, `, whole node` (the timed
    class) or `, shared`. Wave 3's B9 rows read "8 cores + 1 x
    NVIDIA A100-PCIE-40GB, shared".
  - `43_basis_study.slurm` says 10 bases.

Tests:
- `tests/test_cluster_waves.py`: copies, not links; 13b after 13a; F2
  pinned.
- `tests/test_clean_timing.py`: a write keeps other runs' rows.
- `tests/test_followup_items.py`: annotating leaves a hard-linked original
  unchanged; the allocation labels.
- `tests/test_validation_residual.py`: `top_kept_matches_validation`.

---

## 2026-10-01 -- Wave 4 audit: four fixes, and a rehearsal of the package assembly on real data

An audit of the wave 4 commit against the advisor's reply to wave 2, his
follow-up and Addendum v2.3 found four things to fix.

1. **Section 4.6 used logged LiL-Q times.** `kovasznay_comparison.load_lilq`
   read `solve_time_total` from the logged runs. Every quoted LiL-Q time now
   follows the clean-timing rule, so it takes the clean time from
   `B_instrumentation/clean_timing/clean_timing.csv`, keeps the logged one
   beside it (`time_s_logged`), and says which it used (`time_source`). It
   falls back to the logged time only where there is no clean time.
2. **The four-method tables had no LiL-Q rows from the clean-timing runs.**
   The follow-up says those rows "come from them".
   `four_method_tables.lilq_rows` (`--lilq-from-clean-timing`; run by
   `90_finalize`) writes `four_method_lilq.csv` in the four-method schema:
   - time and iterations from `clean_timing.csv`;
   - final loss and convergence from the logged paper pass of the same
     configuration, which follows the same solver path.
3. **The B8 merge in `90_finalize` would have failed.** It took its columns
   from the first table (wave 3's, without `K_max`), and `csv.DictWriter`
   raises on the K_max = 60 rerun rows' extra field. It now takes the union
   of the columns, and gives wave 3's LiL-Q rows their K_max from
   `iterations_cap`: 20 for gravity BL, 50 for viscous.
4. **Table 3's solutions stored a `ComparisonConfig`, a class defined in a
   script run as `__main__`**, so they loaded only with that class made
   visible (wave 1's B6 solutions; the note to the advisor after wave 1).
   Since wave 4 reruns Table 3, the configuration is now saved as a plain
   dict (`dataclasses.asdict`). A test loads one in a separate process.

**Rehearsal of `90_finalize`**, every command, on four waves:
- waves 1-3: the real downloaded results;
- wave 4: this laptop's rehearsal outputs -- clean timing, the gravity BL
  rerun, B10, the B8 K_max = 60 reruns, Table 3, and F1's re-pick
  (selections, F1_18).

Results, all steps completed:
- **Assembly:** 210 files replaced by later waves, all intended. Wave 2:
  the timing reruns and the gate checks. Wave 3: the root `sacct.txt` and
  `report_log.txt`, as every wave writes them (each wave's own copies stay
  in its folder). Wave 4: F1's representative, both selection files, Table
  3, and the gravity BL P = 64 rerun.
- **Check B1:** the same 15 violations.
- **Four-method tables:** 140 rows, 54 controls, and 16 LiL-Q rows (gravity
  BL P = 64: 43 iterations, target).
- **Section 4.6:** LiL-Q on clean times.
- **B8:** 131 rows, K_max 20 / 50 / 60.
- **B9:** 28 rows, the allocation filled.
- **Table 3:** 10 rows, each with `eps_u`.

Tests: `tests/test_kovasznay_comparison.py`, `tests/test_followup_items.py`.

---

## 2026-10-01 -- Wave 4's cluster setup (the advisor's reply to wave 2, Section 4; his follow-up; Addendum v2.3)

**One new commit, the advisor's order:** he reviews the commit; then the
preflight and the gate (29: the search, A1, A2, the F2 Jacobian on the new
code); then the jobs. `submit_wave4.sh`; `LILQ_WAVE` may now be 4
(`sbatch.sh`), the wave report takes `--wave 4`, and `assemble_package.py`
assembles waves 1-4.

**Component A from wave 2's runs (option 3).** Before submitting,
`submit_wave4.sh` copies into `results/wave4/A_calibration`:
- wave 2's `search/`, `screening/` (all 24 + 24 runs) and `tuning_log.md`
  (wave 4's runs are appended to it, as wave 2's were to wave 1's);
- the full runs of F1's finalists F1_04, F1_15, F1_18.

Not F2's: F2_16, F2_03 and F2_17 are not wave 4's finalists. Wave 2's
selection and representative files stay in `results/wave2`; wave 4 writes
its own, which replace them in `package1` (`WAVES.json` overrides).
- `34_A_f1_repick` (shared GPU, 1 h): `select --family F1 --keep-top F1_04
  F1_15 F1_18`, then `full`, which finds the 15 runs, trains nothing, and
  picks F1_18 (rehearsed on wave 2's data: entry "Component A selects by
  validation residual").
- `35_A_f2_full` (timed, 18 h): `select --family F2` -- F2_10, F2_05, F2_14
  -- then `full`: 15 runs of 60 minutes on the allocation of wave 2's job 31
  (one A100, 48 cores; 192 SU/h), the representative by median validation
  residual.
- `32_A_cpu` is submitted once per family (`--array=0` after 34, `--array=1`
  after 35), so F1's CPU reruns do not wait for F2's full stage.
- `33_A_float32` (F1_18) runs after 34.

**The other jobs**, each after the preflight:
- `13a_clean_timing_cpu` (timed-cpu, 1.5 h): first gravity BL P = 64's
  logged paper pass again, now with K_max = 60, for its monitor values; then
  `clean_timing.py` on the CPU for every quoted time, with the logged times
  looked up in wave 4, then wave 2's run folders, then wave 1's (the pinned
  run);
- `13b_clean_timing_gpu` (timed, 1 h): Kovasznay on the GPU;
- `43_basis_study` (cpu): Table 3 again, with the default-init ELM row and
  the new columns;
- `44_b10_cgl_cc` (cpu, 2 h): B10's 16 runs and the comparison with wave 1's
  paper-grid runs;
- `45_b8_kmax60` (cpu, 1 h): wave 3's three capped LiL-Q rows with K_max =
  60, into `b8_jobs/lilq_kmax60/`.

Then `91_wave_report`, after all of them, and `90_finalize`, after the
report. Finalize was moved here from wave 3, where it was submitted and
cancelled; `submit_wave3.sh` no longer submits it. It now fills B9's
`allocation` / `resumed_at` before merging.

**The wave report** adds `A_calibration/representative_thresholds.csv` (the
reply's Section 2). For each family's representative and each of its runs
-- full stage, CPU reruns, float32 -- it gives:
- the first logged time (`t_cum_s`) at which eps_u <= 1e-4, 1e-6, 1e-8 and
  1e-9 (empty if never);
- the final eps_u and the mean-free pressure error;

all read from the runs' `log.csv`. It also packs the validation files, the
clean-timing table, B10's table and logs, and the paper-pass run files.

**Expected cost** (rates of waves 2 and 3), about 3,900 SU, the advisor's
estimate; about 5,300 if every job ran to its walltime:

| Item | Hours | Rate (SU/h) | SU |
|---|---|---|---|
| F2 full stage | ~15.5 | 192 | ~2,980 |
| CPU reruns (F1, F2) | 2 x 5.2 | 48 | ~500 |
| F1 float32 | ~1.15 | 192 | ~220 |
| Preflight and gate | | 80 | ~110 |
| Clean timing | | | ~50 |
| B10, Table 3, B8, report, finalize | | 24 | ~20 |

`submit_lib.sh`'s results folder can be overridden with `LILQ_RESULTS`, so
that the tests can exercise the copy step on a temporary folder. The local
fake-`sbatch` submission: the copies as above (F2_16 not copied), 14 jobs
with the dependencies above.

**Local rehearsal of the clean-timing jobs** (this laptop, with the logged
times of waves 1 and 2 from the downloaded results):
the gravity BL P = 64 logged rerun reached its target at 43 iterations;
`clean_timing.py` wrote 42 rows (CPU and GPU), every one with its logged
time found -- wave 4's gravity rerun, wave 2's run folders, wave 1's pinned
run. The laptop's times are not comparable with Grace's logged ones; the
rehearsal tests the jobs, not the numbers. One observation: on this laptop
Beltrami's timed and warm-up runs agree (301 and 300 s), whereas in wave 2
on Grace the logged run took 303 s and its warm-up 227 s; wave 4's clean run
on Grace settles it.

Tests: `tests/test_cluster_waves.py`.

---

## 2026-10-01 -- The advisor's follow-up items: the default-init ELM row, B9's time records, B8's K_max = 60 reruns, the four-method history cost

**Table 3, default-initialization ELM (item 3).**
`lilq.basis.ELMBasis2D_TorchDefault` uses PyTorch's default `nn.Linear`
initialization: weights and biases uniform on +-1/sqrt(fan_in) = +-0.7071,
since `kaiming_uniform_` with a = sqrt(5) gives 1/sqrt(fan_in). The existing
`ELMBasis2D`, documented as matching `nn.Linear`, uses sqrt(3 / fan_in) =
1.2247 for the weights, i.e. LeCun uniform (corrected from "Kaiming with a =
0", which is sqrt(6 / fan_in); the advisor's reply on wave 3, item 2.3). It
is not the default, is unchanged, and is not used by Table 3, whose
existing ELM row uses `ELMBasis2D_Xavier`. The basis study has a new key,
`elm_default`, with the same width (625) and P as the Xavier `elm` row.

`write_table3_csv` gains `eps_u`, `kappa_raw`, `kappa_retained` and
`num_rank_qr`. `eps_u` is the mean square of u_t + u u_x - nu u_xx on the
uniform 201 x 201 grid of `problems.burgers.make_test_error_fn`, computed for
any basis through its own derivatives (`make_basis_test_error_fn`; the
existing function needs a tensor-product basis). Sin x Sin's `eps_u` is 0 by
construction: it cannot represent the initial condition, its solution is
essentially zero, and zero satisfies the PDE; its final ||R||_h^2 of 4.98
shows the failure.

Local run of the whole table (about 5 minutes):
- the existing rows reproduce wave 1's to round-off where well conditioned
  (relative 1e-15 to 1e-12); the nearly singular rows differ in the last
  digits between machines (Fourier x Fourier: kappa 1.3e16; Xavier ELM:
  rank 43/625);
- `elm_default` reaches ||R||_h^2 = 4.4e-4 against the Xavier ELM's 4.9e-2,
  with SVD rank 176 of 625 and retained kappa 6.6e11.

Wave 4 reruns the whole Table 3 (an untimed CPU job, about 2 SU), so that
every row has the new columns; its files replace wave 1's B6 files in the
package (`WAVES.json` overrides).

**B9's time records (item 4).** `darcy_fv_comparison.csv` gains `allocation`
(e.g. "8 cores + 1 x NVIDIA A100-PCIE-40GB", with ", exclusive" when the job
held the node; from `lilq.provenance.capture_scheduler_info`) and
`resumed_at` (the epochs a NiL run resumed from a checkpoint; `[]` for
none). Wave 3 ran before these columns existed. `darcy_fv_comparison.py
--annotate <darcy_fv>` fills them in an existing table from the job's
`hardware.json` and each run's `network.pt`; the package assembly runs it
before merging. For wave 3: every run on the shared allocation (8 cores, one
A100-PCIE-40GB, not exclusive), and none of the 24 NiL runs resumed.

**B8's capped LiL-Q rows, with K_max = 60 (item 1).** The B8 table gains a
`K_max` column, the LiL-Q K_max of the run; it is the paper pass's 60 since
the entry "Clean timing and K_max = 60", and was 20 for gravity BL in wave
3. `b8_initial_guess.py --rerun-capped-from <tables>` reruns only the LiL-Q
rows of earlier tables that ended on `iteration_cap`, on the CPU, into a
table of their own. Merged with wave 3's, the new rows sit beside the old
ones, told apart by `K_max`. Wave 3 has three such rows, all gravity BL.
Locally, all three reach their targets: initial-condition guess P = 256 and
576 in 23 iterations (losses 0.0749 and 0.0434 against 0.075 and 0.045),
zero guess P = 64 in 43 (0.237 against 0.24).

**Four-method training time and the loss history (the reply to wave 2,
Section 3, item 3).** `training_time` (`training_time_s`) is the
`MetricsTracker` wall time at the last recorded iteration. It includes the
per-iteration record from which `loss_history_every_10` is subsampled after
the run. `experiments/measure_history_cost.py` times it inside real runs
(2,000 iterations, target 0, this laptop):
- the recording: 0.01% of `training_time` on the GPU, 0.05-0.06% on the CPU
  (Bratu P = 100 NiL-N and NiL-Q, Burgers P = 225 NiL-N);
- the loss lookup at the accepted point: 0.44% (GPU) and 0.7% (CPU). It is
  a stored value, no evaluation, and it is the stopping test, which the
  method needs with or without a history. NiL-Q's stopping test is its
  full-loss monitor evaluation (`monitor_evaluations`).

The same rule therefore holds on both sides: a LiL-Q clean time includes
its own stopping test and its per-iteration metrics record, and nothing
else. The same runs show these small networks iterate about 5x faster on
the CPU than on the A100 (9.1-11.1 s against 47-52 s per 2,000
iterations), as the advisor noted in his wave 1 review.

Tests: `tests/test_followup_items.py`.

---

## 2026-10-01 -- Task B10: Kovasznay on CGL grids with Clenshaw-Curtis weights (Addendum v2.3)

**Why.** The advisor's sampling-constant analysis (`Post-JCP/wave2/
S85_Sampling_Constants_Kovasznay.md`, from the Component C collocation files)
found that the paper's equispaced grids and the equal-weight CGL grids do not
satisfy the hypothesis of Corollary 3 for the algorithm as run, while the
same CGL points with Clenshaw-Curtis quadrature weights do, with a constant
of about 1 from N/P = 5-10. B10 puts one experiment inside the proved theory.

**The option** (`KovasznayConfig.weights`, default `'equal'`):
`'clenshaw_curtis'` is allowed only with `sampling = 'cgl'`; any other
sampling, or any other name, raises. The weights come from
`problems.kovasznay._row_weights`:
- **1-D weights:** `lilq.collocation.clenshaw_curtis_weights(n)`, the
  cosine-sum formula of Trefethen's `clencurt`, divided by 2 so that they
  sum to 1, in the node order of `points_1d(..., 'cgl')` (they are
  symmetric). Exact to degree n - 1.
- **Interior:** point (x_i, y_j), each of the three equations:
  sqrt(lambda_block * w_i * w_j), replacing sqrt(lambda_block / n_int).
  The weights are those of the nodes without the grid's 1e-6 inset.
- **Boundary:** edge e with n_e points, each u and v row:
  sqrt(lambda_bc * w_k^(n_e) * |e| / |dOmega|), |dOmega| = 7. Corners keep a
  row on each of their edges.
- **Pressure pin:** unchanged.

The same per-row weights are used by the assembly, the logged residual
vector and the loss (check B2 holds: relative error 1.5e-15 on a small
case), and by `collocation.npz`; `write_collocation_rows` now takes one
weight per row as well as one per block. `run.json` records `weights` in
`collocation_construction`. The interior-row unweighting of the log
(`norm_R_interior`, `norm_Rlin_interior`) needs one scalar interior weight,
so it is empty for Clenshaw-Curtis runs.

**`'equal'` is bitwise unchanged:** `A_final`, `b_final`, the coefficients,
the saved row weights and the iteration counts are identical to commit
`99c78e6`'s. This was checked on equispaced, CGL and scattered grids on the
CPU and two sizes on the GPU, from a separate checkout of `99c78e6`; the
equal branch keeps the scalar expressions it always had.

**Tests** (`tests/test_b10_clenshaw_curtis.py`), the five of Addendum v2.3
Section 1 and more:
- the 1-D weights sum to 1 and integrate x^k exactly for k <= n - 1 (1e-13);
- the interior weights reproduce the normalized integral of exp(x) cos(y):
  1e-13 at the CGL nodes, 1e-5 at the inset grid;
- the boundary weights reproduce the normalized perimeter integral of
  exp(x) + y^2 (1e-12), and each component's weights sum to lambda_bc;
- `'equal'` gives the scalar expressions and the default's solve, bitwise;
- non-CGL sampling or an unknown name raises;
- a Clenshaw-Curtis solve has per-row weights in `collocation.npz`, which
  sum to lambda per equation, and passes check B2;
- the driver end to end.

**The runs** (`experiments/b10_cgl_cc.py`, 16):
- B10-CC: P = 300, 1,200 and 1,875 x N/P = 5 and 10 x the paper and kmax
  passes, Clenshaw-Curtis weights;
- B10-EQ: P = 1,875, the same with equal weights.

Each uses Component C's density rule (`k_for_ratio`, collocation floor 1),
the paper's stopping rule (relative coefficient change 1e-9), and the full
log, `collocation.npz`, model and `hardware.json`. Output: `b10.csv` with
the addendum's columns, plus `rank_deficient` and `K_max`, and
`b10_vs_paper_grid.csv`: the paper passes' errors beside the paper-grid
runs' at the same P.

**K_max of the paper pass.** The addendum's text says 20; the advisor's
follow-up of the same day says 60 for every LiL-Q paper pass. B10 uses 60.
Every paper pass of the local rehearsal converged in 6-9 iterations, so
this makes no difference here.

**Local rehearsal** (this laptop; the record runs are wave 4's).
All 16 runs completed. Every paper pass reached the
tolerance, in 9 iterations at P = 300 and 6 at P = 1,200 and 1,875; every
system had full rank (300, 1,200, 1,875). Raw and retained kappa are equal:
about 6.3e2, 1.0e4 and 3.1e4 for Clenshaw-Curtis, and 4.1-4.4e4 for equal
weights at P = 1,875. Velocity errors eps_u, against the wave 2 paper-grid
paper pass at the same P (equispaced, k = 4):
- P = 300: 2.34e-2 against 2.90e-2 (0.81x);
- P = 1,200: 6.58e-9 against 7.36e-9 (0.89x);
- P = 1,875: 5.8e-14 against 7.0e-13 (0.083x), and equal-weight CGL also
  5.9e-14 (0.084x).

N/P = 5 and 10 give the same errors to three digits. At P = 1,875 the gain
comes from the CGL points rather than the weights: equal and
Clenshaw-Curtis weights agree. The kmax passes stay at the paper passes'
errors.

---

## 2026-10-01 -- Clean timing and K_max = 60 for every LiL-Q paper pass (the advisor's reply to wave 2, Section 3, and his follow-up)

**Why.** In wave 2 Beltrami's untimed warm-up run (no logger) took 227 s and
the timed, logged run 303 s. The advisor set one rule for every LiL-Q time
the paper quotes: it comes from a run with the per-iteration diagnostics
off, after the warm-up. The logged runs stay the source of every monitor
value.

**The switch** (`diagnostics=True` by default) on `lilq.solvers.solve_lil_q`
and the scalar `run_lil_q` wrappers (Bratu, Burgers, BL), `solve_kovasznay`,
`solve_beltrami`, `solve_elasticity` and `solve_lilq_darcy`. With
`diagnostics=False`:
- no `iteration_logger`, `run.json` or conditioning (`analyze_conditioning`,
  `diagnostics_callback`); passing any of them raises;
- the passive work that otherwise ran on the clock is skipped:
  - Kovasznay and Beltrami: the nonlinear residuals recorded in `history`
    every iteration (`NaN` instead, and `pde_mse` / `cont_mse` are `NaN`;
    the stopping rule is the coefficient change);
  - Kovasznay on the GPU: the CPU `gelsy` rank cross-check of a flagged
    iteration (the flag itself is still recorded);
  - Darcy: `total_time` stops when the LiL solve ends. The FVM reference
    solve and the error metrics after it (0.18-0.27 s of 21-28 s in wave 2)
    are not part of the method.
- The scalar loop has no other passive work (its nonlinear loss is the
  stopping test), and neither has elasticity's assembly + solve phase.

The solver path is unchanged: with the switch on and off the final
coefficients are bit for bit identical for Bratu, gravity BL, Kovasznay (CPU
and GPU), Beltrami (one and three pins), elasticity and Darcy
(`tests/test_clean_timing.py`).

**The runs** (`experiments/clean_timing.py`). For every paper-pass
configuration -- Bratu, Burgers, both BL, elasticity, Kovasznay (CPU and
GPU), Beltrami, the pinned Beltrami run of Section 3.7 (the paper's Beltrami
run, the advisor's follow-up item 2; `run_beltrami_pinned.pinned_config`)
and Darcy -- it runs one untimed warm-up, the timed run with
`diagnostics=False`, and, under 1 s, five more reported as their median
(Addendum v2.2 2.10). Recorded quantities are those the logged runs report:
- `training_time` for the scalar benchmarks;
- `solve_time_total` for Kovasznay, Beltrami and pinned Beltrami;
- `time_lil_s` and `solve_time_qr` for elasticity;
- `total_time` for Darcy.

`clean_timing.csv` has one row per run and quantity, with the warm-up time,
the iterations, K_max, and the logged time beside it, found under
`--logged-roots`: wave 2's run folders, and wave 1's `beltrami_pinned`
report for the pinned run.

**K_max = 60** (`lilq.solvers.LILQ_PAPER_KMAX`) for every LiL-Q paper pass:
- the scalar `paper_setup`s' `max_quasi_iters_lil`;
- Kovasznay's `MAX_ITER` (also used by B3 and Component C);
- Component B's Beltrami paper pass;
- the pinned run's configuration (its K_max pass stays 8).

LiL-Q's K_max had shared a constant with NiL-Q's outer-iteration budget
(`MAX_QUASI_ITERS` in each `run_*.py`), so it is now a separate constant.
NiL-Q's budgets are unchanged: 25 (Bratu), 20 (Burgers), 50 (viscous BL)
and 20 (gravity BL).

Only gravity BL at P = 64 behaves differently. It now reaches its target
(0.24) at 43 iterations, as the advisor predicted from wave 1's kmax log;
wave 2's paper pass ended at K_max = 20 without reaching it. Its logged paper
pass is rerun in wave 4 for its monitor values. Every other paper pass
converges within its old cap, e.g. gravity BL P = 256 at 12 as before. The
four-method tables' LiL-Q rows come from the clean-timing runs; B8's LiL-Q
rows that ended on `iteration_cap` in wave 3 are rerun with K_max = 60 in
wave 4. Component C is not rerun.

Tests: `tests/test_clean_timing.py`; `tests/test_component_b.py` and
`tests/test_four_method_tables.py` updated.

---

## 2026-10-01 -- Component A selects by validation residual (the advisor's reply to wave 2)

**Why.** Wave 2 selected each family's top three and representative by
final training loss (Package 1 v2.0 Section 4.3; F1 by its unweighted
loss). In both families that chose the configuration that generalizes
worst: F1_04 (median eps_u 7.4e-2, pressure about 100%) and F2_16 (7.6e-3),
against 3e-5 to 1e-4 (F1) and 4e-9 to 2e-6 (F2) for the other finalists.
These configurations fit their collocation points without learning the
solution: the six lowest-training-loss F2 configurations have fewer residual
rows than parameters, and F1_04 has sigma_FF = 5 with 2,000 points. The
residual on fresh points ranks the 24 screening runs of each family in
nearly the order of the test error (Spearman 0.93 / 0.94, against 0.70 /
0.11 for the training loss; on the 15 full runs 0.90 / 0.95 against -0.62 /
-0.86). The advisor checked this with his own code and a different design (a
96 x 96 Gauss-Legendre quadrature: 0.92 / 0.95, the same leaders) and
adopted our design as the protocol.

**The protocol** (`baselines/validation.py`): F1's unweighted loss on points
no run trained on -- the x-momentum, y-momentum and continuity mean squares
on 20,000 uniform interior points (`torch.Generator().manual_seed(20261001)`,
float64, drawn on the CPU so the points do not depend on the device; chunks
of 2,500), plus, for soft-BC F1 runs, the u and v boundary mean square on
400 points per face. Hard-BC F1 runs and every F2 run satisfy the boundary
data exactly. No exact solution is used beyond the boundary data. On wave
2's saved models the module reproduces the analysis of `wave2-results`
(`results/wave2/analysis/`) bit for bit on the GPU and to round-off (1e-10
relative at 4e-16) on the CPU.

**Selection** (`component_a.select`): the top three distinct configurations
by the screening runs' validation residual. The selection file records the
validation ranking (with each run's training loss), the training-loss
ranking (`ranking_by_training_loss`, `top_by_training_loss`: the paper shows
all 24 screening runs under both criteria), `top_by_validation`, and the
protocol (seed and counts). `--keep-top` keeps given configurations as the
top three instead, recording why (`top_kept`) and the validation top three
beside them.

**Representative** (`component_a.full`): the lowest median validation
residual over the five seeds. The file records the medians of both
criteria and every run's validation residual. Full runs that exist are not
retrained.

**Where the residual is kept.** A run made by this code records
`val_residual`, `val_terms` and `val_protocol` in its `run.json`, computed
off the budget clock after training. An older run's `run.json` is left as it
was written, and the residual goes into `validation.json` beside it. Either
is read back, never recomputed. A run without a saved model (a failure)
ranks last, with `inf`.

**Wave 4, per the advisor's decision (option 3).** F2: `select --family F2`
on wave 2's screening runs gives F2_10, F2_05 and F2_14, the advisor's three;
a new full stage, then the CPU reruns of its representative. F1: no new full
stage; `select --family F1 --keep-top F1_04 F1_15 F1_18`, then `full`, which
finds wave 2's 15 runs and re-picks the representative: F1_18 (median
validation residual 3.4e-6, against 2.3e-5 for F1_15 and 3.8 for F1_04).
Then its CPU reruns and its float32 run. Both were rehearsed on a copy of
wave 2's Component A folder: the selections and F1_18 as above, nothing
retrained. F1_04's and F2_16's runs and their wave-2 selection files stay
in `results/wave2`.

Tests: `tests/test_validation_residual.py`; `tests/test_component_a.py` and
`tests/test_baseline_search.py` updated.

---

## 2026-09-30 -- Beltrami and Darcy timing reruns (the advisor's reply to our note before wave 2)

The advisor accepted the note's three departures but one: every reported
LiL-Q time should follow one rule, so the Beltrami and Darcy paper passes
are rerun with the warm-up run too. `12_timing_reruns_beltrami_darcy.slurm`
(timed-cpu, 1 h, about 20 minutes of work) runs `component_b.py --passes
paper --devices cpu --benchmarks beltrami darcy` into wave 2's run folders,
which have wave 1's names, so the assembled package takes them and
`WAVES.json` lists them under `overrides`.

It could not be added to job 11a, already queued: Slurm copies a job's
script at submission, and replacing 11a with an edited one would change a
file of the bundle, which the lock refuses. So it was submitted by hand as
its own wave-2 job, from a copy of this file on the cluster. The lock hashes
only the bundle's listed files, so the extra file leaves wave 2's tree hash
unchanged (checked on the extracted 905e58c bundle); the code it runs is
905e58c's. This commit adds the file and its line in `submit_wave2.sh` for
the record; the Grace bundle stays 905e58c.

The Section 3.7 runs (`run_beltrami_pinned.py`, wave 1) have no warm-up and
are not rerun; their `solver_time_s` comes from a single cold run each.

---

## 2026-09-29 -- Wave 2's cluster setup: one GPU per timed job, job 21 at 4 h, timing reruns, controls (reply to wave 1, items 2.2-2.5 and Section 3)

**Timed GPU jobs at 120 SU/h (item 2.3).** Wave 1's `sacct` showed that
`--exclusive` on an A100 node allocates both A100s (`gres/gpu=2`) and Grace
charges both: 192 SU/h. The `timed` class (`sbatch.sh`) now requests
`--gres=gpu:a100:1 --ntasks=1 --cpus-per-task=48 --mem=360G` without
`--exclusive`: the job holds every core and all the memory, so no other
job can be placed on the node, and the timing conditions are those of wave
1, at 120 SU/h. The advisor estimates the saving at 3,300-3,600 SU in wave 2.
`hardware.json`'s `scheduler` now records `holds_whole_node` (every core and
all the memory of the node), `gpus_allocated` (from `AllocTRES`) and the
job's `ReqTRES`/`AllocTRES`; `exclusive` stays, and is false from wave 2 on
for the A100 jobs. The `timed-cpu` class keeps `--exclusive` (CPU nodes
carry no GPU surcharge). To verify on wave 2's first timed job: `sacct`
shows `gres/gpu=1`, and its charge in `myproject` is 120 SU/h
(`submit_wave2.sh` prints the command).

**Job 21 at 4 h (item 2.4):** gravity BL's worst case reached 3 h.

**Timing reruns (item 2.2).** `11a_timing_reruns_cpu` (timed-cpu): the paper
passes of Bratu, Burgers, both BL, elasticity and Kovasznay on the CPU;
`11b_timing_reruns_gpu` (timed): the Kovasznay GPU paper passes and check
B3. Both 1 h, both in wave 2, both with the warm-up runs of the entry below.
They write to `results/wave2` under the same run folder names as wave 1, so
`assemble_package.py` takes wave 2's and lists every replaced file in
`WAVES.json` (`overrides`); `90_finalize` rebuilds the run index, check B1
and the merged four-method tables from the assembled package.

**Stall controls in jobs 20 and 21 (item 2.5).** Every task runs its own
controls after its runs (`--controls`). In wave 2 the Bratu task (index 0)
runs only the controls of wave 1's stalled Bratu runs
(`--controls-only --controls-from results/wave1/.../bratu_<device>`), into
`four_method_jobs/bratu_<device>_controls` -- its own folder, so that wave
1's `bratu_<device>` tables are not overridden when the package is
assembled. Wave 2 submits 20 and 21 with `--array=0-3`.

**Wave 2 report (Section 3).** `wave_report.py` writes
`A_calibration/run_endings.csv`: every Component A run's end reason,
budget and wall time, with `ended_before_budget`, and lists those in the
report log. It now also packs each screening run's `log.csv`; it already
packed the search lists, the screening `run.json`s and selections, and the B root's CSVs, which now include
`four_method_controls.csv`.

**Wave 3** compares the code with the last wave's commit (wave 2's when it
exists) to decide whether the preflight runs again, not with wave 1's.

Tests: `tests/test_cluster_waves.py`, `tests/test_provenance.py`. The wave 2
dry run was checked locally with a stand-in `sbatch`: 11 jobs, the five
timed GPU jobs each `--gres=gpu:a100:1 --cpus-per-task=48 --mem=360G`
without `--exclusive`.

---

## 2026-09-29 -- Four-method stall control (reply to wave 1, item 2.5)

**Why.** At Bratu P = 100 and 225, wave 1's nonconvex runs ended on
`optimizer_stall` while their loss was still falling (0.8-19% per 500
iterations). The stop comes from PyTorch's absolute L-BFGS tolerances
(`tolerance_grad` 1e-8, `tolerance_change` 1e-9) -- the settings behind the
published tables, and the loss-scale dependence F1 no longer has. The
control shows whether the stall, rather than the method, limits the
reported loss.

**The rule** (`lilq.solvers.STALL_RULES`; `stall_rule` on `solve_nil_n`,
`solve_nil_q`, `solve_lil_n` and on the Bratu, Burgers and BL `OptConfig`s).
`'pytorch'` is the default and unchanged: the golden-trajectory tests still
pass bit for bit. `'f1'`: tolerances 0, and F1's rule -- a step that does not
lower the loss is followed by a step with a fresh L-BFGS optimizer, and the
run ends on `optimizer_stall` only if that step does not lower it either. A
step that lowers the loss clears the restart, as in F1. "Lowers the loss"
is the loss L-BFGS minimizes: the full loss for NiL-N and LiL-N; for NiL-Q
the linearized loss of the current outer iteration. NiL-Q's inner loop ends
on a second no-progress step in a row, the fresh optimizer serves the rest
of the run, and each linearization starts with no restart used; the outer
stall is unchanged (an outer iteration that leaves the parameters bitwise
unchanged). F1's rule is per 500-iteration call; here it is per step, the
unit at which these loops stop. The summary records `stall_rule` and
`lbfgs_restarts`.

**The runs** (`experiments/four_method_tables.py`). `--controls` reruns,
after a job's own runs, each of them that ended on `optimizer_stall`;
`--controls-from <job dirs>` does the same for an earlier table's rows
(wave 1's Bratu); `--controls-only` skips the job's own runs. Each control
has the original's benchmark, size, method, seed and device, and its
budgets and caps; the configuration comes from the problem's paper settings
(every size, also on `--quick` budgets) and is checked against the row's
collocation seed; a mismatch is logged as a failed control row and the other
controls still run (found in a local rehearsal of wave 2 on wave 1's results). Rows are logged with
`variant = f1_stall_rule`, the history and model saved like any other
(model folder suffixed `_f1_stall_rule`). New columns: `variant`,
`lbfgs_restarts`, `same_start` (iteration 0's loss equals the original's,
bit for bit -- the check that the control started from the same point),
`departs_at_iteration` (the first logged iteration whose loss differs from
the original's), and `original_total_iterations` / `original_final_loss`.
`variant` is part of a row's key, so a control never collides with its
original; wave 1's CSV, which has no such column, reads as the tables' own
runs. `--merge-from` writes the tables' own runs to `four_method_tables.csv`
and the controls to `four_method_controls.csv` beside it.

**Device.** The reply says to run the controls on the GPU. Five of wave 1's
fourteen stalled Bratu runs were on the CPU (the P = 225 CPU pass), and a
CPU run's trajectory cannot be reproduced on the GPU (floating-point order;
the review notes GPU and CPU runs from one seed diverge). So a control runs
on its original's device: GPU rows in job 20, CPU rows in job 21, each after
that job's own runs. For wave 1's Bratu rows: job 20's Bratu task (9 GPU
controls) and job 21's Bratu task (5 CPU controls), both with
`--controls-only --controls-from` wave 1's job folder. Stated in the note to
the advisor.

`same_start` also tests reproducibility across commits and nodes: a
control of a wave-1 row runs in wave 2, on another commit (the solvers'
default path is unchanged) and possibly another node of the same type. If
it is false, the control is still a valid control of that seed, but not of
that trajectory; it will be reported, with `start_loss_rel_diff`. A local
check shows why this matters: the five stalled wave-1 Bratu CPU runs,
controlled on this laptop's CPU with `--controls-only --controls-from`,
start within 2e-16 to 9e-16 of Grace's iteration-0 loss but not bit for
bit, and depart at once; their final losses then differ from the originals
in both directions (e.g. seed 1 NiL-N 5.2e-4 against 1.7e-4). On Grace the
controls run on the originals' node type and core count (jobs 20 and 21),
where the start is expected to be identical.

Tests: `tests/test_stall_control.py`.

---

## 2026-09-29 -- Timing: a warm-up run before every timed run; elasticity's repeats; Beltrami flag removed (reply to wave 1, item 2.2 and Section 1)

**Warm-up.** The advisor found in wave 1's logs that the first solve at
each new matrix size costs 0.6-1.35 s on the A100 against 5-40 ms
afterwards (1.35 s against a 0.60 s median on the CPU at Kovasznay
P = 1,875). The existing warm-up -- one small Kovasznay solve per device --
does not cover a new size, so Kovasznay's GPU paper-pass totals at P = 300
(1.42 s) and 1,200 included one-time setup. Worse, a run pushed over 1 s by
that cost skipped the median-of-five that runs under 1 s get.

`component_b._warm_up_run`: every paper-pass run -- the timed one -- of
every benchmark (Bratu, Burgers, both BL, elasticity, Kovasznay on CPU and
GPU, Beltrami, Darcy) is preceded by one complete untimed run of the same
configuration on the same device. A complete run rather than a single
solve of the same shape: it covers the solve and any other first-call cost
(allocation, basis evaluation), and the runs being rerun take seconds. Its
own time, the cold time, is recorded as `warmup_run_time_s` beside the
timed one. The kmax pass is not timed and gets none. On this laptop's GPU,
Kovasznay P = 300 goes from 0.109 s cold to 0.059 s warm. Check B3's
same-system timings already had a same-shape warm-up (`_median_time` and
`_median_gpu_parts` solve the same system once untimed before timing), so
B3 is unchanged; it is rerun in wave 2 as asked.

**Elasticity's median of five.** Wave 1 repeated `solve_time_total`, which
counts collocation and the error evaluation as well as the solve, so its
medians (0.069-0.862 s) were 2-35x the logged solve (0.0019 s at the
smallest size). `solve_elasticity` now also returns `time_lil_s` = assembly
+ solve, the phase of `iterations.csv`'s `t_cum_s`, and `time_assemble_s`.
Each repeat records `time_lil_s` and `solve_time_qr` (Table 7's quantity);
the summary reports both as medians, their single-run values beside them,
and `solve_time_total` as the logged run's own. The 1 s threshold applies to
`time_lil_s`.

**Beltrami.** `run_beltrami_pinned.py`'s report drops
`improved_over_paper_baseline`: it compared 0.75145% with the paper's
rounded 0.752%, which is no difference. The report keeps both numbers.
Wave 1's `report.json` still carries the flag; it must not be quoted.

**Reruns in wave 2** (on the new commit, in timed jobs): the Kovasznay CPU
and GPU paper passes at all five sizes, check B3, the elasticity paper
passes and the scalar benchmarks' paper passes. Their rows replace wave 1's
in `package1` (`WAVES.json` lists the replaced files); the kmax passes and
every non-timing result of wave 1 stand. Beltrami and Darcy are not rerun,
as the reply lists: their wave-1 times (285 s, 24-30 s) come from a single
cold run each.

Tests: `tests/test_wave1_reply_timing.py`.

---

## 2026-09-29 -- F2 search: 24 distinct configurations (reply to wave 1, item 2.1)

Wave 1's `search/F2_configs.json` had only 17 distinct configurations of
24: `draw_f2` redrew draws over the n_theta cap but kept repeats, so the
top-3 selection could pick one configuration twice and spend 5-10 GPU-hours
of the full stage on it.

**Rule.** `baselines.search.draw_f2` now redraws a repeat from the same
generator (`default_rng(12345)`), exactly as it redraws a draw over the cap,
until it has 24 distinct configurations. Two configurations are the same
when width, depth, m, sigma_FF and N_int all agree. 42 of the space's 72
configurations satisfy n_theta <= 20,000 (width 100 never does, nor does
width 64 at depth 4 with m = 64), so 24 distinct exist; `draw_f2` raises if
a cap ever leaves fewer than 24. The list's first 11 configurations are
wave 1's; from the first repeat on, the draws differ. The saved list
records `redrawn_violators` (32) and `redrawn_duplicates` (11). It is
written once, by wave 2's gate job (29), into `results/wave2`.

`component_a.select` takes the top three *distinct* configurations by
screening loss, whatever the list, and F1's list (already 24 distinct) is
unchanged.

Tests: `tests/test_baseline_search.py` (24 distinct entries in both saved
lists; wave 1's first 11 draws kept; the too-few-under-the-cap error;
selection of three distinct configurations from a list with repeats).

---

## 2026-09-29 -- Wave-1 preflight failed on a test import; tests share helpers through conftest

The wave-1 preflight at `111dddc` (job 19898134, 14 min) failed on two of
its tests: 412 passed, 4 skipped (git), and the two lock-race tests of
`test_advisor_reply_fixes.py` failed with `ModuleNotFoundError: No module
named 'tests.test_data_retention'`. They borrowed a helper by importing
another test file (`from tests.test_data_retention import _fake_bundle`),
which works only when Python resolves the name `tests` to this folder; on
the laptop it did (also from an extracted bundle), in Grace's Python it did
not -- most likely a site-packages package named `tests` came first. The
science code was not involved. As designed, the eight dependent jobs were
cancelled (`--kill-on-invalid-dep`); the preflight had written
`results/wave1/COMMIT` (111dddc), removed for the rerun as the README says.

Fix: the helper is a pytest fixture (`fake_bundle`) in `tests/conftest.py`,
and a new test fails if any test file imports another. Checked by running
the whole suite from an extracted bundle with a decoy package named `tests`
first on `PYTHONPATH`, reproducing the likely Grace condition.

---

## 2026-09-29 -- Grace refuses `--mem=0`; a dry-run mode for the wave scripts

The first wave-1 submission (at `e69dbf7`) stopped at job 10a: Grace's
job_submit plugin refuses `--mem=0` ("all of the node's memory"), which the
whole-node classes (`timed`, `timed-cpu`) used; FASTER had accepted it.
Jobs 00 and 29 had been queued; they were cancelled while pending, before
the preflight wrote `results/wave1/COMMIT`, so nothing ran or was charged
and the wave folder stayed empty. The profiles now give the memory:
`NODE_MEM` and `CPU_NODE_MEM` = 360G on Grace (RealMemory 368,640 MB, the
same on the A100 and CPU nodes), 0 on FASTER, where it works.

`DRY_RUN=1 bash scripts/cluster/submit_wave<N>.sh` now puts every job of a
wave through `sbatch --test-only` -- the scheduler's own checks and an
estimated start -- with the profile's resources, leaving out the
dependencies and submitting, charging and writing nothing; it reports each
job and fails if any would be refused. The README asks for it before every
wave. Tested with a stand-in `sbatch` that refuses `--mem=0` as Grace does.

Also in the README: the venv install keeps the module's numpy
(`-c constraints.txt` with `numpy==1.26.4`). On Grace the newest matplotlib
pulled numpy 2.5.3 into the venv, which the module's scipy 1.13.1 cannot
import; caught before submission by the version check, and removed.

---

## 2026-09-29 -- The advisor's reply, Section 2: fixes for waves 2 and 3, made before wave 1

Made now rather than before waves 2 and 3, so all three waves run on one
commit (a later commit would make wave 2 rerun the preflight and the A1
gate). Each has a test (`tests/test_advisor_reply_fixes.py`).

1. **Component A selection:** `_final_loss` maps every non-finite value
   (NaN from a diverged run, as well as None) to inf, so a failed
   configuration can never enter the top 3 or become the representative.
2. **The lock's creation** (`source_lock.py`): each job writes its own
   temporary file (named by host, process and a random token) and creates
   `COMMIT` by a hard link, which fails if it already exists, so the first
   job's lock is never overwritten; reading retries a half-written file.
   (Jobs 30, 20 and 21 of wave 2 start together.) Tested with 8 threads and
   with 8 separate processes; the suite run from the extracted bundle caught
   a first version whose temporary name (host and process only) collided
   between threads of one process.
3. **PyTorch version in every job:** `env.sh` runs `assert_torch_version`
   after the lock check (waves 2 and 3 skip the preflight on unchanged code).
4. **B8's LiL-Q rows:** a non-finite final loss is `failure`, as 2.3's rule.
5. **Diverged L-BFGS runs stop** (`lilq.solvers`): NaN parameters never
   compare equal, so the stall test cannot fire and a diverged run spent its
   whole budget. NiL-N and LiL-N stop at the first non-finite loss, NiL-Q
   at the first non-finite full loss; the run is classified `failure`.
6. **B9:** `commit` and `n_params` columns in the B9 CSV; the finalize
   counts 24 NiL rows (4 fields x 3 seeds x 2 precisions); the `DarcyPINN`
   docstring says plain MLPs (it said ResNet-style); walltime 4 h per task
   (small networks are overhead-bound, and a Grace core may be slower than
   the laptop's).

From the reply's notes: Component C checks that `N_rows` equals the rows
the solver saved in `collocation.npz`; `run_gpu_equivalence`'s docstring
describes the tightened B3 waiver; `run_beltrami_pinned.py` skips a
completed run, so a resubmitted job 10a does not redo it. **The golden-
trajectory check the advisor suggested**, against the reviewed commit
itself: Bratu P = 100, 300 iterations on the CPU, the loss trajectory from
`2263cef`'s own code and from this commit is bitwise identical for NiL-N and
for LiL-N (301 entries each), with real evaluations 636 -> 337 and
612 -> 313.

---

## 2026-09-29 -- The advisor's reply to our Addendum v2.2 response: before wave 1

The advisor accepted the implementation (a static reading of `2263cef`..
`2c2d0fd`) and gave wave 1 the go-ahead after three changes:

1. **A test needed a git checkout** (`test_bundle_records_a_tree_hash_its_
   files_reproduce` builds a bundle, which runs `git`); on the cluster copy
   it would have failed the preflight, and every wave-1 job waits on the
   preflight. Now `@requires_git_checkout`. The whole suite was then run
   from an extracted bundle on the laptop (no `.git`): 439 passed, 4
   skipped (the four tests that need git), none failed.
2. **A failed preflight no longer leaves the wave stuck.** `sbatch.sh`
   submits with `--kill-on-invalid-dep=yes`, so jobs whose dependency can
   never be met are cancelled rather than left queued with their SUs booked.
   The preflight writes only `results/wave<N>/COMMIT` into the wave folder
   (checked); recovery at a new commit is to remove it and resubmit (README).
   The preflight's smoke outputs now go to a folder per job
   (`$SCRATCH/lilq-run/preflight/<job id>/`): the drivers skip completed runs,
   so a rerun after a fix would otherwise have reused the old smoke results.
3. **Job 20 for Bratu only is submitted with `--time=03:00:00`** (the 8 h
   is sized for the largest benchmark): wave 1 requests ~1,410 SU (~1,770
   if both GPUs of an exclusive node are charged). Walltimes are changed
   only on the command line; editing a `.slurm` file on the cluster would
   change the tree hash and trip the lock.

Records he asked for: our response's items 3.4 (an evaluation finishing
past the budget does not count as reached) and 3.5 (L-BFGS calls in pieces
of 10) are in the 2026-09-29 F1 entry and now also in the Component A
tuning log's header, with his note that capped pieces stop at 624 real
evaluations rather than 625 and iteration counts can differ by one in
exact-zero edge cases; item 3.11 (Kovasznay's tracker and test grid off the
clock, as diagnostics) is in the 2026-09-29 timing entry. The B9 decision:
the manuscript's network, and the single formulation (next entry).

---

## 2026-09-29 -- B9: the manuscript's NiL network; float32 runs beside float64

**The network.** The repository's NiL Darcy network (GitHub `main` and
this branch alike) was three 8 x 200 networks, about 847,000 parameters. The
manuscript's is not (Table 13: three networks of 2 hidden layers x 32,
3,555 parameters, close to LiL's 3,169). The pre-GitHub notebook
(`SPE10/PINN_3_network_for_SEP10.ipynb`) has both, and its printed outputs
identify the paper's runs exactly: the S2, S3 and SPE10 NiL rows of Table
14 (e.g. S2 3.43e-2 / 4.21e-2 / 8.05e-10; SPE10 24.98 / 94.69 / 2.97e-7) come
from the 2 x 32 cells; the 8 x 200 run is a later cell, not in the paper.
The consolidation into the repository kept the large one: GitHub `main` and
this branch carried an 8 x 200 network that produced no number in the paper. `DarcyPINN` and
`run_nil_n_darcy` now default to 2 x 32 (3,555 parameters, tested). The
runtime confirms it: 150,000 epochs take ~19 min in float32 on the laptop
GPU (the manuscript: ~16 min for S1), ~113 min in float64; the 8 x 200
network took 3.2 h in float32 and ~23 h in float64.

Kept from the repository's formulation (the one LiL and the FV reference
solve, and B9 compares against): the SiLU networks with the sqrt(K)
normalization, the loss weights 50 / 20, Adam with cosine annealing and
gradient clipping (all as in the paper's SPE10 NiL run), and pressure
fixed on both the top and bottom faces (as LiL and the FV reference have
it; the paper's SPE10 NiL run differed here, below). The notebook's
synthetic-field runs (S1-S3) used tanh networks with a sigmoid output for
h*, unit loss weights and StepLR, and its SPE10 run a flux condition on
the top face against a matching FV solve. **The advisor's decision
(reply to our Addendum v2.2 response, Section 3): keep the single
formulation for all four fields**, because delta_FV is meaningful only if
NiL, LiL and the FV reference solve the same boundary-value problem; the
report states the NiL recipe, notes that the manuscript's NiL residual MSEs
came from per-field notebook formulations and are replaced, and reports
delta_FV as the primary measure, with the 20% rule applied to delta_FV.

**float32 beside float64.** Addendum v2.2's rule reports the float32 value
where delta_FV differs by more than 20% from float64's, but no float32
delta_FV existed (the manuscript reports only residual MSEs). Each B9 task
now trains its seed in float64 (the result) and float32 (the manuscript's
precision), from the same code: rows carry `dtype`, models are saved in
`NiL_<field>_s<seed>_<dtype>/`. Job 40's walltime: 6 h -> 3 h per task
(~2.2 h measured on the laptop GPU for both precisions); wave 3's request
drops from ~7,700 to ~4,800 SU.

---

## 2026-09-29 -- Audit against Addendum v2.2 before wave 1: four fixes

A pass through every item of Addendum v2.2 against the code found:

1. **The wave report's run index failed** (`wave_report.py` passed a string
   where `write_index` takes a path), so `runs_index.csv`, one of the files
   the advisor asked for after wave 1, would have been missing. Fixed; a
   test now runs the report on real (smoke) Component B output.
2. **F1's pressure only mean-free** (Section 1, item 9): Component A's
   summary of the best test errors over the full runs no longer lists F1's
   pinned-gauge `eps_p`; F2, which has the corner pin, keeps both.
3. **`threadpoolctl`**, which records the thread pools in `hardware.json`
   (Section 2.12), is now in `requirements.txt` and the cluster install
   line, and the preflight fails if it cannot be imported (without it the
   record would say "unavailable").
4. **`time.perf_counter()`** also in the example scripts and the demo
   notebook (Section 2.10.4: "everywhere a duration is measured").

The same pass found two B9 issues, resolved in the next entry above: the
NiL Darcy network was not the manuscript's, and no float32 delta_FV existed
for the advisor's 20% rule.

---

## 2026-09-29 -- Kovasznay GPU solve: Q applied implicitly, as `gels` does (Addendum v2.2 Section 2.10, optional item)

`_lstsq_gpu_qr` used `torch.linalg.qr(mode='reduced')`, which forms the
N x P matrix Q and then multiplies Q^T b; LAPACK's `gels`, the CPU side of
check B3's same-algorithm timing, applies Q^T from the Householder
reflectors and never forms Q. The GPU solve now does the same: `torch.geqrf`,
`torch.ormqr` for Q^T b, then the triangular solve with R (whose diagonal
still feeds the degeneracy flag). Measured on the laptop's RTX 5080 on
Kovasznay's final systems (median of 5):

| P | rows | explicit Q | implicit Q | solution vs old / vs CPU gelsy | peak memory |
|---|---|---|---|---|---|
| 75 | 381 | 0.93 ms | 1.76 ms | 9e-16 / 9e-16 | 16 -> 16 MB |
| 300 | 929 | 5.28 ms | 4.28 ms | 2e-15 / 3e-15 | 23 -> 23 MB |
| 675 | 2,089 | 20.7 ms | 14.6 ms | 8e-15 / 7e-15 | 60 -> 66 MB |
| 1,200 | 3,524 | 81.6 ms | 56.6 ms | 1e-14 / 1e-14 | 148 -> 175 MB |
| 1,875 | 5,564 | 226.7 ms | 143.5 ms | 1e-13 / 7e-14 | 336 -> 412 MB |

The same |R_pp| at every size. Faster by 1.2-1.6x from P = 300; slower at
P = 75, where both take about a millisecond. The peak memory is higher, not
lower as first assumed (the reflector application's workspace), and
immaterial on an A100. The laptop GPU runs float64 at a small fraction of
its float32 rate, so the A100's ratio is measured in wave 1 (job 10b).
Test: on a real Kovasznay system the new solve matches the replaced one to
1e-12 with the same |R_pp|, and on an inconsistent system CPU `gels` to 1e-12.

---

## 2026-09-29 -- Grace execution: CPU nodes for CPU-only timed work; three waves, one results folder each (Addendum v2.2 Section 4)

- **`timed-cpu` resource class** (`sbatch.sh`): a whole CPU node,
  `--exclusive --cpus-per-task=$CPU_NODE_CORES --mem=0` on `$CPU_PARTITION`
  (Grace: 48 cores, `medium`). Grace's CPU nodes have the A100 nodes' CPU,
  2 x Xeon Gold 6248R, and the same memory (`scontrol`, `lscpu`,
  2026-09-29), without the GPU surcharge. Jobs 21 (B4 CPU pass) and 32
  (Component A on the CPU) move to it, and job 10 is split: `10a`
  (timed-cpu, 4 h: the Section 3.3 CPU runs with their K_max passes, then
  Beltrami pinned and its K_max pass) and `10b` (timed A100 node, 2 h: the
  Kovasznay GPU runs and check B3, whose CPU gelsy/gels timings therefore
  come from the A100 node's CPU -- the same model). **Deviation:** Addendum
  v2.1 Section 2's "one node" becomes "one node type per device".
- **B4's CPU pass on a CPU-only node** used to be skipped: `run_problem`
  added the CPU runs only when the primary device was not the CPU, which on a
  CPU node it is. Fixed (a 'cpu'-only call always runs), with a test.
- **Three waves** replace the single submission (`submit_wave1.sh`,
  `submit_wave2.sh`, `submit_wave3.sh`, sharing `submit_lib.sh`, which shows
  `myproject -l` and asks before submitting): wave 1 (~2,000 SU) is the
  preflight, the A1 gate, 10a and 10b, Components C and B6, and B4 for Bratu;
  wave 2 (~10,000 SU) Component A and B4 for the other benchmarks; wave 3
  (~7,700 SU) B8, B9 and the finalize. `submit_all.sh` and
  `submit_component_a.sh` are removed.
- **One results folder per wave** (the user's choice, 2026-09-29):
  `results/wave<N>`, each locked to its own commit by the provenance lock,
  so a code change between waves (after the advisor's review of wave 1,
  say) is allowed and recorded rather than mixed silently. A later wave on
  new code reruns the preflight, and wave 2 the A1 gate; on wave 1's code,
  wave 2 reuses wave 1's Component A search and checks. `sbatch.sh` refuses a
  job without `LILQ_WAVE`. `90_finalize` assembles `results/package1` from
  the three folders by hard links (`scripts/cluster/assemble_package.py`),
  keeping identical files once and taking a differing one from the later
  wave, with `WAVES.json` naming every wave's commit and every override.
  Whether wave 1 must be rerun after a code change is decided if it arises.
- **`91_wave_report`** ends every wave: the run index, check B1, the merged
  four-method table, `sacct`, and `results/wave<N>_report.tar.gz` with what
  the advisor asked to see after wave 1 (models and collocation files stay
  on the cluster).

---

## 2026-09-29 -- Lazy `lilq` imports; the thread pools in effect recorded (Addendum v2.2 Section 2.12)

`lilq/__init__.py` imported every submodule, so `import lilq.blas_threads`
loaded NumPy, SciPy and PyTorch before it set the BLAS thread counts;
harmless on the cluster, where `env.sh` exports them first, but the
record should be right. Submodules now load on first use (PEP 562);
`lilq.basis` and `from lilq import basis` work as before (tested: importing
`lilq.blas_threads` loads none of the three). `hardware.json`'s `threads`
adds `threadpools`: every native pool loaded (BLAS, OpenMP) with its
library and thread count, from `threadpoolctl`.

**Check B3's amended rule, tightened** (Section 1, item 6): the six-figure
test on ||R_lin||_h is waived when |R_lin^GPU - R_lin^CPU| is at most the
CPU run's round-off floor kappa * eps_mach * ||f||_h
(`rlin_diff_within_floor`), instead of when both residuals are at or below
their floors (`rlin_at_floor`, 2026-09-24). beta must still agree to 1e-8
at every size; both verdicts are reported. The other item of Section 2.12 (Beltrami pinned before
check B3 in job 10) went in with Section 2.7.

---

## 2026-09-29 -- Beltrami pinned: the pressure error in the pin gauge too (Addendum v2.2 Section 2.11)

The snapshot and global pressure errors subtract the mean at each time
level, and the null-space modes T_j(t) * 1 are exactly those means, so the
shifted error cannot change when the pins remove the null space (0.7515%
against 0.752%). `compute_errors` and the snapshots now also give the error
as solved, without the shift (`rel_l2_p_pin_gauge`, `p_pin_gauge`), and
the Section 3.7 report gives both at t = 1. Two harmless deviations from
the spec are recorded in its report: the pins are at Chebyshev-Gauss-
Lobatto times rather than at the temporal collocation levels, and each pin
row has weight sqrt(lambda_bc / 8).

---

## 2026-09-29 -- Timing details (Addendum v2.2 Section 2.10)

1. **LiL-Q's time as the other methods report it.** The scalar benchmarks'
   `summary.json` gains `training_time` (the solver's own clock) beside
   `t_cum_s`. A paper-pass LiL-Q run shorter than 1 s (scalar benchmarks,
   Kovasznay, elasticity) is timed five more times without the log and
   reported as their median (`training_time` / `solve_time_total`), with
   all five (`timing_repeats_s`) and the logged run's own time
   (`*_single_run`) kept; +-25% run to run was seen at 0.03 s.
2. **Kovasznay: the tracker and the test-grid fields off the clock** (they
   count as diagnostics). With the log on, P = 75 now takes 0.0446 s
   against 0.0433 s without (the advisor saw about +30%).
3. **Kovasznay GPU path:** the host-to-device copy, the QR + triangular
   solve and the copy back are timed apart, between synchronizations
   (`gpu_qr.h2d_s`, `qr_solve_s`, `d2h_s` per iteration; totals in the
   summary); `t_solve_s` stays the whole solve. Check B3 adds `t_h2d_gpu_s`
   and `t_qr_solve_gpu_s` beside `t_qr_gpu_s`. The optional `geqrf` +
   `ormqr` rewrite of the GPU solve was done afterwards (entry "Kovasznay
   GPU solve: Q applied implicitly", above).
4. **`time.perf_counter()` for every duration**, replacing `time.time()`
   in `MetricsTracker`, the Kovasznay, Beltrami, elasticity and Darcy
   solvers, the Darcy PINN and the experiment scripts.

---

## 2026-09-29 -- Component C: at least P rows at N/P = 1; distinct rows logged; collocation rows saved (Addendum v2.2 Sections 2.8.3, 2.9)

- **Ratio 1.** `k_for_ratio` now takes the smallest density with at least
  P rows at the nominal ratio 1; the closest-count rule gave fewer rows than
  unknowns (97 for Bratu P = 100, 1,189 for Kovasznay P = 1,200). The
  generators' granularity makes it overshoot: Bratu P = 100 116 rows, P =
  225 228; Kovasznay P = 300 300, P = 1,200 1,308. The other ratios keep
  the closest-count rule (within 10%).
- **`N_distinct`** in `oversampling.csv`: rows of the same equation at the
  same point are identical, and the equispaced and CGL tensor grids put
  each corner on two edges. At Kovasznay P = 300, ratio 1: 300 rows, 292
  distinct (4 corners x the u and v rows), matching the advisor's count;
  scattered points have none. The ratio-1 rule counts rows, as specified,
  so the tensor grids there have slightly fewer distinct rows than
  unknowns; reported beside the nominal and actual N/P.
- **`collocation.npz` per run**: every row's coordinates, block (e.g.
  `bc_u_left`), equation, and weight, in assembly order, plus `n_distinct`,
  written by the solver itself from the points it used
  (`solve_kovasznay`/`bratu.run_lil_q` `collocation_path`); for an
  a-posteriori computation of the sampling constants c1, c2 on each grid.
- Each run's directory gets its own `hardware.json`, and each CSV row the
  commit.

---

## 2026-09-29 -- Data retention and the provenance lock (Addendum v2.2 Section 2.8)

Nothing will be rerun, so:

1. **Four-method sweep and B8: the full per-iteration history** of every
   run (`history.csv`: iteration, real evaluations, weighted loss and its
   components, wall time) next to its saved model; the CSV's every-10-
   iteration history gains the wall time (`[iteration, loss, time]`).
   Time to the manuscript targets and to a common loss are read from these.
2. **B8 writes the LiL-Q log in a `finally` block**, so a run that
   diverges or raises keeps its chi_k history.
3. **Provenance lock** (`lilq/source_lock.py`). The bundle records its file
   list and a source-tree hash (SHA-256 over each file's path and content,
   text normalized to LF). The first job on a package root writes
   `$PKG/COMMIT` (commit and tree hash); `env.sh` checks it before every
   job, which refuses to run if the commit or the tree hash differs, if the
   files on disk no longer match the bundle (edited on the cluster), if the
   bundle was built from uncommitted changes, or if the version is
   unknown. `make_hprc_bundle.py` refuses a dirty tree unless
   `--allow-dirty`. The commit is recorded in every `run.json` (all
   LiL-Q runs and Component A), `summary.json`, and every row of the
   four-method, B8 and oversampling CSVs.

---

## 2026-09-29 -- K_max = 60 pass; Beltrami conditioning every iteration and a K_max = 8 pass; retained kappa and ||beta|| logged (Addendum v2.2 Section 2.7)

For the table of where the proposed stopping rule would stop:

1. **The `kmax` pass runs K_max = 60** (`component_b.KMAX_PASS_ITERS`) for
   Bratu, Burgers, both Buckley-Leverett cases and Kovasznay, with the
   stopping rule disabled, instead of reusing the paper caps of 20-30. BL
   gravity P = 64 reaches its plateau only at k ~ 41-45. The `paper` pass
   is unchanged.
2. **Beltrami, unpinned and pinned (Section 3.7):** the pivoted QR of the
   weighted matrix at every iteration (`BeltramiConfig.
   conditioning_every_iteration`, default on; off the clock, about 70 s per
   iteration at P = 7,984), and a `kmax` pass of 8 iterations with a zero
   coefficient-change tolerance for both (`component_b` for the unpinned
   run, `run_beltrami_pinned.py --kmax` for the pinned one). Before, kappa
   existed only at the final iterate above P = 3,200, so the round-off exit
   could not be evaluated for the largest problem.
3. **`iterations.csv` gains four columns after the spec's thirty**, which
   keep their order: `kappa_raw` (sigma_max/sigma_min, or the pivoted QR's
   |R_11|/|R_PP| over all diagonal entries), `kappa_retained` (sigma_1/
   sigma_r with r the numerical rank, or the QR's retained-diagonal ratio),
   `num_rank_qr` (the QR's retained diagonal entries), and `norm_beta` =
   ||beta^(k)||_2, the iterate row k was assembled at (the terminal row:
   the returned coefficients). At BL P = 1,024 the full kappa is about 1e17,
   so kappa * eps_mach ~ 22 and the round-off comparison fires trivially;
   the retained part's is the meaningful one. The `kappa` column keeps its
   meaning (SVD: full ratio; QR: retained ratio).
4. Elasticity and Darcy: no extra runs (linear, one solve).

Job 10 now also runs the pinned K_max pass, and runs Beltrami pinned before
check B3 (Section 2.12: under `set -e` a B3 failure would have skipped it).

---

## 2026-09-29 -- Component A, F1: unweighted selection, best point in budget, criterion, logging, peak memory (Addendum v2.2 Section 2.5)

1. **Selection on an unweighted loss.** `run.json` gains
   `final_loss_unweighted`: the x-momentum, y-momentum and continuity mean
   squares, plus the soft boundary mean square with weight 1. `component_a.py`
   ranks the screening runs and picks the representative on it for F1 (the
   balanced weights are each at least 1 and soft runs carry up to 100x the
   boundary term, so the weighted loss is not comparable across
   configurations); F2 keeps its final loss, whose weights are the same for
   every configuration. `<family>_selection.json` names the loss used.
2. **An interrupted call's best point is logged inside the budget.** The
   restored lowest-loss point is logged at the time its evaluation
   finished (`best["t"]`), with test errors, not after the budget, so it
   counts in "best within budget" and time-to-accuracy. An evaluation that
   finishes past the budget does not count as reached.
3. **Criterion.** L-BFGS runs with `tolerance_grad = tolerance_change = 0`
   (PyTorch's defaults are absolute and ended runs early, with budget left,
   at configuration-dependent accuracy). A call that does not lower the
   loss is followed by one call with a fresh optimizer; the run ends only
   if that call does not lower it either. A later call that makes progress
   re-arms the retry. `run.json`: `lbfgs_restarts`. This is our reading of
   v2.0 Section 4.3's "the family's own criterion", with the advisor's
   agreement.
4. **Logging inside calls.** A call (up to 500 iterations and 625
   evaluations, PyTorch's `max_iter` and default `max_eval`) now runs in
   pieces of 10 iterations with the optimizer state carried over, and
   `log.csv` gets a row after each piece (v2.0 Section 4.4). Every point is
   evaluated once (`LBFGSObjective`), so the piece boundaries add no
   evaluations and the rows' loss, terms and gradient norm come from
   evaluations L-BFGS already made; a test checks that a call run in pieces
   ends at bitwise the same parameters, with the same evaluation count, as
   one piece. `run.json`: `lbfgs_iters`, `lbfgs_evaluations`.
5. **Peak memory.** `torch.cuda.reset_peak_memory_stats()` at the start of
   every F1 and F2 run, so `peak_gpu_bytes` is that run's own.

---

## 2026-09-29 -- PyTorch 2.10.0 on the cluster, enforced (Addendum v2.2 Section 2.4)

Grace's newest module is `PyTorch/2.9.1-CUDA-12.6.0`. Its L-BFGS calls the
strong-Wolfe line search without `max_ls`, so a step can make up to about
27 evaluations regardless of `max_eval`; 2.10.0 passes `max_ls=max_eval -
current_evals` (both checked on Grace by reading `LBFGS.step`). The
evaluation counts and the 16x cap above assume 2.10. The job venv
therefore gets `torch==2.10.0` (CUDA 12.6 wheel) by pip. The module
still supplies Python, numpy 1.26.4 and scipy 1.13.1, but it also puts
its own torch on `PYTHONPATH` ahead of the venv (installing 2.10.0 alone
still imported 2.9.1), so `env.sh` puts the venv's site-packages first.
The preflight fails unless the imported torch is 2.10.0
(`lilq.provenance.assert_torch_version`); `environment.txt` records the
version, the path it was imported from, and `torch.__config__.show()`.

---

## 2026-09-29 -- L-BFGS: each point evaluated once; 16x evaluation cap; `optimizer_stall` (Addendum v2.2 Sections 2.1-2.2)

**Each point evaluated once.** PyTorch's L-BFGS starts every `step` with a
closure call at the point the previous line search already evaluated, and
the loops' stopping test then evaluated the accepted point once more; both
were on the clock and the first was counted. `lilq.solvers.LBFGSObjective`
stores the loss and gradient of every evaluated point (up to 32) and
returns them, gradient restored into `.grad`, whenever the parameters are
bitwise equal to a stored point. The optimizer sees exactly the values it
would have recomputed: on the CPU the loss trajectory and the final
parameters are bitwise identical to the earlier loops over 300 iterations
(Bratu P = 100, NiL-N and LiL-N; NiL-Q over 3 x 40), with real evaluations
636 -> 337 and time 1.77 -> 0.97 s for NiL-N (the advisor measured 623 ->
324, 5.11 -> 2.60 s). `total_line_searches` now counts real evaluations
only. NiL-Q's store is cleared at each linearization (the objective
changes); its stopping test is the full nonlinear loss, a different
function, evaluated after every inner step and counted separately
(`monitor_evaluations`). `memoize=False` reproduces the earlier loops, for
the tests only. Every baseline time in the four-method tables drops by
about half; LiL-Q is unaffected (no line search).

**Cap.** `LINE_SEARCH_CAP_FACTOR` 3 -> 16. With PyTorch 2.10 a step with
`max_eval=15` makes at most 16 evaluations (`_strong_wolfe` gets
`max_ls=max_eval - current_evals`; checked in the installed 2.10.0), so
the cap cannot bind before the iteration cap. The 3x cap left about one
spare trial point per iteration and could only shorten the gradient-trained
methods.

**`optimizer_stall`.** NiL-N and LiL-N end when an L-BFGS step returns with
the parameters bitwise unchanged (the optimizer state is then unchanged,
so every later step would be the same no-op); the stall's iteration
(counting the no-op step), evaluation count and time are recorded. In
NiL-Q a stalled inner step ends that outer iteration (`n_inner_stalls`);
the run ends with `optimizer_stall` only when a whole outer iteration
leaves the parameters unchanged. The target test comes first. NiL-Q keeps
one L-BFGS object across outer iterations, so curvature pairs carry over
between linearizations -- the method behind the published tables, kept
and to be stated in the report.

---

## 2026-09-29 -- Stopping reasons: one rule for the four-method and B8 CSVs (Addendum v2.2 Section 2.3)

`lilq.four_method_log.stopping_fields(method, summary, opt)` gives both
drivers the same iterations, caps, reason and stall fields. NiL-Q is now
classified on its inner-iteration total against (outer cap) x (inner cap);
the four-method CSV used to report the outer count against the outer cap
while B8 reported the product, so `iterations_cap` meant different things
in the two files. Reasons, in order: `failure` for a non-finite final
loss; `target`; `optimizer_stall`; `line_search_cap` when the evaluation
cap is reached with iterations below theirs (an anomaly now); then
`iteration_cap`, including NiL-Q runs that used every outer iteration
after inner loops ended early on stalls. Both CSVs gain `stall_iteration`,
`stall_evaluations`, `stall_time_s`.

---

## 2026-09-28 -- Every trained model is saved, reloadable; long runs checkpoint

Nothing will be rerun after the Grace pass, so every run keeps what later
analysis and figures need (`lilq/saved_models.py`):

- **LiL runs** (Component B's Section 3.3 runs on every benchmark, LiL-N in
  the four-method sweep and B8, LiL-Q in B8, Component C, the B6 basis
  study, Section 3.7, B9's LiL): `solution.pt` next to the run's logs,
  holding the basis objects, the final coefficients and the configuration
  objects. `load_solution`, `evaluate_field`.
- **Network runs** (NiL-N and NiL-Q in the four-method sweep and B8):
  `models/<run>/network.pt`, the network, its `state_dict` and the
  configuration objects. `load_network`.
- **Component A:** F1's `model.pt` and F2's `theta.pt` were already saved;
  they are now written before `run.json` (the completion marker), and
  `load_f1`, `load_f2`, `predict_f2` rebuild the models from `run.json`.
- **B9's Darcy PINN** (2-4 h per run): a checkpoint every 5,000 epochs
  (networks, Adam and scheduler states, history, time so far); a rerun
  of the job resumes from it and continues exactly as if it had not
  stopped (a test crashes a run and checks the resumed weights are
  bit-identical). The trained networks go to `network.pt`
  (`problems.darcy.load_darcy_pinn`), which a rerun loads instead of
  training again.

Models are saved when a run ends, outside every timed phase, and before
the row or file that marks the run complete, so a completed run always has
its model. Runs other than B9's are at most minutes to an hour, and a
crash reruns only the run in progress (the drivers already resume per
run); a timed run cannot be resumed mid-way without corrupting its time.
A failed save in the four-method sweep is recorded in the row's `error`
column instead of stopping the sweep. All files are `torch.save` pickles of
this repository's classes, loadable on a CPU-only machine, with the code
at the commit in the run's `hardware.json`. Sizes: kilobytes to a few MB
per run, about 25 MB for a Darcy checkpoint.

---

## 2026-09-28 -- Buckley-Leverett test error: against a reference solution, not the residual

The spec sets no test metric for Buckley-Leverett; the log had used the
PDE residual's mean square on a uniform 201 x 201 grid, as for Bratu. On
the gravity case it ranked LiL-Q ten times worse than LiL-N at P = 1,024
(3.6 against 0.65) although LiL-Q's training loss is lower. Investigated
before the Grace runs (P = 1,024, `cos_fourier`, paper settings):

- On the collocation points the PDE residual's mean square is 0.0072
  (LiL-Q) and 0.0083 (LiL-N), in line with the training losses: the
  solves are correct.
- On the test grid, 1% of the points carry 99% of the metric. They lie
  on the t = 0 line and in the first few time levels, where the IC's
  steepness-100 front has second derivatives no 32-mode basis resolves
  (mean r^2 over x: 91 at t = 0, 0.02 by t = 0.0175, for both methods),
  and on the domain edges, outside the collocation points' extent (t up
  to 0.1725 of 0.175; LiL-Q's r^2 reaches 1.6e4 at the corner x = 1,
  t = T). The metric measured behaviour where no method is trained, and
  it did not converge with the grid (3.6, 2.5, 2.0 at 201, 401, 801).
- Against a finite-difference reference solution the two methods are
  about equally accurate: relative L2 error of S 1.16e-2 (LiL-Q) and
  1.05e-2 (LiL-N); max error 0.045 and 0.080.

Change: `eps_u` is now the relative L2 error of S, and `maxerr_u` the
maximum absolute error, against `reference_solution(config)` on the same
201 x 201 grid. The reference solves the same PDE with the same data by
second-order central differences on 4,000 intervals (method of lines, BDF,
rtol 1e-9); 2,000 against 4,000 intervals differ by 1.3e-6 relative, and
it takes 0.3 s. It is saved under `reference/bl*.npz` (field `S`). At the
paper sizes, LiL-Q's eps_u falls with P in both cases (viscous 9.9e-2,
3.8e-2, 9.0e-4, 1.9e-4; gravity 1.2e-1, 3.2e-2, 2.1e-2, 1.2e-2). Bratu and
Burgers keep the residual metric: there it tracks the training loss at
every size (checked).

Affects only the logged test-error columns of Buckley-Leverett runs; the
manuscript reports no test metric for this benchmark (Tables 5, 6: target
loss, iterations, time).

---

## 2026-09-25 -- Everything on the cluster; one set of job scripts for Grace or FASTER

The user's rule: all runs on one platform. The untimed work the addendum
allowed on the laptop now runs on the cluster too: B8 (`41_b8_initial_guess`,
one task per case and guess, networks on a shared A100 as in the
four-method GPU pass, so its rows are comparable with Tables 4 and 5),
Component C (`42_component_c`, CPU) and B6 (`43_basis_study`, CPU).
`90_finalize` merges B8's four CSVs.

`scripts/grace/` became `scripts/cluster/`: job scripts carry only their name,
time and array plus a `# lilq-resources:` class (timed / shared-gpu / cpu);
`sbatch.sh` applies the class's resources from `profiles/grace.sh` or
`profiles/faster.sh` (account, partitions, A100 gres, cores per node, module
names), and `submit_all.sh` checks the profile before submitting anything.
Deleted as stale: `scripts/hprc/` (the FASTER shakedown scripts, superseded)
and `experiments/validate_pre_hprc.py` (built configurations by hand with
pre-decision budgets).

---

## 2026-09-25 -- F2 (Levenberg-Marquardt) made faster; same algorithm

Addendum v2.1 Section 6 allows speeding up the reference provided the
finite-difference and A2 checks pass and the step equation, damping
schedule, acceptance rule and stopping rule are unchanged. They are. Why it
matters: the budget is wall-clock, so a faster step means more LM steps and
a stronger F2 baseline. Changes in `baselines/lm_kovasznay.py`:

1. **Batched Taylor-mode residual.** The reference evaluated each interior
   point separately, with three nested forward-mode passes through
   `functional_call` (thousands of tiny kernels). `taylor_forward` pushes the
   value, first derivatives and the two second derivatives the Laplacian
   needs through the network for a whole block of points at once, exactly
   (the Fourier embedding and Linear layers are linear maps; tanh' = 1 -
   tanh^2, tanh'' = -2 tanh tanh'). The Coons interpolant and the distance
   factor do not depend on the parameters, so their derivatives are
   computed once (`boundary_geometry`). Agreement with the reference's
   evaluation: 3-4e-16 relative.
2. **Normal equations by row block.** J^T J and J^T r are accumulated block
   by block; the full Jacobian is never stored (the reference formed J, a
   concatenated copy, then J^T J).
3. **Damping in place** on a copy of J^T J instead of adding a dense
   `diag(d)`.

Measured on this laptop's GPU (weak in float64), per LM step, reference ->
optimized: 1.62 -> 0.49 s (4,291 parameters, 3,001 rows), 4.47 -> 2.03 s
(7,395; 6,001), 5.08 -> 3.45 s (12,675; 3,001); the steps agree to 1e-11
relative (rounding, amplified by the conditioning of J^T J). The Jacobian
itself went from 1.74 to 0.61 s at 12,675 parameters; what remains is
dense float64 linear algebra (J^T J 1.66 s, Cholesky 1.20 s), which an
A100 runs 10-20x faster, so on Grace the step becomes Jacobian-bound.

End to end, the advisor's smoke run reproduced with the optimized code (this
laptop's CPU): the same 60 steps and 115 function evaluations (the same
accept/reject sequence), final loss 1.8783366e-9 against his 1.8783366e-9,
eps_u 9.0925575e-5 against 9.0925571e-5; loss history within 9e-8 relative
throughout. Tests: the batched residual and the block normal equations
against the reference forms; the finite-difference and A2 checks.

---

## 2026-09-25 -- Code review before the Grace runs: fixes

A full read-through against Package 1 v2.0, Addendum v2.1 and the decisions
above. The core monitors (chi_k, o_k, stall flag with tau = 0.1, round-off
comparison, SVD/pivoted-QR conditioning and numerical rank) match the
spec's formulas. Fixed:

1. **F1 could overrun its budget by a whole L-BFGS call.** The clock was
   checked only between calls, and a call runs up to 500 iterations: for
   the largest configurations (three 256-wide networks, 32,000 points) that
   could be minutes against a 10-minute screening budget, unequal across
   configurations. The budget is now checked at every evaluation inside a
   call; an interrupted call keeps the lowest-loss point L-BFGS evaluated.
   Overshoot: at most one evaluation.
2. **Section 4.6 "best within budget" counted rows logged after the budget**
   (an LM step can end just past it). Only rows with t <= budget count, and
   the end-of-run values only if the run did not overrun.
3. **Race in Component A's search.** Both screening array tasks saved the
   search at the same moment; one could read a half-written file. The
   preflight saves it once. The tuning-log header is created atomically.
4. **An F1 run failing before training** (e.g. out of memory building a
   network) would have stopped the stage; it is now a logged failure, as
   for F2.
5. **Component C mislabelled a Kovasznay run that met its tolerance on its
   last allowed iteration** as K_max; the label now comes from the final
   coefficient change.
6. **B1 called round-off a violation.** Elasticity's relative errors (1e-16
   against the paper's 1e-15) failed the factor-2 test on the FASTER run.
   Error entries at or below 1e-13 on both sides are now `round-off`
   (still reported, like B3's amended rule): 8 of the FASTER run's 23
   violations; the 15 left are all known.

Checked, not changed: the FASTER run's Burgers P = 625 LiL-Q time (6.07 s
against the paper's 1.26 s) was the diagnostics on the clock, fixed on
2026-09-24; locally, with full logging, 0.94 s (0.91 s without logging).

---

## 2026-09-24 -- Component C: oversampling sweep; CGL and scattered collocation

`experiments/component_c.py` runs Section 5's 196 LiL-Q runs (Kovasznay P =
300, 1,200; Bratu P = 100, 225; N/P in {1, 1.5, 2, 3, 5, 10, 20}; paper
construction, CGL tensor grid, uniform random points with seeds 0-4) to the
paper's stopping rule with the full Section 3.1 log, and writes
`results/oversampling.csv` and, per benchmark and P, final ||R_lin||_h and
kappa_2 against N/P (random: median with min-max band). Resumable; a
failing run is logged with its traceback.

Choices where the package is open:
- **Hitting N/P.** For each target, the density factor `k_ratio` whose
  actual row count is closest (proportions of row types as in the paper;
  exact counts recorded). Actual N/P lands within 3% of every target
  (0.97-1.01 at N/P = 1).
- **Minimum point counts lowered to 1 in the sweep.** The paper's
  generators enforce at least 10 points per direction and per edge
  (Kovasznay) and 5 and 10 (Bratu). At Kovasznay P = 300 those floors alone
  give ~381 rows, so N/P = 1 would be unreachable, and at small N/P they
  distort the row-type proportions. `KovasznayConfig.collocation_floor`
  (default 10) and `BratuConfig.collocation_floor` (default None: the
  paper's) make them settable; the sweep uses 1 for every run.
- **Distributions.** `lilq.collocation.points_1d`: 'cgl' is the
  Chebyshev-Gauss-Lobatto family (endpoints included; interior grids inset
  by 1e-6 like the paper's), and 'scattered' draws the same number of
  interior points uniformly at random (not a tensor grid). Boundary points
  follow the same family along each edge. The paper's constructions are
  unchanged: bit-identical point sets for 'random' and 'uniform' (checked
  against the previous code).

---

## 2026-09-24 -- Component A driver; F2's test errors off the clock

`experiments/component_a.py` runs Section 4.3 as resumable stages (search,
screen, select, full, cpu, float32, a1, f2-jacobian) under the package's
`A_calibration/` layout, appending every run to `tuning_log.md` in the
order tried (and a "manual intervention" line whenever a stage runs with a
non-package budget). Screening: every configuration, seed 0, 600 s.
Selection: final training loss only. Full: top 3 x seeds 0-4, 3,600 s;
representative = lowest median final training loss; the best test errors
over the 15 runs are reported separately. Test errors are logged at every
log row (every 100 Adam iterations, every L-BFGS call, every LM step), for
time-to-accuracy.

F2 change, not to the algorithm: the reference computed its test errors
inside the clock, so they counted against its budget, while F1's do not.
`baselines/lm_kovasznay.py` now excludes their time from `t_cum_s`, the
budget and `wall_s` (recorded in its docstring). Check A2 still passes.

---

## 2026-09-24 -- Component A, F1 (modern first-order PINN) and the random search

`baselines/search.py`: 24 configurations per family, generator seed 12345
(one `numpy.random.default_rng(12345)` per family), F2 draws over
n_theta = 20,000 redrawn (15 of them), saved once to `search/F*_configs.json`
and never silently replaced. Choice where the package is open: F1's
"hard or soft (lambda_bc in {1, 10, 100})" is drawn as hard/soft with equal
probability, then lambda_bc if soft.

`baselines/f1_pinn.py` implements Section 4.2's F1. Choices where the
package is open, to go into the tuning log:
- Loss balancing: the gradient-norm form of the cited guide (Wang, Sankaran,
  Wang, Perdikaris, arXiv:2308.08468): lambda^_i = sum_k ||grad L_k|| /
  ||grad L_i||, lambda_i <- 0.9 lambda_i + 0.1 lambda^_i, every 100 Adam
  iterations, over the momentum, continuity and (soft) boundary terms;
  the weights are frozen during L-BFGS.
- Learning rate: warm-up factor min(1, (it+1)/1000) times 0.9^(it // 2000),
  both counted from the first Adam iteration.
- No pressure pin in F1's loss (the package lists none); baselines are
  compared with the mean-free pressure error.
- The run ends on the budget, on an L-BFGS call that does not lower the
  loss (the family's criterion), or on a non-finite loss. An L-BFGS call is
  never interrupted (up to 500 iterations), so a run can overshoot the
  budget by one call; the logged time says by how much.
- Test errors (301 x 401 grid) are computed off the clock, every 10th log
  row and at the end.
- Networks are initialized in the run's own precision.
- Check A1's plain PINN (Fourier features off, balancing off, soft with
  lambda_bc = 10; the rest unspecified): width 128, depth 4, shared trunk,
  eta = 1e-3, T_Adam = 20,000, N_int = 8,000, no resampling
  (`f1_pinn.A1_CONFIG`).
Tests check F1's residual against the F2 reference's on the same weights
(1e-12), the exact solution's residual, hard boundary values, the schedule
and balancing formulas, determinism, logging, and the float32-Adam switch.

---

## 2026-09-24 -- Component A, F2: the advisor's Levenberg-Marquardt reference in the repo

`baselines/lm_kovasznay.py` is `lm_reference/lm_kovasznay_reference.py`
with one change, recorded in its docstring: `torch.set_default_dtype
(torch.float64)` moved from import time into `lm_train`/`main`, so
importing the module does not change PyTorch's default precision for the
rest of the process (the same side effect removed from `lilq` on
2026-09-22). The algorithm is untouched. `tests/test_lm_kovasznay.py`
reproduces the advisor's checks: boundary values (< 1e-14), residual
against an independent autograd evaluation (< 1e-12), the exact solution
satisfying the equations (< 1e-12), the Jacobian against central
differences (< 1e-7 relative; advisor 6e-10), and check A2 (two seed-0
runs, identical loss histories over 20 steps). A2 needs a problem the
network cannot fit exactly: with 40 interior points (121 rows, 273
parameters) the loss reaches 1e-31 and the run ends when the damping
overflows, at a step that depends on rounding; 150 points is used.

---

## 2026-09-24 -- Task B8: Buckley-Leverett initial-guess sensitivity

`BLConfig.initial_guess` ('zero' or 'ic'; None keeps the paper's choice:
zero with gravity, the profile without) sets the starting point of all four
methods through `BLPhysics.initial_guess`: the least-squares fit of the
coefficients (LiL-Q, LiL-N; `pretrain_lil`) and the network pretraining
(NiL-N, NiL-Q; `pretrain_nn`). 'ic' is the initial saturation profile
extended in time (constant in t). `run.json` records which.

`experiments/b8_initial_guess.py`: the 128 runs (2 cases x 2 guesses x 4
sizes x LiL-Q, LiL-N, NiL-N and NiL-Q with seeds 0-2), from
`run_bl.paper_setup` (paper budgets and targets; gravity: `cos_fourier`
and the retargeted losses). LiL-Q stops only on its target or at K_max and
keeps its full log in `lilq_logs/`; its CSV row adds the first stall
iteration, whether the stall flag ever fired, and the chi_k history.
Resumable; failures logged with tracebacks. CPU by default (untimed).

LiL-Q at full budget, P = 64 and 256, this laptop (iterations; * = K_max
reached without the target):

| Case, guess | P = 64 | P = 256 |
|---|---|---|
| viscous, zero | 6 | 5 |
| viscous, ic (paper) | 10 | 4 |
| gravity, zero (paper) | 20* (loss 0.951, stall flag from k = 4) | 12 |
| gravity, ic | 14 | 20* (loss 0.099) |

---

## 2026-09-24 -- Four-method harness used the wrong NiL pretraining budget

`experiments/four_method_tables.py` rebuilt each benchmark's configuration
by hand and dropped two settings that the paper scripts
(`experiments/run_*.py`) pass: `pretrain_epochs` (1,000 for Bratu and
Buckley-Leverett; the dataclass default is 500) and `max_quasi_iters_lil`
(20 for gravity; default 50). The first changes the NiL-N/NiL-Q starting
network, so every four-method NiL row for Bratu and Buckley-Leverett so far
used half the paper's pretraining (Burgers uses 500 in both, unaffected).
Those rows (the FASTER run) were already superseded. The second did not
matter there (no LiL-Q in the four-method tables) but would have in B8.
The Section 3.3 driver and the residual-band figures only run LiL-Q, which
uses neither setting.

Fix: each paper script has `paper_setup(N, ...)` returning its
`(config, opt)`; the script itself, the four-method harness and the
residual-band builders all use it, and B8 will too. A test asserts the
harness's configs equal `paper_setup`'s for every size and benchmark.

---

## 2026-09-24 -- Task B9: Darcy pressures against the FVM solution; NiL in float64

`experiments/darcy_fv_comparison.py` (Addendum fix 3.4, second script):
per field and method, delta_FV = ||p_h - p_FV|| / ||p_FV - 3,000 psi|| on
the 60 x 220 cell centres, the TPFA system's residual at the FVM solution,
and `fvm_rel_L2` (normalized by ||p_FV||) kept for comparison only. No
`np.gradient` divergence. `solve_fvm` is split into `assemble_fvm` +
solve (same numbers); `delta_fv` and `tpfa_residual` in `problems/darcy.py`;
`solve_lilq_darcy` now returns `P_lil` and `metrics['delta_fv']`.

LiL, this laptop, order 32 (the paper's), confirming the advisor's values:

| Field | delta_FV | advisor | TPFA residual (relative) |
|---|---|---|---|
| S1 | 1.373e-4 | 1.4e-4 | 5.7e-15 |
| S2 | 2.331e-4 | 2.3e-4 | 1.6e-14 |
| S3 | 6.736e-4 | 6.7e-4 | 6.8e-16 |
| SPE10 | 3.421e-2 | 3.4e-2 | 8.8e-14 |

**NiL (`DarcyPINN`) is now float64 by default**, per Package 1 v2.0
Section 2 ("float64 everywhere"); it had been forced to float32, and the
2026-09-22 entry left it so only because no package task ran it. B9 does.
`dtype=torch.float32` remains available, and a `seed` argument serves the
three-seed runs. Measured cost per Adam epoch on this laptop (the default
3 networks x 200 wide x 8 layers, 13,200 collocation points):

| Device, precision | ms/epoch | 150,000 epochs |
|---|---|---|
| RTX 5080, float64 | 561 | 23.4 h |
| RTX 5080, float32 | 76 | 3.2 h |
| CPU, float64 | 1,132 | 47 h |
| CPU, float32 | 704 | 29 h |

B9 needs 4 fields x 3 seeds = 12 NiL runs: about 280 h in float64 on this
laptop. Open: where and in what precision to run them (the user's call).

---

## 2026-09-24 -- Addendum fixes 3.1 and 3.3; diagnostics taken off the solver clock

**Fix 3.1 (Buckley-Leverett LiL-Q iteration count).** The shared
`solve_lil_q` already counts solves. Tests added for what the addendum
asks: a run that stops after k solves reports k (k = 2, 3, 7), and a real
Buckley-Leverett LiL-Q run whose outer least-squares solves are counted
independently reports exactly that count.

**Fix 3.3 (no PyTorch/CUDA setup in CPU-only LiL-Q drivers).** The
LiL-Q-only drivers (Beltrami, Beltrami pinned, Kovasznay, elasticity;
Darcy when its NiL part is skipped) and the `run_lil_q` of Bratu, Burgers
and Buckley-Leverett now seed NumPy only, instead of `set_seed`. LiL-N
keeps `set_seed`: it trains with PyTorch. Measured whether PyTorch's
presence slows the CPU solve at all: a 24,000 x 5,000 `gelsy` solve
(Beltrami's dominant operation), three repeats per fresh process, two
rounds, 24 threads on this laptop:

| Process | min / 3 (round 1) | min / 3 (round 2) |
|---|---|---|
| NumPy/SciPy only | 36.2 s | 37.8 s |
| + `import torch` | 38.1 s | 37.2 s |
| + CUDA probe (`is_available`, cuDNN version) | 36.0 s | 38.4 s |
| + full CUDA context | 37.7 s | 38.4 s |

No effect beyond run-to-run noise (about 5%), so PyTorch is still
imported by these modules; removing it would touch every problem module
for no measured gain. The 2026-09-22 entries already found that
`set_seed`'s CUDA settings cost ~20 s of ~540 s and that the real
Beltrami regression was the per-iteration SVD.

**Diagnostics taken off the solver clock.** The Section 3.1 diagnostics
(per-iterate test errors, check B2, SVD or pivoted-QR conditioning) are
passive, but their time was inside the reported solver times:
`solve_time_total` of Kovasznay, Beltrami and elasticity, Darcy's
`total_time`, `solve_lil_q`'s `training_time`, and the Section 3.7
"wall-clock". B1 compares Kovasznay's `solve_time_total` with Table 9,
and with logging on the tracker adds an SVD every iteration. Each solver
now times its diagnostics block and subtracts it (`diagnostics_time` is
reported alongside; `QuasilinearMetrics.exclude_time` does it for
`solve_lil_q`). `t_cum_s` in `iterations.csv` (assembly + solve) was
already clean and is unchanged. Section 3.7 now reports the solver time,
the diagnostics time and the process wall-clock separately.

Beltrami on this laptop, paper configuration, full logging, nothing else
running: 4 iterations, **solver time 308.1 s** (assembly 2.2-2.4 s and solve
73.6-75.5 s per iteration; `t_cum_s` 306.6 s), diagnostics 75.8 s, process
wall-clock 384.1 s; errors u 3.445e-4, p 2.614e-3 (Table 11's 0.0345% and
0.261%). The paper says about 300 s; the pre-GitHub code measured 302 s on
2026-09-22. The Section 3.7 figure of 363 s recorded earlier included the
diagnostics.

---

## 2026-09-24 -- Addendum v2.1: reference codebase, budgets, line-search caps, BL-gravity

**Reference codebase.** Addendum v2.1 Decision 2 names the GitHub version
plus four fixes. We use this branch (v3-dev) instead, and will say so to
the advisor. It fixes bugs the GitHub version has (the BL LiL-N gradient,
the ELM class and its memory use, per-iteration SVDs in Kovasznay and
Beltrami, seeds that moved the collocation grid, unpinned threads, an
import-time dtype side effect) and adds the instrumentation the package
requires. Where GitHub made a *choice* rather than a mistake, it did
better than the pre-GitHub values restored here on 2026-09-22 (which
were restored only to reproduce the old manuscript tables, now replaced),
so those choices are GitHub's again:

1. **Pretraining grid** (`cabdc71`): one fixed 50 x 50 grid for every
   problem and size, for the NN fit and the LiL coefficient fit alike
   (`pretrain_grid = 50`; LiL uses max(50, ceil(sqrt(2P))) per direction,
   50 at every P <= 1,250). The restored per-problem grids were sparser at
   every package size (7 x 7 at Bratu P = 25; about 2 points per
   coefficient for the LiL fit) and used floors of 50/100/50 for no stated
   reason. The 2026-09-22 entry called GitHub's LiL formula a structural
   bug; it is the denser fit, and that label was wrong.
2. **Bratu budgets** (`a0b70ed`): P = 100 back to 10,000 iterations
   (NiL-N/LiL-N) and 25 x 400 (NiL-Q).
3. **Line-search caps, standardized** (this commit): the cap on function
   evaluations is 3x each method's own iteration budget, for every
   problem -- `max_iterations` for NiL-N and LiL-N,
   `max_quasi_iters_nn * max_inner_iters_nn` for NiL-Q
   (`lilq.solvers.line_search_cap`; an explicit `max_line_searches`
   overrides it). GitHub's caps, as multiples of the iteration cap, were
   Bratu 3 / 2.5 / 2.5, Burgers 30 / 15 / 15 / 15 / 15 and BL 3, with
   NiL-Q sharing NiL-N's cap whatever its own budget. L-BFGS makes at most
   15 evaluations per iteration, so Burgers' caps could never bind; with
   3x they can. A typical iteration uses about 2 evaluations. This is a
   deliberate deviation from GitHub, to be disclosed: it gives every
   method the same evaluation budget per allowed iteration. The addendum
   asks for runs to end on a target, the iteration cap, the line-search
   cap or failure, so a cap that can bind is part of the protocol.
   Replaces the 2026-09-22 "made inert" BL entry and the Bratu
   `MAX_LINE_SEARCHES` revert.

**BL-gravity: `cos_fourier` and the retargeted losses stay.** The user's
point: the paper's targets were also set a margin above what LiL-Q
reached, so the retargeted values follow the same rule, measured against
LiL-Q's true floor. The remaining question was LiL-Q at P = 64
(`cos_fourier` does not reach the target from zero within K_max = 20).
Diagnostic (scratchpad, not in the repo): with J = A(beta) (the verified
Jacobian) and S = sum_i r_i Hess(r_i), the term Gauss-Newton drops (built
by central differences of J^T r), rho = max|eig((J^T J)^{-1} S)| --
the local GN rate at a solution:

| Case | final loss | rho at the solution | rho along the path from zero (k = 1..12) |
|---|---|---|---|
| `cos_fourier` P=64 | 0.2283 | 0.78 | 9.4, 1.5, 1.07, 1.25, 1.41, 1.64, 1.86, 1.94, 2.32, 2.07, 2.73, 2.00 (loss 0.51 -> 0.82) |
| `cos_fourier` P=256 | 0.0706 | 0.65 | 31, 17, 2.6, then 0.96-1.08, then 0.6 by k = 11 |
| `fourier` P=64 | 0.1968 | 0.51 | 4.0, 3.9, 4.4, 2.1, 7.9, then 0.5 from k = 6 |
| `fourier` P=256 | 0.1230 | 0.63 | 16, 6.8, 1.3, then 0.6-0.8 from k = 4 |

Every solution attracts the undamped Gauss-Newton iteration (rho < 1;
linear, not quadratic, convergence -- this problem is large-residual at
every size). What separates `cos_fourier` P = 64 is the path: the other
three reach a region with rho < 1 within 4-6 iterations; this one settles
near loss 0.5, where the dropped term outweighs the kept one (rho
1.1-2.7), the steps raise the loss, and the iteration never reaches the
basin. Consistent with: one step to the floor from LiL-N's solution; 14
iterations from the fitted initial profile (B8); backtracking along the GN
direction stalling at 0.47. Not explained: why this path lands there for
this basis and size. For the report: LiL-Q is an undamped Gauss-Newton
iteration, it converges from inside the basin, and at P = 64 from zero it
is caught where its own linearization is poor -- the regime the phase
indicator chi_k monitors.

---

## 2026-09-24 -- First HPRC run (FASTER): ELM memory fix; check B3 at P = 1,875

**ELM derivatives are now closed-form.** Job `lilq-b36-b37` was killed
for exceeding 32 GB in the Section 3.6 basis study, on the ELM row.
`ELMBasis2D_Xavier.derivative` built each of the 625 columns with
autograd under `create_graph=True`, keeping every column's graph alive
(peak 11.5 GB on the laptop, over 32 GB on FASTER's Linux nodes). For tanh
and sigmoid the derivatives have closed forms,
$s^{(k)}(z)\,(2\alpha/L_x)^{d_x}(2\beta/L_y)^{d_y}$, now used directly:
1.05 GB peak, 31 s for the ELM row. A test checks them against autograd to
1e-12 for every derivative order and both activations. The ELM row moves
at the rounding level only -- final $\|R\|_h^2$ 0.049469 vs 0.049472,
ranks unchanged (SVD 43, gelsy 70); the matrix has $\kappa \approx
1.3\times10^{18}$, so rounding-level column changes shift the
rank-truncated solution slightly. Paper: 5.0e-2. The ELM basis is used
only by the basis study, so no other finished run is affected. Section
3.6/3.7 is rerun on this commit.

**Check B3 fails at P = 1,875 on the $\|R_{\rm lin}\|$ criterion alone.**
On the A30: $\beta$ agrees to 6.6e-14 (criterion 1e-8), but the final
$\|R_{\rm lin}\|_h$ differs by a relative 1.3e-3 (criterion 5e-7, "six
significant figures"). Reproduced on the laptop GPU (8.9e-4), so it is not
the A30. There $\|R_{\rm lin}\|_h \approx 6.3\times10^{-13}$: the system is
solved to the rounding floor, and a residual that small is rounding
noise, whose leading digits no two machines agree on. P <= 1,200 pass.
The earlier local validation ran B3 only at the smoke size, which is why
this wasn't caught before the cluster run.

Decision (user): both. (a) The report states the spec-rule result as a
failure at P = 1,875, with the explanation above. (b) An amended rule is
recorded alongside it and decides whether the job stops: the six-figure
test is waived when **both** runs' final residuals are at or below
Algorithm 1's round-off floor, $\|R_{\rm lin}\|_h \le
\kappa(A)\,\varepsilon_{\rm mach}\,\|f\|_h$ (the paper's own floor, already
logged per iteration as `roundoff_ratio` vs `kappa_eps`); $\beta$ must
still agree to 1e-8 at every size, and a missing $\kappa$ never waives
it. Values (laptop GPU; the floor is the CPU run's):

| P | $\|R_{\rm lin}\|_h$ | floor $\kappa\varepsilon\|f\|_h$ | spec rule | amended |
|---|---|---|---|---|
| 75 | 2.5 | 1.8e-13 | pass | pass |
| 300 | 1.3e-1 | 1.9e-12 | pass | pass |
| 675 | 6.2e-5 | 1.4e-11 | pass | pass |
| 1,200 | 4.7e-8 | 1.0e-10 | pass | pass (spec rule decides) |
| 1,875 | 6.3e-13 | 9.2e-10 | **fail** | pass (waived: at floor) |

`gpu_cpu_equivalence.csv` gains `rlin_floor_cpu`, `rlin_floor_gpu`,
`rlin_at_floor`, `rlin_ok_amended`, `equivalent_amended`; `equivalent`
stays the spec's verdict. `component_b.py --gpu-equivalence` prints both
and exits non-zero only if the amended rule fails. Revisit: if the spec
is amended differently, change `verify_gpu_cpu_equivalence` only.

---

## 2026-09-23 -- `reference/` and `code/` folders (Sections 2 and 6)

`component_b.py --save-reference` writes every test grid, and the
reference field where one exists, to `<package>/reference/` (Section 2:
"Save the grids and reference fields under reference/"): Kovasznay
301 x 401 with exact u, v, p; the Bratu, Burgers and BL residual grids
(no closed-form reference); elasticity 200 x 200 with exact u_x, u_y;
Beltrami 21^3 x 11 with exact u, v, w, p; the four Darcy fields' FVM
pressure at the cell centres; a README describing each (~4.5 MB). The
grids come from the same constants the error code uses; a test recomputes
a real run's logged error from the saved field to 1e-12.
`--save-code` writes Section 6's `code/`: `PROVENANCE.json` (commit,
branch, diff -- from git locally, from the bundle's record on the
cluster), `uncommitted.diff` if any, and the source directories plus
`DECISIONS.md`. Both run in `40_finalize.slurm`.

---

## 2026-09-23 -- BL-gravity: known pathologies (kept as is; for the report)

Decision: the `cos_fourier` basis, retargeted losses and K_max = 20 stay
as they are. What the runs will show, and why:

1. **LiL-Q at P=64 does not reach its target (0.24) within K_max = 20.**
   From the zero initial coefficients the loss is 0.951 at iteration 20;
   it reaches 0.24 at iteration 43 and levels off at 0.2283. It is not a
   code error: the system matrix matches a finite-difference Jacobian of
   the residual to 1.7e-10 (a true Gauss-Newton step). The quasilinear
   iteration is Gauss-Newton on the least-squares loss, which is fast only
   when the achievable residual is small; at P=64 the basis cannot go
   below ~0.23, and from zero the iterates wander (loss 0.43-0.72 for
   dozens of iterations). A monotone backtracking step on the same
   direction stalls at 0.47 -- the step barely reduces the loss there.
   Started from LiL-N's solution (loss 0.240), LiL-Q reaches 0.2283 in
   one iteration, so near the solution it behaves as elsewhere in the
   paper. LiL-N (L-BFGS with line search) reaches 0.24 in ~80 iterations
   from the same start.
2. **The starting point matters, with no uniformly better choice.**
   Starting LiL-Q from the least-squares fit of the IC profile (the
   viscous case's start) reaches the targets in 14 / 24 / 21 / 11
   iterations at P = 64 / 256 / 576 / 1024, against 43 / 12 / 5 / 5 from
   zero -- better only at P=64, as Q9 found for the `fourier` basis.
3. **At P=64, `fourier` is the better basis for LiL-Q** (6 iterations,
   plateau 0.197 vs `cos_fourier`'s 43 and 0.228). `cos_fourier` wins at
   P >= 256 (plateaus 0.071 / 0.043 / 0.010 vs 0.123 / 0.072 / 0.034) and
   makes LiL-N converge at every size (with `fourier` it stalls at
   P = 576 and 1024 under the paper's own targets).
4. **The test-grid residual (`eps_u`, PDE-only mean square on a uniform
   201 x 201 grid) does not track the training loss here**: at P=1024
   LiL-Q scores 3.6 (`cos_fourier`) and 55 (`fourier`) against LiL-N's
   0.33, although LiL-Q's training loss is lower. Unresolved: candidate
   causes are residual growth between collocation points near the steep
   front, the grid's t=0 line (IC slope ~25), and the metric excluding
   the IC/BC terms the training loss weights. Do not use this column for
   BL-gravity comparisons until it is understood.

Full comparison, 2026-09-23 (this machine; iterations / seconds / final
loss; * = target not reached; budgets from `experiments/run_bl.py`):

| Targets | Method, basis | P=64 | P=256 | P=576 | P=1024 |
|---|---|---|---|---|---|
| paper | LiL-N `fourier` | 94 / 3.5 / 0.247 | 5,748 / 121 / 0.150 | 15,000* / 338 / 0.101 | 20,000* / 477 / 0.061 |
| paper | LiL-N `cos_fourier` | 77 / 1.2 / 0.249 | 125 / 2.2 / 0.150 | 401 / 9.2 / 0.075 | 869 / 21 / 0.035 |
| paper | LiL-Q `fourier` | 6 / 0.0 / 0.219 | 7 / 0.4 / 0.139 | 10 / 2.3 / 0.073 | 8 / 8.3 / 0.035 |
| paper | LiL-Q `cos_fourier` | 20* / 0.1 / 0.951 | 5 / 0.3 / 0.125 | 4 / 0.9 / 0.074 | 5 / 5.0 / 0.010 |
| current | LiL-N `fourier` | 96 / 1.6 / 0.234 | 10,000* / 234 / 0.146 | 15,000* / 361 / 0.101 | 20,000* / 467 / 0.061 |
| current | LiL-N `cos_fourier` | 81 / 1.2 / 0.240 | 859 / 19 / 0.075 | 1,223 / 29 / 0.045 | 20,000* / 448 / 0.013 |
| current | LiL-Q `fourier` | 6 / 0.0 / 0.219 | 20* / 0.9 / 0.123 | 20* / 4.9 / 0.072 | 20* / 19 / 0.034 |
| current | LiL-Q `cos_fourier` | 20* / 0.1 / 0.951 | 12 / 0.6 / 0.074 | 5 / 1.2 / 0.043 | 5 / 5.1 / 0.010 |

Paper targets 0.25 / 0.15 / 0.075 / 0.035; current 0.24 / 0.075 / 0.045 / 0.011.

---

## 2026-09-23 -- SLURM job scripts for Component B (`scripts/hprc/`)

Seven jobs chained by `submit_all.sh`: a pre-flight (test suite + smoke
run of everything on the cluster's own library versions; everything else
waits for it to pass), the Section 3.3 CPU runs, the Kovasznay GPU runs
plus check B3, the four-method sweep as two arrays of four (GPU pass per
benchmark; CPU pass at the largest sizes on a CPU node rather than idling
a GPU), Sections 3.6/3.7, and a finalize job (merge the four-method CSVs,
check B1, Section 3.5 figures). Every job: one task, `--cpus-per-task`
cores and exactly that many threads (24 for timed CPU work = the paper's
count), A100s for float64 GPU work (T4 only for the pre-flight),
resumable after a walltime kill. `--exclusive` is left commented out in
the timed CPU jobs (Section 2's "nothing else runs" vs. being charged for
a whole node) -- the user's call; `scripts/hprc/README.md` explains it.

Supporting changes: `four_method_tables.py --merge-from` combines the
per-job CSVs (a run appearing in two inputs is an error; a job directory
without a CSV is reported and skipped); `run_beltrami_pinned.py
--out-dir`; the upload bundle now writes text files with LF endings (a
Windows checkout has CRLF, which bash on the cluster rejects -- 360 of the
tracked files had it) and marks `.sh`/`.slurm` executable.

---

## 2026-09-23 -- Residual-band figures from the Section 3.3 logs

Section 3.5 asks for the figures "from the LiL-Q logs of 3.3";
`residual_band_figures.py` reran the solves itself.
`--from-logs <package root>` now reads the driver's `iterations.csv`
files instead (`--pass paper|kmax`; the K_max pass shows the plateau)
and copies each panel's CSV next to the figure. Panels plot
$\|\mathbf{R}_{\mathrm{lin}}^{(k)}\|_h$ and $\|\mathbf{R}^{(k+1)}\|_h$ at
integer $k$. Checked on the validation pass: every problem shows the band
closing within a few iterations and $\chi_k$ falling to round-off.

---

## 2026-09-23 -- Check B1 (`reproduction_check.csv`)

`experiments/paper_values.py` transcribes every LiL-Q entry of the
manuscript's tables from `Post-JCP/main.pdf` (Tables 2, 3, 5, 6, 7, 9, 11,
14, 15 in that document's numbering -- one ahead of the package's for
some tables), each tagged with its comparison rule: iterations and ranks
equal, errors and residuals within a factor of 2, condition numbers
within 10, timings reported without tolerance (hardware and load differ).
`component_b.py --reproduction-check` compares them with the CPU
paper-pass reruns and writes `reproduction_check.csv`, discrepancies
first. Two transcription notes: Table 5's "8 x 10^-2" target at P=64 is
the code's 8.5e-2 rounded (the pre-v2 code and the reference runs both
used 8.5e-2 -- unchanged); Table 14's residuals are the code's
physical-unit `mse_*_phys` (SPE10 matches to every digit).

On a full validation pass (all but Beltrami, this machine, not a record
run) the violations were: Bratu P=225 4 iterations vs 3 (Q2); BL P=64
10 vs 11 (Q1's off-by-one); Kovasznay P=300 9 vs 10 and its pressure
errors 2.6-7x *better* than Table 9 (see the Kovasznay entry); Darcy S3
Darcy-x MSE 3.0e-3 vs 1.97e-1 (66x; S1, S2, SPE10 match); BL P=1024
numerical rank 936 vs 934; and BL-gravity throughout, by design.

---

## 2026-09-23 -- Check B3 and the rest of Section 3.2

`experiments/component_b.py --gpu-equivalence` runs check B3 at every
Kovasznay size and writes `gpu_cpu_equivalence.csv`: the GPU run against
the CPU `gelsy` run (`||beta_GPU - beta_CPU|| / ||beta_CPU|| <= 1e-8`,
`||R_lin||_h` to six significant figures), plus the solve time of CPU
`gelsy` (the paper's driver), CPU `gels` (the same algorithm as the GPU
QR -- `_lstsq_cpu_gels` existed but was never called) and the GPU QR, all
on the same final-iterate system, median of 3 after a warm-up. It exits
non-zero if any size fails ("if it fails, stop and report"). Also:
- The Kovasznay GPU path now synchronizes before both clock reads around
  the solve (Section 2); previously only the result copy synchronized
  implicitly. The GPU solve time includes the host-to-device copy of A,
  which is assembled on the CPU.
- `run.json` gains `gpu_qr`: the $3\times8NP$ memory estimate (previously
  only printed), the smallest $\min|R_{pp}|/\max|R_{pp}|$ seen, and the
  iterations flagged below $10^{-13}$ (previously printed, not recorded).
- `solve_kovasznay(..., return_final_system=True)` returns the last
  weighted system for the same-system timing.

---

## 2026-09-23 -- Component B driver (`experiments/component_b.py`)

The Section 3.3 logged reruns had instrumentation but no script that ran
them. `experiments/component_b.py` is that script: 62 runs --
Bratu (3 sizes), Burgers (5), BL viscous and gravity (4 each), each in a
`paper` pass (the paper's stopping rule) and a `kmax` pass (stopping rule
disabled: a zero loss target / zero coefficient-change tolerance can't be
met, so the loop runs to K_max); Kovasznay (5 sizes x CPU/GPU x both
passes); elasticity (5 sizes), Beltrami ($P=7{,}984$), Darcy (S1, S2, S3,
SPE10), `paper` pass only, as Section 3.3 asks. Each writes
`B_instrumentation/<benchmark>_<config>_<device>_<pass>/` with `run.json`,
`iterations.csv`, `summary.json` (the problem's own final metrics plus
the log's), and that run's `hardware.json`/`environment.txt`;
`runs_index.csv` summarizes them. Settings come from each problem's
`experiments/run_*.py` constants (for BL gravity, the `cos_fourier` basis
and retargeted losses -- a documented deviation, kept by decision).

Same operational behavior as the four-method sweep: a folder with
`summary.json` is complete and skipped on rerun (resume after a walltime
kill); an exception writes `error.txt` with the traceback and the run is
retried next time; one untimed warm-up per device; runs are sequential;
`--benchmarks/--passes/--devices/--configs` split the plan into jobs,
`--list` prints it, `--smoke` runs the smallest size of everything in
seconds.

---

## 2026-09-23 -- Per-iterate test errors in `iterations.csv`; Beltrami's final-error memory spike removed

Section 3.1 item 10 (test errors of every iterate, "for the log only,
never for stopping") was the last column group left empty. Row `k` now
carries the errors of $\boldsymbol\beta^{(k)}$ and the terminal row those of
the returned coefficients, on these test grids (never used for
collocation):

| Problem | Grid | Columns |
|---|---|---|
| Kovasznay | 301 x 401 uniform (Section 2) | `eps_u/v/p`, `eps_p_meanfree`, `maxerr_u/v/p`; `eps_p` in the paper's corner-pin gauge, `eps_p_meanfree` after subtracting the grid mean from both fields (Section 2) |
| Bratu | 201 x 201 uniform (Section 2) | `eps_u` = mean square of $\Delta u + \lambda e^u$ (no closed form) |
| Beltrami | 21^3 x 11, the paper's own (Section 2: "as in the paper") | `eps_u/v/p`, `maxerr_*`; pressure shifted to the exact mean per time level, as `compute_errors` does. No `eps_w` column exists; w's error equals u's by symmetry |
| Burgers, BL | 201 x 201 uniform over space x [0,T] -- **our choice**, Section 2 names none | `eps_u` = mean square of the PDE residual (residual-MSE benchmarks, per the spec's note). At a zero start the Burgers row 0 is exactly 0: u=0 satisfies the interior PDE and misses only the IC |
| Elasticity | 200 x 200, the grid behind Table 7 -- **our choice**, Section 2 names none | `eps_u` ($u_x$), `eps_v` ($u_y$), `maxerr_*` |
| Darcy | the 60 x 220 cell centres against the FVM reference | `eps_p`, `maxerr_p` (psi) |

Evaluation goes through the tensor-product structure
(`lilq.test_errors.tensor_grid_values`: $u=\Phi_x\Theta\Phi_y^\top$ and its
N-D analogue) instead of full basis matrices -- a few milliseconds per
iterate even at Kovasznay $P=1{,}875$ and Beltrami $P=7{,}984$, outside the
timed assembly/solve phases. Tests check it against full evaluation for
every basis type and derivative order in use, and check every problem's
terminal-row errors against that problem's own final-error code
(identical to 1e-10).

**Beltrami's final errors now use the same evaluator.** `compute_errors`
built full basis matrices on its 101,871-point grid (4,096 pressure
columns): a 3.8 GB peak and 3.7 s on top of the solve's own memory, just
to report errors. Now 13 MB and 0.02 s, with identical values (0.0
relative difference; snapshots 2e-16). This lowers the memory a
cluster job for Beltrami needs.

---

## 2026-09-23 -- Elasticity gets Section 3.1 logging

Section 3.3 asks for logged elasticity runs at all five sizes; elasticity
was the one problem with no `iteration_logger`/`run_json_path`.
`solve_elasticity` now takes both and logs the same two-row layout as
Darcy (the other linear problem): `k=0` for the single solve and the
terminal `k=1`. Its `lstsq` call now passes `cond=EPS_MACH` explicitly
like every other solver -- scipy's own default for `gelsy`, confirmed
bit-identical against the committed solver in both BC modes (a test does
this against git history; it skips on the cluster copy, which has no
`.git`, as do the two provenance tests that need git).

---

## 2026-09-23 -- `iterations.csv` follows the spec's k numbering; check B2 recorded in real runs

**Numbering.** Rows were labeled by solve count (`k = 1..K`), which put
each row one index off the spec's row k: row "k" held $\|\mathbf{R}_{\mathrm{lin}}^{(k-1)}\|_h$,
$\chi_{k-1}$, $o_{k-1}$, $\kappa(\mathbf{A}^{(k-1)})$, $\delta\boldsymbol\beta^{(k-1)}$
next to $\|\mathbf{R}^{(k)}\|_h$ (the post-solve residual). Now row `k`
(from 0) is outer iteration $k$ exactly as the spec defines it: the system
assembled at $\boldsymbol\beta^{(k)}$ and solved for $\boldsymbol\beta^{(k+1)}$,
with `norm_R_h` $=\|\mathbf{R}^{(k)}\|_h$ computed as the spec's one
mat-vec $\mathbf{A}^{(k)}\boldsymbol\beta^{(k)}-\mathbf{f}^{(k)}$ (and its
interior part from the same vector), alongside
$\|\mathbf{R}_{\mathrm{lin}}^{(k)}\|_h$, $\chi_k$, $o_k$, the stall flag,
$\kappa(\mathbf{A}^{(k)})$, $\delta\boldsymbol\beta^{(k)}$. A terminal row
`k = K` carries $\|\mathbf{R}^{(K)}\|_h$ at the returned coefficients
(nothing is assembled there, so its other columns are empty) -- a run of
$K$ solves has $K+1$ rows. `first_stall_iteration` is therefore in the
spec's indexing. Helpers `solve_rows`/`last_solve_row` (in
`lilq.iteration_log`) separate the solve rows from the terminal row;
the Section 3.5 figures plot $\|\mathbf{R}_{\mathrm{lin}}^{(k)}\|_h$ and
$\|\mathbf{R}^{(k+1)}\|_h$ (the next row's `norm_R_h`) at $k$. The
Section 3.6 CSV (`first_stall_iteration`) and the Section 3.7 run use this
layout once rerun; their existing outputs predate it.

**B2 in real runs.** Until now B2 was checked only in unit tests, and as
direct-evaluation vs direct-evaluation at the final iterate. The tracker
now compares, on every iteration, the mat-vec $\mathbf{R}^{(k)}$ with the
nonlinear operator evaluated directly at $\boldsymbol\beta^{(k)}$ (the
spec's identity, which only holds if the quasilinearization is right) and
`run.json` records `b2_check = {k, rel_err, max_rel_err_over_run}` with
`rel_err` at `k = 1`. Not the run maximum: near convergence
$\mathbf{R}^{(k)}$ is a small difference of O(1) quantities and
cancellation dominates the relative difference -- measured on Kovasznay
$P=1{,}875$: 4.0e-15 at $k=1$, 1.1e-2 at the converged iterate. The
maximum stays in the record for transparency. Verified across all six
nonlinear problems before this change (2.4e-14 or better at every
iterate before convergence; the scratch check is described in the
pre-HPRC audit).

**Also:** `run.json` gains `kappa_qr_raw_ratio`, the $|R_{11}|/|R_{PP}|$
over all pivoted-QR diagonal entries that Section 3.1 item 8 asks for
beside the retained-part ratio (previously computed and discarded).

---

## 2026-09-23 -- Four-method sweep: failures logged, incremental writes, resume, warm-up

`experiments/four_method_tables.py` had no exception handling (one
failing run ended a multi-hour sweep, and Section 3.4's `failure`
stopping reason could never be recorded) and wrote its CSV only at the
end (a walltime kill lost every row). Now: each run is wrapped, and an
exception becomes a `failure` row carrying the traceback (new `error`
column; Section 9: "log it with the traceback"); the CSV is rewritten
atomically after every row; rerunning with the same `--out-dir` resumes,
skipping completed rows and retrying failures (`--fresh` to start over);
one untimed warm-up per device precedes the timed runs (Section 2);
`--P`/`--methods`/`--seeds`/`--passes` select a subset so the sweep can
be split across concurrent jobs, each with its own `--out-dir`;
`hardware.json`/`environment.txt` are written into the output folder.
New columns: `collocation_seed` (always the config's 42; `seed` is the
network-init seed) and `wall_total_s` (setup + pretraining + training;
`training_time_s` remains the optimizer loop alone).

---

## 2026-09-23 -- NiL multi-seed runs no longer change the collocation set

`config.seed` set both the NiL network initialization (`set_seed`) and
the random collocation abscissae (`generate_collocation_points_2d(...,
seed=config.seed)`). The multi-seed harness (`lilq.multiseed`) and
`experiments/four_method_tables.py` replaced `config.seed` with 0/1/2,
so NiL-N/NiL-Q seeds 0/1/2 were trained on three different collocation
grids, none of them the seed-42 grid the spec keeps fixed and the LiL
methods use (confirmed: Bratu's interior points move by up to 0.35
between seeds 0 and 42). Their final losses were therefore measured on a
different point set than the other methods' against the same target.

Fix: `init_seed` on Bratu/Burgers/BL configs (default `None` = `seed`,
so a default single run is unchanged); `run_nil_n`/`run_nil_q` seed from
`lilq.utils.nn_init_seed(config)`; the multi-seed paths vary `init_seed`
only. The LiL runners are untouched (deterministic; `seed` only fixes
their collocation). Nothing in `results/` from before this change used
multi-seed runs, so no stored result is affected.

---

## 2026-09-23 -- Cluster readiness: thread count bounded by the allocation; provenance survives without `.git`

**Thread count.** `lilq/blas_threads.py` defaulted to
`SLURM_CPUS_PER_TASK`, else `os.cpu_count()`. Under an `--ntasks=N`
request (the form in `HPRC_FASTER_Workflow_Guide.md`) `SLURM_CPUS_PER_TASK`
is unset, and `os.cpu_count()` reports the whole node (64 on FASTER), so
BLAS and PyTorch would each start 64 threads on an N-core allocation.
Now: `SLURM_CPUS_PER_TASK`, else `SLURM_CPUS_ON_NODE` (the job's own
cores on the node), else the process's CPU affinity
(`os.sched_getaffinity`, which honors the scheduler's cpuset); only a
machine with no affinity API falls back to `os.cpu_count()`. On the
workstation the result is unchanged (all 24 logical cores).

**Provenance.** The cluster copy is uploaded without `.git`, so
`capture_git_info` would have recorded no commit. New
`scripts/make_hprc_bundle.py` packs the git-tracked files (minus
`reference_results/`, plus `tests/`) under a single `lilq-pinn/` folder
and writes `PROVENANCE.json` (commit, branch, uncommitted diff, time,
host); `capture_git_info` falls back to it, marked `"source": "bundle"`.
`hardware.json` also gains `scheduler` (SLURM job id, partition, node,
CPUs/GPUs/memory actually allocated) and `cpu.usable_cores`/`hostname`,
since a cluster node's hardware alone doesn't say what the job had.

---

## 2026-09-23 -- Kovasznay: diagnostic SVD gated; current configuration confirmed as the paper's

**Found during the pre-HPRC audit.** `solve_kovasznay` called
`np.linalg.cond(A_sys)` (a full SVD) on every outer iteration, recording
it in `history['cond_number']`, which nothing reads. The pre-GitHub code
gated the same call off by default; the v2 consolidation made it
unconditional, and the Phase 1 slowdown fix (`319987f`) only gated
Beltrami's copy. Now opt-in via `analyze_conditioning=False` (same
pattern as Beltrami). Same machine, warm-up excluded, best of 3:

| P | with SVD (s) | without (s) | manuscript Table 9 (s) |
|---|---|---|---|
| 75 | 0.09 | 0.06 | 0.06 |
| 300 | 0.63 | 0.21 | 0.22 |
| 675 | 1.72 | 0.68 | 0.67 |
| 1,200 | 6.52 | 1.92 | 1.87 |
| 1,875 | 17.07 | 5.49 | 5.58 |

**This, not thread contention, explains the reference run's slower
Kovasznay timings** (0.07/0.52/2.0/4.5/12.8 s). The Q5 answer in
`reponse_Package1_v2.md` attributes them to unpinned BLAS threads and says
there was no Kovasznay code difference between versions; both need
correcting.

**Configuration.** The manuscript text (Section 6.6) says $n_d =
\lceil\sqrt{2P}\rceil$, $\lceil P/6\rceil$ points per edge (14,037 rows at
$P=1{,}875$) and a $10^{-12}$ coefficient-change tolerance. That is
`k_ratio=10`, ratios (0.6, 0.2, 0.2). `experiments/run_kovasznay.py` uses
`k_ratio=4` with the same ratios (5,564 rows at $P=1{,}875$) and
tolerance $10^{-9}$. All three candidate configurations were run at all
five sizes:

| Config | rows @1,875 | iterations | time @1,875 | E_u / E_v / E_p @1,875 | E_p @675 |
|---|---|---|---|---|---|
| Manuscript Table 9 | ? | 16/10/6/6/6 | 5.58 s | 7.2e-13 / 5.3e-12 / 1.3e-11 | 8.1e-4 |
| Current script (k=4, .6/.2/.2, 1e-9) | 5,564 | 16/9/6/6/6 | 5.5 s | 7.0e-13 / 5.3e-12 / 1.8e-12 | 1.1e-4 |
| Pre-v2 script (k=4, .8/.1/.1, 1e-9) | 6,580 | 16/10/6/6/6 | 7.5 s | 3.9e-13 / 3.5e-12 / 1.1e-11 | 4.4e-4 |
| Manuscript text (k=10, .6/.2/.2, 1e-12) | 14,037 | 20/11/7/6/6 | 18.2 s | 1.2e-13 / 1.1e-12 / 7.3e-12 | 3.3e-4 |

The current script reproduces Table 9's timings, its velocity errors at
$P \ge 1{,}200$ to two digits, and every iteration count except one
(9 vs 10 at $P=300$); its pressure errors are 2.6-7x *better* than the
table's. The manuscript-text configuration is 3x slower, needs more
iterations than the table reports, and is not uniformly more accurate
(pressure worse than the current script). The tolerance check agrees:
the current configuration with $10^{-12}$ gives 21/11/7/6/6 iterations,
not the table's 16/10/6/6/6. **Decision: keep the current configuration.**
The manuscript's Section 6.6 description (row counts, 14,037, and the
$10^{-12}$ tolerance) does not describe the runs behind Table 9 and should
be corrected, as should the Q5 answer that confirms it. Report the
Table 9 pressure-error difference as an improvement, not a reproduction
failure.

---

## 2026-09-23 -- Section 3.7 (Beltrami pressure pinned at every temporal level) completed

**Same "pulled forward from HPRC, run locally" batch as Section 3.6 above.**
Section 6.9.1 / Section 3.7 of the spec: the Beltrami linear system has
an exact null space (the pressure temporal modes $T_j(t)\cdot 1$, $j=0..N_p-1$,
enter the momentum/continuity residuals only through their *gradient* in
x/y/z -- which is identically zero for a spatially-constant mode -- so
they're constrained only by the single pin row at $t=t_{\mathrm{domain}[0]}$,
leaving $N_p-1$ free directions). Spec asks for a rerun with the pin
generalized to one pin row per temporal collocation level ($N_p=8$ rows
instead of 1), expecting: full column rank, a meaningful $\kappa$ from
the pivoted QR, and a smaller $t=1$ pressure error than the paper's
published 0.752%.

**Implementation** (`problems/beltrami.py`): added
`BeltramiConfig.n_pressure_pin_levels` (default `1`, bit-identical to
the pre-3.7 single pin -- verified both by a direct pre/post-change
bit-identical rerun and by every existing Beltrami test still passing
unmodified). The `n_pin` pin times are Chebyshev-Gauss-Lobatto nodes in
`t_domain` (`_cgl_temporal_pin_nodes`) -- the natural collocation set for
an $N_p$-term (degree $0..N_p-1$) Chebyshev temporal expansion, matching
the null-space argument exactly (`n_pin == N_p` removes exactly enough
directions to leave none free). The pin block's weight generalizes the
existing one-scalar-per-block convention: `sqrt(lambda_bc / n_pin)`
(reduces to the existing `sqrt(lambda_bc)` at `n_pin=1`). Both the
scalar-loss and residual-vector Section 3.1 instrumentation closures
were generalized the same way (mean-of-squares / weighted-vector over
`n_pin` rows instead of the single hardcoded row).

**Verified the null-space claim empirically before the real run**, at a
small config (`N_vel=N_p=3`, so 2 free null-space directions expected):
measured SVD rank directly at `n_pin=1,2,3` and got `P_total-2`,
`P_total-1`, `P_total` respectively -- an exact match to the "$n$ pin
rows close $n$ null-space dimensions, up to $N_p-1$" claim, not just a
plausible-sounding result.

**Real run** (`experiments/run_beltrami_pinned.py`, paper config
$N_{\mathrm{vel}}=6$, $N_p=8$, `chebyshev` basis, $P_{\mathrm{total}}=7984$,
matching the manuscript exactly): converged in 4 iterations. Wall-clock
**363 s** (about 72 s per QR solve), from a later rerun with nothing else
running on the machine; the 531 s first recorded here was invalid -- that
run shared the CPU with the Section 3.6 study and the test suite. Every
other number below is identical between the two runs. (The spec estimated
"about ten minutes".)

| | Result |
|---|---|
| Full column rank | **True** -- `num_rank_gelsy=7984/7984` every iteration (the SVD-based rank isn't computed at this $P$ -- above `DEFAULT_SVD_CONDITIONING_THRESHOLD`, uses pivoted QR instead, by design) |
| $\kappa$ (pivoted QR, final iterate) | 18166.1 -- finite, real, not NaN |
| $t=1$ pressure error | 0.7515% vs. paper's published 0.752% |

**Honest characterization of the last row**: technically confirms the
spec's expectation ("a smaller pressure error at $t=1$") but the margin
is razor-thin -- 0.0005 percentage points, about 0.07% relative, not a
dramatic drop. Resolving the null space to full rank clearly delivers
the two structural guarantees (full rank, meaningful $\kappa$) cleanly,
but apparently wasn't the dominant source of the paper's 0.752% error to
begin with -- most of that error is presumably ordinary Chebyshev
approximation error at $N_p=8$, not null-space ambiguity. Reporting this
as-is rather than as a bigger win than it is.

Five-snapshot table ($t=0,0.25,0.5,0.75,1.0$; $u=v=w$ errors identical
by the problem's own symmetry):

| t | u=v=w | p |
|---|---|---|
| 0.00 | 1.356e-4 | 1.463e-3 |
| 0.25 | 4.141e-4 | 2.822e-3 |
| 0.50 | 3.737e-4 | 3.153e-3 |
| 0.75 | 3.819e-4 | 4.511e-3 |
| 1.00 | 3.430e-4 | 7.515e-3 |

Output: `results/beltrami_pinned/{run.json,iterations.csv,report.json,hardware.json,environment.txt}`.

8 new tests added to `tests/test_beltrami_instrumentation.py` (CGL node
generation incl. the `n_pin=1` backward-compat case, the null-space
rank-closure claim at small scale, pin-row weight formula via a real
`run.json` readback, `N_composition`/Check-B2 residual identity at
`n_pin>1`). Full suite (218 tests, including these and the Section 3.6
tests below): all passing.

---

## 2026-09-23 -- Section 3.6 (Table 3 Burgers basis study) completed

**Not the full Package 1 spec rerun -- these two items (3.6 and 3.7) were
pulled forward and run locally rather than deferred to the HPRC pass,
since both are short enough to run outside that budget** (Section 3.6:
one ~625-coefficient study per basis, 9 bases; Section 3.7: one ~10-minute
Beltrami solve, per the spec's own note that it "is included here rather
than in Package 2 for that reason").

`experiments/run_burgers_basis_comparison.py`'s existing 8-basis study
(pre-existing script, independent of the other 6 problems' shared
`solve_lil_q`/instrumentation wiring) was missing: (a) the "Sin x
{Cos,Sin}" basis row from Table 2/3 -- oddly absent even though it's
`problems/burgers.py`'s actual production `DEFAULT_BASIS`, (b) a protocol
run with the stopping rule disabled to `K_max=50` so each row reports a
stagnation *level* rather than a stopping value, (c) the Section 3.1
instrumentation columns (`kappa`, numerical rank, first stall iteration)
the spec's Table 3 asks for.

**Added:**
- `'sin_fourier'` basis key (`sin(1..N_x)(x) x cos+sin(N_t)(t)`) to
  `BASIS_CONFIGS`/`create_comparison_basis`.
- `ComparisonConfig.disable_stopping_rule` (default `False`, unchanged
  behavior) -- when `True`, both the `R_tol` check and the
  stagnation-window early break are skipped inside
  `solve_lilq_burgers_comparison`'s loop, so every basis always runs the
  full `max_quasi_iters` budget.
- `LilQDiagnosticsTracker`/`IterationLogger` wiring inside
  `solve_lilq_burgers_comparison` (an `iteration_logger` parameter,
  optional, `None` by default -- omitted, behavior is unchanged), via an
  independently-coded `residual_vector(b)` closure (not shared code with
  the existing scalar loss tracking, so the cross-check is real) and the
  same `cond=EPS_MACH` explicit LAPACK `gelsy` pattern used everywhere
  else in this codebase, now also capturing `rank_gelsy` here.
- `run_table3_study()` (defaults: `N_x=N_t=25`, `disable_stopping_rule=True`,
  `max_quasi_iters=50`, all 9 basis keys -- the study's own grid, matching
  the spec's `73x73` interior / 313 IC / 313 BC exactly, confirmed
  directly, no grid change needed) and `write_table3_csv()`, plus a new
  `--table3` CLI flag writing `table3_basis_study.csv` to the script's
  existing `results/burgers_basis_comparison/` output directory (its
  `save_provenance` call included, same as the script's default path).

**Verified before running at full scale:** a small-scale smoke test
(`N_x=N_t=6`, `max_quasi_iters=10`) confirmed real, sensible
per-iteration `chi`/`stall_flag`/`order_obs`/`kappa` values (not NaN or
placeholder), and that `stall_flag` correctly flips to `True` once `chi`
drops below its threshold -- confirming the new `residual_vector_fn`
wiring is correctly connected end-to-end, not just executing without
crashing.

**Full-scale run** (`N_x=N_t=25`, `K_max=50`, all 9 bases, the study's own
grid: 5329 interior collocation points at this density, 313 IC, 313 BC --
`results/burgers_basis_comparison/table3_basis_study.csv`):

| basis | final $\|R\|_h^2$ | $\kappa$ | rank (svd / gelsy) |
|---|---|---|---|
| Cheb x Cheb | 7.82e-05 | 2.5e3 | 625 / 625 |
| Sin x Cheb | 4.91e-09 | 3.4e2 | 625 / 625 |
| Sin x Sin | 4.98 | 5.5e1 | 625 / 625 |
| Cos x Cheb | 1.71e-01 | 3.4e2 | 625 / 625 |
| AugSin x Cheb | 3.14e-08 | 5.2e2 | 625 / 625 |
| Fourier x Cheb | 1.27e-05 | 4.3e9 | 625 / 625 |
| Fourier x Fourier | 1.27e-05 | 1.3e16 | 610 / 624 |
| ELM | 4.95e-02 | 1.3e18 | 43 / 70 |
| **Sin x {Cos,Sin} (new)** | 4.91e-09 | 9.6e8 | 625 / 625 |

All consistent with what's already understood about these bases from
earlier in this engagement: Sin x Sin fails outright (4.98 -- a sine
temporal factor vanishes at $t=0$, structurally unable to represent the
nonzero IC, same degeneracy documented for `cheb_sin`/`sin_cheb`-family
bases elsewhere); Cos x Cheb is poor (cos(0)=1 can't satisfy the
homogeneous Dirichlet BC exactly); ELM is both inaccurate and severely
rank-deficient (43/625 -- most of its 625 random features are
numerically redundant at this collocation density) with the worst
conditioning by 14 orders of magnitude. The new Sin x {Cos,Sin} row
tracks Sin x Cheb almost exactly (4.9085e-09 vs 4.9085e-09) -- both pair
a sin-in-x factor (satisfies the BC) with a *complete* temporal basis
(full Fourier vs. Chebyshev), so both can represent the IC; matches the
production default's (`problems/burgers.py`) good behavior elsewhere in
this codebase.

Noted but not investigated further (out of scope for this item): SVD
rank and gelsy rank disagree at the two worst-conditioned bases
(Fourier x Fourier: 610 vs 624; ELM: 43 vs 70) -- expected when singular
values decay gradually near the rank cutoff, since the two methods
threshold differently (SVD's direct singular-value cutoff vs. gelsy's
pivoted-QR diagonal-decay heuristic); not a bug, just a reminder that
"numerical rank" is method-dependent exactly where it matters least
(these bases are unusable regardless of which rank number is trusted).

9 new tests added to `tests/test_burgers_basis_comparison.py` covering:
the new basis key's structure, `disable_stopping_rule` actually
overriding both the `R_tol` and stagnation checks (not just one),
`run_table3_study`'s config-validation guard, its default 9-basis
coverage, and `write_table3_csv`'s CSV roundtrip. Full suite (218 tests,
including these and the Section 3.7 tests below): all passing.

---

## 2026-09-23 -- BL-gravity `GRAVITY_TARGET_LOSSES` retargeted to LiL-Q's actual floor

**Follow-up to the `cos_fourier` basis entry immediately below, same
investigation.** Prompted by a direct question: since LiL-Q was
consistently reaching the shared target early and stopping (`R_tol` is a
stopping rule, not a ceiling), could it actually do meaningfully better
than what the target lets it show?

**Measured LiL-Q's true floor** by rerunning with `R_tol` effectively
disabled (`1e-12`) and `max_quasi_iters_lil=300` (vs. the default 50),
confirming full plateau (loss identical to 6+ decimal places, `update_norm`
at floating-point noise) before trusting the number -- N=8 needed the
extended budget (still visibly descending at iteration 50, settled by
~100); N=16/24/32 were already exactly flat by iteration 50, so the
default 50-iteration budget was already sufficient there:

| N | Old target | LiL-Q's actual floor | New target (~5% margin) |
|---|---|---|---|
| 8 | 0.25 | 0.2283 | 0.24 |
| 16 | 0.15 | 0.0706 | 0.075 |
| 24 | 0.075 | 0.0427 | 0.045 |
| 32 | 0.035 | 0.0103 | 0.011 |

**Verified the retargeted values against all three other methods**
(NiL-N, NiL-Q, LiL-N) before finalizing, using their real, unmodified
iteration/line-search budgets and the `cos_fourier` basis now in place:

- N=8/16/24: all three converge cleanly under the new targets (N=24 in
  particular lands within 0.00002 of 0.045 for every method -- strong
  confirmation the ~5% margin was well-chosen, not just for LiL-Q).
- N=32: **none of the three reach 0.011**, even run to their full
  existing caps -- NiL-N reaches 0.0296 (20,000-iter cap, 1,464s),
  NiL-Q reaches 0.0378 (10,000-iter cap, 637s), LiL-N reaches 0.0129
  (20,000-iter cap, 425s), closest but still short. This isn't a
  budget shortfall fixable by waiting longer within any reasonable
  margin -- LiL-Q's quasilinearization is genuinely more powerful than
  L-BFGS-based optimization at this scale, and a real capability gap
  opens up between the methods at the largest size that doesn't exist
  at the smaller three.

**Decision (asked and confirmed): tighten N=32 to 0.011 as well**,
accepting that NiL-N/NiL-Q/LiL-N will show as non-converged there. The
alternative (leaving N=32 at its old 0.035, initially proposed as the
safer default) was explicitly rejected -- the target should track what
LiL-Q can actually do, not be loosened to keep every method's row
looking converged. N=32 becomes the size where the four-method
comparison most clearly shows LiL-Q's advantage, which is presumably
closer to the point of the comparison than uniform convergence.

`GRAVITY_TARGET_LOSSES` updated in `experiments/run_bl.py`
(`four_method_tables.py`/`residual_band_figures.py`/`validate_pre_hprc.py`
all import it from there, so no other file needed a change). No test
hard-coded the old literal values (checked directly). 203/203 tests
passing, unchanged from the `cos_fourier` entry -- this is a target-value
change with no code-path/schema implications, so no new tests were
needed beyond what already exercises `GRAVITY_TARGET_LOSSES`.

---

## 2026-09-23 -- BL-gravity switched to `cos_fourier` basis (LiL-N convergence)

**Not Phase 1 work -- found during a pre-HPRC validation pass (small
network-size sanity sweep across all 7 problems, requested to catch
bugs/check results/gauge timing before committing to full HPRC runs;
see `experiments/validate_pre_hprc.py`).** That sweep flagged
Buckley-Leverett-gravity's LiL-N as an outlier: 144s at N=16 versus
NiL-N/NiL-Q's 24-39s at the same size, where LiL-N is normally the
*fast* method.

**Investigation.**

1. **`reference_results/bl_gravity_experiments_fourier/` doesn't help as
   a baseline.** Every stored N (8/16/24/32) shows `converged: False`
   with `total_line_searches` exactly `3 * max_iterations` -- the exact
   signature of the `max_line_searches = max_iterations * 3` bug
   documented in this log's "line-search cap actually binds" entry,
   found and fixed before this session. These reference runs were cut
   off by that bug, not by exhausting a correct budget, so they don't
   establish whether LiL-N converges under the current, fixed codebase.

2. **Real reruns at N=16 and N=24 (current codebase, correct budgets)
   show a genuine stall, not noise.** N=16: 5,748 of a 10,000-iteration
   budget, loss trajectory drops fast to ~0.18 by iteration 300 then
   crawls near-linearly for the remaining ~5,400 iterations to just
   barely cross the 0.15 target. N=24: hits the full 15,000-iteration
   cap without converging at all, plateauing at loss≈0.101 against a
   0.075 target -- the same fast-drop-then-flatline shape, just landing
   short instead of barely crossing.

3. **Root cause: basis representation, not optimizer or gradient.** The
   gravity initial condition is a steepness-100 smooth step
   (`1 - 1/(1+exp(-100(x-0.4)))`), essentially monotonic in $x$.
   `BLConfig`'s default `basis_type='fourier'` (`mode_x='both'`) splits
   its $x$-modes evenly between sine and cosine -- confirmed directly
   (`Fourier1D(N, mode='both').evaluate(...)` has exactly $N$ columns,
   same as `mode='cos'` alone, i.e. `'both'` gets *half* as many pure
   cosine modes as a cosine-only basis at the same $N$). Sine modes
   contribute almost nothing to representing a monotonic profile, so
   half the spatial resolution is wasted. Direct least-squares fit of
   the real IC against each basis, independent of the solver entirely:

   | $N$ | `fourier` (current) | `cos_fourier` |
   |---|---|---|
   | 16 | 7.46e-2 rel. L2 err | 5.27e-2 |
   | 24 | 4.29e-2 | 2.31e-2 |
   | 32 | 2.39e-2 | **9.81e-3** |

   (`cos_fourier`/`cos_cos`/`cheb_cos` all score identically here --
   the win is specifically "full cosine resolution in $x$", not
   Chebyshev per se; `cheb_sin`/`sin_cheb`/`cos_sin`/`sin_cos` are
   degenerate for this check, since a `sin`-mode temporal component
   vanishes at $t=0$ and can't represent anything at the IC regardless
   of the spatial basis.) The non-gravity IC (`exp(-10x)`, smooth) fits
   to 1.3e-5 relative error by $N=16$ under the *same* `fourier` basis
   currently in use -- confirming the representation gap is specific to
   gravity's steep IC, not a general problem with the basis choice.

   This creates an irreducible floor in the loss landscape that L-BFGS
   (LiL-N's optimizer) stalls near -- gradients go small and
   uninformative approaching a floor the basis genuinely can't get
   below, producing exactly the observed crawl. LiL-Q isn't exposed the
   same way because each outer iteration solves the linearized
   least-squares system exactly (Bellman-Kalaba), not via
   gradient-descent creeping -- consistent with LiL-Q converging in
   0.42s at N=16 on the *same* basis where LiL-N needed 144s. NiL-N/
   NiL-Q are less exposed because a neural network isn't capacity-limited
   by a fixed truncated Fourier expansion the same way.

4. **`cos_fourier` (full cosine resolution in $x$, unchanged full Fourier
   in $t$) verified end-to-end with real LiL-N reruns at every paper
   size:**

   | $N$ | `fourier` (current) | `cos_fourier` |
   |---|---|---|
   | 8 | 94 iters, 1.5s, converged | 77 iters, 3.9s, converged |
   | 16 | 5,748 iters, 144s, converged (barely) | **125 iters, 3.9s** |
   | 24 | 15,000 iters (capped), 368s, **not converged** (0.101 vs 0.075) | **401 iters, 8.8s**, converged |
   | 32 | not rerun (extrapolated to fail) | **869 iters, 22.5s**, converged (0.0349 vs 0.035) |

**Decision: `experiments/run_bl.py` gains a `GRAVITY_BASIS = 'cos_fourier'`
constant**, used as the default basis for every BL-gravity config this
script builds (CLI `--basis`, left unset by default, now resolves to
`'cos_fourier'` for `--gravity` and `'fourier'` otherwise; an explicit
`--basis` always overrides). `experiments/four_method_tables.py`,
`experiments/residual_band_figures.py`, and
`experiments/validate_pre_hprc.py` all import `GRAVITY_BASIS` from
`run_bl.py` (not duplicated) and use it identically, so every
"real experiment" pathway in this codebase now agrees. Applied to the
*config* (affects all four methods sharing it), not just LiL-N -- a
better representation of the same physics should not depend on which
solver is asked to use it, and the fit-quality numbers above are
solver-independent. `BLConfig.with_gravity()`'s own dataclass default is
**not** touched -- every call site that builds a real experiment config
passes `basis_type` explicitly, so changing the factory's own default
would not have propagated anyway, and leaving it alone keeps ad hoc/
example callers (`examples/run_bl_lilq.py`, `experiments/run_all_dry.py`)
unaffected unless they ask for this basis explicitly.

**This is a methodology decision, not a bug fix** -- `'fourier'` is the
paper's own established default for BL, both variants; this is a
deliberate, documented deviation from that for the gravity case only,
because the evidence shows it removes a stall that otherwise consumes
disproportionate iteration budget (and, at $N \ge 24$, prevents
convergence entirely) for a reason unrelated to the physics or the
gradient (both already verified correct) -- purely a fixed-basis
representation-capacity limit. Non-gravity BL is untouched; it doesn't
show this problem (`exp(-10x)` fits the current basis to near machine
precision already).

**Not done here, worth knowing:** the pre-existing reference results
never converged either (same non-convergent basis, plus the separate
line-search-cap bug on top), so there's no clean "does this match the
published table" comparison available locally -- only the manuscript
itself would say whether BL-gravity LiL-N's published entries are
already asterisked (non-converged) at $N=24$/$32$, which this change may
now turn into converged entries with different (likely lower/better)
final losses than whatever was previously reported.

Regression tests: `tests/test_bl_experiment_runner_config.py` (the
`GRAVITY_BASIS` constant, and `run_bl.py --gravity`'s CLI default
resolution -- verified functionally via a stubbed `main()` run, not
just source inspection, including that an explicit `--basis` still
overrides), plus a `basis_type` assertion added to the existing
viscous-vs-gravity tests in `tests/test_four_method_tables.py` and
`tests/test_residual_band_figures.py`. 198/198 -> 203/203 tests passing.

---

## 2026-09-22 -- Kovasznay GPU solve path (Section 3.2)

**Phase 1, sub-batch 11 -- the last piece of the Component B
instrumentation rollout.** Section 3.2's GPU full-rank solve path,
Kovasznay-only per the spec. This machine has a real CUDA device
(confirmed directly, `torch.cuda.is_available() == True`), so every
piece of this batch was verified against a real GPU run, not skipped or
mocked.

**`problems/kovasznay.py`**: new `config.use_gpu: bool = False` field
(default off, same backward-compatible pattern as Beltrami's). When
True, each outer iteration's solve runs via `_lstsq_gpu_qr` --
`torch.linalg.qr(A, mode='reduced')` + `solve_triangular`, float64 --
chosen over the spec's other listed option
(`torch.linalg.lstsq(driver='gels')`) because the QR factorization
already produces R's diagonal as a byproduct, which the rank-degeneracy
flag needs anyway. No rank-revealing step (a genuine limitation, not an
oversight -- the spec explicitly says one isn't required in this
package; the docstring states what it would take: a pivoted/randomized
QR, since no `torch.linalg` primitive currently exposes column
pivoting, or a GPU SVD, which would reintroduce the same per-iteration
cost problem already documented for Beltrami's `analyze_conditioning`).

Before each GPU solve, `gpu_memory_estimate_bytes(N, P)` ($3 \times 8NP$)
is printed when `verbose=True` -- this is a prospective estimate, not a
new `iterations.csv` column (the schema is fixed since sub-batch 1;
`gpu_mem_peak_bytes`, the *measured* value, already had a column,
unused by every problem until now). After each solve,
`torch.cuda.max_memory_allocated()` is read (peak stats reset
immediately beforehand, so this is the factorization's own footprint,
not accumulated across the whole run) and logged into that column.

Rank-degeneracy flag: $\min_p|R_{pp}|/\max_p|R_{pp}| < 10^{-13}$ triggers
a real CPU `gelsy` solve for that iteration, purely to get a rank
estimate for the log (`num_rank_gelsy` is otherwise left empty on the
GPU path -- an honest "not computed", not a fabricated value). The GPU
iterate itself still drives the quasilinearization forward when this
fires; substituting the CPU result would silently change what "the GPU
run" actually measures, which the spec doesn't ask for. Verified via a
monkeypatch that forces a near-singular R diagonal on one call and
confirms the fallback rank appears in that row's log, without needing a
genuinely ill-conditioned physical config to hit naturally
(`test_degeneracy_flag_triggers_cpu_gelsy_cross_check`).

`_lstsq_cpu_gels` uses the real LAPACK `gels` routine via
`scipy.linalg.lapack.dgels` directly -- scipy's high-level `lstsq`
wrapper only exposes `gelsd`/`gelsy`/`gelss`, not `gels` -- for the
spec's "time both gelsy... and gels" comparison. Verified against
`gelsy` to ~1e-14 on both a synthetic system and a realistic
Kovasznay-scale one (P=48, N=2000) before being trusted.

`verify_gpu_cpu_equivalence(config)`: runs the same config once on each
device and checks `||beta_GPU - beta_CPU||_2/||beta_CPU||_2 <= 1e-8` and
`||R_lin||_h` agreement to six significant figures (implemented as
relative difference $\le 5\times10^{-7}$, the standard meaning of "equal
to six significant figures" -- not a literal string-formatting
comparison). Returns a dict rather than raising on failure itself --
"if it fails, stop and report" is an experiment-script-level decision,
not something a reusable comparison function should hard-code. Run for
real on an actual small Kovasznay config: `beta_rel_diff ~1.2e-15`,
`R_lin` relative difference `~1.2e-16` -- both dramatically inside
tolerance, essentially machine-precision agreement between the two
algorithms/devices.

**`lilq/iteration_log.py`**: `LilQDiagnosticsTracker.step()` extended
with optional `solver_path`/`gpu_mem_peak_bytes` parameters (defaulting
to the CPU-only values every existing caller relied on implicitly --
`"cpu_gelsy"`/`None` -- so this is additive, not a behavior change for
Bratu/Burgers/BL/Beltrami/Darcy, all still CPU-only) and `rank_gelsy`
now accepts `None` (previously `int(rank_gelsy)` would have crashed --
the GPU path's full-rank solve genuinely has no rank to report most of
the time). Verified the existing tracker/instrumentation test suite
still passes unchanged before building anything on top of it.

Verified `config.use_gpu=False` (the default) bit-identical against the
pre-change implementation loaded from git HEAD, same pattern as every
earlier solver change in this log.

198/198 tests passing.

---

## 2026-09-22 -- Four-method tables (Section 3.4), new lilq/four_method_log.py + experiments/four_method_tables.py

**Phase 1, sub-batch 10.** Section 3.4's rerun of NiL-N, NiL-Q, and LiL-N
(LiL-Q already has its own full Section 3.1 log from sub-batches 3-6/9)
across Bratu/Burgers/BL-viscous/BL-gravity, one CSV row per (benchmark,
P, method, seed, device), logging iterations, function evaluations,
wall-clock time, final loss, whether the target was reached, the
stopping reason, and the loss history every 10 iterations.

New `lilq/four_method_log.py`: `FOUR_METHOD_CSV_COLUMNS` schema +
`FourMethodLogger` (same reject-unknown-column, fill-omitted-with-None
contract as `IterationLogger`); `classify_stopping_reason(converged,
iterations_used, iterations_cap, line_searches_used, line_searches_cap)`
-- checks `iteration_cap` before `line_search_cap` on a tie, a genuine
judgment call (the summary dict a completed run returns doesn't preserve
which cap was hit *first* in wall-clock time, only both final counts),
made in the direction this codebase's own prior empirical finding
already points: DECISIONS.md's existing MAX_LINE_SEARCHES entries note
the line-search cap has never actually bound for Bratu in stored
results (iteration cap always binds first); `subsample_loss_history`
takes every 10th recorded row of a `MetricsTracker.to_dict()` (index
stride, not a re-filter -- `record()` is called once per optimizer step
with a contiguous per-call iteration counter, so stride 10 *is* "every
10 iterations", not an approximation) and always keeps the final row so
the last loss is never missing just because it fell off-stride.

New `experiments/four_method_tables.py`. Reuses every P/target-loss/
iteration-and-line-search-budget value directly from each problem's own
`experiments/run_*.py`, same DRY principle as `residual_band_figures.py`
(sub-batch 7) -- including BL's `max_line_searches` staying
**unset**, letting `BLOptConfig` derive it, matching the existing
`test_bl_experiment_runner_config.py` regression guard (an explicit
override previously truncated LiL-N before convergence). NiL-Q's
`iterations_cap` is `opt.max_quasi_iters_nn` (its outer-loop budget),
not `opt.max_iterations`/`total_iterations` -- NiL-Q has no single named
cap on its inner L-BFGS loop, only the outer quasi-iteration count and
the global line-search count -- confirmed directly against
`lilq.solvers.solve_nil_q`'s actual loop structure, not assumed from
NiL-N's shape; verified with a real run that `iterations_cap` and
`total_iterations` are genuinely different numbers
(`test_run_and_log_nil_q_uses_quasi_iter_cap_not_total_iterations`).
Seeds 0/1/2 for NiL-N/NiL-Q; LiL-N runs once (`seed` logged as empty),
per the spec's own exemption (same reasoning as `lilq.multiseed`).
Every benchmark's *largest* P also gets an additional CPU run alongside
the GPU one (this machine has a real CUDA device, confirmed directly,
not assumed) -- smaller sizes run on GPU only, matching "as in the
paper" plus the one-CPU-comparison-size requirement.

`--quick` (1 size, 1 seed, tiny iteration/line-search caps, real
tolerance `R_tol` left untouched so the run genuinely exercises "hit a
cap" rather than trivially converging) verified end-to-end for real
across all four problems -- 24 rows, ~9s total, CPU vs. GPU losses
matching to ~10 significant figures (real float non-determinism between
devices, not a bug, consistent with the spec's own GPU/CPU-equivalence
framing elsewhere being "six significant figures", not exact).

**The full (non-`--quick`) sweep was not run in this batch.** Unlike
`residual_band_figures.py`'s LiL-Q reruns (direct linear solves, cheap
even at the paper's largest sizes), this is real L-BFGS training with
iteration caps up to 10,000-20,000, at up to 3 seeds, across ~15
(benchmark, P) combinations, plus a duplicate CPU pass for the largest
size per benchmark -- a substantially larger compute commitment,
closer in kind to Component A's baseline search (which the spec itself
says takes "About 19 GPU-hours per family" and is explicitly not
something to run without deliberate intent). Flagged to the user rather
than launched automatically.

185/185 tests passing.

---

## 2026-09-22 -- run.json retrofitted onto Bratu/Burgers/BL/Kovasznay

**Phase 1, sub-batch 9.** Sub-batch 6 built `lilq/run_metadata.py` and
wired `run.json` into Beltrami/Darcy only, deliberately excluding the
other four problems and flagging the retrofit as separate, unscoped
work. This closes that out: `run_json_path` (optional, requires
`iteration_logger`, raises `ValueError` otherwise -- same contract as
Beltrami/Darcy) added to `problems.bratu.run_lil_q`,
`problems.burgers.run_lil_q`, `problems.buckley_leverett.run_lil_q`
(covers both viscous and gravity), and `problems.kovasznay.solve_kovasznay`.

Field values are genuinely derived per problem, not copy-pasted with the
names changed:

- **`initial_coefficients`** actually differs by problem, checked
  against each `initial_guess`/`_ic_no_gravity` function's real source
  rather than assumed: Bratu and Burgers are `"zero"` (confirmed
  `initial_guess` returns `zeros_like` unconditionally in both); BL is
  `"zero"` for gravity but `"fitted initial profile (least-squares
  pretrain of exp(-10*x))"` for viscous -- `BLPhysics.initial_guess`
  dispatches on `self._has_gravity`, and the non-gravity branch returns
  `exp(-10*x)`, not zero. This is exactly the spec's own callout
  ("zero, or the fitted initial profile for viscous Buckley-Leverett")
  verified against the actual code, not taken on faith; locked in by
  `test_run_json_initial_coefficients_distinguishes_viscous_and_gravity`.
  Kovasznay is `"zero"` (no pretraining step exists at all --
  `theta_u`/`theta_v`/`theta_p` are literally `np.zeros(...)`).
- **`N_composition`**/**`row_weights`** match each problem's actual row
  blocks: Bratu (pde, bc), Burgers/BL (pde, ic, bc_left, bc_right),
  Kovasznay (x/y-momentum, continuity, bc_u, bc_v, pressure_pin) --
  reusing the exact same weighted-block structure each problem's
  `_make_lil_q_system_fn`/assembly loop already uses (confirmed
  directly, not re-derived independently), so `N_total` sums to exactly
  what each problem's `A_stacked`/`A_sys` actually has.
- **`collocation_construction`** reports `"random-tensor"` for Bratu/
  Burgers/BL (all three pass `sampling='random'` through
  `generate_collocation_points_2d`, which places points via
  `np.random.uniform`) and `"equispaced tensor grid"` for Kovasznay
  (`_generate_collocation` calls `np.random.seed` but actually builds
  points via `np.linspace`/`meshgrid` -- the seed call is vestigial for
  this problem, confirmed by re-reading the function rather than
  assumed from its name).
- **`stopping_reason`** derives from each problem's own convergence
  signal: Bratu/Burgers/BL from `summary['converged']` (already computed
  by the shared `solve_lil_q`); Kovasznay has no such field in its
  return dict, so this reads `history['coeff_change'][-1] < config.tol`
  directly, matching `solve_kovasznay`'s own loop-exit condition exactly.

Verified bit-identical (two calls without `run_json_path`, matching the
established pattern) for all four; each also smoke-tested with a real
small solve and its `run.json` inspected by hand (N_total/P_total sums
checked against `N_composition`/`P_composition`, BL's viscous vs.
gravity `initial_coefficients` value both printed and confirmed
correct) before writing the automated tests.

164/164 tests passing.

---

## 2026-09-22 -- Multi-seed harness wired into run_bratu.py/run_burgers.py/run_bl.py

**Phase 1, sub-batch 8.** `lilq.multiseed.run_multiseed` was built (and
fully unit-tested) back in Phase 1 batch 2, but deliberately left
unwired into any experiment script at the time -- a decision the user
explicitly flagged and asked not to be forgotten. This closes that out,
scoped narrowly to *wiring the harness in* (Section 2/3.4's "seeds 0, 1,
2 for NiL-N and NiL-Q"), not the full Section 3.4 `four_method_tables.csv`
logging apparatus (stopping reason, function-evaluation counts, loss
history every 10 iterations) -- that remains separate, unscoped work.

New `experiments.exp_utils.run_stochastic_with_seeds(runner, config, opt,
seeds, device, verbose)`: with `seeds` falsy, calls `runner` once exactly
as before (unchanged default behavior, verified bit-identical against a
real Bratu NiL-N run at the same seed); with `seeds` given, runs
`lilq.multiseed.run_multiseed` across all of them and returns the
**median-`final_loss`-seed's own** `(model, metrics, summary)` tuple --
not an average of three trained networks, which has no principled
meaning -- with `summary` additionally carrying the full
`multiseed_aggregate` (median/min/max per field, convergence rate across
all seeds, from `lilq.multiseed.aggregate_summaries`), `multiseed_seeds`,
and `multiseed_representative_seed`. This keeps the *shape* of what every
downstream consumer (checkpoint saving, solution-field plotting,
`save_summary_json`) already expects unchanged, so multi-seed mode
slots into the existing single-run pipeline without touching it.

Wired into all three scripts' `run_experiment_for_N` (Bratu, Burgers,
BL -- both viscous and gravity share BL's one `run_experiment_for_N`):
a new `seeds=None` parameter, threaded only into each script's non-LiL
(NiL-N/NiL-Q) branch via `run_stochastic_with_seeds`; the LiL-N/LiL-Q
branch is untouched and never goes through it, matching
`lilq.multiseed`'s own documented exemption (deterministic from zero, no
random initialization to average over -- confirmed this reasoning
still holds, not just asserted). Each script gained a `--seeds` CLI flag
(e.g. `--seeds 0 1 2`); omitted, every method runs exactly as before this
change -- verified bit-identical against a real Bratu NiL-N run, and
locked in by a regression test that would fail if a future edit routed
the LiL branch through `run_stochastic_with_seeds` by mistake or dropped
it from the NiL branch. `seeds` is also recorded in each script's
`*_master_results.json` `config_info` for provenance.

Verified with a real (not mocked) 3-seed Bratu NiL-N run
(`run_stochastic_with_seeds` called directly against the actual
`run_nil_n`): all three seeds genuinely ran, the representative seed
selected was the one whose `final_loss` was the true median of the
three, and the aggregate's median/min/max matched a hand check.

**Not done here, deliberately out of scope**: the four-method-table
CSV/stopping-reason/function-eval-count logging Section 3.4 also asks
for; Kovasznay/Beltrami/Darcy don't have NiL-N/NiL-Q at all (Kovasznay
and Beltrami are LiL-Q only per their own module docstrings, Darcy's
`DarcyPINN`/`run_nil_n_darcy` is a separate, still-stubbed path per
earlier DECISIONS.md entries) so they're untouched by this batch, not
silently included or silently skipped -- there was nothing for this
harness to wire into there.

140/140 -> 156/156 tests passing.

---

## 2026-09-22 -- Residual-band figures (Section 3.5), new experiments/residual_band_figures.py

**Phase 1, sub-batch 7 of the iterations.csv work.** The last piece of
Component B that consumes the instrumentation built in sub-batches 3-6
rather than adding more of it: Section 3.5 asks for four figures
comparing $\|\mathbf{R}_{\mathrm{lin}}^{(k)}\|_h$ and
$\|\mathbf{R}^{(k+1)}\|_h$ against $k$, one panel per $P$, for Bratu,
Burgers, and both Buckley-Leverett variants, with the y-axis correctly
labeled $\|\cdot\|_h$ ("the present figures say MSE, which is wrong" --
moot here since the repository had no such figures at all, correct or
not, to begin with).

New `experiments/residual_band_figures.py`. Design choices:

- **Every P/target-loss/quasi-iter-budget value is imported directly**
  from that problem's own `experiments/run_*.py` (`DEFAULT_N_VALUES`,
  `TARGET_LOSSES`, `MAX_QUASI_ITERS`, etc.) rather than duplicated as
  separate constants -- guarantees this script uses the exact same
  "paper settings" (Section 3.3) already established elsewhere in this
  codebase, with no risk of silently drifting out of sync with them.
  `pretrain_epochs` is deliberately *not* imported from any of them:
  confirmed by re-reading each problem's `run_lil_q` that the shared
  `pretrain_lil` step (used identically by all three) is a least-squares
  fit, not an epoch-based optimizer, so that config value has no effect
  on the LiL-Q path this script exercises.
- $\chi_k$ goes in **a second row of panels**, not a secondary axis --
  the spec explicitly offers both; a secondary axis was rejected because
  $\chi_k$'s own dynamic range (seen directly in the real reruns below:
  span of 15+ orders of magnitude within a single BL-gravity P) needs
  its own log-scale axis, and forcing it to share space with two
  already-log-scale residual curves would be unreadable.
  `test_plot_residual_bands_produces_pdf_and_png` covers this indirectly
  via a real run; the panel layout itself was verified by eye against
  the actual PDFs (see below) before committing, not merely inferred
  from the code.
- Each (problem, $P$) run's full `iterations.csv` is saved alongside the
  figure -- literally "the CSV behind each panel" the spec asks for,
  reusing `IterationLogger.to_csv` rather than inventing a
  plot-data-only format; a reader gets the complete Section 3.1 row set
  for that run, not just the four columns the figure itself plots.
- `--quick` flag (first 2 $P$ per problem) for fast iteration/testing
  without committing to the full paper-scale sweep; `main()`'s default
  (no flag) is the real full sweep matching Section 3.3 exactly.

**Verified against real output, not just "the code runs":** ran the
full (non-quick) sweep for real -- all 4 figures + 15 CSVs
(3+5+4+4 = 16 total (problem, $P$) reruns) generated in well under a
minute total (LiL-Q's direct-solve-per-iteration cost stays cheap even
at $P=1024$; nothing here resembles Beltrami's cost profile). Visually
inspected all four PDFs: axis labels, log scaling, and the two-curve
comparison all match the spec; Bratu/Burgers converge in as few as 2-4
iterations at their tight paper tolerances (consistent with LiL-Q's
already-documented fast convergence elsewhere in this project, not a
bug); Buckley-Leverett (both variants) shows richer 6-10-iteration
trajectories with a visible transient bump in $\|\mathbf{R}_{\mathrm{lin}}\|_h$
before it settles, which is real algorithm behavior on the more
nonlinear problem, not a plotting artifact.

**Not done here, deliberately out of scope**: the generated
`results/residual_band_figures/` output itself is not committed
(`results/` is gitignored, matching this repository's existing
convention of tracking scripts, not their generated artifacts, with
`reference_results/` the sole documented exception). Re-running this
script is how a reader reproduces the figures, not a stored copy in git.

140/140 tests passing.

---

## 2026-09-22 -- Beltrami and Darcy wired to Section 3.1 instrumentation; run.json added

**Phase 1, sub-batch 6 of the iterations.csv work** -- the last two
problems, plus the "once per run" `run.json` metadata file
(Section 3.1's own list, separate from `iterations.csv`'s per-iteration
columns) that Sections 3.3 and 6 require alongside it but which no
problem had until now.

**Beltrami**: same self-contained-loop situation as Kovasznay (sub-batch
5) -- `solve_beltrami` never calls `solve_lil_q`, so this manually drives
a `LilQDiagnosticsTracker` again. New `_make_beltrami_nonlinear_loss_fn`/
`_make_beltrami_residual_vector_fn`, generalizing the one-scalar-per-block
convention to Beltrami's 26 row-blocks (momentum x3, continuity, BC-u/v/w
x6 faces, IC-u/v/w, pressure pin) -- same "independently re-derived, not
shared code with the assembly loop" discipline as every prior residual-
vector function, so check B2 is a real cross-check (verified `rel_err`
down to exact `0.0` on one real run). Interior-row unweighting is
conditional on `lambda_mom == lambda_cont`, same reasoning and same
guard-with-regression-test discipline as Kovasznay. `iteration_logger` is
CPU-only (`config.use_gpu=False`) -- raises `NotImplementedError`
otherwise, since the GPU path uses `torch.linalg.lstsq(driver='gelsd')`,
not `gelsy`, and a GPU instrumentation path is Section 3.2's concern,
explicitly Kovasznay-only in the spec. At the manuscript's own Beltrami
scale (P_total=7,984, confirmed by direct calculation:
`3*6**4 + 8**4 == 7984`), the tracker automatically uses pivoted-QR at
the final iterate only (never a full per-iteration SVD) purely because
P_total exceeds `DEFAULT_SVD_CONDITIONING_THRESHOLD` -- this is Section
3.1 item 8's Beltrami-specific requirement, already satisfied by the
generic tracker design from sub-batch 1 with no Beltrami-specific code
needed; locked in by `test_large_P_uses_pivoted_qr_at_final_iterate_only`.
Also made the CPU `_lstsq` branch's `cond=EPS_MACH` explicit (was
`cond=None`, same LAPACK `gelsy` RCOND=-1 convention as every earlier
instance of this change) to capture `rank_gelsy`, which the original code
discarded -- verified bit-identical against the pre-change implementation
loaded from git HEAD.

**Darcy**: a genuinely different case from every other problem in this
codebase -- `solve_lilq_darcy`'s system (Darcy-x, Darcy-y, continuity) is
**linear** in h_tilde*/u*/v*, so there is no Bellman-Kalaba
quasilinearization loop at all, just one direct `lstsq` solve. This
produces exactly one logged row (`k=1`) rather than driving an iteration
loop. Consequences, each locked in by
`test_single_row_reflects_linear_system_structure`: `order_obs` is NaN
and `stall_flag` is False (no k-1 history, same degenerate case every
other problem's first row already exercises); `chi` evaluates to exactly
`0.0`, not NaN -- because the system is linear, the nonlinear residual
and the linearized residual are literally the same operator
(`A @ beta - b`), so `compute_residual_vector_fn` needed no separate
formula, and a chi of 0 is the mathematically correct statement that
there is no linearization error for a linear problem; `norm_R_interior`
equals `norm_R_h` exactly, because Darcy's boundary conditions are
satisfied exactly by construction (the lifting function and augmented
bases bake them into the basis functions themselves -- see the module
docstring), so there is no separate BC row block and *every* row is a
PDE/interior row (`n_interior_rows = A.shape[0]`, `interior_weight=1.0`).
Darcy also has no `lambda_pde`/`lambda_bc`-style row-weighting scheme at
all (the only row scaling is the `sqrt(K*)` physics normalization,
applied per-row rather than as a single block scalar) -- `run.json`'s
`row_weights` field says this explicitly rather than forcing it into the
other problems' single-scalar-per-block shape. `iteration_logger` is only
supported for `config.solver_method == 'qr'` (the `gelsy` driver) --
raises `NotImplementedError` for `'lstsq'`, which calls
`numpy.linalg.lstsq` (a different driver; the schema's `num_rank_gelsy`
column specifically means the scipy `gelsy` rank). Also made the `qr`
branch's `cond=EPS_MACH` explicit to capture rank, same pattern, verified
bit-identical.

**`lilq/run_metadata.py` (new module)**: `run.json` schema/writer for
Section 3.1's "once per run" metadata list (N/P composition, row
weights, collocation construction, basis description, initial
coefficients, solver driver/rcond, the stopping rule actually used and
K_max, stopping reason, first stall iteration, device/thread count).
Unlike `iterations.csv` (one fixed column schema every problem fills in
identically), every problem's row/field composition genuinely differs
(Darcy's 3 unweighted blocks vs. Beltrami's 26 lambda-weighted ones), so
`N_composition`/`P_composition`/`basis_description`/`row_weights` are
free-form dicts rather than fixed columns -- only the top-level field
*names* are fixed (`build_run_metadata` rejects an unrecognized one, same
"typo should fail loudly" discipline as `IterationLogger.record`).
`first_stall_iteration(rows)` scans an `IterationLogger.rows` list for
the first `stall_flag=True` (or `None` if the run never stalled),
reusable by any problem. Wired into `solve_beltrami`/`solve_lilq_darcy`
via a new optional `run_json_path` parameter, requiring `iteration_logger`
be given alongside it (raises `ValueError` otherwise) since
`first_stall_iteration` needs the logged rows. `thread_count` reads
`OMP_NUM_THREADS` via the existing `lilq.provenance.capture_blas_thread_env`,
falling back to `os.cpu_count()` (not `1`) when unset -- an unset BLAS
thread env var means "use every core available", and reporting `1` would
have been actively wrong, not just imprecise; caught and fixed before
committing, not left as a plausible-looking bug.

**Not done here, out of scope, flagged rather than silently assumed**:
Bratu/Burgers/BL/Kovasznay (sub-batches 3-5) do **not** yet have
`run.json` wired in -- this sub-batch was explicitly scoped to
"Beltrami/Darcy + run.json" by the user, and retrofitting the other four
problems is a separate decision, not assumed as included here. Whether
`experiments/run_*.py` should be changed to always produce `run.json`
alongside `iterations.csv` for real experiment runs is also undecided,
same as the equivalent `iterations.csv` question flagged in sub-batch 3.

123/123 -> 134/134 tests passing.

---

## 2026-09-22 -- Kovasznay wired to Section 3.1 instrumentation (own solver, manually driven)

**Phase 1, sub-batch 5 of the iterations.csv work** -- the Kovasznay
follow-up flagged as out-of-scope for sub-batch 4. Unlike Bratu/Burgers/
BL, `problems/kovasznay.py`'s `solve_kovasznay` never calls
`lilq.solvers.solve_lil_q`; it is a self-contained three-field
(u, v, p) quasilinearization loop with its own hand-rolled `history`
dict and its own `rel_delta`-based convergence check. Wiring it required
manually driving a `LilQDiagnosticsTracker` inside that loop rather than
just adding parameters to a thin `run_lil_q` wrapper.

New pieces:

- `_make_kovasznay_nonlinear_loss_fn` / `_make_kovasznay_residual_vector_fn`
  (both new -- Kovasznay had no pre-existing loss/residual helpers to
  extend): the scalar-MSE and weighted-vector forms of the same total
  residual, generalized to Kovasznay's 12 row-blocks (x-momentum,
  y-momentum, continuity, BC-u/BC-v for 4 edges, pressure pin) with the
  same one-scalar-per-block weighting (`w_mom=sqrt(lambda_mom/n_pde)`,
  `w_cont=sqrt(lambda_cont/n_pde)`, `w_bc=sqrt(lambda_bc/n_edge)` per
  edge, `w_pin=sqrt(lambda_bc)` for the single pin row -- confirmed by
  direct derivation that `norm(vector)**2 == total` exactly). Each
  function independently re-derives the raw nonlinear residuals rather
  than sharing code with the assembly loop or with each other, so check
  B2 is a real cross-check.
- `solve_kovasznay` gained the same optional `iteration_logger` parameter
  (default `None`, `history` and all existing behavior unchanged when
  omitted -- verified bit-identical against the pre-change implementation,
  loaded from git HEAD and run side-by-side, not just asserted).
- Split `t_assemble_s`/`t_solve_s` timing via `time.perf_counter()`
  around the existing `A_sys`/`b_sys` build and `lstsq` call respectively
  (additive -- the pre-existing `time.time()`-based combined `dt` and
  `history['solve_time']` are untouched). Made the `lstsq` call's `cond`
  explicit (`cond=EPS_MACH`, same as the `solve_lil_q` change earlier in
  this log) to capture `rank_gelsy`, which the original code discarded
  entirely (`...lstsq(...)[0]`) -- verified bit-identical before/after,
  same LAPACK `gelsy` RCOND=-1 convention as before.

**Interior-row unweighting is conditional, not universal.** Kovasznay's
leading (PDE) rows are actually two sub-blocks weighted independently --
momentum (`w_mom`, 2*n_pde rows) and continuity (`w_cont`, n_pde rows) --
which only collapse to the tracker's required single leading scalar
weight when `lambda_mom == lambda_cont` (true for `KovasznayConfig`'s
defaults, and for every config touched so far, but not guaranteed in
general). `solve_kovasznay` checks this explicitly and only passes
`n_interior_rows`/`interior_weight` to the tracker when it holds; falls
back to the tracker's existing documented NaN behavior otherwise --
locked in by `test_interior_norms_nan_when_lambda_mom_and_cont_differ`
in the new `tests/test_kovasznay_instrumentation.py`, not left as an
unverified assumption.

Check B2 verified against a real solve (`rel_err ~1e-16`, both via the
automated test and manually against the actual returned coefficients).
Manually inspected a real-scale `iterations.csv` (default config:
Re=40, chebyshev N_x=N_y=15, P_total=675) -- 7 iterations to
convergence, `stall_flag` correctly latching `True` once at the
round-off floor, `num_rank_svd == num_rank_gelsy == P_total` throughout,
`chi` decreasing then noisy at the floor -- consistent with the pattern
already seen on Bratu.

Not done here, out of scope: `eps_u`/`eps_v`/`eps_p`/`eps_p_meanfree`
(per-iteration test error against the known Kovasznay exact solution)
are left unpopulated, same as Bratu/Burgers/BL -- `solve_kovasznay`
already computes final-iterate `rel_l2_u/v/p` once at the end, but
wiring per-iteration error columns (and deciding what `eps_p_meanfree`
should mean given the pressure pin, rather than a true mean-free
projection) is a separate piece of work, not assumed as part of this
batch.

108/108 -> 112/112 tests passing.

---

## 2026-09-22 -- Burgers and Buckley-Leverett (viscous + gravity) wired to Section 3.1 instrumentation

**Phase 1, sub-batch 4 of the iterations.csv work.** Rolled out the exact
pattern sub-batch 3 proved on Bratu to the two other problems that share
`lilq.solvers.solve_lil_q`:

- `problems/burgers.py`: `run_lil_q` gained the same optional
  `iteration_logger` parameter, plus a new `_make_lil_residual_vector_fn`
  (vector form of `_make_lil_nonlinear_loss_fn`, stacked
  PDE-then-IC-then-BC-left-then-BC-right, matching
  `_make_lil_q_system_fn`'s exact weighting). `n_interior_rows=n_pde`,
  `interior_weight=sqrt(lambda_pde/n_pde)` -- confirmed by direct
  derivation that the weighted vector's squared norm equals `total_loss`
  even though the BC block is itself split across two sub-blocks
  (`bc_left`/`bc_right`) with independently-computed weights
  (`w_bl=sqrt(lb/n_bc_l)`, `w_br=sqrt(lb/n_bc_r)`) rather than one shared
  scalar -- summing their squared contributions still reduces to
  `lb*(mean_left + mean_right)`, matching `compute_loss`'s `bc` term
  exactly.
- `problems/buckley_leverett.py`: same pattern, covering **both**
  configurations (`BLConfig()` viscous and `BLConfig.with_gravity()`)
  since they share one `run_lil_q` -- gravity vs. viscous is fully
  internal to `physics.flux`/`flux_derivative`'s dispatch on `config.N_g`,
  invisible to the instrumentation wiring. The residual-vector function
  uses the same detached `physics.flux_derivative` the existing
  `_make_lil_nonlinear_loss_fn` already used (a forward-only evaluation
  for logging, not a gradient path) -- not the graph-preserving
  `flux_derivative_differentiable` needed only for LiL-N's `.backward()`
  (see the LiL-N gradient fix entry further down this log). BL's BC
  targets are non-zero (`physics.bc_left`/`bc_right`, unlike Bratu's/
  Burgers' homogeneous Dirichlet BCs), so the residual vector subtracts
  them explicitly, matching `_make_lil_q_system_fn`'s `b_stacked`.

Both are backward-compatible (bit-identical coefficients/summary with
`iteration_logger=None`, the default) and both pass check B2
(`test_check_b2_*` in the new `tests/test_burgers_instrumentation.py` /
`tests/test_bl_instrumentation.py`, same independent-reconstruction-via-
public-API method as Bratu's check) at `rel_err < 1e-10`. 108/108 tests
passing.

**Kovasznay deliberately excluded from this batch, not silently
dropped.** Unlike Bratu/Burgers/BL, `problems/kovasznay.py`'s
`solve_kovasznay` is a wholly self-contained quasilinearization loop --
it does not call `lilq.solvers.solve_lil_q` at all, has no
`_make_lil_q_system_fn`/`_make_lil_nonlinear_loss_fn`-style helpers to
reuse, and already computes its own condition number and test errors
(`rel_l2_u/v/p`) inline every iteration via a hand-rolled `history` dict
rather than `IterationLogger`. Wiring it to the shared Section 3.1 schema
means manually replicating the tracker-calling pattern inside that loop
(three coupled fields stacked into one system, `eps_p_meanfree` needing a
real decision for a pressure field pinned at one point rather than the
scalar problems' single-field error columns) -- structurally different,
larger work than the three pattern-repeats above. Flagging this now
rather than assuming it belongs in "sub-batch 4" as originally scoped;
proposed as its own follow-up sub-batch.

---

## 2026-09-22 -- Bratu wired end-to-end to Section 3.1 instrumentation; check B2 passes

**Phase 1, sub-batch 3 of the iterations.csv work ("proof of concept":
wire one real problem all the way through and verify before rolling out
further).** Two parts:

1. `LilQDiagnosticsTracker`/`solve_lil_q` extended with `n_interior_rows`/
   `interior_weight` constructor/call parameters to actually compute
   `norm_R_interior`/`norm_Rlin_interior` (sub-batch 2 left these
   permanently `NaN`, documented as deferred). Both were `NaN`-by-default
   and additive, so this needed no new test of the "does this break
   anything" kind beyond the two new interior-row-specific tests added to
   `tests/test_lil_q_diagnostics_tracker.py`.
2. `problems/bratu.py`'s `run_lil_q` gained an optional `iteration_logger`
   parameter (default `None`, existing behavior unchanged when omitted --
   confirmed bit-identical coefficients/summary with and without it in
   `tests/test_bratu_instrumentation.py`). When given, it builds a new
   `_make_lil_residual_vector_fn` (the vector form of
   `_make_lil_nonlinear_loss_fn` -- same weighted interior-then-boundary
   stacking as `_make_lil_q_system_fn`'s `A_stacked`/`b_stacked`, verified
   by construction: `norm(vector)**2 == total_loss`) and passes
   `n_interior_rows=n_pde`, `interior_weight=sqrt(lambda_pde/n_pde)`
   through to `solve_lil_q`, matching the one-scalar-per-block convention
   confirmed directly in Bratu's own `assemble_system_fn` (documented in
   `lilq/iteration_log.py`'s `LilQDiagnosticsTracker` docstring).

**Check B2** (Computational_Package_1_v2.md Section 3.1: the logged
$\|\mathbf{R}^{(k)}\|_h$ must match the nonlinear operator evaluated
directly at the collocation points, to $10^{-10}$ relative) implemented
as an automated test
(`test_check_b2_residual_identity_against_direct_evaluation`), run
against a real (not synthetic) Bratu solve: reconstructs
`A_u`/`A_uxx`/`A_uyy`/`A_bc` from scratch via the public
`create_basis_2d`/`generate_collocation_points_2d`/`basis.evaluate`/
`basis.derivative` API (same config/seed as `run_lil_q`'s own internal
setup -> deterministic, same collocation points -- confirmed
`generate_collocation_points_2d` reseeds `np.random` internally
regardless of prior RNG state consumed during pretraining), independent
of any of `problems.bratu`'s private helper functions. Passed at
`rel_err < 1e-10` (this codebase's own float64 near-machine-precision
scale, not a loosened tolerance).

Manually inspected two real `iterations.csv` outputs (not committed --
scratch verification, not fixtures) to sanity-check the full 30-column
row at scale: a P=100 Bratu solve converging in 1 iteration under the
default `R_tol=1e-4` (matches the P=100 `final_loss` value already
recorded in `tests/test_solve_lil_q_instrumentation.py`'s bit-identical
check), and the same problem forced to run 25 iterations at a much
tighter `R_tol=1e-12` past its actual round-off floor -- `stall_flag`
correctly latches `True` once `chi`/`norm_Rlin_h` stop moving, and
`order_obs` oscillates (sign flips, occasional large magnitudes) once in
that floor regime, which is the expected behavior of a quadratic-rate
estimator applied to noise rather than a bug.

Not yet done, deliberately out of scope for this batch (per the
established "one step at a time" discipline): rolling this same pattern
out to Burgers/BL-viscous/BL-gravity/Kovasznay (sub-batch 4), and
deciding whether `experiments/run_bratu.py` itself should be changed to
always produce `iterations.csv` for real experiment runs -- that changes
a script's default output and is flagged here rather than assumed, the
same way the multi-seed harness's non-wiring was flagged rather than
silently deferred.

---

## 2026-09-22 -- solve_lil_q's lstsq call: cond=None made explicit as cond=EPS_MACH

**Phase 1, sub-batch 2 of the iterations.csv work.** While wiring the
new `rcond` log column, noticed `solve_lil_q`'s `scipy.linalg.lstsq`
call never passed `cond` explicitly (relying on scipy's `cond=None`
default). Per LAPACK's own `gelsy` convention, `cond=None` maps to
`RCOND=-1`, which means "use machine precision" -- i.e. already
numerically identical to explicitly passing `cond=EPS_MACH`. Verified
directly before changing anything: ran the same `lstsq` call both ways
on a random matrix and confirmed bit-identical output
(`np.array_equal(x1, x2) == True`, max diff `0.0`). Made explicit so the
logged `rcond` value matches what the code actually does rather than
relying on an unstated LAPACK convention -- a documentation/clarity
change, confirmed not a numeric one.

---

## 2026-09-22 -- BLAS thread counts now actually set, not just recorded

**Phase 1, batch 2 follow-up.** The provenance-capture entry below
noted this as a "not yet acted on" gap -- correctly challenged as having
no real reason to wait for a later phase, so closed out the same day.

`lilq/blas_threads.py`: sets `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/
`MKL_NUM_THREADS` (all three, since which one actually governs depends on
which BLAS backend numpy/scipy link against -- setting the irrelevant
ones is harmless) as its own import-time side effect -- the one place in
this codebase where that pattern is the *correct* choice rather than the
antipattern fixed elsewhere in this log: there is no non-environment-
variable way to configure a native BLAS library's thread pool before it
loads, and BLAS reads these at load time, not dynamically. Default value:
`SLURM_CPUS_PER_TASK` when running under sbatch/salloc (correctly matches
the actual allocation rather than the whole node's core count on shared
HPRC nodes), else every logical core on the machine. Never overrides a
value the environment already set (`os.environ.setdefault`, not
assignment) -- an explicit shell/job-script choice always wins.

Because of the load-time requirement, `import lilq.blas_threads` has to
be the first import in every experiment script's entry point, before
`import numpy`/`import scipy` and before any `from lilq...`/
`from problems...` that would pull numpy in transitively. Wired into all
8 real experiment scripts at exactly that position (one script,
`run_burgers_basis_comparison.py`, had numpy imported *before* its own
`sys.path` setup -- reordered so blas_threads and numpy both come after).

Verified end-to-end, tying both provenance-capture pieces together: ran
`run_kovasznay.py` with all three variables explicitly unset in the
calling shell, and confirmed the resulting `hardware.json` shows them all
set to this machine's core count (24) -- the two mechanisms working
together exactly as intended, not just independently unit-tested.

---

## 2026-09-22 -- Provenance capture (hardware.json/environment.txt) and multi-seed harness added

**Phase 1, batch 2.** Two new, independent, tested building blocks
required by Computational_Package_1_v2.md Section 2:

**`lilq/provenance.py`** -- captures everything Section 2 asks for:
CPU/GPU info (`nvidia-smi` for GPU name/driver/memory, `/proc/cpuinfo` on
Linux or `platform.processor()` elsewhere for CPU model), the
`OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS` environment
variables actually in effect, numpy/scipy/torch versions, verbatim
`numpy.show_config()`/`scipy.show_config()` text, and the git commit hash
+ branch + any uncommitted diff. Every capture function degrades to
`None`/`"available": False` on a missing tool rather than raising --
provenance capture must never be why a multi-hour run crashes.

This directly retires the "which run/code/machine produced this number"
class of question that most of the earlier Q1/Q2/Q5/Q6 investigation was
spent answering after the fact (Codebase_v3_Proposal.md S2.5). Confirmed
live: the first real capture on this machine shows
`blas_thread_env: {OMP_NUM_THREADS: null, OPENBLAS_NUM_THREADS: null,
MKL_NUM_THREADS: null}` -- directly, immediately visible confirmation of
Q5's finding (no thread-pinning is set anywhere), instead of something
that took code-reading to establish.

Wired into all 8 real experiment scripts (`run_bratu.py`, `run_burgers.py`,
`run_bl.py`, `run_kovasznay.py`, `run_elasticity.py`, `run_beltrami.py`,
`run_darcy.py`, `run_burgers_basis_comparison.py`) via a new
`save_run_provenance()` helper in `exp_utils.py`, called once per script
invocation right alongside the existing `save_master_results()` call --
not `run_all_dry.py`, which is a fast pipeline smoke test, not a real
timed run. Verified end-to-end: a real Kovasznay run now writes
`hardware.json`/`environment.txt` into its results directory automatically.

**Note:** the spec says these thread-count variables must be *set*, not
just recorded -- this module only ever reported what was already in
effect. See the "BLAS thread counts now actually set" entry above
(newer, listed first) for `lilq/blas_threads.py`, which closes that gap.

**`lilq/multiseed.py`** -- implements the spec's "every stochastic method
runs at seeds {0,1,2} (Component B) / {0-4} (Component A), report
median/min/max, never a single run" requirement. `run_multiseed(runner,
config, seeds, *args, **kwargs)` calls a `run_nil_n`/`run_nil_q`-style
function once per seed via `dataclasses.replace` (never mutates the
config passed in), collects each run's summary dict (always the last
element of the returned tuple, true for every `run_*` function in
`problems/*.py`), and aggregates numeric fields into median/min/max plus
a convergence *rate* for the boolean `converged` field (a median of
booleans isn't meaningful; a rate is).

Deliberately scoped to NiL-N/NiL-Q only -- LiL-N/LiL-Q have no random
initialization of their own (coefficients come from a deterministic
least-squares pretrain fit) and the spec explicitly exempts them
("LiL-N from zero is deterministic; one run", Section 3.4); sweeping
seeds for them would only vary the collocation set, which the spec asks
to keep fixed at seed 42 instead. The utility itself is runner-agnostic
and doesn't special-case this -- it's a caller decision which methods to
sweep.

**Not yet wired into the existing experiment scripts.** Wiring this into
`run_bratu.py`/`run_burgers.py`/`run_bl.py`'s NiL-N/NiL-Q calls would
meaningfully change those scripts' output format and roughly triple their
NiL-method runtime -- a bigger, more disruptive change than provenance
capture's "add two files, nothing else changes." Since the real target
for this requirement is Section 3.4's instrumented reruns (which will
restructure these scripts substantially anyway -- the `iterations.csv`
logger, stall detection, etc.), wiring it in now and restructuring again
later would be duplicate work. Verified instead via a real integration
test: three actual seeds against Bratu's `run_nil_n` at a tiny size,
confirming genuinely different results per seed (final loss 0.31 / 0.25 /
0.063) and correct aggregation.

---

## 2026-09-22 -- torch.set_default_dtype() import-time side effect removed

**Phase 1, batch 1 (second half).** `lilq/solvers.py` used to call
`torch.set_default_dtype(torch.float64)` at module import time -- a
process-wide mutation that silently made every later `nn.Module`
construction anywhere in the process default to float64, regardless of
which file did the constructing, based on import order rather than an
explicit choice. Same class of problem as `set_seed`'s old unconditional
CUDA touching (previous entries): a shared setup step mutating global
state instead of taking explicit configuration -- and, per
`Codebase_v3_Proposal.md` S3, the two were always meant to be fixed
together.

**Fix:** `MLP` (`lilq/nn.py`) now takes its own `dtype: torch.dtype =
torch.float64` parameter, passed directly to each `nn.Linear(...)`
construction. The default preserves every current NiL-N/NiL-Q call
site's existing behavior with zero call-site changes needed (Bratu,
Burgers, and BL all construct `MLP(...)` with no explicit dtype and
correctly keep getting float64). The `torch.set_default_dtype` call
itself was deleted from `lilq/solvers.py`.

Audited every bare (no explicit dtype) `torch.tensor`/`linspace`/`zeros`/
`full`/`empty` construction across `problems/`, `lilq/`, and
`experiments/` (grep, cross-checked against multi-line calls to avoid the
false negatives a naive single-line grep would give) and made each one
explicit:
- `problems/bratu.py`: the IC-loss placeholder and the evaluation-grid
  `linspace` calls -> `dtype=torch.float64`.
- `problems/burgers.py`, `problems/buckley_leverett.py`: same
  evaluation-grid `linspace` pattern -> `dtype=torch.float64`.
- `problems/darcy.py`: `DarcyPINN`'s three `MLP(...)` calls now pass
  `dtype=torch.float32` directly instead of constructing at float64 and
  immediately downcasting via `.float()`.

**Bonus find while auditing Darcy:** `DarcyPINN.xleft`/`.xright` (two
bare `torch.zeros`/`torch.full` calls) had **no explicit dtype at all**,
silently inheriting float64 from the global default while every other
tensor in the same class (`xbot`, `xtop`, `xpde`, etc., all built via an
explicit-float32 `_t()` helper) was float32 -- a real, if currently
harmless (no failure observed, likely masked by implicit type promotion
somewhere downstream), latent inconsistency that would have become a
silent float32 gap once the global default was removed. Fixed to
`dtype=torch.float32`, matching the rest of the class's clear intent.
Darcy's PINN path remains out of scope for this package (Phase 0), but
since this codebase-wide dtype audit touched it anyway, worth fixing
while here rather than leaving a known inconsistency for later.

**Verified:**
- `tests/test_dtype_explicit.py`: importing `lilq.solvers` in a fresh
  subprocess leaves `torch.get_default_dtype()` unchanged; `MLP()`
  defaults to float64 even under deliberately hostile global state
  (`torch.set_default_dtype(torch.float32)` set immediately before
  construction); `MLP(dtype=torch.float32)` still works for Darcy.
- End-to-end: ran real NiL-N solves for Bratu, Burgers, and BL and
  confirmed float64 parameters and float64 evaluation-grid output;
  constructed a real `DarcyPINN` and confirmed float32 parameters and
  (now-fixed) float32 `xleft`/`xright`.

---

## 2026-09-22 -- Beltrami's real slowdown cause: unconditional per-iteration SVD, not set_seed

**Phase 1, batch 1.** While verifying the `set_seed` fix below actually
resolved Beltrami's known slowdown (Q6: paper ~297s, GitHub/v3-dev
~513-539s), a same-machine, same-moment, three-way controlled comparison
told a different story than the original Q6 investigation had concluded:

| Run (today, same machine, back to back) | Time |
|---|---|
| pre-GitHub codebase, actual code, run fresh | **302.0s** |
| v3-dev, `set_seed` new default (`deterministic_cuda=False`) | 539.0s |
| v3-dev, `set_seed` old behavior forced (`deterministic_cuda=True`) | 558.8s |

The `set_seed` fix only accounts for ~20s (539 vs. 559) -- nowhere near
the ~1.7x originally attributed to it. That original comparison was made
hours apart in this same session and wasn't a clean, isolated A/B test;
running pre-GitHub's *actual* code right now (302.0s, matching its
original ~297s closely) ruled out "the machine is just slower today" and
confirmed a real, current, code-level gap the `set_seed` fix doesn't explain.

**Real cause, found by reading `problems/beltrami.py`'s solve loop
directly:** `solve_beltrami` computes `np.linalg.cond(A_sys)` -- a full
SVD on the system matrix, P_total=7,984 columns -- **unconditionally,
every outer iteration**, and nothing downstream ever reads the result
(`history['cond_number']` is appended to and never consumed anywhere).
Pre-GitHub's `beltrami_core.py` has the identical computation but gates
it behind `analyze_svd=False` (default off) -- confirmed by reading that
file directly, not by assumption.

This also isn't just an efficiency gap -- it's the *wrong* algorithm per
the computational package spec: Section 3.1 item 8 explicitly requires
full-SVD conditioning only for $P \le 3{,}200$, and prescribes a cheaper
pivoted-QR check **at the final iterate only** for Beltrami specifically
(P=7,984, over that threshold), precisely because per-iteration SVD isn't
practical at this scale. The unconditional call was doing the
spec-prohibited expensive thing by default.

**Fix (stopgap):** added `analyze_conditioning: bool = False` to
`solve_beltrami`, matching pre-GitHub's `analyze_svd` pattern exactly --
gated the `np.linalg.cond` call behind it, logging `nan` when disabled
rather than silently shortening the history list. Verified:
`experiments/run_beltrami.py` never requested it, so no caller needed
updating. Reran at full scale after the fix: **324.0s** -- matching
pre-GitHub's 302.0s within normal run-to-run variance.

**Not the final fix.** This flag is a stopgap that restores correct
default performance now. The real, spec-correct replacement -- SVD for
$P\le3{,}200$, pivoted QR at the final iterate for Beltrami -- belongs to
Phase 1's `iterations.csv` instrumentation work (Codebase_v3_Proposal.md
S2.1), where conditioning logging is being built properly for every
problem anyway. Revisit this flag when that lands; it should likely be
subsumed rather than kept as a separate toggle.

**Process note, worth keeping in mind for the rest of Phase 1:** the
original Q6 diagnosis (below) wasn't wrong that a regression existed, but
it misattributed the *cause* without ever running a controlled, same-
session A/B test -- it reasoned from plausible mechanism (CUDA context
init cost) rather than measuring the actual isolated effect. This entry
exists because re-verifying an old finding before building on it (as
asked) caught that. Worth treating other not-yet-re-verified claims in
this log with the same scrutiny before leaning on them.

---

## 2026-09-22 -- set_seed(): CUDA/cuDNN determinism made opt-in (real but smaller effect than Q6 claimed)

**Phase 1, batch 1.** `set_seed()` used to unconditionally call
`torch.cuda.manual_seed_all()` and force
`cudnn.deterministic=True`/`benchmark=False`, applied identically at
every one of its ~19 call sites regardless of whether that particular
solve path uses CUDA. Q6 (this project's earlier investigation) attributed
Beltrami's full slowdown to this; re-verified this session with a
controlled A/B test and found the real effect is much smaller (~20s of
~540s) -- see the entry above for the actual dominant cause and the
corrected numbers.

The fix stands on its own merits regardless of the corrected magnitude:
confirmed via direct grep that no architecture in this codebase has
Dropout, BatchNorm, or Conv layers (only `nn.Linear` + activation) --
meaning there is no GPU-side random operation and no convolution for
cuDNN to benchmark, so CUDA-level determinism has zero observable effect
on any current result, for a real (if now-modest) cost. Made opt-in via a
new `deterministic_cuda: bool = False` parameter rather than reclassifying
all 19 call sites individually -- since nothing currently needs it, no
call site needed updating, only the shared function's default. `torch.manual_seed`
(CPU-side, covers this codebase's weight init since parameters are
constructed before any `.to(device)` call) is unaffected and still always
set. Pass `deterministic_cuda=True` explicitly if a future addition
introduces GPU-side randomness or convolutions that need it.

---

## 2026-09-22 -- BL's LiL-N gradient was silently wrong (root cause of the plateau above)

**This is a real correctness bug, confirmed and fixed, not a hyperparameter
or config drift like everything else in this log.**

Root cause of the previous entry's open finding: `_make_lil_n_loss_fn`
computed the PDE residual's flux-divergence term as

```python
f_p = physics.flux_derivative(S)   # detached from the autograd graph
f_x = f_p * S_x
```

`BLPhysics.flux_derivative` deliberately detaches its output -- correct
and required for `_make_lil_q_system_fn` (LiL-Q), which is quasilinear and
is *supposed* to freeze this Jacobian coefficient at the current iterate.
It is not correct for `_make_lil_n_loss_fn`: `solve_lil_n` calls
`total.backward()` directly on this loss to get the true nonlinear
gradient w.r.t. `beta`, and the detached path silently drops the
contribution of `f'(S)`'s own dependence on `beta` through `S = A_u @
beta`. The computed "gradient" was missing a term -- not numerically
imprecise, structurally incomplete. L-BFGS, which relies entirely on
accurate gradients to build its quasi-Newton approximation, then
converges to a stationary point of the wrong effective objective, or
simply plateaus.

Confirmed by comparison: the pre-GitHub `BuckleyLeverettPhysics` had two
parallel implementations for exactly this reason -- `flux_derivative`
(detached, for the quasilinear solver) and
`flux_derivative_differentiable` (graph-preserving, for gradient-based
solvers) -- and `solve_nonlinear_lil` (pre-GitHub's LiL-N) correctly used
the `_differentiable` one. The June 2026 consolidation's `BLPhysics` only
kept the detached version, and `_make_lil_n_loss_fn` ended up wired to it.
This also explains why only LiL-N was affected: `_make_lil_q_system_fn`
correctly wants the detached coefficient (unaffected), and NiL-N's
`_compute_pde_residual_nn` computes its derivative a structurally
different way (autograd directly on `f(S(x,t))` w.r.t. `x,t` with
`create_graph=True`, never calling this helper at all -- also unaffected).

**Fix:** added `BLPhysics.flux_derivative_differentiable(S)` -- computed
via `torch.autograd.grad(f.sum(), S, create_graph=True)` on the
*undetached* `S`, rather than a hand-derived closed-form analytic
expression (more robust: it can't drift out of sync with `flux()` the way
two independently-maintained formulas could) -- and switched
`_make_lil_n_loss_fn` to use it. Every other call site of the detached
`flux_derivative` (LiL-Q's system assembly, LiL-Q's convergence-check-only
nonlinear loss, NiL-Q's linearization coefficients) was checked directly
and confirmed to be a genuinely quasilinear/frozen-coefficient context
where the detached version remains correct -- left unchanged.

**Verification, in order of rigor:**
1. `tests/test_bl_lil_n_gradient.py` uses `torch.autograd.gradcheck`
   (numerical finite-difference gradient checking) on the actual loss
   function, both gravity and no-gravity. Passes with the fix.
2. Confirmed the test is meaningful, not a tautology: temporarily reverted
   the one-line fix and reran the same test -- it fails, with the
   analytical and numerical gradients disagreeing by up to ~100 in
   magnitude on individual components (not floating-point noise). Restored
   the fix immediately after confirming.
3. Reran BL viscous and gravity at N=8/16 end-to-end (see
   `Phase0_Empirical_Verification.md` for the before/after numbers) to
   confirm the practical effect on real training, not just the unit gradient.

This was found by taking the "digging into why" request seriously rather
than assuming a config/hyperparameter explanation (everything else in
this log so far) -- worth remembering that not every regression in this
codebase is a caps/tolerances drift; this one was a genuine math bug
hiding behind code that runs without error and produces plausible-looking
(if wrong) numbers.

---

## 2026-09-22 -- Empirically: has the line-search cap ever actually ended training?

Checked directly against every stored `*_summary.json` in both
`reference_results/` (GitHub) and `pre-v2-local-codebase/*/`'s own results,
for every problem, by comparing `total_iterations` against each run's
`max_iterations` and `total_line_searches` against its line-search cap:

- **Bratu, both codebases: no.** Every non-converged run has
  `total_iterations == max_iterations` exactly (the iteration cap bound),
  with `total_line_searches` comfortably below its cap every time (e.g.
  GitHub N=15: 19,818-21,282 evals against a 25,000 cap).
- **Burgers, GitHub (no pre-v2 stored results found to check): no.** Same
  pattern -- every non-converged run hits its iteration cap with evals well
  under the line-search cap (e.g. N=25: ~20,800 evals against a 225,000 cap).
- **Buckley-Leverett LiL-N, GitHub: yes, every time.** Checked
  `reference_results/bl_experiments_fourier/` and
  `bl_gravity_experiments_fourier/` at every N (8/16/24/32): LiL-N's
  `total_iterations` is always well below `max_iterations`, while
  `total_line_searches` sits at exactly `3 * max_iterations` (e.g. N=16:
  iterations=3938, line_searches=30001, against max_iterations=10000) --
  the signature of a cap that bound and cut the run off. NiL-N/NiL-Q at the
  same sizes converge comfortably within the same budget; only LiL-N needs
  enough steps to hit it.

**This traces to something the previous BL line-search entry below didn't
catch: `experiments/run_bl.py` was passing its own explicit
`max_line_searches=MAX_LBFGS_ITERS.get(N, 10000) * 3` at the call site,
which bypasses `BLOptConfig`'s `__post_init__`-derived default entirely**
(the derived value only applies when the field is left `None`; an explicit
value always wins). The `BLOptConfig` fix made in the previous entry was
real and correct, but had **no effect on actual experiment runs** through
`run_bl.py`, since that script never relied on the dataclass default in
the first place. Confirmed pre-GitHub `run_bl_experiments.py` /
`run_bl_gravity_experiments.py` never set anything like this (only
`n_epochs_lbfgs`, a pure iteration count) -- this override is entirely new
to the GitHub consolidation.

**Fix:** removed the explicit override from `run_bl.py`; it now falls
through to `BLOptConfig`'s derived worst case (`max_iterations * 15`),
which is both correct and, per the instruction below, the more generous
choice anyway.

---

## 2026-09-22 -- Bratu's MAX_LINE_SEARCHES: reverted to the higher (pre-GitHub) values

Every entry differs from pre-GitHub, not just N=10's iteration cap:
pre-GitHub `{5:24000, 10:30000, 15:30000}` vs. the GitHub values that had
been in place, `{5:15000, 10:25000, 15:25000}`. Per the empirical check
above, this cap has never actually bound for Bratu in either codebase, so
there's no correctness question here -- reverted to the pre-GitHub
(higher, more generous) numbers on instruction, documented for the record
rather than because evidence favored one value over the other.

---

## 2026-09-22 -- Bratu's N=10 iteration cap: reverted 10,000 -> 7,500

`experiments/run_bratu.py`'s `MAX_ITERATIONS` schedule is per-size, not one
flat number; only the N=10 (P=100) entry changed during the consolidation.
Confirmed against `pre-v2-local-codebase/Bratu/run_bratu_experiments.py`:
`{5: 5000, 10: 7500, 15: 10000}` there vs. `{5: 5000, 10: 10000, 15: 10000}`
before this change. N=5 and N=15 were already unchanged; only N=10 reverted.

**Flag raised here, resolved same day:** while checking this,
`MAX_LINE_SEARCHES` turned out to *also* differ for Bratu, on every entry
-- something Q1's original writeup claimed was "unchanged" (true for
Burgers, checked and confirmed identical in both versions, but evidently
not checked carefully enough for Bratu at the time). See the "Bratu's
MAX_LINE_SEARCHES" entry above (newer, listed first) for the resolution
-- reverted to the pre-GitHub values on instruction.

---

## 2026-09-22 -- Buckley-Leverett's line-search cap: made inert instead of removed

Pre-GitHub BL had no evaluation-based termination condition at all -- a
pure iteration-count loop, `func_eval_counter` tracked for logging only.
The consolidation added `max_line_searches=100,000` as a second
loop-termination condition. Since each `.step()` is separately capped at
`max_eval=15` (hardcoded in `lilq.solvers`, shared by all problems), the
true worst-case eval count for a never-converging run was always
`max_iterations * 15` regardless -- meaning the added 100,000 cap could
actually cut a run short *before* `max_iterations` did in some
configurations, which pre-GitHub BL would never have done.

Rather than hardcoding a literal "big enough" number, `BLOptConfig` now
derives `max_line_searches = max_iterations * 15` in `__post_init__` when
not explicitly overridden -- it can never bind first by construction,
including if `max_iterations` is changed later, and an explicit override
is still honored if anyone wants a genuinely tighter cap for a specific run.

**Addendum, same day:** this fix alone turned out to be insufficient --
see the "Empirically: has the line-search cap ever actually ended
training?" entry above (newer, listed first) for the follow-up fix this
one needed in `experiments/run_bl.py` itself.

---

## 2026-09-22 -- NN/LiL pretraining fit-grid density: reverted to pre-GitHub, per-problem formulas

**What changed.** Two separate fixes:

1. **`pretrain_nn`'s callers** (Bratu/Burgers/BL's NiL-N and NiL-Q pretrain
   calls): were passing a flat `n_grid=50` (2,500 fit points) for every
   problem size. Now each problem computes its own historical value via the
   new `nn_pretrain_grid_side(target_dof, floor)` helper in
   `lilq/pretraining.py`:

   | Problem | floor | target_dof |
   |---|---|---|
   | Bratu | 50 | `N_x * N_y` |
   | Burgers | 100 | `N_x * N_t` |
   | Buckley-Leverett | 50 | `N_x * N_t` |

2. **`pretrain_lil`'s internal formula**: was `n_side = max(n_grid, ceil(sqrt(2*n_basis)))`
   (a structural bug -- comparing a floor meant for a *total point count*
   against an already-square-rooted quantity). Now correctly
   `n_side = sqrt(max(100, 2*n_basis))`, floor=100, matching all three
   problems' identical pre-GitHub formula exactly (this one *was* shared
   across Bratu/Burgers/BL historically, unlike the NN-pretrain floors above).

**Why.** The August-June 2026 consolidation flattened three separate
per-problem pretraining implementations into shared `lilq/pretraining.py`
functions, and lost each problem's own grid-density formula in the process
(Q1, item 1). Verified by reading the pre-GitHub source for all three
problems directly (`pre-v2-local-codebase/{Bratu,Burgers,BL}/*_core.py`).

**What it affects.** The exact starting point of NiL-N/NiL-Q's neural
network (via `pretrain_nn`) and LiL-N/LiL-Q's initial coefficients (via
`pretrain_lil`) before main training begins -- a coarser or finer pretraining
fit changes the initial loss landscape position, which can change downstream
iteration counts even though it never changes the converged answer's
correctness.

**Note on magnitude, since it's counterintuitive:** at every P actually used
in this package's Component B (Bratu <=225, Burgers 625, BL <=1,024), the
*reverted* (historical) grids are **smaller** than the flat 2,500-point grid
that was there before this change -- e.g. Bratu P=25 now fits on a 7x7=49
point grid, not 50x50=2,500. The original Q1 write-up characterized this
backwards ("the GitHub version uses a fixed, smaller grid... for training
speed"); it's actually the fixed grid that was larger at these sizes.

**Revisit later, if:**
- We want one *consistent* formula across all three problems instead of
  three different ones (would deviate from paper-faithful reproduction, but
  is simpler to maintain and reason about).
- Profiling shows pretraining grid density measurably affects final
  convergence quality (not just iteration count) at some P we care about,
  in which case a deliberately denser grid might be worth choosing over
  historical fidelity.
- We want a single shared floor/multiplier instead of two different NN
  floors (50 vs 100) that have no obvious reason to differ beyond "that's
  what each problem's author happened to pick."

---

## 2026-09-22 -- Burgers basis comparison: ELM class corrected to Xavier-scaled

`experiments/run_burgers_basis_comparison.py`'s `'elm'` branch instantiated
`ELMBasis2D` (fixed bound, +/-1.2247 regardless of size) instead of
`ELMBasis2D_Xavier` (bound scales with size, ~+/-0.098 at n_hidden=625).
This is a plain bug, not a judgment call -- the paper's Table 3/4 ELM row
(final loss 5.0e-2) was produced with the Xavier-scaled class (Q8); the
un-Xavier'd class produces a different, much lower loss (~1.7e-5), matching
the repository's own stored (wrong-class) reference result almost exactly.
One-line fix, no future revisit needed.

---

## 2026-09-22 -- BL's LiL-Q off-by-one iteration count: found already fixed, no action taken

Q1 described a real bug in the pre-GitHub Buckley-Leverett code
(`solve_quasilinear_lil` reported `len(metrics.data[...])`, which included a
pre-loop initial-state snapshot, as the iteration count -- one higher than
solves actually performed). Checked the current shared
`lilq.solvers.solve_lil_q` (used identically by Bratu/Burgers/BL) directly:
it counts via `n_quasi_iters = quasi_iter + 1` set inside the loop, which
does **not** have this bug. The June 2026 consolidation fixed it as a side
effect of merging three separate implementations into one correct shared
one. No code change made; a regression test
(`tests/test_solve_lil_q_iteration_count.py`) locks in the correct behavior
so it can't silently regress in a future refactor.

---

## 2026-09-22 -- BL's `tolerance_grad`: kept at 1e-8 (no revert)

Pre-GitHub BL's L-BFGS calls never set `tolerance_grad` explicitly, so they
silently ran on PyTorch's own default (1e-7). The current shared solver
explicitly sets 1e-8 for every problem including BL. Considered reverting
BL specifically back to the looser implicit value, but: Bratu's and
Burgers' pre-GitHub *main-solve* optimizers already explicitly set
`tolerance_grad=1e-8` (identical to today's value) -- only their
*pretraining* step used a tighter 1e-9. So 1e-8 was already the deliberate
standard for two of three problems before the consolidation; BL's 1e-7
looks like an omission, not a considered choice. Decision: keep 1e-8
uniformly. No code change was needed (current code already does this);
this entry exists purely to record the decision was made deliberately,
not left as an unexplained side effect of the consolidation.

---

## 2026-09-22 -- Darcy's float32 neural-net path: left as-is, confirmed out of scope

`problems/darcy.py`'s `DarcyPINN` class force-casts its three MLPs to
float32 (`lilq/solvers.py` sets float64 as the process-wide default for
every other problem). Checked which code path Computational_Package_1_v2.md
actually requires for Darcy (Section 3.3): `solve_lilq_darcy`, which uses
basis objects (float64, confirmed) -- not `DarcyPINN` at all. Nothing in the
current package calls `run_nil_n_darcy`/`DarcyPINN`. Decision: leave it
alone; revisit only if a future package brings Darcy's NN comparison into
scope, at which point the float64-everywhere requirement (Section 2 of the
package spec) would need to be satisfied there too.

---

## 2026-09-22 -- Bratu's NiL-Q inner-iteration cap: second, separate N=10 revert (found via a real run)

Caught while sanity-checking a fresh v3-dev run against expectations: with
the N=10 `MAX_ITERATIONS` fix already in place, NiL-N correctly stopped at
7,500 iterations, but **NiL-Q ran to 10,000** -- the fix hadn't fully taken.

Root cause: NiL-Q's actual iteration budget is `MAX_QUASI_ITERS` (flat, 25
in both codebases) times `MAX_LBFGS_PER_QUASI_ITER[N]` (a wholly separate
per-size dict from `MAX_ITERATIONS`, which only governs NiL-N/LiL-N's flat
loop). This second dict also changed at N=10 during the consolidation:
pre-GitHub `{5:300, 10:300, 15:400}` vs. the GitHub value that had been in
place, `{5:300, 10:400, 15:400}` -- worst-case NiL-Q totals of 7,500 vs.
10,000 at N=10, exactly matching what the fresh run showed. Confirmed
Burgers' and both Buckley-Leverett variants' equivalent per-quasi-iter
schedules are genuinely unchanged between codebases (checked directly),
so this second-knob issue is isolated to Bratu N=10, same as the first.

Reverted `MAX_LBFGS_PER_QUASI_ITER[10]`: 400 -> 300. This is the kind of
thing the empirical run-and-compare pass this entry belongs to exists to
catch -- two independently-named constants that both nominally describe
"Bratu's N=10 iteration cap" but govern different methods, easy to fix one
and miss the other from source-reading alone.

## 2026-12-15 -- the LiL-Q rows' setup time (reply to the second report, Section 2)

- **His request.** Fill `setup_s` of each LiL-Q row with the time to build the system, from the `trf` run of
  the same size if the build is the same, and say in the note which it is.
- **The build is the same.** The `trf` runs' `setup_s` times `p5_3_lil.Problem` (plus, on viscous
  Buckley-Leverett, loading the start), the system S6 shows to be the delivered run's.
- **What the delivered times include, by source:**
  - Item 1 (Bratu-type), Package 5 item 3 and item 2 (viscous Buckley-Leverett): the time to the rule
    without the build. These runs also recorded their own build. It matches `trf`'s within a few ms,
    except Bratu-type P = 25: 1.53 s against 0.004 s, the process's first run.
  - Package 4 item 2a (Poisson-Boltzmann): `run_timing` builds the system inside the timed region, so
    the delivered time already includes the build. His premise does not hold for these 6 rows.
- **Done.**
  - 14 rows: `setup_s` = the `trf` run's build, with the delivered run's own build in the note.
  - The 6 Poisson-Boltzmann rows: `setup_s` empty, with a note that the build is in `time_s` and `trf`'s
    build beside it, so that adding `setup_s` does not count the build twice.
  - The 12 frozen-space LiL-Q rows (8.4) also build inside the timed region; their note already says so.
- **To report (third report).** The second report's sentence "the setup not timed" for the reused rows is
  wrong for Poisson-Boltzmann. Correct it, and state the Poisson-Boltzmann choice above.
  Done in the gravity note (`results/package6/gravity_seed0.md`, Section 2), which also states the choice.

## 2026-12-15 -- the gravity case's seed 0

- **The stage** (`03780aa`, jobs 20960218 to 20960229, FY2027): 12 LiL runs and 84 network runs. All jobs
  COMPLETED; 1,096 SU by the records. K5's gravity check (relative difference 0), S3 on both weights, the
  gates (first attempt) and the pairing check pass.
- **The assembly** (c5e72b6) adds item 2's 6 reused LiL-Q rows (lifted sine, weight 10^4, p = 8 to 48; the
  rows of `P6_2_bl_gravity30/terminal.csv` with `family` = `bl_sine_gravity30`, `lam` = 1e4), with
  `setup_s` from `trf` as for the other problems (20 such rows now). S6 passes on them. The 1,200 earlier
  rows are unchanged.
- **Device choices** (`P6_6/device_choice/`, frozen for the remaining gravity seeds): A100 for P = 2,500 at
  the network weight and the deep network at both weights; CPU for P = 2,500 at the LiL weight, where both
  seed-0 runs reached the safeguard (`both_budget`, the rule as written, CPU shorter by 0.1 s).
- **Balance:** FY2027 3,673.55 after the stage; 4,792.65 at its submit. The second report's 4,991.85 was read
  before Grace had charged the one-hidden-layer set in full; corrected in the gravity note.
- **Sent:** the rows, with the note. Section 10: wait for the reply before the remaining gravity seeds.

## 2026-12-15 -- the gravity case's remaining seeds (stages p6q1, p6q2)

Section 10, step 7, built while the advisor's reply to the gravity rows is awaited (the user's decision); it
is submitted only after that reply.
- **The runs:** `p6_6_jobs.rest_runs` for `bl_gravity30` with the frozen choices of its seed 0 (a12cd4f):
  248 runs (seeds 1 to 4 at P = 64 to 1,024; seeds 1 and 2 at the large sizes; Adam then L-BFGS at the large
  sizes on the chosen device; the Levenberg-Marquardt on the A100).
- **One generator:** `_generate_rest.py --case gravity` (the viscous case unchanged: its output is
  byte-identical, checked at two balances). The gravity preflight checks p6g's inputs against their manifest
  and copies item 2's reference into the stage's root (as p6g's preflight); the rest is the viscous stage's.
- **Accounts** (the advisor's reply to the second report, Section 3: manage the allocation; the user's
  decision of 15 December 2026, option A): generated against FY2027's 3,673.55. p6q1 (FY2027): CPU at both
  weights and the A100 at the network weight, 2,706 SU requested, 2,426 estimated (memo basis). p6q2
  (Hongchao's account): the A100 job at the LiL weight, 2,442 requested, 2,184 estimated. The viscous
  remaining seeds of Buckley-Leverett used 2,708 SU; expect about that.
- **The cluster scripts:** env.sh, sbatch.sh, submit_lib.sh, stage_report.py and the resubmit helper know
  p6q1 and p6q2 (p6q2 with the second account's guard).

## 2026-12-15 -- the gravity tie at P = 2,500, the LiL weight: the A100, on the advisor's instruction

- **His reply to the gravity rows, Section 1:** both seed-0 L-BFGS runs of this configuration reached the
  safeguard and the rule picked the CPU on 0.1 s of setup, a tie. Seeds 1 and 2 of L-BFGS and of Adam then
  L-BFGS run on the A100, whose seed-0 run ended at the lower loss (0.0203 against 0.217, from the records).
  The tie was resolved this way on his instruction.
- **The record:** `p6_6_jobs.OVERRIDES`; the row of `data/package6/item6_device_choice.json` keeps the rule's
  device (`rule_device`: cpu) and `both_budget`, with `device`: cuda and the reason. A refreeze keeps the
  ruling and stops if the rule's own device changes.
- **Effect:** 4 runs move from the CPU job at the LiL weight (p6q1) to the A100 job at the LiL weight (p6q2);
  248 runs in all. p6q1 2,634 SU requested, 2,358 estimated; p6q2 2,586 requested, 2,319 estimated. Seed 0's
  Adam then L-BFGS run of this configuration stays as delivered, on the CPU.
- The other three large configurations keep their devices.

## 2026-12-15 -- LiL-Q at the larger sizes (the advisor's reply to the gravity rows, Section 2; stage p6x)

- **Gravity p = 56, 64** (lifted sine x Chebyshev, weight 10^4): item 2's code and protocol
  (`p6_2_bl_gravity30.EXTENSION_SIZES`, run only when named with `--P`, so item 2's own jobs never start
  them): the logged runs (K_max = 60), the clean timings (warm-up, median of three, `setup_s` recorded), the
  summary with item 2's factor-of-three rule. LiL-Q only. One whole CPU node (48 threads); item 2's logged
  runs used 3 threads in side-by-side lanes: the thread count changes round-off only.
- **Poisson-Boltzmann p = 34, 38, 42, seed 0: no runs.** Package 5's item 4a delivered all three by Package 4
  item 2a's protocol (seeds 0 to 2, timed). The reply names only P = 1,764 as delivered; its rule ("If a
  size was already delivered ..., reuse it and say so in the note") covers the other two as well. `setup_s`
  stays empty for them, as the reply's Section 3 agreed for Package 4's timings (the build is inside).
- **The stage** (p6x, `results/package6_lilq_sizes`): preflight (inputs by sha256,
  `data/package6/lilq_sizes_inputs.sha256`: item 2's finite-difference reference and fine references p = 88
  and 80 with the choice, as delivered from Grace), one timed-cpu job, the report. It runs from its own run
  folder (`LILQ_HOME=$SCRATCH/lilq-p6x`, the venv linked): env.sh locks each results folder to the commit of
  its first job, so a new bundle in `$SCRATCH/lilq-run` would stop the queued p6q1 jobs.
- **The walltime:** the laptop rehearsal of the job at full size (runs 4,658 s, timings 1,481 s, summary
  441 s, measured beside the full test suite, so long) x 1.5 (Grace over laptop) x 1.35, to 15 min.
- **The assembly** (`p6_6_assemble.py --lilq-sizes`): both sets join exits.csv as LiL-Q rows (S6 checks
  each against its delivered run); `setup_s` is the run's own build where no trf run exists at the size;
  Poisson-Boltzmann systems are built from Package 5's points (`data/package5`), of which Package 4's are
  the first 8,000 (p = 42 needs 14,112; the earlier rows are unchanged, checked); `lilq_sizes.csv` gives
  per run the rule's exit, the rank, the condition number at the rule, the errors by the item's protocol and
  this item's, and for gravity the factor-of-three test and the reply's flag (an error below 3 x 1.38e-5).
- **A run the rule does not stop within K_max** is a result: its last iterate is reported, settings unchanged.
- **Test note:** `test_a3_pairs.py::test_pairing_compares_each_solo_with_its_run` fails when the laptop's
  cores are saturated (1 s windows finish no evaluation; reproduced 3 of 3 under load, passes alone).
  Addendum 3's code, unchanged here.

## 2026-12-16 -- the third report's assembly (the gravity seeds and the larger sizes in)

- **The condition number at the rule, gravity P = 4,096:** the log has none. `LilQDiagnosticsTracker`
  computes the SVD per iterate only for P <= 3,200 (`DEFAULT_SVD_CONDITIONING_THRESHOLD`); above it, only
  at the final iterate, and item 2's logged runs mark none final. The assembly computes it after the run:
  `conditioning_via_svd` of the system at the rule step's iterate (`betas.npy`), the matrix the log would
  have conditioned (`_kappa_at`, `_gravity_system_kappa`). `lilq_sizes.csv` names the source per row
  (`kappa_source`). Checked: at P = 3,136, step 4, the after-the-run value equals the logged one
  (474.2681302523, both ways); a test checks the two agree on a system where both exist. No rerun.
- **p6q1's CPU job at the network weight reached its 4 h walltime** after 45 of its 48 runs (exit 124 by
  `until_end`; the finished runs kept). The walltime came from seed 0's times (TIMES_FILE), as planned; at
  P = 576 L-BFGS and P = 1,024 NiL-Q seed 0 was 7.5 and 8.6 times faster than the mean of seeds 1 to 4, and
  the job's runs took 3.6 h against 2.6 h planned. The job was resubmitted unchanged
  (`resubmit_job.sh`, same commit, same walltime): it skipped the 45 and ran the 3 left (P = 1,024, seed 4:
  L-BFGS, Adam then L-BFGS, NiL-Q), 46 min, 36.9 SU; all 172 of p6q1's runs are in.
- **The reply's "eight Levenberg-Marquardt runs ... below the largest LiL-Q size":** reconstructed from the
  exits.csv the reply was written from (1,302 rows): in L2 the count is exactly 8 (gravity: the deep network,
  seed 0, the network weight; Poisson-Boltzmann: 7 at the LiL weight); in the norm of X it is 11. The report
  uses L2 and says so.

## 2026-12-16 -- seed 0 of Adam then L-BFGS on the device the advisor's ruling chose (stage p6o)

- **Why:** 8.4's table runs Adam then L-BFGS at the large sizes as "Seeds 0 to 2, on the device chosen for
  L-BFGS". The reply to the gravity rows (Section 1) moved gravity's P = 2,500 at the LiL weight to the A100
  and named seeds 1 and 2; seed 0's Adam then L-BFGS had run on the CPU, the rule's device then. The user
  decided (16 December 2026) to run seed 0 on the A100 as well, so that the configuration's three seeds are
  on the chosen device without another round with the advisor. Seed 0's CPU run stays in exits.csv.
- **The run list** (`p6_6_jobs.override_runs`): from the frozen choices alone, the large configurations
  whose override moved the device away from the rule's: one run today (gravity, P = 2,500, the LiL weight,
  seed 0, A100). `adam-large --from-overrides` and `list --stage adam-override` use it.
- **The job** is stage p6g's A100 Adam job (whole two-A100 node, pinned processes, the solo check and the
  pairing gate with up to three attempts, the gate's configuration as p6g's), with this run list and a
  walltime for one run (1 h). Preflight: p6q's gravity inputs by sha256, the run count (stops at 0), the
  OpenMP library, the tests, K1, S3. Report: the tarball, **no pairing check**: that check compares the
  gate's solo window with the stage's own timed run of the gate's configuration (L-BFGS, P = 2,500, the
  network weight; in p6g a run of the stage), and p6o has none, so it can only read "no finished paired
  run" (seen in the laptop rehearsal). The one run runs alone on GPU 0 (GPU 1's process has no run), the
  solo condition itself; the gate still checks the node before it. 234 SU requested, at
  most about 142 if the gate passes at its first attempt.
- **Run folder:** `$SCRATCH/lilq-run` (every earlier stage there has finished; the results folder,
  `package6_item6_override`, is new, so its own lock).
