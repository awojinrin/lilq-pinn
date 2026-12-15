# Computational Package 6, item 6 without the gravity case: second report

**To:** R. Younis. **From:** G. Awojinrin. **Date:** 15 December 2026.
**Refers to:** the Package 6 instructions (7 December 2026), Sections 8 to 11, and your reply of 9 December
(Addendum 2).

**Code:** `awojinrin/lilq-pinn`, branch `v3-dev` at 9a7896f. These are
the 30 commits after a2db6b6, the first report's last commit:

| commits | what | DECISIONS.md entry |
|---|---|---|
| 2bcda63, 29769d0 | the Bratu-type and gravity networks; the Levenberg-Marquardt with the three tests of your reply (1.1); `trf` with `max_nfev` lifted; one run, its measures after the run, `exits.csv` | item 6, batches 1 to 3 |
| 4ff328a | the LiL runs of 8.3 (`trf`, LiL-N) | batch 4 |
| addb477 | the one-hidden-layer set; the item 4b runs re-timed | batch 5 |
| 66c3a1c to de8cbf0 | the seed-0 stage on Grace | batch 6 |
| 7b9d192 to 3877417 | the remaining seeds' stages; the CPU-affinity diagnostic | batches 7 and 8; the diagnostic |
| ac2a092 | the remaining seeds' A100 processes pinned to their GPUs' CPUs | the diagnostic's result |
| fabd82a, c0edc7c | the one-hidden-layer stage; the gravity case's first stage (built, not run) | batches 9 and 10 |
| 8a726a3 | the seed-0 results checked; the device choices of 8.4 frozen | the seed-0 stage's results |
| d68d27f to 17c7e6a | the remaining seeds' jobs; the pairing gate tried up to three times | the remaining seeds |
| d1cfe2c, df432e9, 9a7896f | this report's assembly | the second report's assembly |

**Results:** branch `package6-results`: this memo is `results/package6/report2.md`; the results are under
`results/package6/P6_6/`:
- `exits.csv`, one row per run, with your columns of Section 11 first;
- `tables.md` and `tables.json`, a table per problem and weight;
- `checks.json` (K1 for the networks, K5);
- `trf_beside_lilq.json` (8.3);
- `rf_beside_lilq.json` (8.4, the one-hidden-layer set beside LiL-Q);
- `stages/`, Grace's results folders as Grace wrote them. Every run's folder holds its `run.json`, its exit
  parameters (`network.pt`, or `beta.npy` for the LiL runs), its solution on the test grid
  (`solution.npz`) and its measures after the run (`post.json`).

## Summary

Item 6 without the gravity case is done: the LiL runs, seed 0 at both weights with the `trf` cross-check,
the remaining seeds at both weights, and the one-hidden-layer set. The gravity case is next. Its LiL runs
and seed 0 are built and checked; I will send their rows and wait for your reply, as Section 10 says.

- **Runs:** 1,180 run on Grace: 1,068 network runs and 40 LiL runs, plus the one-hidden-layer set's 60
  network runs and its 12 LiL-Q runs re-timed. The 20 other LiL-Q rows are your reused runs (8.3). Every
  planned run is there; none failed, and no loss was non-finite.
- **Exits** (the one-hidden-layer set in Section 4):
  - Every LiL run ended by its test.
  - L-BFGS: 302 by a test, 6 at the safeguard (all on the CPU at seed 0, at P = 2,500 or the deep network).
  - Adam then L-BFGS: 295 by a test, 1 at the safeguard (CPU, viscous Buckley-Leverett, P = 1,024, the LiL
    weight, seed 2).
  - NiL-Q: all 260 by its test (253 `stalled`, 7 `optimizer_stall`).
  - Levenberg-Marquardt: 59 by a test (30 `ftol`, 20 `gtol`, 9 `xtol`), 107 at the safeguard. None
    reached the damping overflow.
  - `trf` cross-check: 8 by a test, 30 at the safeguard.
- **Checks:** K1 (networks) and K5's S1, S2, S3, S5 and S6 pass (Section 2).
- **8.3, `trf` beside LiL-Q:** the same function to within 0.35% in the norm of X at every size of the
  Bratu-type problem and viscous Buckley-Leverett, and at Poisson-Boltzmann P = 100 to 324. At
  Poisson-Boltzmann P = 484, 676 and 900, `trf`'s error is 0.70, 0.84 and 0.98 of LiL-Q's, at a loss 1% to
  7% above LiL-Q's (Section 3).
- **8.4, the one-hidden-layer set** (Section 4): L-BFGS and Adam then L-BFGS end at an H2 error of 1e-3 to
  2e-3 at every width. That is 0.006 to 0.14 of LiL-Q's at m = 100 and 200, and 3 to 980 times LiL-Q's at
  m = 400 and 800. The Levenberg-Marquardt's medians are 7e-6, 4e-5 and 1e-6 at m = 200, 400 and 800, but
  its draws differ by up to four orders of magnitude (2e-7 to 1.5e-3 at m = 400).
  **Your Section 3:** LiL-Q's rule fired within K_max in all 12 runs, at the delivered step.
- **Cost:** 11,501 SU for item 6 so far by the jobs' records, against your projection of about 18,500
  (cap 21,000). The seed-0 stage, which Section 10 asks for, used 3,518 SU against at most about 6,000.
  **Balances:** FY2027 4,991.85; the old account 280.42.
- **Running on Grace** (Section 5): the pairing check of the A100 jobs, two misses of the check made after
  the runs, one job charged to the wrong account, and part 2 of the remaining seeds run on the second
  account, as you arranged.

**For your reply:** nothing is needed. The gravity case's seed 0 is the next stage; its rows come to you
before the remaining gravity seeds.

## 1. What ran

Grace, partition `medium` (whole CPU nodes, Intel Xeon Gold 6248R, 48 threads) and `gpu` (whole
two-A100 nodes, NVIDIA A100-PCIE-40GB, two runs at a time, 24 threads each). The software is the same in
every job, on both accounts: Python 3.12.3, numpy 1.26.4, scipy 1.13.1, PyTorch 2.10.0+cu126, OpenBLAS
0.3.27 through FlexiBLAS 3.4.4 (each job's `hardware.json`).

| Stage | Account | Jobs | Runs | SU (jobs' records) | Code |
|---|---|---|---|---|---|
| seed 0, `package6_item6_seed0` | FY2027 (one job on the old account, Section 5) | 24 | 268 network, 40 LiL, 7 repeats | 3,518 | b511a26 |
| the CPU-affinity diagnostic, `package6_item6_affinity` | FY2027 | 1 | 16 windows of 60 s | 58.4 | 5e83891 |
| remaining seeds, part 1, `package6_item6_rest1` | FY2027 | 13 | 724 network | 6,463 | 03780aa |
| remaining seeds, part 2, `package6_item6_rest2` | second account | 3 | 76 network | 1,028 | 03780aa |
| one-hidden-layer set, `package6_item6_onehidden` | FY2027 | 7 | 60 network, 12 LiL-Q re-timed | 433.3 | 03780aa |

Every run ran under the source lock at the commit shown. d1cfe2c adds the assembly only.

**The device choices of 8.4** ("the device that was faster at seed 0", your 1.3): all 12 large
configurations, at both weights, chose the A100. For example, viscous Buckley-Leverett at P = 2,500 and the
LiL weight took 468 s on the A100 and 971 s on the CPU (`data/package6/item6_device_choice.json`).

**The measures of 8.6** (the error in the norm of X and the validation residual) were computed after the
runs, on the laptop, from each run's saved exit state (`post.json`). They are off the clock, as 8.6 asks.
- One run's validation residual is very large: Bratu-type, P = 25, the LiL weight, seed 4, L-BFGS on the
  A100. It ended by its test at a loss of 11.6, where the other nine seeds of that configuration ended at
  0.05 to 0.65. Between its points the network reaches u = 579, so exp(u) is about 1e251, and the RMS of
  the interior residual is 3.5e250.
- The RMS is computed scaled by the largest residual, so that its squares do not overflow.

**The Levenberg-Marquardt** is the one of your reply (1.1), from its first run. No run was made with
MINPACK's definitions, so none was discarded.

## 2. Checks (K1, K5)

| Check | Result | Numbers |
|---|---|---|
| K1, networks | pass | Grace's preflight of each stage (`P6_checks/k1_networks.json`). |
| S1, the library ended the run | pass | Every one of the 1,053 rows flagged `test` ended before the safeguard, with its test named; 147 rows reached the safeguard. |
| S2, viscous Buckley-Leverett | pass | 84 runs (weight 10, seeds 0 to 2, P = 64 to 1,024, both devices): the loss before the first iteration equals row 0 of Package 5 item 3's `history.csv`; the largest difference 9.2e-16 relative. |
| S3 | pass | Each stage's preflight: the Levenberg-Marquardt and `trf` residuals equal the L-BFGS loss, and the Jacobians agree with central differences, on one run per problem at both weights. |
| S5, repeatability | pass | 7 runs made twice (viscous Buckley-Leverett, P = 64, seed 0, weight 10: every network method; LiL's `trf` and LiL-N at P = 64): the same exit, test, iterations and loss. Times within 0.65% (networks), 1.2% and 10% (the two LiL runs, 0.2 s each). |
| S6, reused rows | pass | 20 rows. Measured from the delivered returned iterate, the errors equal the delivered ones within 6.4e-6 relative. The system is the delivered run's: the residual at the returned iterate equals the delivered log's within 5e-11 of the residual at the start (below). |

**S6's system check.** First I took one LiL-Q step on this item's rows from the delivered iterate 0 and
compared it with the delivered iterate 1.
- On the Bratu-type problem and Buckley-Leverett the two agree within 2e-15.
- On Poisson-Boltzmann they differ from 3e-8 at P = 196 up to 0.5 at P >= 484. That step is a solve whose
  condition number reaches 1e18 (Package 4's own `kappa_raw` at the rule), so it is not reproduced from one
  machine to the next.
- Evaluating the residual is well conditioned, so S6 compares that instead, at the returned iterate. Both
  numbers are in `checks.json`.

## 3. Results

`tables.md` holds the table of Section 11 for each problem and each weight. For each method, device and
size, it gives:
- the runs, and how many ended by a test;
- the other exits;
- the median time with setup and of the solver alone;
- the median L2 error, and the median error in the norm of X.

`exits.csv` has every run.

**8.3: `trf` beside LiL-Q** (the error in the norm of X, at the same size; `trf_beside_lilq.json`):

| Problem | P | LiL-Q | `trf` | `trf` / LiL-Q |
|---|---|---|---|---|
| Bratu-type | 25 to 1,089 (8 sizes) | 0.581 to 3.59e-8 | the same | 1.0000 at every size |
| Buckley-Leverett, viscous | 64 | 0.406 | 0.408 | 1.0035 |
| | 256 to 2,304 (5 sizes) | 0.0887 to 0.0114 | the same | 1.0000 |
| Poisson-Boltzmann | 100, 196, 324 | 0.370, 0.0704, 0.00818 | the same | 1.0000 |
| | 484 | 7.54e-4 | 5.29e-4 | 0.70 |
| | 676 | 3.73e-5 | 3.14e-5 | 0.84 |
| | 900 | 1.12e-6 | 1.10e-6 | 0.98 |

Every `trf` run ended by its test (7 `ftol`, 13 `gtol`). At the three larger Poisson-Boltzmann sizes `trf`
ended by `gtol` after 4 or 5 iterations, with a loss slightly above that of LiL-Q's returned iterate and a
smaller error in the norm of X. The L2 errors are within 5% of each other.

| P | LiL-Q: iterate, loss, H2 error, L2 error | `trf`: iterations, loss, H2 error, L2 error |
|---|---|---|
| 484 | 5, 1.014e-5, 7.54e-4, 1.89e-5 | 5, 1.084e-5, 5.29e-4, 1.94e-5 |
| 676 | 5, 1.590e-8, 3.73e-5, 8.25e-7 | 4, 1.655e-8, 3.14e-5, 8.34e-7 |
| 900 | 5, 9.386e-12, 1.12e-6, 1.90e-8 | 5, 9.483e-12, 1.10e-6, 1.90e-8 |

At these sizes the systems are ill conditioned: Package 4's condition numbers at the rule are 3e15 to 1e18.

**The LiL-Q rows** are your reused runs. Their time is the delivered time of the paper's protocol (median
of three, to the rule, the setup not timed), not item 6's clock.

## 4. The one-hidden-layer set (8.4)

Poisson-Boltzmann, widths m = 100, 200, 400 and 800, sigma 4, draws 0 to 2.
- **Network runs (60):** L-BFGS and Adam then L-BFGS on the CPU and the A100, and the Levenberg-Marquardt
  on the A100. Each starts at item 4b's random features with zero output weights and trains every weight.
- **Beside them:** LiL-Q in the frozen space of the same draw, that is, the 12 item 4b runs, re-timed on
  Grace by the usual protocol, with the system built inside the timed region. Their errors are the
  re-timed iterate's own. The re-timing does not keep its coefficients, so their validation residual in
  `exits.csv` is that of the delivered returned iterate.

**The start check** (the network's loss at the start against ||N(0)||^2 of the LiL system, 1e-12): it
passes for all 12 widths and draws on both devices, the largest difference 2.0e-16 relative.

**Exits:**
- L-BFGS and Adam then L-BFGS: all 48 by their test (`change`).
- The Levenberg-Marquardt: 9 by a test (8 `gtol`, 1 `xtol`), and 3 at the safeguard (m = 100, draws 0 and 2;
  m = 400, draw 0).

**The H2 error at the exit, the median over the three draws** (`tables.md`, which also has the L2 errors,
the times and the exits; `rf_beside_lilq.json` has every run beside LiL-Q of its draw):

| m | LiL-Q | L-BFGS, CPU / A100 | Adam then L-BFGS, CPU / A100 | Levenberg-Marquardt |
|---|---|---|---|---|
| 100 | 0.159 | 2.24e-3 / 2.31e-3 | 1.87e-3 / 1.93e-3 | 4.13e-3 |
| 200 | 0.0177 | 1.83e-3 / 1.59e-3 | 1.79e-3 / 1.73e-3 | 6.87e-6 |
| 400 | 4.03e-4 | 1.43e-3 / 1.44e-3 | 1.41e-3 / 1.38e-3 | 3.52e-5 |
| 800 | 1.59e-6 | 1.35e-3 / 1.40e-3 | 1.13e-3 / 1.06e-3 | 1.01e-6 |

| m | Median time (s): LiL-Q | L-BFGS, CPU / A100 | Adam then L-BFGS, CPU / A100 | Levenberg-Marquardt |
|---|---|---|---|---|
| 100 | 0.037 | 81 / 148 | 125 / 172 | 1,200 (2 of 3 at the safeguard) |
| 200 | 0.16 | 91 / 125 | 116 / 144 | 45 |
| 400 | 0.53 | 126 / 105 | 233 / 120 | 131 (1 of 3 at the safeguard) |
| 800 | 2.9 | 508 / 114 | 745 / 110 | 67 |

**Per draw, beside LiL-Q of the same draw** (the H2 error over LiL-Q's):

| m | L-BFGS and Adam then L-BFGS (12 runs) | Levenberg-Marquardt, draws 0, 1, 2 |
|---|---|---|
| 100 | 0.006 to 0.018 | 0.092, 0.026, 3.5e-5 |
| 200 | 0.052 to 0.14 | 3.0e-4, 4.0e-4, 4.5e-4 |
| 400 | 3.0 to 5.7 | 0.076, 3.6, 7.2e-4 |
| 800 | 620 to 980 | 0.066, 0.64, 4.9 |

**Your Section 3, whether LiL-Q's rule fired within K_max:** yes, in all 12 runs.
- The rule fired at the delivered step in each: step 2 or 3 at m = 100, 3 at m = 200 and 400, 4 at m = 800.
- At m = 100 to 400, the re-timed returned coefficients equal the delivered ones within the tolerance set
  before the runs (10 kappa eps; they differ by at most 4e-5).
- At m = 800 they do not. They differ by 0.6%, 1.7% and 1.1% against a tolerance of about 0.13%. There the
  condition number of the retained system is about 6e11. The H2 errors still equal the delivered ones within
  0.1%; the L2 errors, at about 2e-8, differ by 0.6% to 30%.
- The re-timing job ended with an error for these three runs, as built to; every record was kept. I report
  the miss as it is and did not change the tolerance.

## 5. Running on Grace

**The pairing check of the A100 jobs.** Each A100 job runs two runs at a time, one per GPU.
- **Before the runs**, the job makes two short runs of 60 s each:
  - the job's first configuration alone on GPU 0 (the solo);
  - the same configuration on both GPUs at once (the gate).

  The runs go ahead only if GPU 0's time per evaluation in the gate is within 5% of the solo's.
- **After the runs**, the report job compares the solo with the timed run of the same configuration.

**Seed 0, four gate stops.** In seed 0, 4 of the gate attempts failed (+5.8% to +40.4%).
- Each job stopped before any run, cost 10 to 22 SU, and was resubmitted.
- A diagnostic job (16 windows of 60 s; DECISIONS, the diagnostic's result) found the cause: the two
  processes' threads shared the node's cores.
  - Unpinned, 3 of 4 paired windows were off by more than 5% (-10% to +32%).
  - With each process held to its own GPU's CPUs (the even and the odd cores, 24 each), 1 of 4 was
    (+8.3%).
  - Pinned solo runs took 12.85 to 13.27 ms per evaluation, against 12.86 to 14.54 unpinned.
- From the remaining seeds on, every A100 process runs on its own GPU's CPUs, and a job tries its gate up
  to three times before it stops.
- Seed 0's A100 times are unpinned; the later stages' are pinned.

**Every gate, both GPUs.** The gate checks GPU 0 only. GPU 1's reading is in the record too:

| Stage | Configuration (L-BFGS, the first run of the job) | Gate, GPU 0 | Gate, GPU 1 | Timed run vs solo |
|---|---|---|---|---|
| seed 0 | Bratu-type, P = 2,500, weight 10 | -2.3% | -1.1% | -1.9% |
| | Bratu-type, P = 2,500, LiL weight | -1.3% | -4.7% | +1.7% |
| | viscous BL, P = 2,500, weight 10 | +3.2% | +0.8% | -0.9% |
| | viscous BL, P = 2,500, LiL weight | -2.5% | -0.8% | +4.5% |
| | Poisson-Boltzmann, P = 2,500, weight 10 | +3.4% | -1.0% | +3.8% |
| | Poisson-Boltzmann, P = 2,500, LiL weight | -4.2% | +11.8% | **-6.4%** |
| | Adam then L-BFGS job: viscous BL, P = 2,500, weight 10 | -1.2% | +38.2% | -2.4% |
| remaining seeds | Bratu-type, deep network, weight 10 | -0.3% | +11.3% | +1.3% |
| | Bratu-type, deep network, LiL weight | +1.7% | -0.2% | -1.1% |
| | viscous BL, deep network, weight 10 | +1.5% | +15.5% | -1.3% |
| | viscous BL, deep network, LiL weight | +3.1% | +0.9% | +0.5% |
| | Poisson-Boltzmann, deep network, weight 10 | -0.3% | -0.5% | -3.4% |
| | Poisson-Boltzmann, deep network, LiL weight (second account) | -3.6% | +9.4% | **-5.4%** |
| one hidden layer | Poisson-Boltzmann, m = 400, draw 2 | -2.1% | +2.4% | -1.1% |
| | Poisson-Boltzmann, m = 800, draw 1 | -1.9% | +28.7% | +2.4% |

Every gate passed: the later stages' at their first attempt, seed 0's after the resubmissions above.
- **The check after the runs** missed its 5% twice, both times on Poisson-Boltzmann at the LiL weight, on
  different nodes. In both, the solo is the slow measurement, and the timed runs were faster than it, not
  slower. Seed 0: solo 14.28 ms per evaluation, gate 13.68, timed run 13.37. Part 2: 20.85, 20.10, 19.72.
- **GPU 1** read 9% to 38% slower than the solo in six of the 15 gates.
- **In seed 0's timed runs:**
  - The L-BFGS, NiL-Q and Levenberg-Marquardt runs agree with the same run at the other weight within
    about 5%, on both GPUs. Buckley-Leverett's Levenberg-Marquardt at P = 64 is the exception (+11%).
  - Adam then L-BFGS cannot be compared this way: the share of Adam steps changes with the weight.

  I state this as found; no run was repeated.

**One job charged to the old account.** Seed 0's third attempt at viscous Buckley-Leverett at the LiL
weight (job 20949848) was submitted without the account set, and Grace charged it to the old account:
427.6 SU. Its runs are valid and are in the results. The three jobs queued behind it were moved to FY2027
before they started. Every later command sets the account itself.

**Part 2 of the remaining seeds on the second account.** The remaining seeds needed more than the FY2027
balance. As you arranged, the one job that did not fit (Poisson-Boltzmann, the LiL weight, A100: 76 runs)
ran on Hongchao's account, in its own folder and with the same software. `pip freeze` of its venv equals
mine. Its preflight passed the same checks.

## 6. SUs and balances

| | SU |
|---|---|
| Seed 0 (Section 10 asks for it), on the jobs' records | 3,518, of which 65 for the four gate stops and 427.6 on the old account |
| The CPU-affinity diagnostic (job 20950677, 18 min on a two-A100 node) | 58.4 |
| Remaining seeds, part 1, FY2027 | 6,463 by the jobs' records; the balance fell by 6,555.30 |
| Remaining seeds, part 2, second account | 1,028 |
| One-hidden-layer set, FY2027 | 433.3 (your projection about 600) |
| **Item 6 without the gravity case** | **11,501** (your projection about 18,500, cap 21,000) |

**Balances:**
- FY2027: 15,000 before item 6; 11,789.68 after seed 0 and the diagnostic; 5,234.38 after part 1;
  4,991.85 after the one-hidden-layer set.
- The old account: 280.42.

The gravity case's first stage (its LiL runs and seed 0) requests 3,114 SU on Grace, with every large run
and every Levenberg-Marquardt run counted to the safeguard. The SUs of the stages above suggest it will use
less. Your projection is about 2,000 SU.

## 7. Files

Under `results/package6/P6_6/`:

| File | What |
|---|---|
| `exits.csv` | one row per run: your columns of Section 11 first, then the absolute errors with the references' norms, setup and pretraining times, the safeguard, the source folder |
| `tables.md`, `tables.json` | the table per problem and weight |
| `checks.json` | K1 for the networks, S1, S2, S3, S5, S6, and the one-hidden-layer set's start check and re-timing, with every compared number |
| `trf_beside_lilq.json` | 8.3: `trf` beside LiL-Q at each size |
| `rf_beside_lilq.json` | 8.4: each one-hidden-layer run beside LiL-Q of its width and draw |
| `stages/<stage>/` | Grace's results folders: every run, the gates (`networks_checks/`), `provenance/` with each job's `hardware.json`, `slurm_logs/`, `sacct.txt`, `su_per_job.csv`, `report_log.txt` |
| `stages/package6_item6_affinity/` | the CPU-affinity diagnostic's windows and table |
| `REDACTED_FILES.txt` | the files in which the allocation accounts, user names, scratch paths and the laptop's host name were replaced by placeholders before publishing. In 332 `network.pt` files only the saved Halton-points folder (a Grace path) changed; their weights are identical. |
