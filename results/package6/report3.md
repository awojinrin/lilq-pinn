# Computational Package 6, item 6: third report (the gravity case's remaining seeds; the larger LiL-Q sizes)

**To:** R. Younis. **From:** G. Awojinrin. **Date:** 16 December 2026.
**Refers to:** the Package 6 instructions (7 December 2026), Section 10, step 7 ("The remaining gravity seeds,
and a short third report"), and your reply to the gravity rows (15 December).

**Code:** `awojinrin/lilq-pinn`, branch `v3-dev` at 3d1f6dee. These are the 9 commits after
06ce35e, the gravity note's last commit:

| commits | what | DECISIONS.md entry |
|---|---|---|
| a12cd4f, e2985f1 | the gravity case's remaining seeds: the device choices and seed-0 times frozen; stages p6q1 (FY2027) and p6q2 (second account) | the gravity case's remaining seeds |
| c1dc22c | P = 2,500 at the LiL weight on the A100 (your reply, Section 1) | the gravity tie at P = 2,500 |
| b49f906, d6c84bd, 6e0cdf2 | the larger LiL-Q sizes (your reply, Section 2): stage p6x, the rows in the assembly | LiL-Q at the larger sizes |
| 4cbc4e9 | this report's assembly: the condition number at the rule where the log has none (Section 2) | the third report's assembly |
| e9fceb3b, 3d1f6dee | seed 0 of Adam then L-BFGS on the A100 at P = 2,500, the LiL weight (stage p6o; Section 1) | seed 0 of Adam then L-BFGS on the device the advisor's ruling chose |

**Results:** branch `package6-results`: this memo is `results/package6/report3.md`; the results are under
`results/package6/P6_6/`: `exits.csv`, `tables.md`, `tables.json`, `checks.json`, `trf_beside_lilq.json`,
and the new `lilq_sizes.csv` (Section 2). Grace's folders are under `P6_6/stages/`.

## Summary

The gravity case is done: its remaining seeds at both weights, and the larger LiL-Q sizes of your reply.
With this, Package 6 is complete.

- **Runs:** all 248 planned network runs of the remaining gravity seeds are in (seeds 1 to 4 at P = 64 to
  1,024, seeds 1 and 2 at P = 2,500 and on the deep network, both weights). Each ended by its test or at the
  safeguard; none failed. One CPU job reached its walltime after 45 of its 48 runs and was resubmitted
  unchanged for the last 3 (Section 3). The 1,302 rows of the earlier stages are unchanged; `exits.csv` now
  has 1,556 (with the 248, the 5 LiL-Q rows of Section 2 and the seed-0 run of Section 1).
- **Your Section 1:** seeds 1 and 2 of L-BFGS and of Adam then L-BFGS at P = 2,500 and the LiL weight ran
  on the A100. The record keeps `both_budget` and the rule's own pick (the CPU); DECISIONS.md says the tie
  was resolved on your instruction. Seed 0 of Adam then L-BFGS, which had run on the CPU, also ran on the
  A100, as 8.4's table puts seeds 0 to 2 on the chosen device (Section 1). It reached the safeguard with an L2
  error of 4.4e-3, against 3.0e-2 for the same seed on the CPU.
- **Your Section 2, the larger LiL-Q sizes:**
  - Poisson-Boltzmann p = 34, 38, 42: all three were already delivered (Package 5, item 4a: Package 4 item
    2a's protocol at these sizes). They are reused, as your reply says for a delivered size. The rule fired
    at steps 4, 4 and 5, at H2 errors of 1.7e-8, 1.8e-10 and 5.2e-12.
  - Gravity p = 56, 64: two new runs. The rule fired at steps 4 and 5, at H^{2,1} errors of 3.4e-4 and
    1.0e-4 (L2 2.1e-7 and 1.1e-7). Both are above 3 x 1.38e-5, so the ratios are reported (1.002 and 1.001)
    and nothing is flagged.
  - The eight Levenberg-Marquardt runs your reply names now each have a LiL-Q size at or below their error
    (Section 2).
- **Checks:** S1, S3 and S6 pass on all rows, the new ones included. K5's gravity check passes. All three A100
  gates passed at the first attempt (p6q1, p6q2 and p6o), and the pairing check after the runs passed for the
  two p6q jobs (p6o has none, Section 1).
- **SUs:** 2,979 for the remaining gravity seeds (1,546 on FY2027, 1,433 on the second account; the gravity
  note estimated about 2,700), 98 for the larger sizes and 91 for seed 0 on the A100. The gravity case in all:
  4,263.9 (your projection about 6,000, cap 7,000).
- **Jobs on the second account (your Section 4):** one job and its preflight and report: the A100 job at the
  LiL weight. Section 4 lists them.

**For your reply:** nothing is needed. With this report, Package 6 is complete.

## 1. The remaining gravity seeds

**What ran where.** Five jobs on FY2027 (stage p6q1) and three on the second account (stage p6q2), split by
the rule of the gravity note: jobs go to FY2027 while its balance covers their requests; the rest go to
the second account.

| stage | account | jobs | runs |
|---|---|---|---|
| p6q1 | FY2027 | preflight; CPU at the network weight; CPU at the LiL weight; A100 at the network weight; report | 48 + 48 + 76 |
| p6q2 | second account | preflight; A100 at the LiL weight; report | 76 |
| p6o | FY2027 | preflight; A100, seed 0 of Adam then L-BFGS at P = 2,500, the LiL weight; report | 1 |

The A100 jobs ran in pinned pairs behind the solo check and the pairing gate, with up to three attempts, as
in the earlier stages. Both gates passed at the first attempt of three.

**Your Section 1 in the tables.** At P = 2,500 and the LiL weight, your reply moved seeds 1 and 2 to the
A100. Seed 0's Adam then L-BFGS run had been made on the CPU, the rule's device at the time. 8.4's table runs
Adam then L-BFGS at the large sizes as "Seeds 0 to 2, on the device chosen for L-BFGS", so seed 0 also ran on
the A100 (stage p6o, one run). It used the same job, node, pinning and gate as the gravity seed-0 stage's
A100 Adam job (jobs 20969025 to 20969027 on FY2027). The gate passed at its first attempt of three (the other
GPU's run 1.3% faster than solo). The run:

| seed 0, Adam then L-BFGS | exit | iterations | time (s) | final loss | L2 error | H^{2,1} error (relative) |
|---|---|---|---|---|---|---|
| the A100 (this run) | safeguard | 70,069 | 1,200 | 8.4e-3 | 4.4e-3 | 7.1e-2 |
| the CPU (delivered) | safeguard | 4,822 | 1,200 | 2.5e-1 | 3.0e-2 | 3.1e-1 |

The A100 medians over the three seeds are L2 4.4e-3 and H^{2,1} 8.0e-2 (over seeds 1 and 2 they were 4.2e-3 and
9.6e-2). No other table row changed. The CPU run stays in `exits.csv`. For this configuration the table per device now holds:
- L-BFGS: the CPU 1 seed (seed 0), the A100 3 seeds;
- Adam then L-BFGS: the CPU 1 seed (seed 0), the A100 3 seeds.

p6o's report has no pairing check after the run. That check compares the gate's solo window with the stage's
own timed run of the gate's configuration (L-BFGS, P = 2,500, the network weight), and p6o has none. The one
run ran alone on the node's first A100, so no second process could slow it; the gate checked the node before
it.

**Exits** of the 248 new runs:
- L-BFGS: 71 by a test (`change`), 1 at the safeguard.
- Adam then L-BFGS: 65 by a test (`change`), 7 at the safeguard.
- NiL-Q: all 64 by its test (62 `stalled`, 2 `optimizer_stall`).
- Levenberg-Marquardt: 19 by a test (6 `gtol`, 7 `ftol`, 6 `xtol`), 21 at the safeguard.

As at seed 0, some Levenberg-Marquardt runs ended by their own test at an H^{2,1} error above 1. This
happened in 12 of the 40, at both weights: from 2.5 at P = 64 (network weight, seed 4) to 5.6e4 at P = 64
(network weight, seed 2) and 1.0e5 at P = 256 (LiL weight, seed 3). They are results, reported as returned.

**Tables.** The gravity tables per weight (`tables.md`) now hold every seed. On its chosen device, each
configuration has 5 runs, or 3 at P = 2,500 and on the deep network. Where the device choice ran seed 0 on
both devices, the other device keeps that single run. P = 2,500 at the LiL weight is as in Section 1 above.

## 2. The larger LiL-Q sizes (your reply, Section 2)

Each run as returned: the rule's exit, the rank, the condition number at the rule, the errors in L2 and in
the norm of X by the item's own protocol. `lilq_sizes.csv` has these with item 6's measures (8.6) beside them;
the rows are in `exits.csv` as LiL-Q rows, and S6 checks each against its run.

**Poisson-Boltzmann, seed 0 (Chebyshev, weight 10^3): reused, no runs.** Package 5's item 4a delivered
p = 34, 38 and 42 by Package 4 item 2a's protocol (seeds 0 to 2, timed). Your reply names P = 1,764 as
delivered; the other two sizes were delivered with it, so all three are reused, and the note of each row says
so.

| p | P | exit | rank (gelsy / SVD) | condition number at the rule (retained / raw) | L2 error | H2 error | time to the rule (s) |
|---|---|---|---|---|---|---|---|
| 34 | 1,156 | rule fired, step 4 | 1,097 / 1,000 | 4.4e11 / 4.0e18 | 1.7e-10 | 1.7e-8 | 4.71 |
| 38 | 1,444 | rule fired, step 4 | 1,340 / 1,197 | 3.6e11 / 4.0e18 | 3.0e-12 | 1.8e-10 | 8.43 |
| 42 | 1,764 | rule fired, step 5 | 1,588 / 1,399 | 3.0e11 / 4.5e18 | 6.5e-14 | 5.2e-12 | 19.5 |

- Item 6's measures of the same iterates agree with these errors within 1e-5 relative (S6), and each row's
  system is the delivered one.
- `setup_s` is empty: Package 4's timing builds the system inside the timed region, as your Section 3 agreed.

**Gravity Buckley-Leverett (lifted sine x Chebyshev, weight 10^4): two new runs, item 2's protocol.** The
logged runs (K_max = 60, every iterate's measures) and the clean timings (warm-up, median of three, to the
iterate the rule returns), on one whole CPU node. `setup_s` is the run's own recorded build: there is no
`trf` run at these sizes.

| p | P | exit | rank | condition number at the rule | L2 error | H^{2,1} error | delta_X | ratio reported | below 3 x 1.38e-5 | setup_s | time to the rule (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 56 | 3,136 | rule fired, step 4 (iterate 5 returned) | 3,136 | 474 | 2.1e-7 | 3.42e-4 | 3.42e-4 | 1.002 | no | 2.38 | 98.8 |
| 64 | 4,096 | rule fired, step 5 (iterate 6 returned) | 4,096 | 619 * | 1.1e-7 | 1.03e-4 | 1.03e-4 | 1.001 | no | 3.73 | 278 |

- **The factor-of-three rule of item 2:** a ratio to delta_X is reported only where delta_X exceeds three
  times the fine references' own difference (1.38e-5 in H^{2,1}). delta_X is the best approximation in the
  space (projection by `gelsy`; `gelsd` gives the same to 13 figures). Both new sizes pass that test, and
  the error is within 0.2% of delta_X at both.
- **Your flag, an error below three times the reference's own (4.14e-5):** none. The smallest H^{2,1} error
  is 1.03e-4, at P = 4,096, 2.5 times the flag's level.
- **Full rank, and a small condition number:** neither run lost rank, and the condition numbers are 474 and
  619. At these sizes, the lifted sine x Chebyshev system is well conditioned.
- \* **The condition number at P = 4,096 was computed after the run.** The log computes the SVD per iterate
  only up to P = 3,200, and at P = 4,096 it recorded none. The assembly takes the SVD of the system at the rule
  step's iterate, which the run saved, and `lilq_sizes.csv` names the source (`kappa_source`). At P = 3,136,
  where the log has it, the two agree to 13 figures. Nothing ran again.

**The eight Levenberg-Marquardt runs of your reply.** Your reply does not say which error. From the
`exits.csv` you had (1,302 rows), the count is exactly eight in L2, so this uses L2. They are:
- gravity: the deep network, seed 0, the network weight (6.6e-7), against LiL-Q's largest then, P = 2,304
  (8.7e-7);
- Poisson-Boltzmann: seven runs at the LiL weight (9.6e-10 to 1.7e-8), against P = 900 (1.9e-8).

All eight now have a LiL-Q size at or below their error: P = 3,136 (2.1e-7) for the gravity run, and
P = 1,156 (1.7e-10) for the seven Poisson-Boltzmann runs. With every gravity seed in, no Levenberg-Marquardt run
on either problem ends below the largest LiL-Q size (gravity 1.1e-7 at P = 4,096; Poisson-Boltzmann 6.5e-14 at
P = 1,764). In the norm of X the earlier count was 11, not 8. It is in DECISIONS.md if you meant that.

## 3. Decisions and departures

Each is in DECISIONS.md under the entry named in the table above.
- **p6q1's CPU job at the network weight reached its 4 h walltime** after 45 of its 48 runs. The walltime
  came from seed 0's times, as planned. But at two configurations seed 0 was unusually fast: P = 576 L-BFGS
  (47 s against a mean of 348 s for seeds 1 to 4) and P = 1,024 NiL-Q (51 s against 442 s). The job's runs
  took 3.6 h against 2.6 h planned. It was resubmitted unchanged (same code, same walltime). It skipped the
  45 finished runs and ran the 3 left (P = 1,024, seed 4: L-BFGS, Adam then L-BFGS, NiL-Q) in 46 minutes,
  for 36.9 SU. Each of the 3 ended by its test.
- **The condition number at the rule, gravity P = 4,096:** computed after the run from the saved iterate
  (Section 2).
- **The tie at P = 2,500 (your Section 1):** applied as instructed. Seed 0 of Adam then L-BFGS also ran on
  the A100 (stage p6o), by 8.4's table; your reply named seeds 1 and 2 only, so this is our reading of the
  two together. The CPU run of seed 0 stays in the record.
- **Poisson-Boltzmann:** all three sizes reused, not only P = 1,764, by your reuse rule; `setup_s` empty.
- **Gravity's `setup_s` at the new sizes:** the run's own build, because there is no `trf` run at these sizes
  to take it from (your reply to the second report, Section 2, takes it from `trf` where one exists).
- **Gravity's logged runs at the new sizes used the whole node (48 threads)**, where item 2's ran at 3
  threads in side-by-side processes. The thread count changes round-off only.
- **Poisson-Boltzmann's systems at the assembly** are built from Package 5's shipped points (16,000 per seed),
  because p = 42 needs 14,112 and Package 4 shipped 8,000. Package 4's points are their first 8,000; the
  earlier Poisson-Boltzmann rows are unchanged (checked).
- **The larger sizes ran from their own run folder on Grace.** Each results folder is locked to the commit of
  its first job, and the gravity seeds' jobs were still queued from the earlier code.

## 4. Jobs on the second account (your Section 4)

| job | ID | elapsed | state | SU |
|---|---|---|---|---|
| p6q2 preflight | 20965568 | 0:13:11 | COMPLETED | 5.3 |
| p6q2 A100, LiL weight (76 runs) | 20965570 | 7:26:12 | COMPLETED | 1,427.8 |
| p6q2 report | (the job that writes the record) | a few minutes | COMPLETED | about 1 |

In all, 1,433.1 SU on the second account by the jobs' records (requested 2,586).

The rest of the gravity seeds and the larger sizes ran on FY2027. From `P6_6/stages/package6_item6_gravity_rest2/sacct.txt` and `su_per_job.csv`.

## 5. SUs and balances

| | SU |
|---|---|
| The gravity case's remaining seeds, FY2027 (p6q1) | 1,545.8, of which 36.9 is the resubmitted job (requested 2,634 + 210) |
| The gravity case's remaining seeds, second account (p6q2) | 1,433.1 (requested 2,586) |
| The larger LiL-Q sizes (p6x, FY2027) | 97.9 (requested 216) |
| Seed 0 of Adam then L-BFGS on the A100 (p6o, FY2027) | 91.1: preflight 5.7, the A100 job 85.4 (0:26:42) (requested 234) |
| The gravity case in all (seed 0 1,096 + the above) | 4,263.9 (your projection about 6,000, cap 7,000) |
| Item 6 in all (11,501 through the second report + 4,263.9) | 15,764.9 |

These are the jobs' records. A stage's last report job is not in its own record; each takes a few minutes on a
24-core node (about 1 SU).

**Balances:** FY2027 1,968.13; the old account 280.42. Grace showed the FY2027 figure just after p6o, 23.74
below the figure before it, while p6o's records come to 91.1; the balance may still fall by up to about 67 as
Grace catches up.

## 6. Files

On `package6-results`, under `results/package6/`:
- `report3.md`: this memo.
- `P6_6/exits.csv`, `tables.md`, `tables.json`, `checks.json`, `trf_beside_lilq.json`: all stages.
- `P6_6/lilq_sizes.csv`: Section 2.
- `P6_6/stages/package6_item6_gravity_rest1/`, `package6_item6_gravity_rest2/`, `package6_lilq_sizes/`,
  `package6_item6_override/`:
  Grace's folders, each with `su_per_job.csv` and `sacct.txt`.
- `P6_6/REDACTED_FILES.txt`: the files where placeholders replaced cluster paths, user names and accounts.
