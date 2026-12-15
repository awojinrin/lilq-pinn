# Computational Package 6, item 6: the gravity case's LiL runs and seed 0

**To:** R. Younis. **From:** G. Awojinrin. **Date:** 15 December 2026.
**Refers to:** the Package 6 instructions (7 December 2026), Section 10, step 6 ("Send these rows and wait
for our reply"), and your reply to the second report (15 December).

**Code:** `awojinrin/lilq-pinn`, branch `v3-dev` at 06ce35e. These are the 3 commits after 9a7896f, the
second report's last commit. The stage itself ran the second report's code (`03780aa`).

| commit | what | DECISIONS.md entry |
|---|---|---|
| d619fb5 | `setup_s` of the LiL-Q rows (your reply, Section 2) | the LiL-Q rows' setup time |
| c5e72b6, 06ce35e | the gravity stage in the assembly: item 2's reused LiL-Q rows, S3 per stage, K5's gravity check | the gravity case's seed 0 |

**Results:** branch `package6-results`: this note is `results/package6/gravity_seed0.md`. The rows are in
`results/package6/P6_6/exits.csv` (`problem` = `bl_gravity30`) and in the gravity tables of `tables.md`.
Grace's folder is `P6_6/stages/package6_item6_gravity_seed0/`.

## Summary

The gravity case's LiL runs and seed 0 at both weights are done, with the `trf` cross-check. These are the
rows Section 10 asks me to send. **I will wait for your reply before the remaining gravity seeds.**

- **Rows:** 102 in all:
  - 6 of your reused LiL-Q runs (item 2, lifted sine x Chebyshev, weight 10^4, p = 8 to 48);
  - 12 LiL runs (`trf` and LiL-N);
  - 84 network runs.

  Every planned run is there. None failed, and no loss was non-finite. The rows of the earlier stages are
  unchanged.
- **Checks:**
  - K5's gravity check: with `ic_steepness` = 100, the loss before the first iteration at P = 1,024,
    seed 0, equals the Package 1 gravity run's exactly (relative difference 0).
  - S1, S3 and S6 pass on the gravity rows. S2 is for viscous Buckley-Leverett only, and S5's repeat is
    the viscous one of the seed-0 stage (second report).
  - The A100 gates passed at the first attempt, and the pairing check after the runs passed.
- **Exits:**
  - Every LiL run ended by its test.
  - L-BFGS: 18 by a test, 6 at the safeguard.
  - Adam then L-BFGS: 17 by a test, 3 at the safeguard.
  - NiL-Q: all 16 by its test (15 `stalled`, 1 `optimizer_stall`).
  - Levenberg-Marquardt: 8 by a test (4 `gtol`, 2 `ftol`, 2 `xtol`), 4 at the safeguard.
  - `trf` cross-check: 1 by a test, 11 at the safeguard.
- **8.3, `trf` beside LiL-Q:**
  - They return the same function in the norm of X: within 0.26% at P = 64 and 0.03% at P = 256, and to
    every printed figure at P = 576 to 2,304.
  - LiL-Q's time to the rule is below `trf`'s at P = 64 to 1,600; at P = 2,304 it is 43.3 s against 39.5 s.
    LiL-Q's time is the delivered one (the paper's protocol), `trf`'s is item 6's clock.
- **One fact to note in the Levenberg-Marquardt rows:** three runs at the LiL weight ended by their own test
  at an H^{2,1} error far above 1: P = 64 (663, `xtol`), P = 1,024 (233, `ftol`) and the deep network
  (1.0e6, `ftol`). One run at the network weight, P = 64, reached the safeguard at 3.1e3. The other eight
  are between 1.3e-4 and 0.40.
- **SUs:** 1,096 by the jobs' records (your projection about 2,000). FY2027's balance is now 3,673.55
  (Section 4).

## 1. The device choice of 8.4 for the large configurations

Per weight, the faster seed-0 L-BFGS run (`time_s`, setup and pretraining included). The remaining gravity
seeds' Adam then L-BFGS runs will use these devices.

| Configuration | Weight | CPU | A100 | Device |
|---|---|---|---|---|
| P = 2,500 | network | safeguard (1,200 s) | 484 s, `change` | A100 |
| P = 2,500 | LiL | safeguard | safeguard | CPU (see below) |
| deep network (8 x 20) | network | safeguard | 190 s, `change` | A100 |
| deep network (8 x 20) | LiL | safeguard | 701 s, `change` | A100 |

At P = 2,500 and the LiL weight, both runs reached the safeguard. The rule was applied as written, as for
item 6 without the gravity case: the two times differ by setup and pretraining only, and the CPU's was
0.1 s shorter. The record flags `both_budget`.

## 2. `setup_s` of the LiL-Q rows (your reply, Section 2)

Done for all four problems. Each LiL-Q row's note says where its `setup_s` comes from.

- **Bratu-type, both Buckley-Leverett cases (20 rows):** `setup_s` is the `trf` run's build at the same
  size, which builds the same system (S6). These delivered runs also recorded their own build, and it
  matches `trf`'s within a few milliseconds, except Bratu-type P = 25: 1.53 s against 0.004 s, the
  process's first run. The note gives the delivered run's own figure.
- **Poisson-Boltzmann (6 rows): `setup_s` left empty, which departs from your instruction.** Package 4's
  timing built the system inside the timed region, so the delivered `time_s` already includes the build.
  Filling `setup_s` as well would count the build twice. The note says so and gives `trf`'s build beside
  it.
- **The frozen-space LiL-Q rows of 8.4 (12):** these also build inside the timed region; their note already
  says so.

**A correction to the second report.** Section 3 said the reused LiL-Q rows' time is "to the rule, the
setup not timed". That holds for the Bratu-type and viscous Buckley-Leverett rows, but not for
Poisson-Boltzmann, whose time includes the build.

## 3. Allocation for the remaining gravity seeds (your reply, Section 3)

I will manage it as you asked, and the third report will give what it cost.
- **Estimate:** the remaining gravity seeds should cost about 2,700 SU. On viscous Buckley-Leverett, the
  remaining seeds' network jobs cost 2.75 times its seed 0 (2,708 against 986 SU); gravity's seed-0
  network jobs cost 981 SU.
- **Balance:** this fits within FY2027's balance.
- **A job whose request (its time limit times its rate) exceeds what is left on FY2027** goes to the
  second account, as for the remaining seeds of item 6 without the gravity case.

## 4. SUs and balances

| | SU |
|---|---|
| The gravity case's LiL runs and seed 0, on the jobs' records | 1,096 (requested 3,114; your projection about 2,000) |
| Item 6 so far | 12,597 |

**Balances:** FY2027 3,673.55 after this stage; the old account 280.42.

**A correction to the second report.** It gave FY2027's balance after the one-hidden-layer set as 4,991.85.
That reading was taken before Grace had charged all of that stage. When this stage was submitted, the
balance was 4,792.65, so the one-hidden-layer set's charge was complete by then. This stage then took it to
3,673.55.

## 5. Files

On `package6-results`, under `results/package6/`:
- `gravity_seed0.md`: this note.
- `P6_6/exits.csv`, `tables.md`, `tables.json`, `checks.json` (now with `K5_gravity` and the gravity S3),
  `trf_beside_lilq.json`: all stages so far.
- `P6_6/stages/package6_item6_gravity_seed0/`: Grace's folder, including:
  - `su_per_job.csv` and `sacct.txt`;
  - `P6_6/device_choice/`;
  - `P6_6/networks_checks/`;
  - `P6_checks/k5_gravity.json`.
- `P6_6/REDACTED_FILES.txt`: the files where placeholders replaced cluster paths, user names and accounts.
