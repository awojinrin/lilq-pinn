# Computational Package 6 results (items 1 to 5, and Addendum 1)

This is `package6_results/`, for items 1 to 5 of Computational Package 6 (the advisor's instructions of
7 December 2026) and for Addendum 1 (square collocation on the Bratu-type problem, 8 December 2026).
The branch holds `v3-dev` at `a2db6b6` and adds only `results/package6/`.

**Start with `report.md`.** It ends with a list of its files.

**Commits:**
- **The runs:** the eight Grace jobs of 8 December 2026 ran at `18ac56a` (`COMMIT`), under the source
  lock.
- **After the runs:** `a2db6b6` adds the assembly (`experiments/p6_assemble.py`, its tests and a
  DECISIONS entry). No code a run uses changed between the runs and the assembly. The assembly
  reruns the summaries only.
- **Where they are recorded:** `provenance.json` records the runs' commit, the assembly's and the
  commits between. `DECISIONS_package6.md` gives the reasons.

**What is Grace's.** Every run folder, table, log and timing is as Grace wrote it. The cluster did not
have the advisor's expected files, so the assembly reran the summaries on Grace's files with them:
- the comparisons with the advisor's values: `P6_1_bratu_type/compare_expected.csv`,
  `P6_1_bratu_type/compare_square_expected.csv` (Addendum 1), `P6_2_bl_gravity30/compare_expected.csv`,
  `P6_3_estimate/compare_expected.json`, and the comparisons in `P6_4_ladders/summary.json` and
  `P6_5_reuse/summary.json`;
- `P6_checks/k3_compared.json`: check K3 with the advisor's three rows (Grace's `k3.json` is kept);
- `checks.json`: K1 to K4;
- `reference_norms.json`: the norm of every reference, so that every relative error can be read as
  an absolute one;
- the summaries also rewrote Grace's tables. The tables kept here are Grace's. Every column agreed
  exactly except delta_P's (the error of the best approximation), which differ by round-off of at
  most 1.7e-7 relative. These differences are recorded in `table_rerun_differences.json`.

**Written at the assembly, not on Grace:**
- **Item 2's tables** (`P6_2_bl_gravity30/terminal.csv`, `references.json`). Item 2's summary was
  stopped on Grace by the report job's 5-minute limit. Its runs had all finished and written their
  records. The tables are built from those records.
- **Addendum 1's comparison** uses the addendum's printed table, transcribed. Its file
  (`expected_square_bratu_type.json`) was not in the advisor's folder. The transcription's SHA-256
  is in `provenance.json`.

The advisor's own files (the instructions, the expected values, his reference scripts) are not
included.

**Cost:** `su.csv` gives the SUs per job at Grace's rates: 236.8 SU in all. The report job's line
comes from `sacct` after it ended. Its log is in `slurm_logs/`, but it is not in `sacct.txt`, which
was written inside that job.

**Redactions.** Before publishing, these were replaced by placeholders in the text files listed in
`REDACTED_FILES.txt`:
- the cluster user's scratch path (`$SCRATCH`);
- the HPRC allocation account (`<account>`);
- the user name (`<user>`);
- the laptop's host name, where the bundle was built (`<laptop-host>`).

Nothing else changed. Every number, every binary file (`*.npy`, `*.npz`) and every CSV is as
assembled; the only numbers removed are the account numbers. The authors keep the unredacted
originals.
