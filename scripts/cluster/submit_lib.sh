# Shared by submit_wave1.sh ... submit_wave4.sh (sourced, with
# LILQ_WAVE set). Run the wave scripts from a login node:
#   bash scripts/cluster/submit_wave1.sh            (CLUSTER=grace is the default)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p logs   # sbatch does not create the --output directory
S=scripts/cluster
RESULTS="${LILQ_RESULTS:-$PWD/results}"   # LILQ_RESULTS: tests only

# Check the profile before submitting anything (a failure halfway would leave
# part of a wave queued).
CLUSTER="${CLUSTER:-grace}"
[[ -f $S/profiles/$CLUSTER.sh ]] || { echo "no profile $S/profiles/$CLUSTER.sh" >&2; exit 1; }
source $S/profiles/$CLUSTER.sh
[[ -n "$ACCOUNT" ]] || { echo "set LILQ_ACCOUNT to your HPRC allocation account (myproject -l)" >&2; exit 1; }
[[ -n "$CPU_PARTITION" && -n "${CPU_NODE_CORES:-}" ]] || { echo "the profile needs CPU_PARTITION and CPU_NODE_CORES" >&2; exit 1; }
export CLUSTER CPU_PARTITION LILQ_WAVE

# The code's commit (the bundle's, on the cluster) and a wave's locked commit.
code_commit() {
    python3 -c "import json; print(json.load(open('PROVENANCE.json'))['commit'])" 2>/dev/null \
        || git rev-parse HEAD 2>/dev/null || echo unknown
}
wave_commit() {   # wave_commit <N>: the commit results/wave<N> is locked to, or nothing
    python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['commit'])" "$RESULTS/wave$1/COMMIT" 2>/dev/null || true
}

# DRY_RUN=1: every job goes through `sbatch --test-only` -- the scheduler's own
# checks (Grace's job_submit rules, partitions, limits) and an estimated start --
# and nothing is submitted, charged or written; dependencies are left out (there
# are no job IDs). Run it before each wave.
DRY_RUN="${DRY_RUN:-0}"
dry_failed=""
if [[ "$DRY_RUN" == 1 ]]; then
    trap 'echo; if [[ -n "$dry_failed" ]]; then echo "DRY RUN FAILED for:$dry_failed (nothing was submitted)"; exit 1;
          else echo "DRY RUN OK: every job passed sbatch --test-only; nothing was submitted."; fi' EXIT
fi

# Before each wave: the balance, then an explicit go-ahead (YES=1 skips the question).
confirm_balance() {   # confirm_balance <the advisor's SU estimate for this wave>
    local what="wave $LILQ_WAVE"
    if [[ "$LILQ_WAVE" == p5c ]]; then   # Package 5, item 3, the CPU set (16 November 2026): results/package5_item3_cpu
        what="Package 5, item 3, the CPU set"
        echo "Package 5, item 3, the CPU set (results/package5_item3_cpu), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p5r ]]; then   # Package 5, item 3: the CPU network runs again, numpy first (17 November 2026)
        what="Package 5, item 3, the CPU network runs again"
        echo "Package 5, item 3, the CPU network runs again (results/package5_item3_cpu_rerun), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p5o ]]; then   # Package 5, item 3: the OpenMP library diagnostic (17 November 2026)
        what="Package 5, item 3, the OpenMP library diagnostic"
        echo "Package 5, item 3, the OpenMP library diagnostic (results/package5_item3_openmp), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p5k ]]; then   # Package 5, item 3: the OpenMP library of Package 1's Component A baselines (17 November 2026)
        what="Package 5, item 3, the OpenMP library of Component A's baselines"
        echo "Package 5, item 3, the OpenMP library of Component A's baselines (results/package5_item3_openmp_kovasznay), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p5e ]]; then   # Package 5, item 3: the C4 diagnostic, Buckley-Leverett LM (17 November 2026)
        what="Package 5, item 3, the C4 diagnostic"
        echo "Package 5, item 3, the C4 diagnostic (results/package5_item3_c4_diagnostic), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == a3e ]]; then   # Package 5, Addendum 3: the estimate stage (19 November 2026)
        what="Package 5, Addendum 3, the estimate stage"
        echo "Package 5, Addendum 3, the estimate stage (results/package5_a3_estimate), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p6 ]]; then   # Package 6 (7 December 2026), items 1 to 5: results/package6
        what="Package 6, items 1 to 5"
        echo "Package 6, items 1 to 5 (results/package6), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p6s ]]; then   # Package 6, item 6: the LiL runs and seed 0 of the networks: results/package6_item6_seed0
        what="Package 6, item 6, the seed-0 stage"
        echo "Package 6, item 6, the seed-0 stage (results/package6_item6_seed0), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p6r1 || "$LILQ_WAVE" == p6r2 ]]; then   # Package 6, item 6: the remaining seeds (p6r1: the FY2027 account's jobs, p6r2: the second account's)
        local dir=package6_item6_rest${LILQ_WAVE#p6r}
        what="Package 6, item 6, the remaining seeds, part ${LILQ_WAVE#p6r}"
        echo "Package 6, item 6, the remaining seeds, part ${LILQ_WAVE#p6r} (results/$dir), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p6q1 || "$LILQ_WAVE" == p6q2 ]]; then   # Package 6, item 6: the gravity case's remaining seeds (p6q1: the FY2027 account's jobs, p6q2: the second account's)
        local dir=package6_item6_gravity_rest${LILQ_WAVE#p6q}
        what="Package 6, item 6, the gravity case's remaining seeds, part ${LILQ_WAVE#p6q}"
        echo "Package 6, item 6, the gravity case's remaining seeds, part ${LILQ_WAVE#p6q} (results/$dir), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p6o ]]; then   # Package 6, item 6: seed 0 of Adam then L-BFGS on the device the advisor's ruling chose
        what="Package 6, item 6, seed 0 on the chosen device"
        echo "Package 6, item 6, seed 0 on the chosen device (results/package6_item6_override), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p6x ]]; then   # Package 6: LiL-Q at the larger gravity sizes (the reply to the gravity rows, Section 2)
        what="Package 6, LiL-Q at the larger gravity sizes"
        echo "Package 6, LiL-Q at the larger gravity sizes (results/package6_lilq_sizes), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p6g ]]; then   # Package 6, item 6: the gravity case's LiL runs and seed 0
        what="Package 6, item 6, the gravity case's LiL runs and seed 0"
        echo "Package 6, item 6, the gravity case's LiL runs and seed 0 (results/package6_item6_gravity_seed0), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p6h ]]; then   # Package 6, item 6: the one-hidden-layer set (8.4)
        what="Package 6, item 6, the one-hidden-layer set"
        echo "Package 6, item 6, the one-hidden-layer set (results/package6_item6_onehidden), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p6a ]]; then   # Package 6, item 6: the CPU-affinity diagnostic of the A100 pairs (14 December 2026)
        what="Package 6, item 6, the CPU-affinity diagnostic"
        echo "Package 6, item 6, the CPU-affinity diagnostic (results/package6_item6_affinity), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == a3f ]]; then   # Package 5, Addendum 3: the remaining runs, after the estimate
        what="Package 5, Addendum 3, the remaining runs"
        echo "Package 5, Addendum 3, the remaining runs (results/package5_a3_full), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p5g ]]; then   # Package 5, item 3, the A100 set: results/package5_item3_gpu
        what="Package 5, item 3, the A100 set"
        echo "Package 5, item 3, the A100 set (results/package5_item3_gpu), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p5a ]]; then   # Package 5, Addendum 2 (16 November 2026): results/package5_a2
        what="Package 5, Addendum 2"
        echo "Package 5, Addendum 2 (results/package5_a2), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p5t ]]; then   # Package 5, item 2: one run re-timed (14 November 2026): results/package5_retime
        what="Package 5, the re-time of one item 2 run"
        echo "Package 5, the re-time of one item 2 run (results/package5_retime), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p5 ]]; then   # Package 5 (13 November 2026), items 1, 2 and 4: results/package5
        what="Package 5, items 1, 2 and 4"
        echo "Package 5, items 1, 2 and 4 (results/package5), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p4 ]]; then   # Package 4 (12 November 2026): results/package4
        what="Package 4"
        echo "Package 4 (results/package4), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p3 ]]; then   # Package 3 (8 October 2026) and its Addendum 1: results/package3
        what="Package 3"
        echo "Package 3 (results/package3), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p2s2g ]]; then   # Stage 2's GPU addendum (batch 8): results/package2_stage2_gpu
        what="Package 2, stage 2, the GPU addendum"
        echo "Package 2, stage 2, the GPU addendum (results/package2_stage2_gpu), code at $(code_commit)."
    elif [[ "$LILQ_WAVE" == p2s* ]]; then   # Package 2's stages write results/package2_stage<N>
        what="Package 2, stage ${LILQ_WAVE#p2s}"
        echo "Package 2, stage ${LILQ_WAVE#p2s} (results/package2_stage${LILQ_WAVE#p2s}), code at $(code_commit)."
    else
        echo "Wave $LILQ_WAVE of 4 (results/wave$LILQ_WAVE), code at $(code_commit)."
    fi
    echo "Estimated request: $1. Read the 'Requested SUs' line sbatch prints for each job."
    if command -v myproject >/dev/null; then myproject -l || true; else echo "(myproject not found: check the balance another way)"; fi
    [[ "$DRY_RUN" == 1 ]] && { echo "DRY RUN: checking each job with sbatch --test-only."; return 0; }
    if [[ "${YES:-0}" != 1 ]]; then
        read -r -p "Balance checked; submit $what? [y/N] " answer
        [[ "$answer" =~ ^[yY] ]] || { echo "Nothing submitted."; exit 1; }
    fi
}

# sbatch can fail without a usable job ID (e.g. "Socket timed out"); stop at
# the first such failure. A timeout may still have queued the job, so check
# `squeue -u $USER` (and `sacct`) before resubmitting anything.
submitted=""
submit() {   # submit <variable> <job script> [sbatch options...]: sets <variable> to the job ID
    local var=$1 script=$2 id; shift 2
    if [[ "$DRY_RUN" == 1 ]]; then
        local args=() a
        for a in "$@"; do [[ "$a" == --dependency=* ]] || args+=("$a"); done
        printf '  %-28s ' "$(basename "$script")"
        if bash $S/sbatch.sh "$script" --test-only ${args[@]+"${args[@]}"} 2>&1 | tail -3 | tr '\n' ' '; [[ ${PIPESTATUS[0]} -eq 0 ]]; then
            echo
        else
            echo " <- FAILED"; dry_failed="$dry_failed $(basename "$script")"
        fi
        printf -v "$var" '%s' 0
        return 0
    fi
    id=$(bash $S/sbatch.sh "$script" --parsable "$@" | cut -d';' -f1) || true
    if [[ ! "$id" =~ ^[0-9]+$ ]]; then
        echo "submission failed for $script; submitted so far:${submitted:- none}." >&2
        echo "Check squeue -u \$USER before resubmitting." >&2
        exit 1
    fi
    submitted="$submitted $id"
    printf -v "$var" '%s' "$id"
    printf '  %-28s %s %s\n' "$(basename "$script")" "$id" "$*"
}
