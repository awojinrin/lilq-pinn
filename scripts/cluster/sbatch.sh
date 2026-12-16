#!/bin/bash
# Submit one job script with the resources its class needs on this cluster:
#   bash scripts/cluster/sbatch.sh <job.slurm> [extra sbatch options...]
# CLUSTER (grace, the default, or faster) picks profiles/$CLUSTER.sh. Each job
# script declares its class in a "# lilq-resources:" line:
#   timed       one A100 and all of the node's cores and memory, without
#               --exclusive: no other job fits on the node. Grace charges
#               192 SU/h for it (waves 2-3, sacct and myproject), as for an
#               --exclusive node with both A100s (wave 1), not the 120 SU/h
#               expected for one A100 (the advisor's reply to wave 1, item 2.3).
#               --mem=$NODE_MEM: Grace refuses --mem=0, "all of it".
#   timed-cpu   a whole CPU node (--exclusive): CPU-only timed work, same CPU
#               as the A100 nodes, no GPU surcharge (Addendum v2.2 Section 4.1)
#   shared-gpu  one A100, 8 cores, 32 GB (untimed GPU work)
#   cpu         24 cores, 32 GB, no GPU (untimed CPU work)
#   cpu-mem     24 cores, 96 GB, no GPU (untimed CPU work that needs more memory: Package 5's
#               p = 88 reference, about 38 GB; Beltrami B2, about 18 GB). 96 GB is under 24
#               cores' share of a node (360 GB / 48 x 24 = 180 GB), so it is billed as 24 cores:
#               Package 5's preflight checks the billing before the other jobs run.
#   gpu-pair    both A100s of a node and all of its cores and memory (192 SU/h, as `timed`): two
#               runs side by side, one per GPU (Package 5, item 3; the user's decision, 16 November 2026)
# LILQ_WAVE (1, 2, 3 or 4, Package 2's stages p2s1 and p2s2, or p3, p4, p5, p5t, p5a, p5c, p5g, p5o, p5r, p5k, p5e, a3e, a3f, p6, p6s, p6r1, p6r2, p6a, p6h, p6g, p6q1, p6q2, p6x, p6o) must be set: it picks the results folder,
# results/wave<N>, each locked to one commit (env.sh). Use this for
# resubmissions too (e.g. LILQ_WAVE=1 bash scripts/cluster/sbatch.sh job.slurm --array=2).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
CLUSTER="${CLUSTER:-grace}"
source "$here/profiles/$CLUSTER.sh"
[[ -n "$ACCOUNT" ]] || { echo "set LILQ_ACCOUNT to your HPRC allocation account (myproject -l)" >&2; exit 1; }
: "${LILQ_WAVE:?set LILQ_WAVE to 1, 2, 3, 4, p2s1, p2s2, p2s2g, p3, p4, p5, p5t, p5a, p5c, p5g, p5o, p5r, p5k, p5e, a3e, a3f, p6, p6s, p6r1, p6r2, p6a, p6h, p6g, p6q1, p6q2, p6x or p6o (the wave or stage this job belongs to)}"
[[ "$LILQ_WAVE" =~ ^([1234]|p2s[12]|p2s2g|p3|p4|p5|p5t|p5a|p5c|p5g|p5o|p5r|p5k|p5e|a3e|a3f|p6|p6s|p6r1|p6r2|p6a|p6h|p6g|p6q1|p6q2|p6x|p6o)$ ]] || { echo "LILQ_WAVE must be 1, 2, 3, 4, p2s1, p2s2, p2s2g, p3, p4, p5, p5t, p5a, p5c, p5g, p5o, p5r, p5k, p5e, a3e, a3f, p6, p6s, p6r1, p6r2, p6a, p6h, p6g, p6q1, p6q2 or p6x, not '$LILQ_WAVE'" >&2; exit 1; }
export CLUSTER LILQ_MODULES LILQ_WAVE

script="$1"; shift
class=$(sed -n 's/^# lilq-resources: \([a-z-]*\).*/\1/p' "$script")
case "$class" in
    timed)      res=(--partition="$GPU_PARTITION" --gres="$GPU_GRES" --ntasks=1
                     --cpus-per-task="$NODE_CORES" --mem="$NODE_MEM") ;;
    timed-cpu)  [[ -n "$CPU_PARTITION" && -n "${CPU_NODE_CORES:-}" && -n "${CPU_NODE_MEM:-}" ]] || { echo "profile needs CPU_PARTITION, CPU_NODE_CORES and CPU_NODE_MEM" >&2; exit 1; }
                res=(--partition="$CPU_PARTITION" --exclusive --ntasks=1
                     --cpus-per-task="$CPU_NODE_CORES" --mem="$CPU_NODE_MEM") ;;
    gpu-pair)   [[ -n "${GPU_PAIR_GRES:-}" ]] || { echo "profile needs GPU_PAIR_GRES (both GPUs of a node)" >&2; exit 1; }
                res=(--partition="$GPU_PARTITION" --gres="$GPU_PAIR_GRES" --ntasks=1
                     --cpus-per-task="$NODE_CORES" --mem="$NODE_MEM") ;;
    shared-gpu) res=(--partition="$GPU_PARTITION" --gres="$GPU_GRES" --ntasks=1 --cpus-per-task=8 --mem=32G) ;;
    cpu)        [[ -n "$CPU_PARTITION" ]] || { echo "set CPU_PARTITION (see sinfo -s)" >&2; exit 1; }
                res=(--partition="$CPU_PARTITION" --ntasks=1 --cpus-per-task=24 --mem=32G) ;;
    cpu-mem)    [[ -n "$CPU_PARTITION" ]] || { echo "set CPU_PARTITION (see sinfo -s)" >&2; exit 1; }
                res=(--partition="$CPU_PARTITION" --ntasks=1 --cpus-per-task=24 --mem=96G) ;;
    *)          echo "$script: no '# lilq-resources:' class" >&2; exit 1 ;;
esac
# --kill-on-invalid-dep: a job whose dependency can no longer be satisfied (the
# preflight failed, say) is cancelled instead of staying queued with its SUs
# booked (the advisor's reply to Addendum v2.2, item 1.2).
exec sbatch --account="$ACCOUNT" --export=ALL --kill-on-invalid-dep=yes "${res[@]}" "$@" "$script"
