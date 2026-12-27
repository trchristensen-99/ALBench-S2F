#!/bin/bash
# Count FULL GPUs by type, free and total, per node feature.
#
# WHY THIS EXISTS. A plain `sinfo` free-GPU count is inflated by MIG slices. bamgpu18 advertises
# 28 of gres/gpu:nvidia_h100_nvl_1g.12gb and reads as "28 free H100" in any count that sums
# gres/gpu, but a slice is not an H100: albench/core/time_budget.py costs one at 8.0x an H100
# (GPU_FACTORS MIG 8.0) and they live in their own `mig` QoS, so none of them can take a 300k
# design. On 2026-12-26 that single node was the whole difference between "16 H100 free" and the
# true figure, which was one.
#
# It also splits by node feature, because a bare total hides that most H100s are lab-priority
# hardware: `h100` is the general pool, while `h100_sxm`, `jtor_prio` and `koo_prio` are not
# generally schedulable and should not be counted as available to an ordinary job.
#
# HOW IT WORKS. GresUsed is per node and already excludes other people's partial allocations, so
# free = Gres - GresUsed. The type filter `^[hv]100$` keeps h100 and v100 and drops every MIG
# gres name, which are spelled nvidia_h100_nvl_<N>g.<M>gb.
#
# REMEMBER WHAT THIS DOES NOT TELL YOU. Free GPUs are not free capacity. A QoS caps JOBS PER USER
# as well as TRES, and on 2026-12-26 arm3's first design parked on QOSMaxJobsPerUserLimit with
# ten V100s idle, because `default` allows 8 jobs per user and ar195 held all 8. Check both:
#   squeue -u "$USER" -h -o "%q" | sort | uniq -c        # my jobs per QoS
#   sacctmgr -P show qos format=Name,MaxTRESPU,MaxJobsPU,MaxWall,Flags
# A lane cap looks exactly like ordinary queueing; read the pending REASON, not the count.
#
# Usage: scripts/gpufree.sh [partition]      (default: gpuq)

set -euo pipefail
PART="${1:-gpuq}"
SINFO="$(command -v sinfo || echo /cm/shared/apps/slurm/current/bin/sinfo)"

"$SINFO" -h -p "$PART" -N -O "NodeHost:12,Gres:34,GresUsed:34,Features:16" | awk '
{
  split($2, g, ":"); split($3, u, ":")
  type = g[2]
  if (type !~ /^[hv]100$/) next          # drops MIG slices (nvidia_h100_nvl_1g.12gb etc.)
  have = g[3] + 0
  sub(/\(.*/, "", u[3]); used = u[3] + 0 # GresUsed carries an (IDX:...) suffix
  key = sprintf("%-6s %-12s", type, $4)
  free[key] += have - used
  total[key] += have
}
END {
  for (k in free) printf "  %s %3d free of %3d\n", k, free[k], total[k]
}' | sort
