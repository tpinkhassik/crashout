#!/usr/bin/env bash
#SBATCH --job-name=l90-shared
#SBATCH --account=oasys
#SBATCH --partition=csail-shared-h200
#SBATCH --qos=shared-if-available
#SBATCH --requeue
#SBATCH --array=0-89%32
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%A_%a.out

# Stream B (preemptible, episode-level resumable):
# libero_90 backward trial_id 29 -> 0 (30 trials x 90 tasks = 2,700 eps, 30 tasks/shard).
# NEVER deletes partial shards on preemption: scans all prior runs for this shard,
# writes only the remaining task_ids, and outputs into a fresh attempt directory.
set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"

TASK_ID=${SLURM_ARRAY_TASK_ID:?must run as Slurm array}
TRIAL=$((29 - TASK_ID / 3))
PART=$((TASK_ID % 3))
TASK_START=$((PART * 30))
TASK_END=$((TASK_START + 29))

ROOT="$WORK_DIR/runs/l90_collect"
NAME="l90_t${TRIAL}_p${PART}"
ATTEMPT="r${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
RUN="$ROOT/${NAME}_${ATTEMPT}"
EP_FILE="$ROOT/episodes/${NAME}_${ATTEMPT}.json"
mkdir -p "$ROOT/episodes"

# Compute exact remaining task_ids across all prior attempts for this shard
REMAINING_N=$(python3 - "$ROOT" "$NAME" "$TRIAL" "$TASK_START" "$TASK_END" "$EP_FILE" << 'PY'
import glob, json, os, sys

root, name, trial, t_start, t_end, ep_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
done = set()
for path in glob.glob(os.path.join(root, f"{name}*", "val_dumps", "eval_0.jsonl")):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                env = rec.get("extra_fields", {}).get("episode", {}).get("env", {})
                if env.get("suite") == "libero_90" and int(env.get("trial_id", -1)) == trial:
                    done.add(int(env["task_id"]))
            except Exception:
                pass

remaining = [t for t in range(t_start, t_end + 1) if t not in done]
if remaining:
    spec = {
        "env_class": "pear.envs.libero.env.LiberoEnv",
        "data_source": "suite",
        "env": {
            "suite": ["libero_90"],
            "task_id": remaining,
            "trial_id": [trial],
        },
    }
    with open(ep_file, "w") as f:
        json.dump(spec, f, indent=1)
print(len(remaining))
PY
)

if [ "$REMAINING_N" -eq 0 ]; then
  echo "[$(date +%T)] Shard $NAME already 100% complete (30/30 eps across prior attempts). Skipping."
  exit 0
fi

SESS=$(( REMAINING_N < 8 ? REMAINING_N : 8 ))
EXTRA_ARGS=(transfer_queue.backend.SimpleStorage.num_data_storage_units=4)
if [ "$SESS" -lt 8 ]; then
  EXTRA_ARGS+=(run_sizes.seqs_per_agent_worker=1)
fi

mkdir -p "$RUN"

# Disjoint from Stream A (6410-6429, 3000-8999) and Ray defaults (10001, 8265)
RAY_PORT=$((6500 + TASK_ID))
MIN_WORKER_PORT=$((10300 + TASK_ID * 300))
MAX_WORKER_PORT=$((MIN_WORKER_PORT + 299))
RAY_TEMP_DIR="/var/tmp/$USER/pear/ray_b_${SLURM_JOB_ID}_${TASK_ID}"
trap 'rm -rf "$RAY_TEMP_DIR"' EXIT

echo "[$(date +%T)] Stream B | host=$(hostname) | $NAME ($ATTEMPT) | remaining=$REMAINING_N/30 | sess=$SESS | ray=$RAY_PORT"
RAY_PORT="$RAY_PORT" \
  RAY_TEMP_DIR="$RAY_TEMP_DIR" \
  MIN_WORKER_PORT="$MIN_WORKER_PORT" \
  MAX_WORKER_PORT="$MAX_WORKER_PORT" \
  NUM_CPUS=24 \
  LIBERO_SERVERS="$SESS" \
  SESSIONS_PER_REPLICA="$SESS" \
  EPISODES="$EP_FILE" \
  RUN="$RUN" \
  bash "$REPO/scripts/collect.sh" "${EXTRA_ARGS[@]}"

DONE=$(wc -l < "$RUN/val_dumps/eval_0.jsonl")
echo "[$(date +%T)] Finished $NAME ($ATTEMPT): saved $DONE/$REMAINING_N remaining episodes."
