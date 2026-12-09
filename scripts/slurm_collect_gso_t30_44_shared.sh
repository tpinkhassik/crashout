#!/usr/bin/env bash
#SBATCH --job-name=gso-shared
#SBATCH --account=oasys
#SBATCH --partition=csail-shared-h200
#SBATCH --qos=shared-if-available
#SBATCH --requeue
#SBATCH --array=0-14
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%A_%a.out

# Resumable shared collection for GSO (libero_goal, libero_spatial, libero_object)
# trial_id 30..44 (15 shards x 30 episodes = 450 episodes).
set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"

TASK_ID=${SLURM_ARRAY_TASK_ID:?must run as Slurm array}
TRIAL=$((30 + TASK_ID))

ROOT="$WORK_DIR/runs/gso_t30_44_collect"
NAME="gso_t${TRIAL}"
ATTEMPT="r${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
RUN="$ROOT/${NAME}_${ATTEMPT}"
EP_FILE="$ROOT/episodes/${NAME}_${ATTEMPT}.json"
mkdir -p "$ROOT/episodes"

REMAINING_N=$(python3 - "$ROOT" "$TRIAL" "$EP_FILE" << 'PY'
import glob, json, os, sys

root, trial, ep_file = sys.argv[1], int(sys.argv[2]), sys.argv[3]
suites = ["libero_goal", "libero_spatial", "libero_object"]
done = set()
for path in glob.glob(os.path.join(root, f"gso_t{trial}_*", "val_dumps", "eval_0.jsonl")):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                env = rec.get("extra_fields", {}).get("episode", {}).get("env", {})
                if env.get("suite") in suites and int(env.get("trial_id", -1)) == trial:
                    done.add((env["suite"], int(env["task_id"])))
            except Exception:
                pass

products = []
total_rem = 0
for s in suites:
    rem = [t for t in range(10) if (s, t) not in done]
    if rem:
        products.append({"suite": [s], "task_id": rem, "trial_id": [trial]})
        total_rem += len(rem)

if products:
    spec = {
        "env_class": "pear.envs.libero.env.LiberoEnv",
        "data_source": "suite",
        "env": products,
    }
    with open(ep_file, "w") as f:
        json.dump(spec, f, indent=1)
print(total_rem)
PY
)

if [ "$REMAINING_N" -eq 0 ]; then
  echo "[$(date +%T)] Shard $NAME already 100% complete (30/30 eps). Skipping."
  exit 0
fi

SESS=$(( REMAINING_N < 8 ? REMAINING_N : 8 ))
EXTRA_ARGS=(transfer_queue.backend.SimpleStorage.num_data_storage_units=4)
if [ "$SESS" -lt 8 ]; then
  EXTRA_ARGS+=(run_sizes.seqs_per_agent_worker=1)
fi

mkdir -p "$RUN"

# Ports 58000..62499: disjoint from Ray defaults (8265, 10001, 52365) and l90 scripts
RAY_PORT=$((6700 + TASK_ID))
MIN_WORKER_PORT=$((58000 + TASK_ID * 300))
MAX_WORKER_PORT=$((MIN_WORKER_PORT + 299))
RAY_TEMP_DIR="/var/tmp/$USER/pear/ray_gso_${SLURM_JOB_ID}_${TASK_ID}"
trap 'rm -rf "$RAY_TEMP_DIR"' EXIT

echo "[$(date +%T)] GSO shared | host=$(hostname) | $NAME ($ATTEMPT) | remaining=$REMAINING_N/30 | sess=$SESS | ray=$RAY_PORT"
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
