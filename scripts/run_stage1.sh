#!/usr/bin/env bash
# Stage 1 final experiments (no obstacles, gust_hold=30). Resumable: finished runs/evals are skipped.
#
#   conda activate drones
#   MACHINE_TAG=lab2 bash scripts/run_stage1.sh
#
# Optional: SAC_JOBS=<parallel SAC runs> (default: nproc), EVAL_JOBS=<parallel evals> (default: nproc), PY=<python>.
set -u
cd "$(dirname "$0")/.."

PY=${PY:-python}
TAG=${MACHINE_TAG:-$(hostname)}
NPROC=$(nproc)
SAC_JOBS=${SAC_JOBS:-$NPROC}
EVAL_JOBS=${EVAL_JOBS:-$NPROC}

GUST_HOLD=30
TRAIN_WINDS="0.0 0.05"
SEEDS="0 1 2"
EVAL_WINDS="0.0 0.04 0.05 0.065"
EVAL_NOISES="0.0 0.2"      # 0.2: PID drops to 96% success at no wind (0.1 -> 100%, 0.3 -> 34%)
PPO_STEPS=${PPO_STEPS:-500000}
SAC_STEPS=${SAC_STEPS:-1000000}
EPISODES=${EPISODES:-100}

mkdir -p logs results/stage1_parts
run_dir() { echo "runs/$1_stage1_wind$2_seed$3_gh30"; }   # must match train.py's naming with --tag gh30
wait_for_slot() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n; done; }

train_one() {   # algo wind seed steps n_envs
  local d; d=$(run_dir "$1" "$2" "$3")
  if [ -f "$d/final_model.zip" ]; then echo "[skip ] $d (already trained)"; return; fi
  rm -rf "$d"   # drop a half-finished run so its CSVs are not mixed with the new one
  echo "[train] $d  ($4 steps, n_envs=$5)  $(date +%H:%M:%S)"
  $PY train.py --algo "$1" --stage 1 --wind "$2" --gust-hold $GUST_HOLD --seed "$3" --steps "$4" \
        --n-envs "$5" --tag gh30 > "logs/$(basename "$d").log" 2>&1
  if [ -f "$d/final_model.zip" ]; then echo "[done ] $d  $(grep '^\[done\]' "logs/$(basename "$d").log" | sed 's/.*throughput/throughput/')"
  else echo "[FAIL ] $d  see logs/$(basename "$d").log"; fi
}

eval_one() {    # policy wind noise
  local name part; name=$(basename "$1"); part="results/stage1_parts/${name}_w$2_n$3.csv"
  if [ -f "$part" ]; then return; fi
  if $PY evaluate.py --policy "$1" --stage 1 --wind "$2" --noise "$3" --gust-hold $GUST_HOLD \
        --episodes $EPISODES --seed0 20000 --tag "$TAG" --out "$part.tmp" > /dev/null 2>&1; then
    mv "$part.tmp" "$part"; echo "[eval ] $name wind=$2 noise=$3: $(tail -1 "$part" | cut -d, -f9-11) (success,collision,timeout rates)"
  else rm -f "$part.tmp"; echo "[FAIL ] eval $name wind=$2 noise=$3"; fi
}

echo "=== machine=$TAG nproc=$NPROC  PPO: one run at a time, n_envs=$NPROC | SAC: $SAC_JOBS in parallel ==="

echo "--- 1/3 PPO training (6 runs) ---"
for w in $TRAIN_WINDS; do for s in $SEEDS; do train_one ppo "$w" "$s" $PPO_STEPS "$NPROC"; done; done

echo "--- 2/3 SAC training (6 runs) ---"
for w in $TRAIN_WINDS; do for s in $SEEDS; do wait_for_slot "$SAC_JOBS"; train_one sac "$w" "$s" $SAC_STEPS 1 & done; done
wait

echo "--- 3/3 evaluation ($EPISODES episodes each) ---"
POLICIES="pid random"
for a in ppo sac; do for w in $TRAIN_WINDS; do for s in $SEEDS; do
  d=$(run_dir $a "$w" "$s"); [ -f "$d/best_model.zip" ] && POLICIES="$POLICIES $d"
done; done; done
for p in $POLICIES; do for w in $EVAL_WINDS; do for n in $EVAL_NOISES; do
  wait_for_slot "$EVAL_JOBS"; eval_one "$p" "$w" "$n" &
done; done; done
wait

# merge: evaluation table + training curves, each with a machine column
out="results/stage1_eval_$TAG.csv"
first=$(ls results/stage1_parts/*.csv | head -1)
{ head -1 "$first"; for f in results/stage1_parts/*.csv; do tail -n +2 "$f"; done; } > "$out"
curves="results/stage1_train_curves_$TAG.csv"
: > "$curves"
for f in runs/*_stage1_*_gh30/eval.csv; do
  [ -f "$f" ] || continue
  awk -v m="$TAG" -v r="$(basename "$(dirname "$f")")" -v first="$([ -s "$curves" ] && echo 0 || echo 1)" \
      'NR==1 { if (first == 1) print "machine,run," $0; next } { print m "," r "," $0 }' "$f" >> "$curves"
done
echo "=== finished: $out ($(($(wc -l < "$out") - 1)) rows), $curves ==="
