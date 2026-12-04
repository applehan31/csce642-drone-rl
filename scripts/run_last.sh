#!/usr/bin/env bash
# Last queue ("v3"), Stage 1 only. Start with:  nohup bash scripts/run_last.sh > /dev/null 2>&1 &
# Progress: logs/last.log. New tags only; nothing existing is overwritten.
#   1. training: (v) residual-on-PID, wind curriculum, NO frame stack, 1M steps, seeds 0-2 (two at a time)
#                (vi) PPO, wind curriculum only, 4M steps, seeds 0-2 (one at a time on all cores)
#      no new run starts after 13:30; a run still training at 14:10 is stopped (its best checkpoint is still evaluated)
#   2. held-out evaluation (4 winds x 2 noise, 100 episodes, seeds 20000+) -> results/stage1_eval_v3.csv
#   3. paired McNemar vs PID for (v) and (vi) -> results/stage1_paired_pid_v3.*
#   4. scripts/make_figures_v3.py -> results/tables_v3.tex, figures/v3/ ; commit + push
set -u
cd "$(dirname "$0")/.."
source "$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh"
conda activate drones
mkdir -p logs results/v3_parts/stage1
LOG=logs/last.log; MK=logs/last; TAG=yonghee; GUST_HOLD=30
CUTOFF=${CUTOFF:-$(date -d "2026-12-04 13:30" +%s)}      # no new training run starts after this
TRAIN_END=${TRAIN_END:-$(date -d "2026-12-04 14:10" +%s)} # training still running at this time is stopped
PARTS=results/v3_parts
EVJ=$(nproc)

log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }
wait_for_slot() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n; done; }
step_done() { [ -f "${MK}_step$1.done" ]; }
mark() { touch "${MK}_step$1.done"; }
log "=== last queue started (pid $$) ==="

train_one() {   # what tag steps n_envs seed extra-args...
  local what=$1 tag=$2 steps=$3 nenv=$4 seed=$5; shift 5
  local d="runs/ppo_stage1_wind0.05_seed${seed}_${tag}"
  if [ -f "$d/final_model.zip" ]; then log "step 1: skip $d (already trained)"; return; fi
  local now; now=$(date +%s)
  if [ "$now" -ge "$CUTOFF" ]; then log "step 1: CUTOFF reached, NOT started: $what seed $seed ($d)"; return; fi
  rm -rf "$d"      # only ever a half-finished run of this queue (new tag)
  log "step 1: train $what seed $seed -> $d ($steps steps, n_envs=$nenv)"
  timeout $((TRAIN_END - now)) python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold $GUST_HOLD --seed "$seed" \
         --steps "$steps" --n-envs "$nenv" --wind-curriculum --tag "$tag" "$@" > "logs/$(basename "$d").log" 2>&1
  if [ -f "$d/final_model.zip" ]; then log "step 1: done  $d  $(grep '^\[done\]' "logs/$(basename "$d").log" | sed 's/.*best/best/')"
  elif [ -f "$d/best_model.zip" ]; then log "step 1: STOPPED EARLY $d (time limit); best checkpoint so far is evaluated"
  else log "step 1: FAILED $d (see logs/$(basename "$d").log)"; fi
}
RES_ARGS="--log-std-init -1.5 --eval-episodes 50 --eval-freq 50000"     # same as run (iv)
if ! step_done 1; then
  for s in 0 1 2; do wait_for_slot 2
    train_one "(v) S1 residual-PID curriculum, no stack" pidres_wc 1000000 4 $s --residual-pid $RES_ARGS & done
  wait
  for s in 0 1 2; do train_one "(vi) S1 PPO curriculum only 4M" wc4M 4000000 "$(nproc)" $s; done
  mark 1
fi

eval_one() {    # policy wind noise
  local name part; name=$(basename "$1"); part="$PARTS/stage1/${name}_w$2_n$3.csv"
  [ -f "$part" ] && return
  if python evaluate.py --policy "$1" --stage 1 --wind "$2" --noise "$3" --gust-hold $GUST_HOLD \
        --episodes 100 --seed0 20000 --tag "$TAG" --out "$part.tmp" > /dev/null 2>&1; then
    mv "$part.tmp" "$part"; log "step 2: eval $name wind=$2 noise=$3 -> $(tail -1 "$part" | cut -d, -f9-11) (success,collision,timeout)"
  else rm -f "$part.tmp"; log "step 2: eval FAILED $name wind=$2 noise=$3"; fi
}
NEW=""
for d in runs/ppo_stage1_wind0.05_seed[0-9]_pidres_wc runs/ppo_stage1_wind0.05_seed[0-9]_wc4M; do [ -f "$d/best_model.zip" ] && NEW="$NEW $d"; done
if ! step_done 2; then
  log "step 2: evaluating:$NEW"
  for w in 0.0 0.04 0.05 0.065; do for n in 0.0 0.2; do
    for p in $NEW; do wait_for_slot $EVJ; eval_one "$p" $w $n & done
  done; done
  wait
  out=results/stage1_eval_v3.csv
  { cat results/stage1_eval_v2.csv; for f in "$PARTS"/stage1/*.csv; do [ -f "$f" ] && tail -n +2 "$f"; done; } > "$out"
  log "step 2: wrote $out ($(($(wc -l < "$out") - 1)) rows = $(($(wc -l < results/stage1_eval_v2.csv) - 1)) old + new)"
  mark 2
fi

if ! step_done 3; then
  if [ -n "$NEW" ]; then
    log "step 3: paired analysis vs PID"
    python scripts/paired_v2.py --stage 1 --baseline pid --episodes 100 --jobs $EVJ --prefix results/stage1_paired_pid_v3 \
        --check results/stage1_eval_v3.csv --models $NEW 2>&1 | grep "^\[paired\]\|^ *ppo_\|model \|Error\|Traceback" >> "$LOG"
  else log "step 3: no finished model, skipped"; fi
  mark 3
fi

if ! step_done 4; then
  log "step 4: v3 figure and tables"
  python scripts/make_figures_v3.py 2>&1 | grep "^\[figures\|Error\|Traceback" >> "$LOG" || log "step 4: make_figures_v3.py FAILED"
  mark 4
fi
git add -A >> "$LOG" 2>&1
git commit -q -m "v3 Stage 1 experiments: residual-on-PID without frame stack, 4M-step curriculum PPO; evaluation, paired analysis, figure, tables

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1
if GIT_TERMINAL_PROMPT=0 timeout 120 git push origin main >> "$LOG" 2>&1; then log "committed and pushed"
else
  GIT_TERMINAL_PROMPT=0 timeout 120 git fetch origin >> "$LOG" 2>&1 && git merge --no-edit origin/main >> "$LOG" 2>&1 \
    && GIT_TERMINAL_PROMPT=0 timeout 120 git push origin main >> "$LOG" 2>&1 && log "committed, merged remote, pushed" || log "committed; PUSH FAILED"
fi
touch logs/last_all.done
log "=== last queue finished ==="
