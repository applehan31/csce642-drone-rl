#!/usr/bin/env bash
# Queue "last2", Stage 2 only. Start with:  nohup bash scripts/run_last2.sh > /dev/null 2>&1 &   Progress: logs/last2.log
#   1. (vii) residual-on-APF, wind curriculum, NO frame stack, 1M steps, seeds 0-2, two at a time
#      (no run starts after 15:15; a run still training at 15:40 is stopped and its best checkpoint evaluated)
#   2. held-out evaluation (4 winds x 2 noise, 200 episodes, seeds 20000+) -> results/stage2_eval_v3.csv
#   3. paired McNemar vs APF -> results/stage2_paired_v3.*   4. results/tables_stage2_v3.tex/.txt ; commit + push
set -u
cd "$(dirname "$0")/.."
source "$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh"
conda activate drones
mkdir -p logs results/v3_parts/stage2
LOG=logs/last2.log; MK=logs/last2; TAG=yonghee; GUST_HOLD=30
CUTOFF=${CUTOFF:-$(date -d "2026-12-04 15:15" +%s)}
TRAIN_END=${TRAIN_END:-$(date -d "2026-12-04 15:40" +%s)}
PARTS=results/v3_parts/stage2
EVJ=$(nproc)
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }
wait_for_slot() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n; done; }
step_done() { [ -f "${MK}_step$1.done" ]; }
mark() { touch "${MK}_step$1.done"; }
log "=== last2 queue started (pid $$) ==="

train_one() {   # seed
  local seed=$1 d="runs/ppo_stage2_wind0.05_seed$1_apfres_wc"
  if [ -f "$d/final_model.zip" ]; then log "step 1: skip $d (already trained)"; return; fi
  local now; now=$(date +%s)
  if [ "$now" -ge "$CUTOFF" ]; then log "step 1: CUTOFF reached, NOT started: seed $seed ($d)"; return; fi
  rm -rf "$d"      # only ever a half-finished run of this queue (new tag)
  log "step 1: train (vii) S2 residual-APF curriculum, no stack seed $seed -> $d (1000000 steps, n_envs=4)"
  timeout $((TRAIN_END - now)) python train.py --algo ppo --stage 2 --wind 0.05 --gust-hold $GUST_HOLD --seed "$seed" \
         --steps 1000000 --n-envs 4 --wind-curriculum --residual --prox 0.1 --log-std-init -1.5 --eval-episodes 50 \
         --eval-freq 50000 --tag apfres_wc > "logs/$(basename "$d").log" 2>&1
  if [ -f "$d/final_model.zip" ]; then log "step 1: done  $d  $(grep '^\[done\]' "logs/$(basename "$d").log" | sed 's/.*best/best/')"
  elif [ -f "$d/best_model.zip" ]; then log "step 1: STOPPED EARLY $d (time limit); best checkpoint so far is evaluated"
  else log "step 1: FAILED $d (see logs/$(basename "$d").log)"; fi
}
if ! step_done 1; then
  for s in 0 1 2; do wait_for_slot 2; train_one $s & done
  wait; mark 1
fi

eval_one() {    # policy wind noise
  local name part; name=$(basename "$1"); part="$PARTS/${name}_w$2_n$3.csv"
  [ -f "$part" ] && return
  if python evaluate.py --policy "$1" --stage 2 --wind "$2" --noise "$3" --gust-hold $GUST_HOLD \
        --episodes 200 --seed0 20000 --tag "$TAG" --out "$part.tmp" > /dev/null 2>&1; then
    mv "$part.tmp" "$part"; log "step 2: eval $name wind=$2 noise=$3 -> $(tail -1 "$part" | cut -d, -f9-11) (success,collision,timeout)"
  else rm -f "$part.tmp"; log "step 2: eval FAILED $name wind=$2 noise=$3"; fi
}
NEW=""
for d in runs/ppo_stage2_wind0.05_seed[0-9]_apfres_wc; do [ -f "$d/best_model.zip" ] && NEW="$NEW $d"; done
if ! step_done 2; then
  log "step 2: evaluating:$NEW"
  for w in 0.0 0.04 0.05 0.065; do for n in 0.0 0.2; do
    for p in $NEW; do wait_for_slot $EVJ; eval_one "$p" $w $n & done
  done; done
  wait
  out=results/stage2_eval_v3.csv
  { cat results/stage2_eval_v2.csv; for f in "$PARTS"/*_apfres_wc_w*.csv; do [ -f "$f" ] && tail -n +2 "$f"; done; } > "$out"
  log "step 2: wrote $out ($(($(wc -l < "$out") - 1)) rows = $(($(wc -l < results/stage2_eval_v2.csv) - 1)) old + new)"
  mark 2
fi
if ! step_done 3; then
  if [ -n "$NEW" ]; then
    log "step 3: paired analysis vs APF (new models only; earlier models are in results/stage2_paired_v2.csv)"
    python scripts/paired_v2.py --stage 2 --baseline apf --episodes 200 --jobs $EVJ --prefix results/stage2_paired_v3 \
        --check results/stage2_eval_v3.csv --models $NEW 2>&1 | grep "^\[paired\]\|^ *ppo_\|model \|Error\|Traceback" >> "$LOG"
  else log "step 3: no finished model, skipped"; fi
  mark 3
fi
if ! step_done 4; then
  log "step 4: Stage 2 v3 tables"
  python scripts/make_tables_stage2_v3.py 2>&1 | grep "^\[tables\|Error\|Traceback" >> "$LOG" || log "step 4: make_tables_stage2_v3.py FAILED"
  mark 4
fi
git add -A >> "$LOG" 2>&1
git commit -q -m "Stage 2 residual-on-APF with wind curriculum, no frame stack: evaluation, paired analysis, tables

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1
if GIT_TERMINAL_PROMPT=0 timeout 120 git push origin main >> "$LOG" 2>&1; then log "committed and pushed"
else
  GIT_TERMINAL_PROMPT=0 timeout 120 git fetch origin >> "$LOG" 2>&1 && git merge --no-edit origin/main >> "$LOG" 2>&1 \
    && GIT_TERMINAL_PROMPT=0 timeout 120 git push origin main >> "$LOG" 2>&1 && log "committed, merged remote, pushed" || log "committed; PUSH FAILED"
fi
touch logs/last2_all.done
log "=== last2 queue finished ==="
