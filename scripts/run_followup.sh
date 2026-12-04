#!/usr/bin/env bash
# Follow-up queue: waits for scripts/run_final.sh to finish, then runs unattended. Start with:
#   nohup bash scripts/run_followup.sh > /dev/null 2>&1 &
# Progress: logs/followup.log. Finished steps leave logs/followup<SFX>_step<N>.done and are skipped on re-run.
#   1. Stage 1 PPO at wind 0.05, 2M steps, seeds 0-2 (tag "2M"), evaluated on the held-out Stage 1 grid
#   2. Stage 2 paired analysis APF vs residual (exact McNemar)
#   3. figures + videos again, then commit and push
# Test overrides: SMOKE=1 (no waiting, no git, no step 3, separate markers), TRAIN_STEPS, N_ENVS, EPISODES, LABEL.
set -u
cd "$(dirname "$0")/.."
source "$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh"
conda activate drones
mkdir -p logs results/stage1_parts

SMOKE=${SMOKE:-0}
LABEL=${LABEL:-2M}                      # run-directory tag of the long PPO runs
TRAIN_STEPS=${TRAIN_STEPS:-2000000}
N_ENVS=${N_ENVS:-$(nproc)}
EPISODES=${EPISODES:-100}               # same as scripts/run_stage1.sh
EVAL_JOBS=${EVAL_JOBS:-$(nproc)}
TAG=yonghee
GUST_HOLD=30
SFX=$([ "$SMOKE" = 1 ] && echo "_smoke" || echo "")
LOG=logs/followup$SFX.log
S1_OUT=results/stage1_eval_$TAG$SFX.csv
QUEUE_PID=${QUEUE_PID:-30848}           # pid of the running scripts/run_final.sh

log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }
wait_for_slot() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n; done; }
step_done() { [ -f "logs/followup${SFX}_step$1.done" ]; }
mark() { touch "logs/followup${SFX}_step$1.done"; }

log "=== follow-up started (pid $$) ==="
if [ "$SMOKE" != 1 ]; then
  log "waiting for scripts/run_final.sh (logs/final_all.done)"
  until [ -f logs/final_all.done ]; do
    if ! kill -0 "$QUEUE_PID" 2>/dev/null && ! pgrep -f "bash scripts/run_final.sh" > /dev/null; then
      sleep 5
      [ -f logs/final_all.done ] || log "WARNING: run_final.sh is not running and logs/final_all.done is missing; continuing anyway"
      break
    fi
    sleep 30
  done
  log "run_final.sh finished; starting follow-up"
fi

# ---- 1. Stage 1 PPO, wind 0.05, long training, one run at a time on all cores ---------------------------
run_dir() { echo "runs/ppo_stage1_wind0.05_seed$1_$LABEL"; }
eval_one() {    # policy wind noise   (same call as scripts/run_stage1.sh)
  local name part; name=$(basename "$1"); part="results/stage1_parts/${name}_w$2_n$3.csv"
  [ -f "$part" ] && return
  if python evaluate.py --policy "$1" --stage 1 --wind "$2" --noise "$3" --gust-hold $GUST_HOLD \
        --episodes "$EPISODES" --seed0 20000 --tag "$TAG" --out "$part.tmp" > /dev/null 2>&1; then
    mv "$part.tmp" "$part"; log "step 1: eval $name wind=$2 noise=$3 -> $(tail -1 "$part" | cut -d, -f9-11) (success,collision,timeout)"
  else rm -f "$part.tmp"; log "step 1: eval FAILED $name wind=$2 noise=$3"; fi
}
if ! step_done 1; then
  for s in 0 1 2; do
    d=$(run_dir $s)
    if [ -f "$d/final_model.zip" ]; then log "step 1: skip $d (already trained)"; continue; fi
    rm -rf "$d"
    log "step 1: train $d ($TRAIN_STEPS steps, n_envs=$N_ENVS)"
    python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold $GUST_HOLD --seed $s --steps "$TRAIN_STEPS" \
           --n-envs "$N_ENVS" --tag "$LABEL" > "logs/$(basename "$d").log" 2>&1
    if [ -f "$d/final_model.zip" ]; then log "step 1: done  $d  $(grep '^\[done\]' "logs/$(basename "$d").log" | sed 's/.*best/best/')"
    else log "step 1: FAILED $d (see logs/$(basename "$d").log)"; fi
  done
  for s in 0 1 2; do
    d=$(run_dir $s); [ -f "$d/best_model.zip" ] || continue
    for w in 0.0 0.04 0.05 0.065; do for n in 0.0 0.2; do
      wait_for_slot "$EVAL_JOBS"; eval_one "$d" "$w" "$n" &
    done; done
  done
  wait
  # re-merge the Stage 1 table: 500k and long runs side by side (the policy column carries the run name, e.g. ..._2M)
  first=$(ls results/stage1_parts/*.csv | head -1)
  { head -1 "$first"; for f in results/stage1_parts/*.csv; do tail -n +2 "$f"; done; } > "$S1_OUT"
  log "step 1: wrote $S1_OUT ($(($(wc -l < "$S1_OUT") - 1)) rows, $(grep -c "_$LABEL," "$S1_OUT") from the $LABEL runs)"
  curves=results/stage1_train_curves_${TAG}_$LABEL.csv
  : > "$curves"
  for f in runs/ppo_stage1_wind0.05_seed*_$LABEL/eval.csv; do
    [ -f "$f" ] || continue
    awk -v m="$TAG" -v r="$(basename "$(dirname "$f")")" -v first="$([ -s "$curves" ] && echo 0 || echo 1)" \
        'NR==1 { if (first == 1) print "machine,run," $0; next } { print m "," r "," $0 }' "$f" >> "$curves"
  done
  mark 1
fi

# ---- 2. Stage 2 paired analysis (re-runs APF + residual models at noise 0, saving per-episode outcomes) ---
if ! step_done 2; then
  log "step 2: paired analysis"
  if [ "$SMOKE" = 1 ]; then extra="--episodes 6 --jobs 2 --prefix results/smoke_stage2 --models runs/ppo_stage2_wind0.05_seed0_res"; else extra=""; fi
  if python scripts/paired_stage2.py $extra 2>&1 | grep "^\[paired\]\|^ *[0-9]\|train_wind\|Error\|Traceback" >> "$LOG"; then mark 2
  else log "step 2: paired_stage2.py FAILED"; fi
fi

# ---- 3. Figures, tables and videos again ---------------------------------------------------------------
if [ "$SMOKE" != 1 ] && ! step_done 3; then
  log "step 3: figures"
  python scripts/make_figures.py 2>&1 | grep "^\[figures\]\|Error\|Traceback" >> "$LOG" || log "step 3: make_figures.py FAILED"
  # Stage 1 video: the wind-0.05 PPO model with the best held-out success at wind 0.05, noise 0
  best=$(for d in runs/ppo_stage1_wind0.05_seed*_gh30 runs/ppo_stage1_wind0.05_seed*_$LABEL; do
           p="results/stage1_parts/$(basename "$d")_w0.05_n0.0.csv"
           [ -f "$p" ] && [ -f "$d/best_model.zip" ] && echo "$(tail -1 "$p" | cut -d, -f9) $d"
         done | sort -g | tail -1 | cut -d' ' -f2)
  log "step 3: videos (Stage 1 model: ${best:-default})"
  S1_RUN=${best:-runs/ppo_stage1_wind0.05_seed0_gh30} bash scripts/make_final_videos.sh >> "$LOG" 2>&1 || log "step 3: make_final_videos.sh FAILED"
  mark 3
fi

if [ "$SMOKE" != 1 ]; then
  git add -A >> "$LOG" 2>&1
  git commit -q -m "Follow-up: Stage 1 PPO 2M-step runs, Stage 2 paired McNemar analysis, final figures and videos

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1
  if GIT_TERMINAL_PROMPT=0 timeout 120 git push origin main >> "$LOG" 2>&1; then log "committed and pushed"
  else log "committed; PUSH FAILED"; fi
  touch logs/followup_all.done
fi
log "=== follow-up finished ==="
