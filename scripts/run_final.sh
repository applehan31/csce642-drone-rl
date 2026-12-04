#!/usr/bin/env bash
# Final experiment queue (unattended, resumable). Start with:
#   nohup bash scripts/run_final.sh > /dev/null 2>&1 &
# Progress: logs/final.log. A finished block leaves logs/final_block<N>.done and is skipped on re-run.
set -u
cd "$(dirname "$0")/.."
source "$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh"
conda activate drones
export PY=python
mkdir -p logs results/stage2_parts
LOG=logs/final.log
TAG=yonghee
GUST_HOLD=30
FINAL_SEED0=20000            # held-out evaluation seeds (checkpoint selection used 10000-10049)
PURE_PPO=runs/ppo_stage2_wind0.0_seed0_trackA

log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }
wait_for_slot() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n; done; }
block_done() { [ -f "logs/final_block$1.done" ]; }
finish_block() {   # number, commit message
  touch "logs/final_block$1.done"
  git add -A >> "$LOG" 2>&1
  git commit -q -m "Final experiments: block $1 - $2

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1
  if GIT_TERMINAL_PROMPT=0 timeout 120 git push origin main >> "$LOG" 2>&1; then log "block $1 done, committed and pushed"
  else log "block $1 done, committed; PUSH FAILED"; fi
}

log "=== queue started (pid $$) ==="

# ---- 1. Track A (pure PPO, Stage 2): wait for the running job, record its result -------------------------
if ! block_done 1; then
  log "block 1: waiting for Track A ($PURE_PPO)"
  until [ -f "$PURE_PPO/final_model.zip" ]; do sleep 20; done
  log "block 1: Track A finished: $(grep '^\[done\]' logs/trackA.log | sed 's/.*-> //')"
  log "block 1: Track A best eval row: $(sort -t, -k4,4 -g "$PURE_PPO/eval.csv" | tail -1 | cut -d, -f1,4-6)  (timesteps,success,collision,timeout)"
  finish_block 1 "Track A (pure PPO Stage 2) result"
fi

# ---- 2. Stage 2 residual-on-APF training: 4 envs per run, 2 runs at a time ------------------------------
train_res() {   # wind seed
  local d="runs/ppo_stage2_wind$1_seed$2_res"
  if [ -f "$d/final_model.zip" ]; then log "block 2: skip $d (already trained)"; return; fi
  rm -rf "$d"
  log "block 2: train $d"
  python train.py --algo ppo --stage 2 --wind "$1" --gust-hold $GUST_HOLD --seed "$2" --steps 1000000 --n-envs 4 \
         --residual --prox 0.1 --log-std-init -1.5 --eval-episodes 50 --eval-freq 50000 --tag res \
         > "logs/$(basename "$d").log" 2>&1
  if [ -f "$d/final_model.zip" ]; then log "block 2: done  $d  $(grep '^\[done\]' "logs/$(basename "$d").log" | sed 's/.*best/best/')"
  else log "block 2: FAILED $d (see logs/$(basename "$d").log)"; fi
}
if ! block_done 2; then
  for ws in "0.05 0" "0.05 1" "0.05 2" "0.0 1" "0.0 2" "0.0 0"; do
    wait_for_slot 2; train_res $ws &
  done
  wait
  finish_block 2 "Stage 2 residual-on-APF training (6 models)"
fi

# ---- 3. Stage 2 final evaluation: 200 held-out episodes per cell ---------------------------------------
eval2() {   # policy wind noise
  local name part flag=""; name=$(basename "$1"); part="results/stage2_parts/${name}_w$2_n$3.csv"
  [ -f "$part" ] && return
  case "$1" in *_res) flag="--residual";; esac
  if python evaluate.py --policy "$1" $flag --stage 2 --wind "$2" --noise "$3" --gust-hold $GUST_HOLD \
        --episodes 200 --seed0 $FINAL_SEED0 --tag $TAG --out "$part.tmp" > /dev/null 2>&1; then
    mv "$part.tmp" "$part"; log "block 3: eval $name wind=$2 noise=$3 -> $(tail -1 "$part" | cut -d, -f9-11) (success,collision,timeout)"
  else rm -f "$part.tmp"; log "block 3: eval FAILED $name wind=$2 noise=$3"; fi
}
if ! block_done 3; then
  POLICIES="pid apf $PURE_PPO"
  for w in 0.0 0.05; do for s in 0 1 2; do
    d="runs/ppo_stage2_wind${w}_seed${s}_res"; [ -f "$d/best_model.zip" ] && POLICIES="$POLICIES $d"
  done; done
  for p in $POLICIES; do for w in 0.0 0.04 0.05 0.065; do for n in 0.0 0.2; do
    wait_for_slot 8; eval2 "$p" "$w" "$n" &
  done; done; done
  wait
  out=results/stage2_eval_final.csv
  first=$(ls results/stage2_parts/*.csv | head -1)
  { head -1 "$first"; for f in results/stage2_parts/*.csv; do tail -n +2 "$f"; done; } > "$out"
  log "block 3: wrote $out ($(($(wc -l < "$out") - 1)) rows)"
  finish_block 3 "Stage 2 final evaluation"
fi

# ---- 4. Stage 1 final experiments on this machine ------------------------------------------------------
if ! block_done 4; then
  log "block 4: Stage 1 experiments (scripts/run_stage1.sh, output in logs/stage1_queue.log)"
  MACHINE_TAG=$TAG bash scripts/run_stage1.sh >> logs/stage1_queue.log 2>&1
  log "block 4: $(tail -1 logs/stage1_queue.log)"
  finish_block 4 "Stage 1 final experiments (machine $TAG)"
fi

# ---- 5. Figures and tables ---------------------------------------------------------------------------
if ! block_done 5; then
  log "block 5: figures"
  python scripts/make_figures.py >> "$LOG" 2>&1 || log "block 5: make_figures.py FAILED"
  finish_block 5 "figures and LaTeX tables"
fi

# ---- 6. Presentation videos --------------------------------------------------------------------------
if ! block_done 6; then
  log "block 6: videos"
  bash scripts/make_final_videos.sh >> "$LOG" 2>&1 || log "block 6: make_final_videos.sh FAILED"
  finish_block 6 "presentation videos"
fi

touch logs/final_all.done
log "=== queue finished ==="
