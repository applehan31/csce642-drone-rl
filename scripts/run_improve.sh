#!/usr/bin/env bash
# Third queue ("v2"): waits for scripts/run_followup.sh, backs up the v1 results, then tests whether observability
# (frame stack) and a wind curriculum fix the learned policies under held gusts. Start with:
#   nohup bash scripts/run_improve.sh > /dev/null 2>&1 &
# Progress: logs/improve.log. Resumable (finished runs / steps are skipped).
#   0. backup_v1/ + git tag v1-results
#   1. training, priority order (ii) (iii) (iv) (i); no new run is started after the cutoff (08:30)
#   2. held-out evaluation of every finished best checkpoint  -> results/stage{1,2}_eval_v2.csv
#   3. paired McNemar analysis  -> results/stage2_paired_v2.*, results/stage1_paired_pid_v2.*
#   4. v2 figures, tables, videos (figures/v2/, results/tables_v2.tex, videos/final_v2/), commit + push
# Smoke test: SMOKE=1 (tiny runs with tag suffix "smk", outputs under *_v2smoke, no waiting / backup / git).
set -u
cd "$(dirname "$0")/.."
source "$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh"
conda activate drones
mkdir -p logs

SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then V=v2smoke; SFX=smk; BIG=12000; MID=12000; ENVS_ALL=2; ENVS_HALF=2; PAR=1; EP1=3; EP2=3; EVJ=2
else V=v2; SFX=""; BIG=2000000; MID=1000000; ENVS_ALL=$(nproc); ENVS_HALF=4; PAR=2; EP1=100; EP2=200; EVJ=$(nproc); fi
LOG=logs/improve$([ "$SMOKE" = 1 ] && echo _smoke).log
MK=logs/improve$([ "$SMOKE" = 1 ] && echo _smoke)
TAG=yonghee
GUST_HOLD=30
CUTOFF=${CUTOFF:-$(date -d "2026-12-04 08:30" +%s)}     # no new training run starts after this
PARTS=results/${V}_parts
mkdir -p "$PARTS/stage1" "$PARTS/stage2"

log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }
wait_for_slot() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n; done; }
step_done() { [ -f "${MK}_step$1.done" ]; }
mark() { touch "${MK}_step$1.done"; }

log "=== improve queue started (pid $$) ==="
# ---- wait for the follow-up queue, then step 0: backup ---------------------------------------------------
if [ "$SMOKE" != 1 ]; then
  log "waiting for scripts/run_followup.sh (logs/followup_all.done)"
  until [ -f logs/followup_all.done ]; do
    if ! pgrep -f "^bash scripts/run_followup.sh" > /dev/null; then
      sleep 5; [ -f logs/followup_all.done ] || log "WARNING: run_followup.sh is not running and its marker is missing; continuing"
      break
    fi
    sleep 30
  done
  if ! step_done 0; then
    if [ -e backup_v1 ]; then log "step 0: backup_v1/ already exists, not touching it"
    else
      mkdir -p backup_v1/videos
      cp -a results backup_v1/results && cp -a figures backup_v1/figures && cp -a videos/final backup_v1/videos/final \
        && cp -a results/tables.tex backup_v1/tables.tex
      rm -rf "backup_v1/results/${V}_parts" backup_v1/figures/v2*      # created by this script, not part of v1
      log "step 0: backup_v1/ written ($(find backup_v1 -type f | wc -l) files)"
    fi
    git add -A >> "$LOG" 2>&1
    git commit -q -m "Backup of the v1 results (backup_v1/) and code for the v2 experiments

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1
    git tag -f v1-results >> "$LOG" 2>&1
    if GIT_TERMINAL_PROMPT=0 timeout 120 git push origin main >> "$LOG" 2>&1 && GIT_TERMINAL_PROMPT=0 timeout 120 git push origin v1-results >> "$LOG" 2>&1
    then log "step 0: committed, tag v1-results pushed"; else log "step 0: committed and tagged locally; PUSH FAILED"; fi
    chmod -R a-w backup_v1 2>/dev/null     # guard: nothing below writes to backup_v1/
    mark 0
  fi
fi

# ---- 1. training -----------------------------------------------------------------------------------------
train_one() {   # name stage tag steps n_envs extra-args...
  local what=$1 stage=$2 tag=$3 steps=$4 nenv=$5 seed=$6; shift 6
  local d="runs/ppo_stage${stage}_wind0.05_seed${seed}_${tag}${SFX}"
  if [ -f "$d/final_model.zip" ]; then log "step 1: skip $d (already trained)"; return; fi
  if [ "$(date +%s)" -ge "$CUTOFF" ]; then log "step 1: CUTOFF reached, NOT started: $what seed $seed ($d)"; return; fi
  rm -rf "$d"      # only ever a half-finished run of this queue (new tag)
  log "step 1: train $what seed $seed -> $d ($steps steps, n_envs=$nenv)"
  python train.py --algo ppo --stage "$stage" --wind 0.05 --gust-hold $GUST_HOLD --seed "$seed" --steps "$steps" \
         --n-envs "$nenv" --wind-curriculum --tag "${tag}${SFX}" "$@" > "logs/$(basename "$d").log" 2>&1
  if [ -f "$d/final_model.zip" ]; then log "step 1: done  $d  $(grep '^\[done\]' "logs/$(basename "$d").log" | sed 's/.*best/best/')"
  else log "step 1: FAILED $d (see logs/$(basename "$d").log)"; fi
}
RES_ARGS="--log-std-init -1.5 --eval-episodes 50 --eval-freq 50000"     # same as the v1 residual-on-APF runs
if ! step_done 1; then
  # (ii) Stage 1 PPO, wind curriculum + frame stack, one at a time on all cores
  for s in 0 1 2; do train_one "(ii) S1 PPO curriculum+stack" 1 wcfs $BIG $ENVS_ALL $s --frame-stack 4; done
  # (iii) Stage 2 residual-on-APF and (iv) Stage 1 residual-on-PID, curriculum + frame stack, two at a time
  for s in 0 1 2; do wait_for_slot $PAR
    train_one "(iii) S2 residual-APF curriculum+stack" 2 apfres_wcfs $MID $ENVS_HALF $s --frame-stack 4 --residual --prox 0.1 $RES_ARGS & done
  for s in 0 1 2; do wait_for_slot $PAR
    train_one "(iv) S1 residual-PID curriculum+stack" 1 pidres_wcfs $MID $ENVS_HALF $s --frame-stack 4 --residual-pid $RES_ARGS & done
  wait
  # (i) Stage 1 PPO, wind curriculum only (ablation)
  for s in 0 1 2; do train_one "(i) S1 PPO curriculum only" 1 wc $BIG $ENVS_ALL $s; done
  mark 1
fi

# ---- 2. held-out evaluation (same grids as v1) -----------------------------------------------------------
eval_one() {    # stage policy wind noise episodes
  local name part; name=$(basename "$2"); part="$PARTS/stage$1/${name}_w$3_n$4.csv"
  [ -f "$part" ] && return
  if python evaluate.py --policy "$2" --stage "$1" --wind "$3" --noise "$4" --gust-hold $GUST_HOLD \
        --episodes "$5" --seed0 20000 --tag "$TAG" --out "$part.tmp" > /dev/null 2>&1; then
    mv "$part.tmp" "$part"; log "step 2: eval $name wind=$3 noise=$4 -> $(tail -1 "$part" | cut -d, -f9-11) (success,collision,timeout)"
  else rm -f "$part.tmp"; log "step 2: eval FAILED $name wind=$3 noise=$4"; fi
}
S1_NEW=""; S2_NEW=""
for d in runs/ppo_stage1_wind0.05_seed[0-9]_{wcfs,pidres_wcfs,wc}$SFX; do [ -f "$d/best_model.zip" ] && S1_NEW="$S1_NEW $d"; done
for d in runs/ppo_stage2_wind0.05_seed[0-9]_apfres_wcfs$SFX; do [ -f "$d/best_model.zip" ] && S2_NEW="$S2_NEW $d"; done
if ! step_done 2; then
  log "step 2: evaluating Stage 1:$S1_NEW | Stage 2:$S2_NEW"
  for w in 0.0 0.04 0.05 0.065; do for n in 0.0 0.2; do
    for p in $S1_NEW; do wait_for_slot $EVJ; eval_one 1 "$p" $w $n $EP1 & done
    for p in $S2_NEW; do wait_for_slot $EVJ; eval_one 2 "$p" $w $n $EP2 & done
  done; done
  wait
  for st in 1 2; do
    old=$([ $st = 1 ] && echo results/stage1_eval_$TAG.csv || echo results/stage2_eval_final.csv)
    out=results/stage${st}_eval_$V.csv
    { cat "$old"; for f in "$PARTS/stage$st"/*.csv; do [ -f "$f" ] && tail -n +2 "$f"; done; } > "$out"
    log "step 2: wrote $out ($(($(wc -l < "$out") - 1)) rows = $(($(wc -l < "$old") - 1)) old + new)"
  done
  mark 2
fi

# ---- 3. paired analysis ----------------------------------------------------------------------------------
if ! step_done 3; then
  flt() { grep "^\[paired\]\|^ *ppo_\|model \|Error\|Traceback" >> "$LOG"; }
  log "step 3: paired analysis, Stage 2 vs APF (v1 residual models + new)"
  python scripts/paired_v2.py --stage 2 --baseline apf --episodes $EP2 --jobs $EVJ --prefix results/stage2_paired_$V \
      --check results/stage2_eval_$V.csv --models $([ "$SMOKE" = 1 ] || echo runs/ppo_stage2_wind*_seed[0-9]_res) $S2_NEW 2>&1 | flt
  S1_PID=""; for d in runs/ppo_stage1_wind0.05_seed[0-9]_pidres_wcfs$SFX; do [ -f "$d/best_model.zip" ] && S1_PID="$S1_PID $d"; done
  if [ -n "$S1_PID" ]; then
    log "step 3: paired analysis, Stage 1 residual-on-PID vs PID"
    python scripts/paired_v2.py --stage 1 --baseline pid --episodes $EP1 --jobs $EVJ --prefix results/stage1_paired_pid_$V \
        --check results/stage1_eval_$V.csv --models $S1_PID 2>&1 | flt
  else log "step 3: no finished residual-on-PID model, Stage 1 paired analysis skipped"; fi
  mark 3
fi

# ---- 4. figures, tables, videos, commit ------------------------------------------------------------------
if ! step_done 4; then
  log "step 4: v2 figures and tables"
  python scripts/make_figures_v2.py --v $V --tag-suffix "$SFX" 2>&1 | grep "^\[figures\|Error\|Traceback" >> "$LOG" || log "step 4: make_figures_v2.py FAILED"
  log "step 4: v2 videos"
  bash scripts/make_videos_v2.sh $V "$PARTS" "$SFX" >> "$LOG" 2>&1 || log "step 4: make_videos_v2.sh FAILED"
  mark 4
fi
if [ "$SMOKE" != 1 ]; then
  git add -A >> "$LOG" 2>&1
  git commit -q -m "v2 experiments: wind curriculum, frame stack, residual-on-PID; evaluation, paired analysis, figures, videos

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1
  if GIT_TERMINAL_PROMPT=0 timeout 120 git push origin main >> "$LOG" 2>&1; then log "committed and pushed"
  else log "committed; PUSH FAILED"; fi
  touch logs/improve_all.done
fi
log "=== improve queue finished ==="
