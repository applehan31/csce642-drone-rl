#!/usr/bin/env bash
# v2 presentation videos -> videos/final_<v>/ (v1 videos in videos/final/ are not touched).
# Usage: bash scripts/make_videos_v2.sh [v] [parts-dir] [tag-suffix]
cd "$(dirname "$0")/.."
V=${1:-v2}; PARTS=${2:-results/v2_parts}; SFX=${3:-}
OUT=videos/final_$V; mkdir -p "$OUT"
best_of() {   # stage, run-dir glob...: finished run with the best held-out success at wind 0.05, noise 0
  local st=$1; shift
  for d in "$@"; do
    p="$PARTS/stage$st/$(basename "$d")_w0.05_n0.0.csv"
    [ -f "$p" ] && [ -f "$d/best_model.zip" ] && echo "$(tail -1 "$p" | cut -d, -f9) $d"
  done | sort -g | tail -1 | cut -d' ' -f2
}
vid() {   # run, stage, label, out
  [ -n "$1" ] || { echo "no finished model for $4 (skipped)"; return; }
  echo "video $4: $1"
  python scripts/make_video.py --run "$1" --stage "$2" --wind 0.05 --gust-hold 30 --scan 40 --episodes 4 --label "$3" \
      --out "$OUT/$4" 2>&1 | grep "scanned\|episode\|saved\|Error"
}
vid "$(best_of 1 runs/ppo_stage1_wind0.05_seed[0-9]_wcfs$SFX)"        1 "PPO, wind curriculum + frame stack" stage1_pid_vs_ppo_wcfs_wind0.05.mp4
vid "$(best_of 1 runs/ppo_stage1_wind0.05_seed[0-9]_pidres_wcfs$SFX)" 1 "Residual PPO + PID"                 stage1_pid_vs_residual_pid_wind0.05.mp4
vid "$(best_of 2 runs/ppo_stage2_wind0.05_seed[0-9]_apfres_wcfs$SFX)" 2 "Residual PPO + APF (v2)"            stage2_apf_vs_residual_v2_wind0.05.mp4
