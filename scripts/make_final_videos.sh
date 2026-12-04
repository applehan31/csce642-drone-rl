#!/usr/bin/env bash
# Presentation videos -> videos/final/*.mp4 (run from the repo root with the drones env active).
cd "$(dirname "$0")/.."
mkdir -p videos/final
S1_RUN=${S1_RUN:-runs/ppo_stage1_wind0.05_seed0_gh30}   # Stage 1 PPO model shown against PID
echo "stage 1 video model: $S1_RUN"
python scripts/make_video.py --run "$S1_RUN" --stage 1 --wind 0.05 --gust-hold 30 \
    --scan 40 --episodes 4 --out videos/final/stage1_pid_vs_ppo_wind0.05.mp4 2>&1 | grep "scanned\|episode\|saved\|Error"
python scripts/make_video.py --run runs/ppo_stage2_wind0.05_seed0_res --residual --stage 2 --wind 0.05 --gust-hold 30 \
    --scan 40 --episodes 4 --out videos/final/stage2_apf_vs_residual_wind0.05.mp4 2>&1 | grep "scanned\|episode\|saved\|Error"
python scripts/render_3d.py --run runs/ppo_stage2_wind0.05_seed0_res --out videos/final/stage2_3d_residual.mp4 2>&1 \
    | grep "saved\|Error" || echo "3D offscreen rendering failed (skipped)"
