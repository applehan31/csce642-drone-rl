"""APF gain check: python scripts/tune_apf.py K_REP K_TAN FADE_DIST REP_MAX SMOOTH SLOW_RHO [wind gust_hold]  (Stage 2, 100 episodes)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines import APF
from evaluate import run_episodes
k_rep, k_tan, fade, rep_max, smooth, slow = map(float, sys.argv[1:7])
wind = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
hold = int(sys.argv[8]) if len(sys.argv) > 8 else 1
r = run_episodes(APF(k_rep=k_rep, k_tan=k_tan, fade_dist=fade, rep_max=rep_max, smooth=smooth, slow_rho=slow), 100, wind_sigma=wind, stage=2, gust_hold=hold)
print(f"k_rep={k_rep} k_tan={k_tan} fade={fade} rep_max={rep_max} smooth={smooth} slow={slow} wind={wind}: success={r['success_rate']:.2f} "
      f"obstacle={r['n_obstacle']} tilt={r['n_tilt']} vol={r['n_out_of_volume']} ground={r['n_ground']} "
      f"timeout={r['n_timeout']} t_goal={r['mean_time_to_goal']:.1f}")
