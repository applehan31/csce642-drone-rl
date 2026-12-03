"""Merge per-job result CSVs (written separately so parallel jobs never race on one file) into results/eval.csv."""
import csv, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import append_csv
for f in sorted(glob.glob(sys.argv[1])):
    for r in csv.DictReader(open(f)):
        append_csv("results/eval.csv", r)
        print(f"{r['policy']:>4} stage{r['stage']} wind={r['wind_sigma']:<6} success={float(r['success_rate']):.2f} "
              f"collision={float(r['collision_rate']):.2f} timeout={float(r['timeout_rate']):.2f} | obstacle={r['n_obstacle']} "
              f"tilt={r['n_tilt']} out_of_volume={r['n_out_of_volume']} ground={r['n_ground']} timeout={r['n_timeout']} "
              f"| t_goal={float(r['mean_time_to_goal']):.1f}s")
    os.remove(f)
