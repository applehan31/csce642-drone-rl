"""Paired comparison APF vs each residual model on Stage 2 (same held-out episodes, observation noise 0).

Re-runs the evaluations saving per-episode outcomes (the final evaluation only saved totals), then for every
residual model and wind level counts the discordant episodes and runs an exact (binomial) McNemar test.

    python scripts/paired_stage2.py                 # 200 episodes, seeds 20000+, all cores

Outputs: results/stage2_episodes.csv (per episode), results/stage2_paired.csv, results/stage2_paired.tex
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import glob
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

WINDS = [0.0, 0.04, 0.05, 0.065]
GUST_HOLD = 30


def worker(job):
    """One (policy, wind) cell -> list of per-episode rows. Mirrors evaluate.run_episodes exactly."""
    name, wind, n, seed0 = job
    import torch
    torch.set_num_threads(1)
    from baselines import ResidualAPF
    from envs.goal_env import GoalAviary
    from evaluate import make_policy
    policy = make_policy(name)
    env = GoalAviary(wind_sigma=wind, obs_noise=0.0, gust_hold=GUST_HOLD, c3=0.0, n_obstacles=3, gui=False)
    if name != "apf":
        env = ResidualAPF(env)
    rows = []
    for i in range(n):
        obs, info = env.reset(seed=seed0 + i)
        if hasattr(policy, "reset"):
            policy.reset()
        done, steps = False, 0
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            steps += 1
            done = term or trunc
        rows.append(dict(policy=name, wind_sigma=wind, episode_seed=seed0 + i, success=int(info["is_success"]),
                         cause=info["cause"], steps=steps))
    env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=20_000)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--prefix", default="results/stage2", help="output prefix (<prefix>_episodes.csv, _paired.csv, .tex)")
    ap.add_argument("--models", nargs="*", default=None, help="residual run dirs (default: runs/ppo_stage2_wind*_res)")
    args = ap.parse_args()

    models = args.models or sorted(glob.glob("runs/ppo_stage2_wind*_seed*_res"))
    models = [m for m in models if os.path.exists(os.path.join(m, "best_model.zip"))]
    jobs = [(p, w, args.episodes, args.seed0) for p in ["apf"] + models for w in WINDS]
    with Pool(min(args.jobs, len(jobs))) as pool:
        rows = [r for part in pool.map(worker, jobs, chunksize=1) for r in part]

    os.makedirs(os.path.dirname(args.prefix) or ".", exist_ok=True)
    with open(args.prefix + "_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    import pandas as pd
    from scipy.stats import binomtest
    df = pd.DataFrame(rows)

    # consistency with the final evaluation table (same seeds -> the success counts must be identical)
    final = "results/stage2_eval_final.csv"
    if os.path.exists(final) and args.seed0 == 20_000:
        fe = pd.read_csv(final)
        fe = fe[(fe.obs_noise == 0) & (fe.episodes == args.episodes)]
        bad = checked = 0
        for (p, wind), g in df.groupby(["policy", "wind_sigma"]):
            ref = fe[(fe.policy.str.replace("+residual", "", regex=False) == p) & (fe.wind_sigma == wind)]
            checked += len(ref) > 0
            if len(ref) and round(ref.success_rate.iloc[0] * args.episodes) != g.success.sum():
                bad += 1
                print(f"[paired] MISMATCH {p} wind={wind}: rerun {g.success.sum()} vs final table "
                      f"{round(ref.success_rate.iloc[0] * args.episodes)}")
        print(f"[paired] consistency with {final}: {bad} of {checked} cells differ"
              f"{' (OK, identical)' if bad == 0 and checked else ''}")

    out = []
    for m in models:
        name = os.path.basename(m)
        train_wind = float(name.split("_wind")[1].split("_")[0]); seed = int(name.split("_seed")[1].split("_")[0])
        for wind in WINDS:
            a = df[(df.policy == "apf") & (df.wind_sigma == wind)].set_index("episode_seed").success
            r = df[(df.policy == m) & (df.wind_sigma == wind)].set_index("episode_seed").success.reindex(a.index)
            b = int(((a == 0) & (r == 1)).sum())    # APF fails, residual succeeds
            c = int(((a == 1) & (r == 0)).sum())    # APF succeeds, residual fails
            p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
            out.append(dict(model=name, train_wind=train_wind, seed=seed, wind_sigma=wind, episodes=len(a),
                            apf_success=int(a.sum()), residual_success=int(r.sum()),
                            both_success=int(((a == 1) & (r == 1)).sum()), both_fail=int(((a == 0) & (r == 0)).sum()),
                            apf_fail_res_success=b, apf_success_res_fail=c, mcnemar_exact_p=round(p, 5)))
    pd.DataFrame(out).to_csv(args.prefix + "_paired.csv", index=False)

    tex = ["% generated by scripts/paired_stage2.py; needs \\usepackage{booktabs}", r"\begin{table}[t]", r"\centering",
           rf"\caption{{Stage 2, paired comparison on the same {args.episodes} held-out episodes (observation noise 0). "
           r"Each cell: episodes where APF fails and the residual policy succeeds / the reverse, "
           r"with the exact McNemar $p$-value in parentheses.}", r"\label{tab:stage2-paired}",
           r"\begin{tabular}{cc" + "c" * len(WINDS) + "}", r"\toprule",
           "Trained at (N) & Seed & " + " & ".join(rf"$\sigma_w={w:g}$" for w in WINDS) + r" \\", r"\midrule"]
    for m in models:
        rs = [o for o in out if o["model"] == os.path.basename(m)]
        cells = [f"{o['apf_fail_res_success']} / {o['apf_success_res_fail']} ({o['mcnemar_exact_p']:.3f})" for o in rs]
        tex.append(f"{rs[0]['train_wind']:g} & {rs[0]['seed']} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    open(args.prefix + "_paired.tex", "w").write("\n".join(tex))
    print(f"[paired] wrote {args.prefix}_episodes.csv, {args.prefix}_paired.csv, {args.prefix}_paired.tex")
    print(pd.DataFrame(out).drop(columns=["model", "episodes"]).to_string(index=False))


if __name__ == "__main__":
    main()
