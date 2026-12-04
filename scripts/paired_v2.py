"""Paired comparison of learned models against a classical baseline on the same held-out episodes (noise 0).

Generalises scripts/paired_stage2.py (kept unchanged for the v1 results): any stage, any baseline, and models
trained with frame stacking / residual wrappers (read from each run's config.json).

    python scripts/paired_v2.py --stage 2 --baseline apf --episodes 200 --prefix results/stage2_paired_v2 \
        --models runs/ppo_stage2_wind*_seed*_res runs/ppo_stage2_wind0.05_seed*_apfres_wcfs
    python scripts/paired_v2.py --stage 1 --baseline pid --episodes 100 --prefix results/stage1_paired_pid_v2 \
        --models runs/ppo_stage1_wind0.05_seed*_pidres_wcfs

Outputs: <prefix>_episodes.csv, <prefix>.csv, <prefix>.tex. Test: exact two-sided binomial McNemar per (model, wind).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

WINDS = [0.0, 0.04, 0.05, 0.065]
GUST_HOLD = 30


def worker(job):
    """One (policy, wind) cell -> per-episode rows. Mirrors evaluate.run_episodes."""
    name, stage, wind, n, seed0 = job
    import torch
    torch.set_num_threads(1)
    from baselines import wrap_env
    from envs.goal_env import GoalAviary
    from evaluate import make_policy, run_config
    policy = make_policy(name)
    env = GoalAviary(wind_sigma=wind, obs_noise=0.0, gust_hold=GUST_HOLD, c3=0.0, n_obstacles=0 if stage == 1 else 3, gui=False)
    if name not in ("pid", "apf"):
        env = wrap_env(env, **run_config(name))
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
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--baseline", required=True, choices=["pid", "apf"])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=20_000)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--check", default=None, help="evaluation CSV whose success counts must match the re-run")
    args = ap.parse_args()

    models = sorted(m.rstrip("/") for m in args.models if os.path.exists(os.path.join(m, "best_model.zip")))
    if not models:
        print("[paired] no finished models, nothing to do"); return
    jobs = [(p, args.stage, w, args.episodes, args.seed0) for p in [args.baseline] + models for w in WINDS]
    with Pool(min(args.jobs, len(jobs))) as pool:
        rows = [r for part in pool.map(worker, jobs, chunksize=1) for r in part]
    os.makedirs(os.path.dirname(args.prefix) or ".", exist_ok=True)
    with open(args.prefix + "_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    import pandas as pd
    from scipy.stats import binomtest
    from v2_common import label_of
    df = pd.DataFrame(rows)

    if args.check and os.path.exists(args.check):
        fe = pd.read_csv(args.check)
        fe = fe[(fe.obs_noise == 0) & (fe.episodes == args.episodes) & (fe.eval_seed0 == args.seed0)]
        bad = checked = 0
        for (p, wind), g in df.groupby(["policy", "wind_sigma"]):
            ref = fe[(fe.policy.str.replace("+residual", "", regex=False) == p) & (fe.wind_sigma == wind)]
            checked += len(ref) > 0
            if len(ref) and round(ref.success_rate.iloc[0] * args.episodes) != g.success.sum():
                bad += 1
                print(f"[paired] MISMATCH {p} wind={wind}: rerun {g.success.sum()} vs table {round(ref.success_rate.iloc[0] * args.episodes)}")
        print(f"[paired] consistency with {args.check}: {bad} of {checked} cells differ{' (OK, identical)' if bad == 0 and checked else ''}")

    B = args.baseline.upper()
    out = []
    for m in models:
        fam, label, tw, seed = label_of(m)
        for wind in WINDS:
            a = df[(df.policy == args.baseline) & (df.wind_sigma == wind)].set_index("episode_seed").success
            r = df[(df.policy == m) & (df.wind_sigma == wind)].set_index("episode_seed").success.reindex(a.index)
            b = int(((a == 0) & (r == 1)).sum())    # baseline fails, learned succeeds
            c = int(((a == 1) & (r == 0)).sum())    # baseline succeeds, learned fails
            p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
            out.append({"model": os.path.basename(m), "method": label, "seed": seed, "wind_sigma": wind, "episodes": len(a),
                        f"{args.baseline}_success": int(a.sum()), "learned_success": int(r.sum()),
                        "both_success": int(((a == 1) & (r == 1)).sum()), "both_fail": int(((a == 0) & (r == 0)).sum()),
                        f"{args.baseline}_fail_learned_success": b, f"{args.baseline}_success_learned_fail": c,
                        "mcnemar_exact_p": round(p, 5)})
    pd.DataFrame(out).to_csv(args.prefix + ".csv", index=False)

    tex = ["% generated by scripts/paired_v2.py; needs \\usepackage{booktabs}", r"\begin{table}[t]", r"\centering", r"\small",
           rf"\caption{{Stage {args.stage}, paired comparison with {B} on the same {args.episodes} held-out episodes "
           rf"(observation noise 0). Each cell: episodes where {B} fails and the learned policy succeeds / the reverse, "
           r"with the exact McNemar $p$-value in parentheses.}", rf"\label{{tab:stage{args.stage}-paired-v2}}",
           r"\begin{tabular}{lc" + "c" * len(WINDS) + "}", r"\toprule",
           "Method & Seed & " + " & ".join(rf"$\sigma_w={w:g}$" for w in WINDS) + r" \\", r"\midrule"]
    for m in models:
        rs = [o for o in out if o["model"] == os.path.basename(m)]
        cells = [f"{o[f'{args.baseline}_fail_learned_success']} / {o[f'{args.baseline}_success_learned_fail']} ({o['mcnemar_exact_p']:.3f})" for o in rs]
        tex.append(f"{rs[0]['method']} & {rs[0]['seed']} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    open(args.prefix + ".tex", "w").write("\n".join(tex))
    print(f"[paired] wrote {args.prefix}_episodes.csv, {args.prefix}.csv, {args.prefix}.tex")
    print(pd.DataFrame(out).drop(columns=["method", "episodes", "both_success", "both_fail"]).to_string(index=False))


if __name__ == "__main__":
    main()
