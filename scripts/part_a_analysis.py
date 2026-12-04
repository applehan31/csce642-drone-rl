"""Part A checks: (2) machine comparison yonghee vs pranav on Stage 1, (3) Stage 1 failure causes at wind 0.05, noise 0.

    python scripts/part_a_analysis.py      -> results/stage1_machine_comparison.csv, results/stage1_failure_causes_w0.05.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from v2_common import label_of

pd.set_option("display.width", 250)


def load(path):
    d = pd.read_csv(path)
    d["family"], d["label"], _, d["seed"] = zip(*d["policy"].map(label_of))
    return d


us, them = load("results/stage1_eval_v2.csv"), load("results/stage1_eval_pranav.csv")
key = ["label", "wind_sigma", "obs_noise"]
agg = lambda d: d.groupby(key)["success_rate"].agg(mean="mean", std=lambda x: x.std(ddof=0), n="size")
c = agg(us).join(agg(them), lsuffix="_yonghee", rsuffix="_pranav", how="inner").reset_index()
c["diff"] = c.mean_pranav - c.mean_yonghee
c["spread"] = c[["std_yonghee", "std_pranav"]].max(axis=1)
# two means of n seeds each: standard error of the difference from the two seed stds
c["se_diff"] = ((c.std_yonghee ** 2 + c.std_pranav ** 2) / c.n_yonghee.clip(lower=1)) ** 0.5
c["within_spread"] = c["diff"].abs() <= c["spread"].where(c.n_yonghee > 1, 0)
c.round(4).to_csv("results/stage1_machine_comparison.csv", index=False)
pc = c.copy()
for k in ("mean_yonghee", "std_yonghee", "mean_pranav", "std_pranav", "diff", "spread", "se_diff"):
    pc[k] = (100 * pc[k]).round(1)
print("== machine comparison (success %, mean over seeds; diff = pranav - yonghee) ==")
print(pc.drop(columns=["n_yonghee", "n_pranav"]).to_string(index=False))
print("\nlargest |diff|:")
print(pc.reindex(pc["diff"].abs().sort_values(ascending=False).index).head(10)
        .drop(columns=["n_yonghee", "n_pranav"]).to_string(index=False))
learned = c[c.n_yonghee > 1]
print(f"\nlearned cells: {len(learned)}, |diff| <= larger seed std in {int(learned.within_spread.sum())}, "
      f"|diff| <= 2 se in {int((learned['diff'].abs() <= 2 * learned.se_diff).sum())}")
det = c[c.n_yonghee == 1]
print(f"deterministic baselines (PID, random): {len(det)} cells, identical in {int((det['diff'].abs() < 1e-9).sum())}")

print("\n== per-seed check: same seed, both machines, noise 0 ==")
ps = us.merge(them, on=["policy", "wind_sigma", "obs_noise"], suffixes=("_y", "_p"))
ps = ps[(ps.obs_noise == 0)]
print((100 * ps.assign(d=(ps.success_rate_p - ps.success_rate_y)).pivot_table(index="policy", columns="wind_sigma", values="d")).round(0).to_string())

print("\n== Stage 1 failure causes, wind 0.05 N, noise 0 (% of episodes, mean over seeds) ==")
want = ["PID", "PPO (trained at 0 N, 500k)", "NEW (i) PPO, wind curriculum only (2M)", "SAC (trained at 0 N, 1M)",
        "NEW (iv) Residual PPO+PID, wind curriculum + frame stack (1M)"]
f = us[(us.wind_sigma == 0.05) & (us.obs_noise == 0) & us.label.isin(want)].copy()
cols = ["n_tilt", "n_out_of_volume", "n_ground", "n_timeout"]
for k in cols:
    f[k] = 100 * f[k] / f["episodes"]
f["success"] = 100 * f["success_rate"]
t = f.groupby("label")[["success"] + cols].mean().reindex(want).round(1)
t.columns = ["success", "tilt", "out_of_volume", "ground", "timeout"]
t.to_csv("results/stage1_failure_causes_w0.05.csv")
print(t.to_string())
