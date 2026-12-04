"""Single-column (3.5 in wide) versions of the five report figures -> overleaf_figures/*.pdf.

Drawn at their final size with 8 pt text, so nothing is scaled down in the paper. Does not touch figures/.

    python scripts/make_overleaf_figures.py [--skip-trajectory]
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import pandas as pd
import make_figures as m
from v2_common import label_of
plt = m.plt
OUT = "overleaf_figures"
W = 3.5
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 7.5, "lines.linewidth": 1.6, "lines.markersize": 5, "legend.handlelength": 2.6})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig)
    print(f"[overleaf] wrote {OUT}/{name}.pdf")


def learning_curves_stage1():
    fig, axes = plt.subplots(2, 1, figsize=(W, 4.3), sharex=True)
    for ax, w in zip(axes, ["0.0", "0.05"]):
        for algo, lab in (("ppo", "PPO"), ("sac", "SAC")):
            m.plot_curve(ax, m.curve(f"runs/{algo}_stage1_wind{w}_seed*_gh30/eval.csv"), algo.upper(), lab)
        m.plot_curve(ax, m.curve(f"runs/ppo_stage1_wind{w}_seed*_2M/eval.csv"), "PPO", "PPO, 2M steps", ls=":")
        ax.set_title(f"Trained at wind {float(w):g} N"); ax.set_ylim(0, 102); ax.set_ylabel("eval success (%)")
        ax.legend(loc="lower right" if w == "0.0" else "upper left")
    axes[1].set_xlabel("environment steps (millions)")
    fig.tight_layout(h_pad=0.8)
    save(fig, "learning_curves_stage1")


# label prefix -> (short legend label, line style, marker)
S1 = [("PID", "PID", "-", "o"),
      ("NEW (iv)", "Residual PPO on PID (1M)", "-", "P"),
      ("NEW (i)", "PPO, wind curriculum (2M)", "-", "v"),
      ("PPO (trained at 0.05 N, 2M", "PPO, fixed wind 0.05 N (2M)", "-", "^"),
      ("SAC (trained at 0 N", "SAC, no wind (1M)", "--", "D"),
      ("NEW (ii)", "PPO, curriculum + frame stack (2M)", "-", "X"),
      ("PPO (trained at 0 N, 500k", "PPO, no wind (500k)", "--", "^")]


# final version: the six lines used in the report (v3 data)
S1_FINAL = [("PID", "PID", "-", "o"),
            ("NEW (v)", "Residual on PID, curriculum", "-", "P"),
            ("NEW (iv)", "Residual on PID, curriculum + frame stack", "-", "X"),
            ("NEW (i)", "PPO, wind curriculum (2M)", "-", "v"),
            ("SAC (trained at 0 N", "SAC, trained without wind", "--", "D"),
            ("PPO (trained at 0 N, 500k", "PPO, trained without wind", "--", "^")]


def success_vs_wind_stage1_v2(path="results/stage1_eval_v2.csv", name="success_vs_wind_stage1_v2", items=None, png=False):
    items = items or S1
    df = pd.read_csv(path); df = df[df.obs_noise == 0]
    df["family"], df["label"], _, _ = zip(*df["policy"].map(label_of))
    fig, ax = plt.subplots(figsize=(W, 4.1))
    for prefix, short, ls, mk in items:
        d = df[df.label.str.startswith(prefix)]
        if d.empty:
            continue
        fam = d["family"].iloc[0]; col = m.COL.get(fam) or __import__("v2_common").COL[fam]
        g = d.groupby("wind_sigma")["success_rate"]
        x = np.array(sorted(d.wind_sigma.unique())); mu = g.mean().reindex(x).values
        if g.size().max() > 1:
            lo = hi = g.std(ddof=0).reindex(x).values
        else:
            ep = int(d.episodes.iloc[0]); lo, hi = np.array([m.wilson(round(p * ep), ep) for p in mu]).T
        ax.errorbar(x, 100 * mu, yerr=100 * np.array([lo, hi]), fmt=mk + ls, color=col, capsize=2, elinewidth=0.9, label=short,
                    mfc=col if ls == "-" else "white", mec="white" if ls == "-" else col, mew=0.7 if ls == "-" else 1.3,
                    lw=2.2 if prefix == "PID" else 1.6, zorder=4 if prefix == "PID" else 3)
    ws = sorted(df.wind_sigma.unique()); ax.set_xticks(ws); ax.set_xticklabels([f"{w:g}" for w in ws])
    ax.set_ylim(-2, 104); ax.set_xlabel("wind sigma (N)"); ax.set_ylabel("success rate (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout()
    if png:
        fig.savefig(f"{OUT}/{name}.png", dpi=200)
    save(fig, name)


def obs_encoding_ablation():
    runs = [("raw offsets\n(metres)", "runs/ppo_stage2_wind0.0_seed0_D1_far/eval.csv"),
            ("obstacle dims\nzeroed", "runs/ppo_stage2_wind0.0_seed0_D1_far_masked/eval.csv"),
            ("direction x\ncloseness (final)", "runs/ppo_stage2_wind0.0_seed0_D1_far_newobs/eval.csv")]
    vals = [100 * pd.read_csv(f).sort_values("timesteps")["success_rate"].iloc[-1] for _, f in runs]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.bar(range(3), vals, width=0.55, color=m.COL["PPO"])
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=8.5, color=m.INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for n, _ in runs]); ax.set_ylim(0, 112)
    ax.set_ylabel("eval success at 200k steps (%)"); ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "obs_encoding_ablation")


def failure_causes_stage2(path="results/stage2_eval_final.csv"):
    d = m.load_eval(path); d = d[d.obs_noise == 0]
    for c, _, _ in m.CAUSES:
        d[c] = d[c] / d["episodes"]
    g = d.groupby(["label", "family", "wind_sigma"], as_index=False)[[c for c, _, _ in m.CAUSES]].mean()
    labels = sorted(g["label"].unique(), key=lambda l: (m.ORDER.index(g[g.label == l]["family"].iloc[0]), l))
    short = [l.replace("Residual PPO+APF (trained at 0 N)", "Res.\n0 N").replace("Residual PPO+APF (trained at 0.05 N)", "Res.\n.05 N")
              .replace("PPO (pure, 1 seed)", "PPO") for l in labels]
    winds = sorted(g["wind_sigma"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.6), sharey=True, sharex=True)
    for ax, w in zip(axes.ravel(), winds):
        bottom = np.zeros(len(labels))
        for c, cname, col in m.CAUSES:
            if g[c].sum() == 0:
                continue
            v = np.array([100 * g[(g.label == l) & (g.wind_sigma == w)][c].sum() for l in labels])
            ax.bar(range(len(labels)), v, bottom=bottom, width=0.66, color=col, edgecolor="white", linewidth=0.8, label=cname)
            bottom += v
        for i, b in enumerate(bottom):
            ax.text(i, b + 1.5, f"{b:.0f}", ha="center", va="bottom", fontsize=7.5, color=m.INK)
        ax.set_title(f"wind {w:g} N", pad=3); ax.set_xticks(range(len(labels))); ax.set_xticklabels(short, fontsize=7.5)
        ax.set_ylim(0, 112); ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("failed episodes (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.6)
    save(fig, "failure_causes_stage2")


def trajectory(run="runs/ppo_stage2_wind0.05_seed0_res", wind=0.05, max_seeds=80):
    """Same episode selection as make_figures.fig_trajectory (first held-out seed where APF fails, residual succeeds)."""
    from baselines import APF, ResidualAPF
    from envs.goal_env import GoalAviary, VOL_LOW, VOL_HIGH, MARGIN, OBS_RADIUS, GOAL_RADIUS
    from evaluate import FINAL_SEED0, load_sb3_policy
    mk = lambda res: (ResidualAPF if res else (lambda e: e))(GoalAviary(wind_sigma=wind, gust_hold=30, n_obstacles=3))
    runners = {"APF": (mk(False), APF()), "Residual": (mk(True), load_sb3_policy(run))}

    def roll(name, seed):
        env, pol = runners[name]; u = env.unwrapped
        obs, info = env.reset(seed=seed)
        if hasattr(pol, "reset"):
            pol.reset()
        xyz, done = [u.pos[0].copy()], False
        while not done:
            obs, r, term, trunc, info = env.step(pol(obs)); xyz.append(u.pos[0].copy()); done = term or trunc
        return np.array(xyz), info["cause"], u.goal.copy(), u.obstacles.copy()

    for seed in range(FINAL_SEED0, FINAL_SEED0 + max_seeds):
        a = roll("APF", seed)
        if a[1] == "success":
            continue
        r = roll("Residual", seed)
        if r[1] == "success":
            break
    fig, ax = plt.subplots(figsize=(W, 3.9))
    ax.add_patch(plt.Rectangle(VOL_LOW[:2], *(VOL_HIGH - VOL_LOW)[:2], fill=False, ls="--", ec=m.AXIS))
    for c in a[3]:
        ax.add_patch(plt.Circle(c, OBS_RADIUS, color=m.INK2, alpha=0.45, lw=0))
    ax.add_patch(plt.Circle(a[2][:2], GOAL_RADIUS, color="#008a17", alpha=0.8, lw=0))
    ax.annotate("goal", a[2][:2], xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.plot(*a[0][0, :2], "s", color=m.INK, ms=5); ax.annotate("start", a[0][0, :2], xytext=(6, 6), textcoords="offset points", fontsize=8)
    for (xyz, cause, _, _), fam, name in ((a, "APF", "APF"), (r, "Residual", "Residual PPO+APF")):
        ax.plot(xyz[:, 0], xyz[:, 1], "-", color=m.COL[fam], lw=2, label=f"{name}: {cause.replace('_', ' ')} ({(len(xyz) - 1) / 30:.1f} s)")
        ax.plot(xyz[-1, 0], xyz[-1, 1], "X" if cause != "success" else "o", color=m.COL[fam], ms=8, mec="white", mew=1.1)
    ax.set_xlim(VOL_LOW[0] - MARGIN, VOL_HIGH[0] + MARGIN); ax.set_ylim(VOL_LOW[1] - MARGIN, VOL_HIGH[1] + MARGIN)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.grid(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    print(f"[overleaf] trajectory uses evaluation seed {seed}, wind {wind:g} N")
    save(fig, "trajectory_apf_vs_residual")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-trajectory", action="store_true")
    ap.add_argument("--only-trajectory", action="store_true")
    ap.add_argument("--only-final", action="store_true", help="only success_vs_wind_stage1_final (pdf + png preview)")
    a = ap.parse_args()
    if a.only_final:
        success_vs_wind_stage1_v2("results/stage1_eval_v3.csv", "success_vs_wind_stage1_final", S1_FINAL, png=True); sys.exit()
    if not a.only_trajectory:
        learning_curves_stage1(); success_vs_wind_stage1_v2(); obs_encoding_ablation(); failure_causes_stage2()
        success_vs_wind_stage1_v2("results/stage1_eval_v3.csv", "success_vs_wind_stage1_final", S1_FINAL, png=True)
    if not a.skip_trajectory:
        trajectory()
