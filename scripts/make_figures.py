"""Figures and LaTeX tables for the report -> figures/*.pdf, figures/*.png, results/tables.tex.

    python scripts/make_figures.py

Each figure is skipped (with a message) if its input files are missing.
"""
import glob, os, re, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# one colour per method family, fixed across all figures
COL = {"PID": "#257de0", "APF": "#f47230", "PPO": "#00b894", "SAC": "#f2a600", "Residual": "#ee7fac", "Random": "#9c9c9c"}
MARK = {"PID": "o", "APF": "s", "PPO": "^", "SAC": "D", "Residual": "P", "Random": "x"}
CAUSES = [("n_obstacle", "hit cylinder", "#6a4ce2"), ("n_tilt", "tipped over", "#ec4647"),
          ("n_out_of_volume", "left volume", "#008a17"), ("n_ground", "hit ground", "#666666"),
          ("n_timeout", "timeout", "#c2c2c2")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
                     "lines.markersize": 6, "pdf.fonttype": 42, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"[figures] wrote figures/{name}.pdf / .png")


def wilson(k, n, z=1.96):
    """Binomial 95% (Wilson) interval half-widths around k/n, as (lower, upper) distances."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(p - (c - h), 0.0), max((c + h) - p, 0.0)   # rounding can give -1e-17 at p = 0 or 1


def method_of(policy):
    """policy column -> (family, label, train_wind or None, seed or None)."""
    name = os.path.basename(policy.replace("+residual", "").rstrip("/"))
    if name in ("pid", "apf", "random"):
        return {"pid": "PID", "apf": "APF", "random": "Random"}[name], {"pid": "PID", "apf": "APF", "random": "Random"}[name], None, None
    m = re.match(r"(ppo|sac)_stage(\d)_wind([\d.]+)_seed(\d+)_?(.*)", name)
    algo, stage, wind, seed, tag = m.group(1), int(m.group(2)), float(m.group(3)), int(m.group(4)), m.group(5)
    if stage == 1:   # training length is part of the label: PPO 500k (default) or 2M (tag "2M"), SAC 1M
        steps = "2M" if "2M" in tag else {"ppo": "500k", "sac": "1M"}[algo]
        return algo.upper(), f"{algo.upper()} (trained at {wind:g} N, {steps} steps)", wind, seed
    if tag.startswith("res"):
        return "Residual", f"Residual PPO+APF (trained at {wind:g} N)", wind, seed
    if "trackA" in tag:
        return "PPO", "PPO (pure, 1 seed)", wind, seed
    return algo.upper(), f"{algo.upper()} (trained at {wind:g} N)", wind, seed


def load_eval(path):
    df = pd.read_csv(path)
    info = df["policy"].map(method_of)
    df["family"], df["label"], df["train_wind"], df["seed"] = zip(*info)
    return df


def summarise(df):
    """Per (label, wind, noise): success mean; error = std across seeds (learned, >1 seed) or Wilson CI (others)."""
    rows = []
    for (label, w, n), g in df.groupby(["label", "wind_sigma", "obs_noise"]):
        fam, tw = g["family"].iloc[0], g["train_wind"].iloc[0]
        if len(g) > 1:
            mean, lo, hi, kind = g["success_rate"].mean(), g["success_rate"].std(ddof=0), g["success_rate"].std(ddof=0), "std"
        else:
            ep = int(g["episodes"].iloc[0]); mean = g["success_rate"].iloc[0]
            lo, hi = wilson(round(mean * ep), ep); kind = "ci"
        rows.append(dict(label=label, family=fam, train_wind=tw, wind=w, noise=n, mean=mean, lo=lo, hi=hi, kind=kind, n=len(g)))
    return pd.DataFrame(rows)


ORDER = ["PID", "APF", "Random", "PPO", "SAC", "Residual"]
def ordered_labels(s):
    return sorted(s["label"].unique(), key=lambda l: (ORDER.index(s[s.label == l]["family"].iloc[0]), l))


# ---- learning curves -----------------------------------------------------------------------------------
def curve(pattern):
    """mean / std of eval success over the runs matching a glob; returns (steps, mean, std, n_runs)."""
    runs = [pd.read_csv(f)[["timesteps", "success_rate"]] for f in sorted(glob.glob(pattern))]
    if not runs:
        return None
    n = min(len(r) for r in runs)
    y = np.array([r["success_rate"].values[:n] for r in runs])
    return runs[0]["timesteps"].values[:n], y.mean(0), y.std(0), len(runs)


def plot_curve(ax, c, fam, label, ls="-"):
    if c is None:
        return
    x, m, s, n = c
    ax.plot(x / 1e6, 100 * m, ls, color=COL[fam], label=f"{label} (n={n})")
    if n > 1:
        ax.fill_between(x / 1e6, 100 * (m - s), 100 * np.minimum(m + s, 1), color=COL[fam], alpha=0.18, lw=0)


def fig_learning_stage1():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    found = False
    for ax, w in zip(axes, ["0.0", "0.05"]):
        for algo in ("ppo", "sac"):
            c = curve(f"runs/{algo}_stage1_wind{w}_seed*_gh30/eval.csv")
            found |= c is not None
            plot_curve(ax, c, algo.upper(), algo.upper())
        c = curve(f"runs/ppo_stage1_wind{w}_seed*_2M/eval.csv")   # follow-up: longer PPO training
        plot_curve(ax, c, "PPO", "PPO, 2M-step runs", ls=":")
        ax.set_title(f"Stage 1, trained at wind {float(w):g} N"); ax.set_xlabel("environment steps (millions)")
        ax.set_ylim(0, 102); ax.legend(loc="lower right")
    axes[0].set_ylabel("eval success (%)")
    if not found:
        plt.close(fig); print("[figures] skip learning_stage1 (no runs/*_stage1_*_gh30)"); return
    save(fig, "learning_curves_stage1")


def fig_learning_stage2():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    apf = None
    if os.path.exists("results/stage2_eval_final.csv"):
        d = load_eval("results/stage2_eval_final.csv"); apf = d[(d.family == "APF") & (d.obs_noise == 0)].set_index("wind_sigma")["success_rate"]
    for ax, w in zip(axes, ["0.0", "0.05"]):
        plot_curve(ax, curve(f"runs/ppo_stage2_wind{w}_seed*_res/eval.csv"), "Residual", "Residual PPO+APF")
        if w == "0.0":
            plot_curve(ax, curve("runs/ppo_stage2_wind0.0_seed0_trackA/eval.csv"), "PPO", "PPO (pure)")
        if apf is not None and float(w) in apf.index:
            ax.axhline(100 * apf[float(w)], color=COL["APF"], ls="--", lw=1.5, label="APF (final eval)")
        ax.set_title(f"Stage 2, trained at wind {float(w):g} N"); ax.set_xlabel("environment steps (millions)")
        ax.set_ylim(0, 102); ax.legend(loc="center right" if w == "0.0" else "upper right")
    axes[0].set_ylabel("eval success (%)")
    save(fig, "learning_curves_stage2")


# ---- success vs wind -----------------------------------------------------------------------------------
def fig_success_vs_wind(path, stage):
    if not os.path.exists(path):
        print(f"[figures] skip success_vs_wind_stage{stage} ({path} missing)"); return None
    s = summarise(load_eval(path))
    noises = sorted(s["noise"].unique())
    fig, axes = plt.subplots(1, len(noises), figsize=(3.9 * len(noises), 3.2), sharey=True, squeeze=False)
    for ax, nz in zip(axes[0], noises):
        for label in ordered_labels(s):
            g = s[(s.label == label) & (s.noise == nz)].sort_values("wind")
            if g.empty:
                continue
            fam, tw = g["family"].iloc[0], g["train_wind"].iloc[0]
            ls = "--" if (tw == 0 and fam in ("PPO", "SAC", "Residual") and "pure" not in label) else "-"
            if "2M steps" in label:
                ls = ":"
            ax.errorbar(g["wind"], 100 * g["mean"], yerr=100 * np.array([g["lo"], g["hi"]]), fmt=MARK[fam] + ls,
                        color=COL[fam], capsize=2.5, elinewidth=1, label=label,
                        mfc=COL[fam] if ls == "-" else "white", mec="white" if ls == "-" else COL[fam],
                        mew=0.8 if ls == "-" else 1.5)
        ax.set_title(f"Stage {stage}, observation noise {nz:g}"); ax.set_xlabel("wind sigma (N)")
        ax.set_xticks(sorted(s["wind"].unique())); ax.set_xticklabels([f"{w:g}" for w in sorted(s["wind"].unique())], fontsize=8)
        ax.set_ylim(-2, 104)
    axes[0][0].set_ylabel("success rate (%)")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.text(0.01, -0.04, "Error bars: std across seeds (learned methods with several seeds), binomial 95% CI otherwise. "
             "Dashed = trained without wind" + ("; dotted = PPO trained for 2M steps." if stage == 1 else "."), fontsize=7, color=INK2)
    save(fig, f"success_vs_wind_stage{stage}")
    return s


# ---- Stage 2 failure causes ----------------------------------------------------------------------------
def fig_failure_causes(path="results/stage2_eval_final.csv", name="failure_causes_stage2"):
    if not os.path.exists(path):
        print("[figures] skip failure_causes (results/stage2_eval_final.csv missing)"); return
    d = load_eval(path); d = d[d.obs_noise == 0]
    for c, _, _ in CAUSES:
        d[c] = d[c] / d["episodes"]
    g = d.groupby(["label", "family", "wind_sigma"], as_index=False)[[c for c, _, _ in CAUSES]].mean()
    labels = sorted(g["label"].unique(), key=lambda l: (ORDER.index(g[g.label == l]["family"].iloc[0]), l))
    short = [l.replace("Residual PPO+APF (trained at ", "Residual\n(train ").replace(" (pure, 1 seed)", "\n(pure)") for l in labels]
    winds = sorted(g["wind_sigma"].unique())
    fig, axes = plt.subplots(1, len(winds), figsize=(2.6 * len(winds), 3.3), sharey=True)
    for ax, w in zip(axes, winds):
        bottom = np.zeros(len(labels))
        for c, cname, col in CAUSES:
            v = np.array([100 * g[(g.label == l) & (g.wind_sigma == w)][c].sum() for l in labels])
            if g[c].sum() == 0:
                continue
            ax.bar(range(len(labels)), v, bottom=bottom, width=0.62, color=col, edgecolor="white", linewidth=1.2, label=cname)
            bottom += v
        for i, b in enumerate(bottom):
            ax.text(i, b + 1.5, f"{b:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_title(f"wind {w:g} N"); ax.set_xticks(range(len(labels))); ax.set_xticklabels(short, rotation=55, ha="right", fontsize=7)
        ax.set_ylim(0, 108); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("failed episodes (%)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="failure cause")
    fig.suptitle("Stage 2 failure causes (observation noise 0; number = total failure %)", fontsize=10, y=1.02)
    save(fig, name)


# ---- observation-encoding ablation ---------------------------------------------------------------------
def fig_obs_ablation():
    runs = [("raw offsets\n(metres)", "runs/ppo_stage2_wind0.0_seed0_D1_far/eval.csv"),
            ("obstacle dims\nzeroed", "runs/ppo_stage2_wind0.0_seed0_D1_far_masked/eval.csv"),
            ("direction x closeness\n(final encoding)", "runs/ppo_stage2_wind0.0_seed0_D1_far_newobs/eval.csv")]
    if not all(os.path.exists(f) for _, f in runs):
        print("[figures] skip obs_ablation (D1 runs missing)"); return
    vals = [100 * pd.read_csv(f).sort_values("timesteps")["success_rate"].iloc[-1] for _, f in runs]
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    ax.bar(range(3), vals, width=0.55, color=COL["PPO"])
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for n, _ in runs], fontsize=8); ax.set_ylim(0, 112)
    ax.set_ylabel("eval success at 200k steps (%)"); ax.grid(axis="x", visible=False)
    ax.set_title("PPO, cylinders never block the path:\neffect of the obstacle observation encoding", fontsize=9)
    save(fig, "obs_encoding_ablation")


# ---- trajectory figure ---------------------------------------------------------------------------------
def fig_trajectory(run="runs/ppo_stage2_wind0.05_seed0_res", wind=0.05, max_seeds=80):
    if not os.path.exists(os.path.join(run, "best_model.zip")):
        print(f"[figures] skip trajectory ({run} missing)"); return
    from baselines import APF, ResidualAPF
    from envs.goal_env import GoalAviary, VOL_LOW, VOL_HIGH, MARGIN, OBS_RADIUS, GOAL_RADIUS
    from evaluate import FINAL_SEED0, load_sb3_policy
    mk = lambda res: (ResidualAPF if res else (lambda e: e))(GoalAviary(wind_sigma=wind, gust_hold=30, n_obstacles=3))
    runners = {"APF": (mk(False), APF()), "Residual PPO+APF": (mk(True), load_sb3_policy(run))}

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
        r = roll("Residual PPO+APF", seed)
        if r[1] == "success":
            break
    else:
        print("[figures] skip trajectory (no seed where APF fails and the residual policy succeeds)"); return
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.add_patch(plt.Rectangle(VOL_LOW[:2], *(VOL_HIGH - VOL_LOW)[:2], fill=False, ls="--", ec=AXIS))
    for c in a[3]:
        ax.add_patch(plt.Circle(c, OBS_RADIUS, color=INK2, alpha=0.45, lw=0))
    ax.add_patch(plt.Circle(a[2][:2], GOAL_RADIUS, color="#008a17", alpha=0.8, lw=0))
    ax.annotate("goal", a[2][:2], xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.plot(*a[0][0, :2], "s", color=INK, ms=6); ax.annotate("start", a[0][0, :2], xytext=(6, 6), textcoords="offset points", fontsize=8)
    for (xyz, cause, _, _), fam, name in ((a, "APF", "APF"), (r, "Residual", "Residual PPO+APF")):
        ax.plot(xyz[:, 0], xyz[:, 1], "-", color=COL[fam], label=f"{name}: {cause.replace('_', ' ')} ({(len(xyz) - 1) / 30:.1f} s)")
        ax.plot(xyz[-1, 0], xyz[-1, 1], "X" if cause != "success" else "o", color=COL[fam], ms=9, mec="white", mew=1.2)
    ax.set_xlim(VOL_LOW[0] - MARGIN, VOL_HIGH[0] + MARGIN); ax.set_ylim(VOL_LOW[1] - MARGIN, VOL_HIGH[1] + MARGIN)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.grid(False)
    ax.set_title(f"Stage 2, wind {wind:g} N, evaluation seed {seed} (top-down)", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14))
    save(fig, "trajectory_apf_vs_residual")


# ---- LaTeX tables --------------------------------------------------------------------------------------
def latex_table(s, caption, label):
    out = []
    for nz in sorted(s["noise"].unique()):
        winds = sorted(s["wind"].unique())
        out += [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}, observation noise {nz:g}. Success rate (\%); "
                r"$\pm$ is the std across seeds where several seeds exist.}", rf"\label{{{label}-noise{str(nz).replace('.', '')}}}",
                r"\begin{tabular}{l" + "c" * len(winds) + "}", r"\toprule",
                "Method & " + " & ".join(rf"$\sigma_w={w:g}$" for w in winds) + r" \\", r"\midrule"]
        for lab in ordered_labels(s):
            cells = []
            for w in winds:
                g = s[(s.label == lab) & (s.noise == nz) & (s.wind == w)]
                if g.empty:
                    cells.append("--"); continue
                g = g.iloc[0]
                cells.append(f"{100 * g['mean']:.1f} $\\pm$ {100 * g['lo']:.1f}" if g["kind"] == "std" else f"{100 * g['mean']:.1f}")
            out.append(lab.replace("+", "+") + " & " + " & ".join(cells) + r" \\")
        out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return out


def main():
    summaries = {}
    s1 = sorted(glob.glob("results/stage1_eval_*.csv"))
    s1_path = "results/stage1_eval_yonghee.csv" if "results/stage1_eval_yonghee.csv" in s1 else (s1[0] if s1 else "missing")
    jobs = [("learning_stage1", fig_learning_stage1), ("learning_stage2", fig_learning_stage2),
            ("success_stage1", lambda: summaries.__setitem__(1, fig_success_vs_wind(s1_path, 1))),
            ("success_stage2", lambda: summaries.__setitem__(2, fig_success_vs_wind("results/stage2_eval_final.csv", 2))),
            ("failure_causes", fig_failure_causes), ("obs_ablation", fig_obs_ablation), ("trajectory", fig_trajectory)]
    for name, fn in jobs:
        try:
            fn()
        except Exception:
            print(f"[figures] {name} FAILED:"); traceback.print_exc()
    tex = ["% generated by scripts/make_figures.py; needs \\usepackage{booktabs}", ""]
    for st in (1, 2):
        if summaries.get(st) is not None:
            tex += latex_table(summaries[st], f"Stage {st}", f"tab:stage{st}")
    if len(tex) > 2:
        open("results/tables.tex", "w").write("\n".join(tex)); print("[figures] wrote results/tables.tex")


if __name__ == "__main__":
    main()
