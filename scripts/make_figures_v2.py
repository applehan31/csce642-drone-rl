"""v2 figures and tables: old and new variants side by side. Writes figures/<v>/*.pdf|png and results/tables_<v>.tex;
nothing from v1 (figures/*.pdf, results/tables.tex) is touched.

    python scripts/make_figures_v2.py            # --v v2
Inputs: results/stage1_eval_<v>.csv, results/stage2_eval_<v>.csv (old + new rows), runs/*/eval.csv.
"""
import argparse, glob, os, sys, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import make_figures as m          # rcParams, wilson(), curve()
from v2_common import COL, ORDER, NEW, label_of
plt = m.plt
INK2 = m.INK2

ap = argparse.ArgumentParser()
ap.add_argument("--v", default="v2")
ap.add_argument("--tag-suffix", default="", help="suffix of the new run tags (smoke tests)")
args = ap.parse_args()
FIG = f"figures/{args.v}"
os.makedirs(FIG, exist_ok=True)
SFX = args.tag_suffix


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig); print(f"[figures {args.v}] wrote {FIG}/{name}.pdf / .png")


def load(path):
    df = pd.read_csv(path)
    df["family"], df["label"], df["train_wind"], df["seed"] = zip(*df["policy"].map(label_of))
    return df


def summarise(df):
    rows = []
    for (label, w, n), g in df.groupby(["label", "wind_sigma", "obs_noise"]):
        fam = g["family"].iloc[0]
        if len(g) > 1:
            mean = g["success_rate"].mean(); lo = hi = g["success_rate"].std(ddof=0); kind = "std"
        else:
            ep = int(g["episodes"].iloc[0]); mean = g["success_rate"].iloc[0]; lo, hi = m.wilson(round(mean * ep), ep)
            kind = "ci" if fam in ("PID", "APF", "Random") or "1 seed" in label else "single"
        rows.append(dict(label=label, family=fam, wind=w, noise=n, mean=mean, lo=lo, hi=hi, kind=kind, n=len(g)))
    return pd.DataFrame(rows)


def ordered(s):
    return sorted(s["label"].unique(), key=lambda l: (ORDER.index(s[s.label == l]["family"].iloc[0]), l))


# label substring -> (line style, marker); what is drawn in the success-vs-wind plots (everything is in the tables)
STYLE = [("PID", "-", "o"), ("APF", "-", "s"), ("PPO (pure", "-", "^"), ("PPO (trained at 0 N, 500k", "--", "^"),
         ("PPO (trained at 0.05 N, 2M", "-", "^"), ("SAC (trained at 0 N", "--", "D"),
         ("Residual PPO+APF (trained at 0 N", "--", "P"), ("Residual PPO+APF (trained at 0.05 N", "-", "P"),
         ("NEW (i)", "-.", "v"), ("NEW (ii)", "-", "X"), ("NEW (iii)", "-", "X"), ("NEW (iv)", "-", "P")]


def fig_success(path, stage):
    if not os.path.exists(path):
        print(f"[figures {args.v}] skip success stage {stage} ({path} missing)"); return None
    s = summarise(load(path))
    noises = sorted(s["noise"].unique())
    fig, axes = plt.subplots(1, len(noises), figsize=(4.1 * len(noises), 3.4), sharey=True, squeeze=False)
    for ax, nz in zip(axes[0], noises):
        for label in ordered(s):
            st = [x for x in STYLE if label.startswith(x[0])]
            g = s[(s.label == label) & (s.noise == nz)].sort_values("wind")
            if not st or g.empty:
                continue
            _, ls, mk = st[0]
            fam = g["family"].iloc[0]; new = fam in NEW
            ax.errorbar(g["wind"], 100 * g["mean"], yerr=100 * np.array([g["lo"], g["hi"]]), fmt=mk + ls, color=COL[fam],
                        capsize=2.5, elinewidth=1, label=label, lw=2.4 if new else 1.6, ms=7 if new else 5,
                        mfc=COL[fam] if ls == "-" else "white", mec="white" if ls == "-" else COL[fam],
                        mew=0.8 if ls == "-" else 1.5, zorder=3 if new else 2)
        ax.set_title(f"Stage {stage}, observation noise {nz:g}"); ax.set_xlabel("wind sigma (N)")
        ws = sorted(s["wind"].unique()); ax.set_xticks(ws); ax.set_xticklabels([f"{w:g}" for w in ws], fontsize=8)
        ax.set_ylim(-2, 104)
    axes[0][0].set_ylabel("success rate (%)")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
    fig.text(0.01, -0.05, "Held-out episodes. Error bars: std across 3 seeds (learned methods), binomial 95% CI otherwise. "
             "Dashed = trained without wind. NEW = added in v2.", fontsize=7, color=INK2)
    save(fig, f"success_vs_wind_stage{stage}_{args.v}")
    return s


def fig_learning():
    """Eval success at wind 0.05 N during training (selection episodes): old wind-0.05 runs vs the new variants."""
    panels = [("Stage 1 (eval at wind 0.05 N)", [("runs/ppo_stage1_wind0.05_seed*_2M", "PPO", "PPO, fixed wind 0.05 N (2M)", "-"),
                                                ("runs/ppo_stage1_wind0.05_seed[0-9]_wc" + SFX, "PPO+WC", "NEW (i) wind curriculum", "-."),
                                                ("runs/ppo_stage1_wind0.05_seed[0-9]_wcfs" + SFX, "PPO+WC+FS", "NEW (ii) curriculum + frame stack", "-"),
                                                ("runs/ppo_stage1_wind0.05_seed[0-9]_pidres_wcfs" + SFX, "ResPID+WC+FS", "NEW (iv) residual on PID", "-")]),
              ("Stage 2 (eval at wind 0.05 N)", [("runs/ppo_stage2_wind0.05_seed*_res", "Residual", "Residual on APF, fixed wind 0.05 N", "-"),
                                                ("runs/ppo_stage2_wind0.05_seed[0-9]_apfres_wcfs" + SFX, "ResAPF+WC+FS", "NEW (iii) curriculum + frame stack", "-")])]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1))
    for ax, (title, items) in zip(axes, panels):
        for pat, fam, label, ls in items:
            c = m.curve(pat + "/eval.csv")
            if c is None:
                continue
            x, mu, sd, n = c
            ax.plot(x / 1e6, 100 * mu, ls, color=COL[fam], label=f"{label} (n={n})")
            if n > 1:
                ax.fill_between(x / 1e6, 100 * (mu - sd), 100 * np.minimum(mu + sd, 1), color=COL[fam], alpha=0.18, lw=0)
        ax.set_title(title); ax.set_xlabel("environment steps (millions)"); ax.set_ylim(0, 102); ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("eval success (%)")
    save(fig, f"learning_curves_{args.v}")


def latex_table(s, stage):
    out = []
    for nz in sorted(s["noise"].unique()):
        winds = sorted(s["wind"].unique())
        out += [r"\begin{table}[t]", r"\centering", r"\small",
                rf"\caption{{Stage {stage}, observation noise {nz:g}, held-out episodes. Success rate (\%); $\pm$ is the std "
                r"across 3 seeds. Rows marked NEW were added in v2.}", rf"\label{{tab:stage{stage}-v2-noise{str(nz).replace('.', '')}}}",
                r"\begin{tabular}{l" + "c" * len(winds) + "}", r"\toprule",
                "Method & " + " & ".join(rf"$\sigma_w={w:g}$" for w in winds) + r" \\", r"\midrule"]
        seen_new = False
        for lab in ordered(s):
            if lab.startswith("NEW") and not seen_new:
                out.append(r"\midrule"); seen_new = True
            cells = []
            for w in winds:
                g = s[(s.label == lab) & (s.noise == nz) & (s.wind == w)]
                if g.empty:
                    cells.append("--"); continue
                g = g.iloc[0]
                cells.append(f"{100 * g['mean']:.1f} $\\pm$ {100 * g['lo']:.1f}" if g["kind"] == "std" else f"{100 * g['mean']:.1f}")
            out.append(lab + " & " + " & ".join(cells) + r" \\")
        out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return out


def text_table(s, stage):
    s = s.copy()
    s["v"] = [f"{100 * a:.1f}" + (f" ± {100 * b:.1f}" if k == "std" else "") for a, b, k in zip(s["mean"], s["lo"], s["kind"])]
    lines = []
    for nz in sorted(s["noise"].unique()):
        t = s[s.noise == nz].pivot_table(index="label", columns="wind", values="v", aggfunc="first").reindex(ordered(s))
        lines += [f"Stage {stage}, observation noise {nz:g} (success %, held-out episodes)", t.to_string(), ""]
    return lines


def main():
    summ = {}
    for st in (1, 2):
        try:
            summ[st] = fig_success(f"results/stage{st}_eval_{args.v}.csv", st)
        except Exception:
            print(f"[figures {args.v}] success stage {st} FAILED:"); traceback.print_exc()
    try:
        fig_learning()
    except Exception:
        print(f"[figures {args.v}] learning curves FAILED:"); traceback.print_exc()
    tex, txt = ["% generated by scripts/make_figures_v2.py; needs \\usepackage{booktabs}", ""], []
    for st in (1, 2):
        if summ.get(st) is not None:
            tex += latex_table(summ[st], st); txt += text_table(summ[st], st)
    if txt:
        open(f"results/tables_{args.v}.tex", "w").write("\n".join(tex))
        open(f"results/tables_{args.v}.txt", "w").write("\n".join(txt))
        print(f"[figures {args.v}] wrote results/tables_{args.v}.tex and .txt")


if __name__ == "__main__":
    main()
