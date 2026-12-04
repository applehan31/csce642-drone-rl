"""Shared by the v2 scripts: run name -> method label (old and new variants)."""
import os
import re

# family -> colour (same palette as scripts/make_figures.py, plus violet for the new learned variants)
COL = {"PID": "#257de0", "APF": "#f47230", "Random": "#9c9c9c", "PPO": "#00b894", "SAC": "#f2a600",
       "Residual": "#ee7fac", "PPO+WC": "#b49cf5", "PPO+WC+FS": "#6b4de0", "ResPID+WC+FS": "#ee7fac",
       "ResAPF+WC+FS": "#6b4de0", "ResPID+WC": "#c2410c", "PPO+WC4M": "#0f766e", "ResAPF+WC": "#c2410c"}
ORDER = ["PID", "APF", "Random", "PPO", "SAC", "Residual", "PPO+WC", "PPO+WC+FS", "ResPID+WC+FS", "ResAPF+WC+FS",
         "ResPID+WC", "PPO+WC4M", "ResAPF+WC"]
NEW = ("PPO+WC", "PPO+WC+FS", "ResPID+WC+FS", "ResAPF+WC+FS", "ResPID+WC", "PPO+WC4M", "ResAPF+WC")


def label_of(policy):
    """policy column / run dir -> (family, label, train_wind or None, seed or None)."""
    name = os.path.basename(str(policy).replace("+residual", "").rstrip("/"))
    if name in ("pid", "apf", "random"):
        lab = {"pid": "PID", "apf": "APF", "random": "Random"}[name]
        return lab, lab, None, None
    m = re.match(r"(ppo|sac)_stage(\d)_wind([\d.]+)_seed(\d+)_?(.*)", name)
    algo, stage, wind, seed, tag = m.group(1), int(m.group(2)), float(m.group(3)), int(m.group(4)), m.group(5)
    if tag.startswith("pidres_wc") and "wcfs" not in tag:      # v3
        return "ResPID+WC", "NEW (v) Residual PPO+PID, wind curriculum, no frame stack (1M)", None, seed
    if tag.startswith("wc4M"):                                  # v3
        return "PPO+WC4M", "NEW (vi) PPO, wind curriculum only (4M)", None, seed
    if tag.startswith("apfres_wc") and "wcfs" not in tag:      # last2
        return "ResAPF+WC", "NEW (vii) Residual PPO+APF, wind curriculum, no frame stack (1M)", None, seed
    if "pidres" in tag:
        return "ResPID+WC+FS", "NEW (iv) Residual PPO+PID, wind curriculum + frame stack (1M)", None, seed
    if "apfres" in tag:
        return "ResAPF+WC+FS", "NEW (iii) Residual PPO+APF, wind curriculum + frame stack (1M)", None, seed
    if "wcfs" in tag:
        return "PPO+WC+FS", "NEW (ii) PPO, wind curriculum + frame stack (2M)", None, seed
    if tag.startswith("wc"):
        return "PPO+WC", "NEW (i) PPO, wind curriculum only (2M)", None, seed
    if tag.startswith("res"):
        return "Residual", f"Residual PPO+APF (trained at {wind:g} N, 1M)", wind, seed
    if "trackA" in tag:
        return "PPO", "PPO (pure, 1 seed, trained at 0 N)", wind, seed
    steps = "2M" if "2M" in tag else {"ppo": "500k", "sac": "1M"}[algo]
    return algo.upper(), f"{algo.upper()} (trained at {wind:g} N, {steps})", wind, seed
