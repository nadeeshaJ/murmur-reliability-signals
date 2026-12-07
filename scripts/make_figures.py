"""Figures for the EMBC paper, from frozen result tables only."""
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; F = ROOT / "figures"; F.mkdir(exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.edgecolor": "#444",
                     "axes.labelcolor": "#222", "xtick.color": "#444", "ytick.color": "#444"})
COL = {"M": "#257de0", "D": "#f47230", "Q": "#00b894", "A": "#f2a600", "R": "#8a8a8a"}
NAME = {"M": "Margin (M)", "D": "Seed disagreement (D)", "Q": "Recording quality (Q)",
        "A": "Architecture disagreement (A)", "R": "Random"}
MK = {"M": "o", "D": "s", "Q": "^", "A": "D", "R": None}

# Fig. 1: risk-coverage in the mixed stream
rc = pd.read_csv(R / "S1_risk_coverage.csv")
fig, ax = plt.subplots(figsize=(3.45, 2.75))
for sg in ["R", "Q", "A", "M", "D"]:
    d = rc[rc.signal == sg].sort_values("coverage")
    ax.plot(100 * d.coverage, 100 * d.error_rate_retained, color=COL[sg], lw=2 if sg != "R" else 1.2,
            ls="--" if sg == "R" else "-", marker=MK[sg], ms=3.5, mec="white", mew=0.6, zorder=3 if sg == "D" else 2)
h, l = ax.get_legend_handles_labels()
ax.axvline(80, color="#bbb", lw=0.6, ls=":"); ax.text(80.8, 4.6, "20% set aside", fontsize=6, color="#555", ha="left", va="bottom")
ax.legend([ax.lines[i] for i in [4, 3, 2, 1, 0]], [NAME[s] for s in ["D", "M", "A", "Q", "R"]], loc="upper center",
          bbox_to_anchor=(0.45, -0.24), ncol=2, fontsize=6, frameon=False, handlelength=2.2, columnspacing=1.2)
ax.set_ylim(4, 22.6)
ax.set_xlim(49, 101); ax.set_xticks([50, 60, 70, 80, 90, 100])
ax.set_xlabel("Encounters decided by the system (%)"); ax.set_ylabel("Errors among decided (%)")
ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
fig.tight_layout(pad=0.3); fig.savefig(F / "fig1_risk_coverage.pdf"); fig.savefig(F / "fig1_risk_coverage.png", dpi=300)

# Fig. 2: share of missed murmurs and false alarms caught at 20% set-aside (mixed stream)
L = pd.read_csv(R / "levels.csv").query("stream=='S1_mix50' and q==0.2")
order = ["M", "D", "Q", "A"]
fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.85), sharey=True)
for ax, kind, title in zip(axs, ["fn", "fp"], ["Missed murmurs", "False alarms"]):
    v = [100 * L[(L.signal == s) & (L.kind == kind)].share_caught.iloc[0] for s in order]
    y = np.arange(len(order))[::-1]
    ax.barh(y, v, color=[COL[s] for s in order], height=0.62, edgecolor="white", linewidth=1)
    for yi, vi in zip(y, v):
        ax.text(max(vi, 20) + 2, yi, f"{vi:.0f}%", va="center", fontsize=6.5, color="#222")
    ax.axvline(20, color=COL["R"], ls="--", lw=1); ax.text(21, 3.42, "random", fontsize=6, color="#555", va="bottom")
    ax.set_xlim(0, 78); ax.set_xticks([0, 20, 40, 60]); ax.set_title(title, fontsize=7.5)
axs[0].set_yticks(np.arange(len(order))[::-1]); axs[0].set_yticklabels([NAME[s].split(" (")[0] for s in order])
for ax in axs: ax.tick_params(axis="y", length=0)
fig.supxlabel("Share of these errors among the 20% set aside (%)", fontsize=7, y=0.02)
fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(F / "fig2_fn_fp.pdf"); fig.savefig(F / "fig2_fn_fp.png", dpi=300)
print("ok")
