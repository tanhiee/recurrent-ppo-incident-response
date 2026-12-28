"""
gen_fig2_fp_robustness.py
=========================
Generate Figure 2 (False-positive robustness sweep) directly from the
measured sweep exported by ``measure_fp_robustness.py``.

Data source: ``results/fp_robustness_summary.csv`` (5 seeds x 50 episodes =
250 episodes/cell). Numbers are read from that file, never hardcoded, so this
figure and Table IV of the manuscript cannot drift apart.

Panel (a): Median reward with IQR band vs pFP
Panel (b): Wasted restorations per episode vs pFP
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# -- Data: measured, loaded from the released sweep -------------------------
# measure_fp_robustness.py writes this file; see CLAUDE.md Sec. 3.
_SUMMARY = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "results", "fp_robustness_summary.csv")
TABLE_III = {}
with open(_SUMMARY, newline="") as _fh:
    for _r in csv.DictReader(_fh):
        TABLE_III.setdefault(_r["agent"], {})[round(float(_r["pFP"]), 2)] = {
            "median": float(_r["median_return"]),
            "iqr": float(_r["iqr_return"]),
            "wasted": float(_r["wasted_per_ep"]),
        }

PFP = [0.05, 0.15, 0.30, 0.45]

# ── Style ─────────────────────────────────────────────────────────────────────
# Print-friendly: a dark canvas does not survive greyscale printing.
BG_DARK   = "#FFFFFF"
BG_PANEL  = "#FFFFFF"
COL_GRID  = "#B0B0B8"
COL_TEXT  = "#101014"
COL_SPINE = "#55555C"
COL_RPPO  = "#C62828"    # red (same as Figs. 2 and 4)
COL_PLAY  = "#1B5E20"    # dark green
COL_RPPO_FILL  = "#C6282830"
COL_PLAY_FILL  = "#1B5E2030"
COL_MLP   = "#0277BD"    # blue: learned but memoryless
COL_MLP_FILL   = "#0277BD30"

def setup_ax(ax):
    ax.set_facecolor(BG_PANEL)
    for spine in ax.spines.values():
        spine.set_edgecolor(COL_SPINE)
    ax.tick_params(colors=COL_TEXT, labelsize=7.5)
    ax.grid(color=COL_GRID, linewidth=0.5, linestyle=":", alpha=0.7)
    ax.xaxis.label.set_color(COL_TEXT)
    ax.yaxis.label.set_color(COL_TEXT)

# ── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(7.16, 3.0), facecolor=BG_DARK)
gs  = gridspec.GridSpec(1, 2, figure=fig,
                        left=0.09, right=0.97,
                        bottom=0.18, top=0.88,
                        wspace=0.34)

# ── Panel (a): Median reward with IQR band ────────────────────────────────────
ax_a = fig.add_subplot(gs[0])
setup_ax(ax_a)

for agent, color, fill, label, mk in [
    ("rppo",     COL_RPPO,  COL_RPPO_FILL,  "Recurrent PPO", "^"),
    ("mlpppo",   COL_MLP,   COL_MLP_FILL,   "MLP-PPO", "o"),
    ("playbook", COL_PLAY,  COL_PLAY_FILL,  "Playbook", "s"),
]:
    medians = [TABLE_III[agent][p]["median"] for p in PFP]
    iqrs    = [TABLE_III[agent][p]["iqr"]    for p in PFP]
    lo = [m - iq/2 for m, iq in zip(medians, iqrs)]
    hi = [m + iq/2 for m, iq in zip(medians, iqrs)]

    ax_a.plot(PFP, medians, mk + "-", color=color, linewidth=1.8,
              markersize=5, zorder=5, label=label)
    ax_a.fill_between(PFP, lo, hi, color=fill, zorder=3)

ax_a.set_xlabel(r"$p_{\mathrm{FP}}$", fontsize=9)
ax_a.set_ylabel("Median return (IQR band)", fontsize=8)
ax_a.set_title("(a) Return vs. $p_{\\mathrm{FP}}$", color=COL_TEXT, fontsize=9, pad=4)
ax_a.set_xticks(PFP)
ax_a.set_xticklabels([str(p) for p in PFP])
ax_a.legend(fontsize=7.5, facecolor=BG_PANEL, labelcolor=COL_TEXT,
            edgecolor=COL_SPINE, loc="lower left",
            handlelength=1.4, handletextpad=0.5)

# ── Panel (b): Wasted restorations ───────────────────────────────────────────
ax_b = fig.add_subplot(gs[1])
setup_ax(ax_b)

wasted_rppo = [TABLE_III["rppo"][p]["wasted"]     for p in PFP]
wasted_mlp  = [TABLE_III["mlpppo"][p]["wasted"]    for p in PFP]
wasted_play = [TABLE_III["playbook"][p]["wasted"]  for p in PFP]

ax_b.plot(PFP, wasted_rppo, "^-", color=COL_RPPO, linewidth=1.8,
          markersize=5, zorder=5, label="Recurrent PPO")
ax_b.plot(PFP, wasted_mlp, "o-", color=COL_MLP, linewidth=1.5,
          markersize=5, zorder=5, label="MLP-PPO")
ax_b.plot(PFP, wasted_play, "s--", color=COL_PLAY, linewidth=1.5,
          markersize=5, zorder=5, label="Playbook")

# Annotate the rise; computed from the data so the label cannot go stale
ax_b.annotate("",
    xy=(0.45, TABLE_III["rppo"][0.45]["wasted"]),
    xytext=(0.05, TABLE_III["rppo"][0.05]["wasted"]),
    # Neutral grey: the previous orange was MLP-PPO's series colour, so the
    # annotation read as a fourth data curve.
    arrowprops=dict(arrowstyle="->", color="#6E6E76", lw=1.1, linestyle="--",
                    connectionstyle="arc3,rad=-0.3"))
_fold = TABLE_III["rppo"][0.45]["wasted"] / max(TABLE_III["rppo"][0.05]["wasted"], 1e-9)
ax_b.text(0.28, 30, r"$\times$%.1f$\uparrow$" % _fold,
          color="#6E6E76", fontsize=8, ha="center")

ax_b.set_xlabel(r"$p_{\mathrm{FP}}$", fontsize=9)
ax_b.set_ylabel("Wasted restorations / episode", fontsize=8)
ax_b.set_title("(b) Wasted restorations", color=COL_TEXT, fontsize=9, pad=4)
ax_b.set_xticks(PFP)
ax_b.set_xticklabels([str(p) for p in PFP])
ax_b.set_ylim(-3, 65)
ax_b.legend(fontsize=7.5, facecolor=BG_PANEL, labelcolor=COL_TEXT,
            edgecolor=COL_SPINE, loc="upper left",
            handlelength=1.4, handletextpad=0.5)

# ── Save ──────────────────────────────────────────────────────────────────────
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

pdf_path = os.path.join(OUT_DIR, "fig_fp_robustness.pdf")
png_path = os.path.join(OUT_DIR, "fig_fp_robustness.png")

fig.savefig(pdf_path, bbox_inches="tight", dpi=250, facecolor=fig.get_facecolor())
fig.savefig(png_path, bbox_inches="tight", dpi=200, facecolor=fig.get_facecolor())

print(f"[OK] PDF: {pdf_path}")
print(f"[OK] PNG: {png_path}")
print("\nData source: results/fp_robustness_summary.csv")
print("pFP    | RPPO median  | RPPO IQR | RPPO wasted | Playbook median | Playbook wasted")
for p in PFP:
    r = TABLE_III["rppo"][p]
    pb = TABLE_III["playbook"][p]
    print(f"{p:.2f}   | {r['median']:>10.1f}  | {r['iqr']:>8.1f} | {r['wasted']:>11.1f} | {pb['median']:>15.1f} | {pb['wasted']:>15.1f}")
