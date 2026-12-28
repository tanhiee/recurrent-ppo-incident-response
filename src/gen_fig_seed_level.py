"""Per-seed figure answering the pseudo-replication objection.

The reviewer asked to see every seed rather than a pooled median, so that a reader can
judge whether the hierarchy is carried by a few collapsed recurrent runs. Two panels:

  (a) one dot per seed per agent at each scale, on a symmetric-log axis so the
      catastrophic N=24 seeds are visible without flattening everything else;
  (b) the paired per-seed difference (comparator minus recurrent), which is the
      quantity the seed-level Wilcoxon test actually operates on.

Reads results/stats_seed_level.json -- run stats_seed_level.py first.
Print-friendly: white canvas, colour-blind-safe palette, vector output.

    python gen_fig_seed_level.py
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figures", "fig_seed_level.pdf")

CLR = {"playbook": "#1B5E20", "mlpppo": "#0277BD", "rppo": "#C62828"}
LBL = {"playbook": "Playbook", "mlpppo": "MLP-PPO (masked at $N{\\geq}16$)",
       "rppo": "Recurrent PPO"}
MRK = {"playbook": "s", "mlpppo": "o", "rppo": "^"}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF", "text.color": "#101014",
        "axes.labelcolor": "#101014", "xtick.color": "#101014",
        "ytick.color": "#101014", "axes.edgecolor": "#55555C",
        "grid.color": "#B0B0B8", "grid.alpha": 0.5,
    })

    d = json.load(open(os.path.join(RES, "stats_seed_level.json")))
    scales = [k for k in ("N6", "N16", "N24") if k in d]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(11.0, 3.9))

    # ---- (a) every seed ----
    xt, xl = [], []
    for si, sc in enumerate(scales):
        sm = d[sc]["seed_means"]
        for ai, ag in enumerate(("playbook", "mlpppo", "rppo")):
            if ag not in sm:
                continue
            x = si * 4 + ai
            v = np.array(sm[ag], float)
            axa.scatter(np.full_like(v, x) + np.linspace(-0.18, 0.18, len(v)), v,
                        s=26, color=CLR[ag], marker=MRK[ag], alpha=0.85,
                        edgecolors="white", linewidths=0.4, zorder=3,
                        label=LBL[ag] if si == 0 else None)
            axa.plot([x - 0.3, x + 0.3], [v.mean()] * 2, color=CLR[ag],
                     lw=2.0, zorder=4)
            xt.append(x)
            xl.append({"playbook": "Playbook", "mlpppo": "MLP-PPO", "rppo": "Recurrent PPO"}[ag])
    axa.axhline(0.0, color="#55555C", lw=0.8, ls=":", zorder=1)
    axa.set_yscale("symlog", linthresh=1000)
    axa.set_xticks(xt)
    axa.set_xticklabels(xl, fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
    for si, sc in enumerate(scales):
        axa.text(si * 4 + 1, 1.02, "$N{=}%s$" % sc[1:], ha="center",
                 va="bottom", transform=axa.get_xaxis_transform(), fontsize=9)
    axa.set_ylabel("Per-seed mean return", fontsize=9)
    axa.set_title("(a) One dot per seed ($K{=}10$); bar = mean of seed means",
                  fontsize=9, pad=14)
    axa.grid(True, axis="y", ls="--", lw=0.5)
    axa.legend(fontsize=7.5, edgecolor="none", loc="lower left", framealpha=0.9)

    # ---- (b) paired differences ----
    pos, labs = [], []
    for si, sc in enumerate(scales):
        sm = d[sc]["seed_means"]
        rp = np.array(sm["rppo"], float)
        for ai, ref in enumerate(("playbook", "mlpppo")):
            if ref not in sm:
                continue
            x = si * 3 + ai
            diff = np.array(sm[ref], float) - rp
            wins = int((diff > 0).sum())
            axb.scatter(np.full_like(diff, x) + np.linspace(-0.14, 0.14, len(diff)),
                        diff, s=26, color=CLR[ref], marker=MRK[ref], alpha=0.85,
                        edgecolors="white", linewidths=0.4, zorder=3)
            axb.plot([x - 0.26, x + 0.26], [np.median(diff)] * 2,
                     color=CLR[ref], lw=2.0, zorder=4)
            axb.annotate("%d/%d" % (wins, len(diff)), (x, 0), xytext=(0, -14),
                         textcoords="offset points", ha="center", fontsize=7.5,
                         color=CLR[ref])
            pos.append(x)
            labs.append({"playbook": "Playbook", "mlpppo": "MLP-PPO"}[ref])
    axb.axhline(0.0, color="#C62828", lw=1.0, zorder=2)
    axb.set_yscale("symlog", linthresh=1000)
    axb.set_xticks(pos)
    axb.set_xticklabels(labs, fontsize=7)
    for si, sc in enumerate(scales):
        axb.text(si * 3 + 0.5, 1.02, "$N{=}%s$" % sc[1:], ha="center",
                 va="bottom", transform=axb.get_xaxis_transform(), fontsize=9)
    axb.set_ylabel("Paired difference vs. Recurrent PPO", fontsize=9)
    axb.set_title("(b) Per-seed paired advantage; bar = median, "
                  "label = seeds won", fontsize=9, pad=14)
    axb.grid(True, axis="y", ls="--", lw=0.5)

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=200, bbox_inches="tight",
                facecolor="#FFFFFF")
    print("[OK] %s (+ .png)" % OUT)

    # ponytail: one assert -- panel (b) must agree with the recorded win counts.
    for sc in scales:
        sm = d[sc]["seed_means"]
        rp = np.array(sm["rppo"], float)
        for ref in ("playbook", "mlpppo"):
            if ref in sm:
                assert int((np.array(sm[ref], float) - rp > 0).sum()) == \
                    d[sc][ref]["wins"], (sc, ref)
    print("[OK] win counts match stats_seed_level.json")


if __name__ == "__main__":
    main()
