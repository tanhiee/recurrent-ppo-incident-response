"""The beta curve: where the structural playbook stops being the safe choice.

The playbook is never trained, so its curve is exact at every level and costs
nothing to measure. The recurrent policy is measured in distribution at beta=0
(nominal), beta=0.4 (A4 retraining), and beta=0.5, 0.6 (A5 crossover retraining).

Print-friendly: white canvas, vector output.

    python gen_fig_beta_crossover.py
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figures", "fig_beta_crossover.pdf")

CLR = {"playbook": "#1B5E20", "rppo": "#C62828"}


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

    S = json.load(open(os.path.join(RES, "beta_sweep.json")))["by_beta"]
    b = np.array(sorted(float(k) for k in S))
    pb = np.array([S["%.2f" % x]["playbook"]["mean"] for x in b])
    sd = np.array([S["%.2f" % x]["playbook"]["sd"] for x in b])

    A4 = json.load(open(os.path.join(RES, "beta_retrain.json")))["per_seed"]
    # Measured in-distribution points:
    # beta=0.0 (canonical_n6.json), beta=0.4 (A4), beta=0.5 & 0.6 (A5 crossover log)
    rb = np.array([0.0, 0.4, 0.5, 0.6])
    rp = np.array([3189.4, A4["rppo"]["mean"], 2931.4, 2959.97])
    rsd = np.array([1612.1, A4["rppo"]["sd"], 328.9, 515.4])

    fig, ax = plt.subplots(figsize=(5.4, 3.5))

    ax.plot(b, pb, "s-", color=CLR["playbook"], lw=2.0, ms=5,
            label="Playbook, published rule (exact)")
    ax.fill_between(b, pb - sd, pb + sd, color=CLR["playbook"], alpha=0.15, lw=0)

    # The strongest hand-written rule we could construct: give up on the
    # confirmation after k attempts and restore anyway.
    _pv = os.path.join(RES, "playbook_variants.json")
    if os.path.exists(_pv):
        V = json.load(open(_pv))["by_beta"]
        vb = np.array(sorted(float(k) for k in V))
        vk = np.array([V["%.2f" % x]["k=2"]["mean"] for x in vb])
        ax.plot(vb, vk, "o--", color="#F9A825", lw=1.8, ms=4.5,
                label=r"Playbook, give up after $k{=}2$ (exact)")

    ax.plot(rb, rp, "^-", color=CLR["rppo"], lw=2.0, ms=6,
            label="Recurrent PPO (retrained in distribution)")
    ax.fill_between(rb, rp - rsd, rp + rsd, color=CLR["rppo"], alpha=0.12, lw=0)
    ax.plot([0.6, 0.9], [rp[-1], rp[-1]], ":", color=CLR["rppo"], lw=1.6)

    # Empirical crossing between published playbook and measured rppo curve
    x = None
    for i in range(len(b) - 1):
        if b[i] >= 0.4 and pb[i] >= rp[1] >= pb[i + 1]:
            x = b[i] + (pb[i] - rp[1]) / (pb[i] - pb[i + 1]) * (b[i + 1] - b[i])
            break
    if x is not None:
        ax.axvline(x, color="#55555C", ls="--", lw=1.1)
        ax.annotate(r"Crossing $\beta^*\approx%.2f$" % x, (x, 0.86),
                    xycoords=("data", "axes fraction"),
                    xytext=(6, 0), textcoords="offset points", fontsize=8.5,
                    color="#333338", ha="left", va="top")

    ax.axhline(0.0, color="#55555C", lw=0.8, ls=":")
    ax.set_yscale("symlog", linthresh=1000)
    ax.set_yticks([1e4, 1e3, 0, -1e3, -1e4, -1e5])
    ax.set_yticklabels([r"$10^4$", r"$10^3$", r"$0$", r"$-10^3$", r"$-10^4$", r"$-10^5$"])
    ax.yaxis.set_minor_locator( plt.NullLocator() )
    ax.set_xlabel(r"Investigation false-negative rate $\beta$", fontsize=9.5)
    ax.set_ylabel("Mean return (per-seed mean, $K{=}10$)", fontsize=9.5)
    ax.grid(True, ls="--", lw=0.5)
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.92, edgecolor="none")
    fig.tight_layout()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=200, bbox_inches="tight",
                facecolor="#FFFFFF")
    print("[OK] %s (+ .png)" % OUT)
    if x is not None:
        print("     crossing drawn at beta = %.3f" % x)

    assert abs(pb[0] - 4594.0) < 1.0, pb[0]
    print("[OK] beta=0 reproduces the canonical playbook (%.1f)" % pb[0])


if __name__ == "__main__":
    main()
