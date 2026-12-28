"""Resumable training queue for the three experiments the reviewer ranked highest.

The background tool caps one call at 2 hours and the full queue is ~25, so every job
is skipped when its checkpoint already exists. Re-invoking the script continues where
it stopped; invoking it after everything is trained is a no-op. Phases run in priority
order, so an interrupted queue always has done the most valuable work first.

  Phase 1  A2      retrain in-distribution at p_omit>0   -- decides the main thesis
  Phase 2  A3      frame-stacked MLP (memory, no BPTT)   -- separates the two
                                                            explanations of the tax
  Phase 3  belief  agent fed the Bayesian posterior      -- the upper bound the
                                                            reviewer asked for

    python run_queue.py --budget-min 110
    python run_queue.py --phases 2 3 --budget-min 110
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

SEEDS = 10
STEPS = 500_000


def jobs(seeds: int, steps: int, p_omit: float):
    """(phase, checkpoint, argv-tail) in priority order."""
    out = []
    for s in range(seeds):
        for agent in ("rppo", "mlpppo"):
            out.append((1, "models/%s_pomit%g_seed%d.zip" % (agent, p_omit, s),
                        ["--agent", agent, "--seed", str(s),
                         "--p-omit", str(p_omit)]))
    for s in range(seeds):
        for k in (2, 4):
            out.append((2, "models/mlpppo_stack%d_seed%d.zip" % (k, s),
                        ["--agent", "mlpppo", "--seed", str(s), "--stack", str(k)]))
    for s in range(seeds):
        for agent in ("mlpppo", "rppo"):
            out.append((3, "models/%s_belief_seed%d.zip" % (agent, s),
                        ["--agent", agent, "--seed", str(s), "--belief"]))
    return [(p, c, t + ["--timesteps", str(steps)]) for p, c, t in out]


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--timesteps", type=int, default=STEPS)
    ap.add_argument("--p-omit", type=float, default=0.3, dest="p_omit")
    ap.add_argument("--phases", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--budget-min", type=float, default=110.0,
                    help="stop launching new runs after this many minutes")
    args = ap.parse_args()

    allj = [j for j in jobs(args.seeds, args.timesteps, args.p_omit)
            if j[0] in args.phases]
    todo = [j for j in allj if not os.path.exists(j[1])]

    for ph in sorted(set(j[0] for j in allj)):
        tot = sum(1 for j in allj if j[0] == ph)
        left = sum(1 for j in todo if j[0] == ph)
        print("[queue] phase %d: %d/%d done" % (ph, tot - left, tot))
    if not todo:
        print("[queue] nothing to do -- every requested checkpoint exists.")
        return
    print("[queue] %d runs pending, budget %.0f min\n" % (len(todo), args.budget_min))

    t0 = time.time()
    built = 0
    for phase, ck, tail in todo:
        used = (time.time() - t0) / 60.0
        if used >= args.budget_min:
            print("\n[queue] budget reached at %.0f min. Re-run to continue." % used)
            break
        print("\n[queue] phase %d -> %s  (%.0f min elapsed)" % (phase, ck, used),
              flush=True)
        r = subprocess.run([sys.executable, "run.py", "train"] + tail)
        if r.returncode != 0:
            print("[queue] FAILED (exit %d): %s" % (r.returncode, ck))
            continue
        if not os.path.exists(ck):
            print("[queue] WARNING: expected %s was not written" % ck)
            continue
        built += 1

    still = [j for j in allj if not os.path.exists(j[1])]
    print("\n[queue] built this call: %d | remaining: %d / %d"
          % (built, len(still), len(allj)))
    if still:
        nxt = still[0]
        print("[queue] next up: phase %d -> %s" % (nxt[0], nxt[1]))


if __name__ == "__main__":
    main()
