"""A2: retrain in-distribution at p_omit > 0. Resumable.

The background tool caps a single call at 2 hours, and the full sweep is ~10, so this
skips any (agent, seed) whose checkpoint already exists. Re-invoking it continues
where it stopped; running it after the sweep finishes is a no-op.

This is the experiment the reviewer ranked first: the omission result currently in the
paper is an out-of-distribution transfer test, so it cannot say whether memory pays
once omission is in the training distribution.

    python run_a2_local.py --p-omit 0.3 --seeds 10
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def tag(p_omit: float) -> str:
    return "_pomit%g" % p_omit


def ckpt(agent: str, p_omit: float, seed: int) -> str:
    return os.path.join("models", "%s%s_seed%d.zip" % (agent, tag(p_omit), seed))


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--p-omit", type=float, default=0.3, dest="p_omit")
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--timesteps", type=int, default=500_000)
    ap.add_argument("--agents", nargs="+", default=["rppo", "mlpppo"])
    ap.add_argument("--budget-min", type=float, default=110.0,
                    help="stop launching new runs after this many minutes")
    args = ap.parse_args()

    todo = [(a, s) for s in range(args.seeds) for a in args.agents
            if not os.path.exists(ckpt(a, args.p_omit, s))]
    done = args.seeds * len(args.agents) - len(todo)
    print("[A2] p_omit=%g  done=%d  remaining=%d  budget=%.0f min"
          % (args.p_omit, done, len(todo), args.budget_min))
    if not todo:
        print("[A2] sweep complete -- nothing to do.")
        return

    t0 = time.time()
    for agent, seed in todo:
        used = (time.time() - t0) / 60.0
        if used >= args.budget_min:
            print("[A2] budget reached at %.0f min; %d runs still pending. "
                  "Re-run this script to continue." % (used, len(todo) - done))
            break
        cmd = [sys.executable, "run.py", "train", "--agent", agent,
               "--seed", str(seed), "--p-omit", str(args.p_omit),
               "--timesteps", str(args.timesteps)]
        if args.beta is not None:
            cmd += ["--beta", str(args.beta)]
        print("\n[A2] %s seed=%d  (%.0f min elapsed)" % (agent, seed, used),
              flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print("[A2] FAILED: %s seed=%d (exit %d)" % (agent, seed, r.returncode))
            continue
        # ponytail: trust run.py's own [sensor] assert; just confirm the file landed
        if not os.path.exists(ckpt(agent, args.p_omit, seed)):
            print("[A2] WARNING: expected %s was not written"
                  % ckpt(agent, args.p_omit, seed))
        done += 1

    left = [(a, s) for s in range(args.seeds) for a in args.agents
            if not os.path.exists(ckpt(a, args.p_omit, s))]
    print("\n[A2] checkpoints present: %d / %d"
          % (args.seeds * len(args.agents) - len(left), args.seeds * len(args.agents)))
    if left:
        print("[A2] still missing: %s" % ", ".join("%s/s%d" % (a, s) for a, s in left))


if __name__ == "__main__":
    main()
