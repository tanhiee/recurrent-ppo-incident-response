"""N=24 Recurrent PPO collapse audit (Section V-F, response to RC2-M1/RC2-M2).

Reproduces every number in the N=24 paragraph of Section V-F from existing
artifacts only -- no training and no new rollouts:

  * deterministic per-seed returns   <- results/canonical_scalability.json
  * training rollout ep_rew_mean     <- TensorBoard logs RecurrentPPO_67..69
                                        (seeds 0..2; the only N=24 RPPO rollout
                                        logs that were retained)

Collapsed seeds are those with a negative deterministic mean (seeds 4, 8, 9).
No rollout log exists for them, so this script makes NO claim about the cause
of their collapse (late divergence vs. deterministic-decoding artefact).

Standard library only (TensorBoard is not required): event files are parsed
directly as TFRecord + protobuf.

Usage (from src/):
    python n24_collapse_audit.py --logdir logs
Writes results/n24_collapse_audit.json.
"""
import argparse
import glob
import json
import os
import statistics as st
import struct
from math import comb

ROLLOUT_RUNS = {0: "RecurrentPPO_67", 1: "RecurrentPPO_68", 2: "RecurrentPPO_69"}


# ---------------------------------------------------------------- tfevents
def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b):
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        f, t = key >> 3, key & 7
        if t == 0:
            v, i = _varint(b, i)
        elif t == 1:
            v = b[i:i + 8]; i += 8
        elif t == 5:
            v = b[i:i + 4]; i += 4
        elif t == 2:
            n, i = _varint(b, i); v = b[i:i + n]; i += n
        else:
            raise ValueError(f"unsupported wire type {t}")
        yield f, t, v


def read_scalar(run_dir, tag="rollout/ep_rew_mean"):
    files = sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*")))
    if not files:
        raise FileNotFoundError(run_dir)
    out = []
    for path in files:
        data = open(path, "rb").read()
        i = 0
        while i < len(data):
            n = struct.unpack("<Q", data[i:i + 8])[0]
            ev = data[i + 12:i + 12 + n]
            i += 12 + n + 4
            step, summ = 0, None
            for f, _, v in _fields(ev):
                if f == 2:
                    step = v
                elif f == 5:
                    summ = v
            if summ is None:
                continue
            for f, _, v in _fields(summ):
                if f != 1:
                    continue
                name = val = None
                for f2, t2, v2 in _fields(v):
                    if f2 == 1:
                        name = v2.decode()
                    elif f2 == 2 and t2 == 5:
                        val = struct.unpack("<f", v2)[0]
                if name == tag and val is not None:
                    out.append((step, val))
    return out


# ---------------------------------------------------------------- stats
def iqr_linear(x):
    q = st.quantiles(sorted(x), n=4, method="inclusive")  # == numpy 'linear'
    return q[2] - q[0]


def summ(x):
    return {"mean": st.mean(x), "sd": st.stdev(x), "median": st.median(x),
            "iqr_linear": iqr_linear(x), "min": min(x), "max": max(x), "n": len(x)}


def mw_complete_separation(n, m):
    """Exact one-sided Mann-Whitney p when U = n*m (complete separation)."""
    return 1.0 / comb(n + m, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/canonical_scalability.json")
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--out", default="results/n24_collapse_audit.json")
    a = ap.parse_args()

    agents = json.load(open(a.results))["N24"]["agents"]
    rppo = agents["rppo"]["per_seed_means"]
    mask = agents["mlpppo"]["per_seed_means"]
    pb = agents["playbook"]["per_seed_means"]

    collapsed = [s for s, v in enumerate(rppo) if v < 0]
    keep = [s for s in range(len(rppo)) if s not in collapsed]
    nc = [rppo[s] for s in keep]

    roll = {}
    for seed, run in ROLLOUT_RUNS.items():
        v = [x[1] for x in read_scalar(os.path.join(a.logdir, run))]
        roll[seed] = {"run": run, "n_points": len(v), "peak": max(v), "final": v[-1]}

    assert max(nc) < min(mask), "separation vs MaskablePPO no longer complete"
    assert max(nc) < min(pb), "separation vs playbook no longer complete"
    n = len(nc)
    res = {
        "collapsed_seeds": collapsed,
        "collapsed_det_returns": [rppo[s] for s in collapsed],
        "non_collapsed_seeds": keep,
        "non_collapsed_det": summ(nc),
        "seeds_0_2_det": summ(rppo[:3]),
        "seeds_0_2_rollout": {
            "per_seed": roll,
            "peak": summ([r["peak"] for r in roll.values()]),
            "final": summ([r["final"] for r in roll.values()]),
        },
        "rollout_logs_for_collapsed_seeds": "not retained",
        "maskableppo_matched_seeds": summ([mask[s] for s in keep]),
        "maskableppo_min_all10": min(mask),
        "playbook_seed_means": summ(pb),
        "tests": {
            "vs_maskableppo_matched": {"n": n, "m": n, "U": n * n,
                                       "p_one_sided": mw_complete_separation(n, n)},
            "vs_playbook_all10": {"n": n, "m": len(pb), "U": n * len(pb),
                                  "p_one_sided": mw_complete_separation(n, len(pb))},
        },
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
