"""Document the persistent attacker foothold of ScalableIRSEnv (N >= 16).

ScalableIRSEnv does not override SchoolIRSEnv._red_spread, whose re-entry step
adds 'Student_PC1' or 'Student_PC2' to the compromised set. Those hosts do not
exist in the scaled topology, so once the network is first cleaned the attacker
keeps a foothold that no defender action can remove. No agent is trained here:
the playbook is run for 50 episodes per scale and the first step at which the
phantom host appears is recorded.

    python check_n16_foothold.py   ->  results/n16_foothold_check.json
"""
import json
import os
import random

import numpy as np

from baseline_agent import StaticPlaybookAgent
from scalable_env import ScalableIRSEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def main(episodes=50, horizon=200):
    out = {'policy': 'StaticPlaybookAgent', 'episodes': episodes}
    for n in (16, 24):
        first = []
        for ep in range(episodes):
            random.seed(ep)
            np.random.seed(ep)
            env = ScalableIRSEnv(n_hosts=n)
            pb = StaticPlaybookAgent(obs_channels=env.obs_channels, n_hosts=n)
            obs, _ = env.reset(seed=ep)
            for t in range(horizon):
                a = pb.predict(obs)
                a = a[0] if isinstance(a, tuple) else a
                obs, _, term, trunc, _ = env.step(np.asarray(a))
                if any(h not in env.hosts for h in env.compromised):
                    first.append(t + 1)
                    break
                if term or trunc:
                    break
        out['N%d' % n] = {'episodes_with_foothold': len(first),
                          'first_step_median': float(np.median(first)),
                          'first_step_iqr': [float(np.percentile(first, 25)),
                                             float(np.percentile(first, 75))]}
    with open(os.path.join(HERE, 'results', 'n16_foothold_check.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
