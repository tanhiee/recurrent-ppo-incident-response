"""Stronger playbook baselines, to test whether the beta threshold is an artefact.

The objection is fair: if the published playbook collapses under beta only because
its rule is weak, then "the playbook stops being the safe default" says nothing
about memory, and the crossing is an artefact of a strawman.

Note first what the published rule already does. It investigates on alert and
restores only on a confirming alert. When the confirmation misses (probability
beta), it does nothing that step -- but the host is then un-investigated, so it
alerts again with probability one and the rule investigates again. It is therefore
already an implicit retry loop, and "investigate k times" is not the missing
baseline. Each failed cycle simply costs two steps of escalating compromise
penalty, and the expected number of cycles is 1/(1-beta).

The rule that genuinely should not collapse is the one that stops trusting the
confirmation: restore on the first alert. It pays false-positive restorations at
p_FP, but it never waits on an investigation that may never confirm. Two variants:

  Aggressive     restore immediately on any alert; never investigate.
  Adaptive(k)    investigate, and restore after at most k investigation attempts
                 whether or not a confirmation ever arrives -- the natural
                 operator response to an unreliable tool.

If either holds up where the published playbook collapses, the threshold claim must
be withdrawn. If both collapse too, the collapse is a property of investigate-then-
restore control under an unreliable primitive, which is a stronger result.

    python playbook_variants.py        # self-check
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from config import HOSTS

ACTION_DO_NOTHING: int = 0
ACTION_INVESTIGATE: int = 1
ACTION_RESTORE: int = 2


class AggressivePlaybookAgent:
    """Restore on the first alert; never investigate.

    Immune to beta by construction -- it never consults the unreliable primitive --
    at the cost of restoring every false positive.
    """

    def __init__(self, obs_channels: int = 3, n_hosts: int | None = None) -> None:
        self.name = "AggressivePlaybook"
        self.n_hosts = n_hosts if n_hosts is not None else len(HOSTS)
        self.obs_channels = obs_channels

    def reset(self) -> None:
        pass

    def predict(self, obs, state: Optional[object] = None,
                episode_start=None, deterministic: bool = True):
        obs = np.asarray(obs, dtype=np.float32).flatten()
        a = np.zeros(self.n_hosts, dtype=np.int64)
        for i in range(self.n_hosts):
            base = i * self.obs_channels
            if obs[base + 2] > 0:                      # downtime
                continue
            if obs[base + 0] == 1.0:                   # alert
                a[i] = ACTION_RESTORE
        return a, None


class AdaptivePlaybookAgent:
    """Investigate, but give up on confirmation after ``k`` attempts and restore.

    k=1 reproduces the behaviour of a one-shot confirmation; large k approaches the
    published rule. The counter is per host and resets when the host is restored or
    stops alerting.
    """

    def __init__(self, obs_channels: int = 3, n_hosts: int | None = None,
                 k: int = 2) -> None:
        self.name = "AdaptivePlaybook(k=%d)" % k
        self.n_hosts = n_hosts if n_hosts is not None else len(HOSTS)
        self.obs_channels = obs_channels
        self.k = k
        self._tries = None
        self.reset()

    def reset(self) -> None:
        self._tries = np.zeros(self.n_hosts, dtype=np.int64)

    def predict(self, obs, state: Optional[object] = None,
                episode_start=None, deterministic: bool = True):
        obs = np.asarray(obs, dtype=np.float32).flatten()
        if episode_start is not None and len(np.atleast_1d(episode_start)) > 0 \
                and bool(np.atleast_1d(episode_start)[0]):
            self.reset()

        a = np.zeros(self.n_hosts, dtype=np.int64)
        for i in range(self.n_hosts):
            base = i * self.obs_channels
            alert = obs[base + 0]
            investigated_prev = obs[base + 1]
            if obs[base + 2] > 0:                      # downtime
                self._tries[i] = 0
                continue
            if alert == 1.0 and investigated_prev == 1.0:
                a[i] = ACTION_RESTORE                  # confirmed
                self._tries[i] = 0
            elif alert == 1.0:
                if self._tries[i] >= self.k:
                    a[i] = ACTION_RESTORE              # give up on confirming
                    self._tries[i] = 0
                else:
                    a[i] = ACTION_INVESTIGATE
                    self._tries[i] += 1
            # NOTE: do NOT reset the counter on a silent step. A missed
            # confirmation looks exactly like silence, and the host alerts again
            # next step; resetting here made the counter unreachable and the rule
            # collapsed back into the published one (identical numbers at every
            # beta). The counter is cleared only on a restore or on downtime.
        return a, None


def demo() -> None:
    """Self-check: each rule must do what its name says on a crafted observation."""
    n, c = 3, 3
    # host 0 alerting and not investigated; host 1 alerting and investigated;
    # host 2 in downtime.
    obs = np.zeros(n * c, dtype=np.float32)
    obs[0 * c + 0] = 1.0
    obs[1 * c + 0] = 1.0
    obs[1 * c + 1] = 1.0
    obs[2 * c + 2] = 0.5

    agg, _ = AggressivePlaybookAgent(c, n).predict(obs)
    assert agg.tolist() == [ACTION_RESTORE, ACTION_RESTORE, ACTION_DO_NOTHING], agg
    assert ACTION_INVESTIGATE not in agg.tolist(), "aggressive must never investigate"

    ad = AdaptivePlaybookAgent(c, n, k=2)
    a1, _ = ad.predict(obs, episode_start=np.ones(1, dtype=bool))
    assert a1[0] == ACTION_INVESTIGATE and a1[1] == ACTION_RESTORE, a1
    assert a1[2] == ACTION_DO_NOTHING

    # host 0 keeps alerting, never confirmed: must give up after k and restore
    solo = np.zeros(n * c, dtype=np.float32)
    solo[0] = 1.0
    seq = [ad.predict(solo)[0][0] for _ in range(4)]
    assert ACTION_RESTORE in seq, seq
    assert seq.index(ACTION_RESTORE) == 1, \
        "k=2 should restore on the attempt after its second investigation: %s" % seq

    # the counter must SURVIVE a silent step: a missed confirmation is silence,
    # and resetting there is what made this rule identical to the published one.
    ad2 = AdaptivePlaybookAgent(c, n, k=2)
    silent = np.zeros(n * c, dtype=np.float32)
    alerting = np.zeros(n * c, dtype=np.float32); alerting[0] = 1.0
    ad2.predict(alerting, episode_start=np.ones(1, dtype=bool))   # try 1
    ad2.predict(silent)                                           # confirmation missed
    a3, _ = ad2.predict(alerting)                                 # try 2
    a4, _ = ad2.predict(alerting)                                 # must give up now
    assert a4[0] == ACTION_RESTORE, ("counter did not survive a silent step: "
                                     "%s then %s" % (a3[0], a4[0]))

    print("[OK] aggressive never investigates; adaptive(k) gives up after k tries")
    print("     adaptive k=2 on a never-confirming host: %s" % seq)
    print("[OK] the give-up counter survives a missed confirmation")


if __name__ == "__main__":
    demo()
