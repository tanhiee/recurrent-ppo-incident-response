"""Static rule-based playbook agent used as a comparison baseline.

The agent encodes a deterministic Tier-1/Tier-2 SOC workflow: when a host
alerts, it is first investigated; if it still alerts on the following step
(confirmation), it is restored. The observation stride is read from the
environment so the agent works with both the 18-channel and 24-channel
observation layouts.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from config import HOSTS

ACTION_DO_NOTHING: int = 0
ACTION_INVESTIGATE: int = 1
ACTION_RESTORE: int = 2


class StaticPlaybookAgent:
    """Deterministic two-step investigate-then-restore playbook."""

    def __init__(self, obs_channels: int = 3, n_hosts: int | None = None) -> None:
        """Create the agent.

        Parameters
        ----------
        obs_channels:
            Number of channels per host in the observation vector (3 or 4).
            This must match the environment's ``obs_channels`` so that the
            per-host alert/downtime fields are read from the correct offsets.
        """
        self.name = "StaticPlaybook"
        self.n_hosts = n_hosts if n_hosts is not None else len(HOSTS)
        self.obs_channels = obs_channels
        self._investigated_prev: set[str] = set()

    def reset(self) -> None:
        """Clear internal memory at the start of an episode."""
        self._investigated_prev = set()

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[object] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        """Return the playbook action for ``obs`` (sb3-compatible signature)."""
        obs = np.asarray(obs, dtype=np.float32).flatten()
        if episode_start is not None and len(episode_start) > 0 and bool(episode_start[0]):
            self._investigated_prev = set()

        actions = np.zeros(self.n_hosts, dtype=np.int64)
        newly_investigated: set[str] = set()

        for i in range(self.n_hosts):
            host = i  # host identity not needed by the rule
            base = i * self.obs_channels
            alert_signal = obs[base + 0]
            investigated_prev = obs[base + 1]
            downtime_frac = obs[base + 2]

            if downtime_frac > 0:
                actions[i] = ACTION_DO_NOTHING
                continue

            if alert_signal == 1.0:
                if investigated_prev == 1.0:
                    actions[i] = ACTION_RESTORE
                else:
                    actions[i] = ACTION_INVESTIGATE
                    newly_investigated.add(i)
            else:
                actions[i] = ACTION_DO_NOTHING

        self._investigated_prev = newly_investigated
        return actions, None
