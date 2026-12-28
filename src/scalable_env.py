"""Scalable, action-masked variant of the incident-response POMDP.

This module generalizes :class:`SchoolIRSEnv` to an arbitrary host count ``N``
arranged in a three-tier topology (endpoints, workstations, servers) and exposes
an action-validity mask. The mask restricts the defender, at each step, to hosts
that currently raise an alert and are not in downtime; this is the action-masking
mechanism used to keep the effective branching factor tractable as the nominal
action space grows as :math:`\\mathcal{O}(3^N)`.

The mask is provided in two compatible forms:
  * :meth:`action_masks` returns a flat boolean array suitable for
    sb3-contrib ``MaskablePPO``;
  * when ``apply_mask=True``, the environment itself coerces actions on
    non-alerting / downtime hosts to *DoNothing* inside :meth:`step`, which makes
    masking usable with RecurrentPPO (which has no native masking hook).
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np
from gymnasium import spaces

from environment import (
    SchoolIRSEnv,
    ACTION_DO_NOTHING,
    ACTION_INVESTIGATE,
    ACTION_RESTORE,
)


def build_tiered_topology(n_hosts: int) -> tuple[list[str], dict[str, float]]:
    """Construct a three-tier host list and weight map for ``n_hosts`` hosts.

    The split allocates roughly 50% endpoints (weight 1.0), 30% workstations
    (weight 2.0), and 20% servers (weight 10.0), preserving the asset-weight
    hierarchy of the six-host base network.

    Parameters
    ----------
    n_hosts:
        Total number of hosts (must be >= 3 so every tier is non-empty).

    Returns
    -------
    hosts, weights:
        Ordered host names and their asset weights.
    """
    if n_hosts < 3:
        raise ValueError("n_hosts must be >= 3 to populate all three tiers.")
    n_server = max(1, round(0.2 * n_hosts))
    n_work = max(1, round(0.3 * n_hosts))
    n_end = n_hosts - n_server - n_work
    hosts, weights = [], {}
    for k in range(n_end):
        name = f"Endpoint_{k+1}"
        hosts.append(name)
        weights[name] = 1.0
    for k in range(n_work):
        name = f"Workstation_{k+1}"
        hosts.append(name)
        weights[name] = 2.0
    for k in range(n_server):
        name = f"Server_{k+1}"
        hosts.append(name)
        weights[name] = 10.0
    return hosts, weights


class ScalableIRSEnv(SchoolIRSEnv):
    """Incident-response POMDP with a parameterized host count and action mask."""

    def __init__(
        self,
        n_hosts: int = 16,
        use_belief: Optional[bool] = None,
        apply_mask: bool = True,
        render_mode: Optional[str] = None,
    ) -> None:
        """Initialise the scalable environment.

        Parameters
        ----------
        n_hosts:
            Number of hosts in the generated three-tier topology.
        use_belief:
            Whether to append the Bayesian belief channel (see base class).
        apply_mask:
            If True, actions on non-alerting or downtime hosts are coerced to
            DoNothing inside :meth:`step` (usable with RecurrentPPO).
        render_mode:
            Unused; retained for Gymnasium API compatibility.
        """
        hosts, weights = build_tiered_topology(n_hosts)
        self._hosts = hosts
        self._weights = weights
        super().__init__(render_mode=render_mode, use_belief=use_belief,
                         hosts=hosts, host_weights=weights)
        self.apply_mask = apply_mask
        self._start_host = hosts[0]

    def _make_obs(self) -> np.ndarray:
        """Override to save the alert signals for non-leaking action masking."""
        obs = super()._make_obs()
        self._last_alert_signals = np.zeros(self.n_hosts, dtype=np.float32)
        for i in range(self.n_hosts):
            self._last_alert_signals[i] = obs[i * self.obs_channels + 0]
        return obs

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset with the first endpoint as the attacker's entry point."""
        obs, info = super().reset(seed=seed, options=options)
        # Re-seed the initial compromise to the scalable topology's first host.
        self.compromised = {self._start_host}
        self.compromise_age = {self._start_host: 1}
        # Update obs with the new initial state.
        obs = self._make_obs()
        return obs, info

    def action_masks(self) -> np.ndarray:
        """Return a flat per-host-per-action validity mask.

        For each host, *DoNothing* is always valid; *Investigate* and *Restore*
        are valid only when the host is online (not in downtime) and is currently
        raising an alert. Shape: ``(N * 3,)`` boolean, the ``MaskablePPO`` layout.
        """
        mask = np.ones((self.n_hosts, 3), dtype=bool)
        alert_signals = getattr(self, "_last_alert_signals", None)
        for i, host in enumerate(self._hosts):
            in_downtime = host in self.downtime
            # An alert is active if the alert signal is 1.0 (true or false positive)
            alerting = (alert_signals[i] == 1.0) if alert_signals is not None else False
            active = alerting and not in_downtime
            if in_downtime or not active:
                mask[i, ACTION_INVESTIGATE] = False
                mask[i, ACTION_RESTORE] = False
        return mask.flatten()

    def step(self, action: np.ndarray):
        """Apply the action, optionally filtering it through the validity mask."""
        if self.apply_mask:
            action = np.asarray(action, dtype=np.int64).copy()
            mask = self.action_masks().reshape(self.n_hosts, 3)
            for i in range(self.n_hosts):
                if action[i] != ACTION_DO_NOTHING and not mask[i, action[i]]:
                    action[i] = ACTION_DO_NOTHING
        return super().step(action)
