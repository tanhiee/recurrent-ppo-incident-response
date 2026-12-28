"""Bayesian belief-state estimator for the incident-response POMDP.

The estimator maintains a per-host posterior probability of compromise. Each
call performs a two-stage recursive Bayesian update: a prediction step that
propagates the attacker's lateral-movement model over the communication graph,
followed by a correction step that filters the noisy SIEM alert through the
observation model. When a host was investigated in the previous step, the alert
reading is treated as noise-free ground truth.
"""

from __future__ import annotations

import numpy as np

from config import (HOSTS, SPREAD_PROB, RED_REENTRY_PROB,
                    FALSE_POSITIVE_RATE, INVESTIGATE_FN_RATE,
                    OMISSION_RATE)


class BayesianBeliefEstimator:
    """Recursive Bayesian filter over per-host compromise probabilities."""

    def __init__(self, hosts: list | None = None,
                 host_weights: dict | None = None) -> None:
        # Instance-level topology; falls back to the configuration defaults.
        import config as _cfg
        self.hosts = list(hosts) if hosts is not None else list(_cfg.HOSTS)
        self.weights = (dict(host_weights) if host_weights is not None
                        else dict(_cfg.HOST_WEIGHTS))
        self.n_hosts = len(self.hosts)
        self.adj = self._build_adjacency()
        self.belief = np.zeros(self.n_hosts, dtype=np.float32)
        self._start_host = self.hosts[0]
        self.reset()

    def _build_adjacency(self) -> np.ndarray:
        """Build a tier-based symmetric adjacency matrix.

        Tier is inferred from the asset weight: 1.0 = endpoint, 2.0 = workstation,
        10.0 = server. Hosts in the same tier are connected; the server tier is
        connected to every host (servers are reachable hubs); endpoints and
        workstations are not directly connected across those two tiers. For the
        canonical six-host network this reproduces the original adjacency.
        """
        n = self.n_hosts
        adj = np.zeros((n, n), dtype=np.float32)

        def tier(w: float) -> str:
            if w >= 10.0:
                return "server"
            if w >= 2.0:
                return "workstation"
            return "endpoint"

        tiers = [tier(self.weights.get(h, 1.0)) for h in self.hosts]
        for i in range(n):
            for j in range(n):
                same = tiers[i] == tiers[j]
                involves_server = "server" in (tiers[i], tiers[j])
                if same or involves_server:
                    adj[i, j] = 1.0
        return adj

    def reset(self) -> None:
        """Reset the prior to the known initial compromise (first host)."""
        self.belief = np.zeros(self.n_hosts, dtype=np.float32)
        self.belief[0] = 1.0

    def update(
        self,
        alert_signals: np.ndarray,
        investigated_prev: np.ndarray,
        downtime_frac: np.ndarray,
    ) -> np.ndarray:
        """Return the updated per-host compromise belief vector.

        Parameters
        ----------
        alert_signals:
            Noisy SIEM alert per host (0.0 or 1.0).
        investigated_prev:
            Flag indicating whether each host was investigated last step.
        downtime_frac:
            Remaining downtime fraction per host (0.0 means online).
        """
        prior = np.zeros(self.n_hosts, dtype=np.float32)

        # Prediction step: propagate lateral movement over the graph.
        for i in range(self.n_hosts):
            if downtime_frac[i] > 0:
                prior[i] = 0.0
                continue
            p_not_infected = 1.0
            for j in range(self.n_hosts):
                if i != j and self.adj[j, i] > 0:
                    p_not_infected *= 1.0 - self.belief[j] * SPREAD_PROB
            prior[i] = self.belief[i] + (1.0 - self.belief[i]) * (1.0 - p_not_infected)

        # Re-entry: if the network is predicted clean, the attacker may return
        # via the student subnet.
        if float(np.sum(prior)) < 0.05:
            endpoint_idx = [i for i, h in enumerate(self.hosts)
                            if self.weights.get(h, 1.0) < 2.0][:2]
            for i in endpoint_idx:
                prior[i] = prior[i] + (1.0 - prior[i]) * RED_REENTRY_PROB

        # Correction step: filter the noisy alert through the observation model.
        new_belief = np.zeros(self.n_hosts, dtype=np.float32)
        for i in range(self.n_hosts):
            if downtime_frac[i] > 0:
                new_belief[i] = 0.0
            elif investigated_prev[i] > 0:
                # Investigation is informative but imperfect: with false-negative
                # rate beta it misses a true compromise. An observed alert is
                # conclusive (belief 1); an observed-clean reading leaves a residual
                # compromise probability proportional to beta (missed detection).
                if alert_signals[i] > 0:
                    new_belief[i] = 1.0
                else:
                    # Normalized Bayesian posterior P(compromised | clean obs
                    # after investigation) under false-negative rate beta:
                    #   P = beta*p_c / (beta*p_c + 1.0*(1 - p_c)).
                    beta = INVESTIGATE_FN_RATE
                    p_c = prior[i]
                    den = beta * p_c + (1.0 - p_c)
                    new_belief[i] = float(beta * p_c / den) if den > 0 else 0.0
            elif alert_signals[i] > 0:
                # P(alert | compromised) = 1 - p_omit; P(alert | clean) = p_FP.
                p_c = prior[i]
                p_hit = 1.0 - OMISSION_RATE
                den = p_hit * p_c + FALSE_POSITIVE_RATE * (1.0 - p_c)
                new_belief[i] = float(p_hit * p_c / den) if den > 0 else 0.0
            else:
                # A silent host is only conclusively clean when p_omit = 0; with
                # omission a compromise can hide, leaving residual probability
                #   P = p_omit * p_c / (p_omit * p_c + (1 - p_FP)(1 - p_c)).
                p_c = prior[i]
                den = (OMISSION_RATE * p_c
                       + (1.0 - FALSE_POSITIVE_RATE) * (1.0 - p_c))
                new_belief[i] = (float(OMISSION_RATE * p_c / den)
                                 if den > 0 else 0.0)

        self.belief = np.clip(new_belief, 0.0, 1.0)
        return self.belief
