"""SchoolIRSEnv: a POMDP environment for autonomous incident response.

The environment models a six-host school network defended by a single Blue
agent under partial observability. A raised SIEM alert may be a genuine
compromise or a false positive (probability :data:`FALSE_POSITIVE_RATE`); a genuine
compromise may conversely be missed, either because the sensor omits it
(:data:`OMISSION_RATE`) or because a deep investigation fails
(:data:`INVESTIGATE_FN_RATE`),
so a single observation is insufficient for correct action. The agent must
follow a two-step *investigate-then-restore* workflow: an ``Investigate`` action
at step :math:`t` returns the noise-free alert state for the targeted host at
step :math:`t+1`, after which a confirmed compromise can be safely ``Restore``-d.

Action space
------------
``MultiDiscrete([3] * N)`` -- one decision per host:
``0 = Do Nothing``, ``1 = Investigate``, ``2 = Restore``.

Observation space
-----------------
``Box(0, 1, shape=(C * N,))`` where ``C`` is 3 or 4 depending on
:data:`USE_BELIEF_CHANNEL`. Per host ``i`` the channels are
``[alert_signal, investigated_prev, downtime_frac]`` and, when the belief
channel is enabled, a fourth ``belief_state`` channel produced by
:class:`BayesianBeliefEstimator`.

Reward
------
The shaped reward aggregates a constant step penalty, a per-clean-host bonus, an
exponential compromise penalty bounded by :data:`COMPROMISE_AGE_CAP`, a downtime
penalty, and action-outcome terms (see :data:`REWARD`). All component values are
returned in the ``info`` dictionary for auditability.
"""

from __future__ import annotations

import random
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import (
    HOSTS,
    HOST_WEIGHTS,
    FALSE_POSITIVE_RATE,
    MAX_STEPS,
    REWARD,
    COMPROMISE_AGE_CAP,
    DOWNTIME_MIN,
    DOWNTIME_MAX,
    SPREAD_PROB,
    RED_REENTRY_PROB,
    RED_START_HOST,
    USE_BELIEF_CHANNEL,
    INVESTIGATE_FN_RATE,
    OMISSION_RATE,
)
from belief_estimator import BayesianBeliefEstimator

ACTION_DO_NOTHING: int = 0
ACTION_INVESTIGATE: int = 1
ACTION_RESTORE: int = 2


class SchoolIRSEnv(gym.Env):
    """Self-contained Gymnasium POMDP for the school incident-response task."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        use_belief: Optional[bool] = None,
        hosts: Optional[list] = None,
        host_weights: Optional[dict] = None,
    ) -> None:
        """Initialise the environment.

        Parameters
        ----------
        render_mode:
            Unused; retained for Gymnasium API compatibility.
        use_belief:
            Whether to append the Bayesian belief channel. When ``None`` the
            value of :data:`USE_BELIEF_CHANNEL` from the configuration is used.
            Training and evaluation must agree on this flag.
        """
        super().__init__()
        self.render_mode = render_mode
        self.use_belief = USE_BELIEF_CHANNEL if use_belief is None else use_belief
        # Instance-level topology (avoids fragile module-global mutation).
        self.hosts = list(hosts) if hosts is not None else list(HOSTS)
        self.host_weights = (dict(host_weights) if host_weights is not None
                             else dict(HOST_WEIGHTS))
        self.n_hosts = len(self.hosts)
        self.obs_channels = 4 if self.use_belief else 3

        self.action_space = spaces.MultiDiscrete([3] * self.n_hosts)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.obs_channels * self.n_hosts,),
            dtype=np.float32,
        )

        self.current_step: int = 0
        self.compromised: set[str] = set()
        self.downtime: dict[str, int] = {}
        self.compromise_age: dict[str, int] = {}
        self._prev_investigated: set[str] = set()
        self.belief_estimator = BayesianBeliefEstimator(
            hosts=self.hosts, host_weights=self.host_weights)

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #
    def _make_obs(self) -> np.ndarray:
        """Return the (noisy) observation vector for the current state."""
        obs = np.zeros(self.obs_channels * self.n_hosts, dtype=np.float32)

        alert_signals = np.zeros(self.n_hosts, dtype=np.float32)
        investigated_prev = np.zeros(self.n_hosts, dtype=np.float32)
        downtime_frac = np.zeros(self.n_hosts, dtype=np.float32)

        for i, host in enumerate(self.hosts):
            remaining = self.downtime.get(host, 0)
            downtime_frac[i] = remaining / DOWNTIME_MAX
            investigated_prev[i] = 1.0 if host in self._prev_investigated else 0.0

            investigated = host in self._prev_investigated
            if remaining > 0:
                # A host in recovery emits no telemetry at all.
                alert_signals[i] = 0.0
            elif host in self.compromised:
                if investigated:
                    # Investigation denoises the reading, but with false-negative
                    # rate beta a genuine compromise is missed (anti-forensics,
                    # rootkits, living-off-the-land).
                    alert_signals[i] = (
                        0.0 if random.random() < INVESTIGATE_FN_RATE else 1.0
                    )
                else:
                    # Un-investigated compromise: the sensor omits the alert with
                    # probability p_omit.
                    alert_signals[i] = (
                        0.0 if random.random() < OMISSION_RATE else 1.0
                    )
            elif investigated:
                # A clean host that was investigated reports clean with certainty.
                alert_signals[i] = 0.0
            else:
                alert_signals[i] = (
                    1.0 if random.random() < FALSE_POSITIVE_RATE else 0.0
                )

        beliefs = None
        if self.use_belief:
            beliefs = self.belief_estimator.update(
                alert_signals, investigated_prev, downtime_frac
            )

        for i in range(self.n_hosts):
            base = i * self.obs_channels
            obs[base + 0] = alert_signals[i]
            obs[base + 1] = investigated_prev[i]
            obs[base + 2] = downtime_frac[i]
            if self.use_belief and beliefs is not None:
                obs[base + 3] = beliefs[i]

        return obs

    # ------------------------------------------------------------------ #
    # Reward
    # ------------------------------------------------------------------ #
    def _compute_reward(
        self,
        actions: np.ndarray,
        restored: list[str],
        wasted: list[str],
        true_positives: list[str],
        invalid: list[str],
    ) -> tuple[float, dict]:
        """Compute the shaped reward and its component-wise decomposition."""
        r_step = REWARD["step_penalty"]
        r_downtime = 0.0
        r_compromise = 0.0
        r_clean = 0.0

        base = REWARD["compromise_base"]
        scale = REWARD["compromise_exp_scale"]

        for host in self.hosts:
            weight = self.host_weights[host]
            if host in self.downtime:
                r_downtime += REWARD["downtime_penalty"]
            elif host in self.compromised:
                age = min(self.compromise_age.get(host, 1), COMPROMISE_AGE_CAP)
                r_compromise -= base * float(np.exp(scale * age)) * weight
            else:
                r_clean += REWARD["clean_host"] * weight

        r_restore_bonus = REWARD["restore_bonus"] * len(restored)
        r_wasted_restore = REWARD["wasted_restore"] * len(wasted)
        r_investigate_success = REWARD["investigate_success"] * len(true_positives)
        r_invalid_action = REWARD["invalid_action"] * len(invalid)

        n_investigated = int(np.sum(actions == ACTION_INVESTIGATE))
        r_investigate_cost = REWARD["investigate_cost"] * n_investigated

        r_do_nothing_bonus = 0.0
        if (
            not self.compromised
            and not self.downtime
            and np.all(actions == ACTION_DO_NOTHING)
        ):
            r_do_nothing_bonus = REWARD["do_nothing_bonus"]

        total = (
            r_step
            + r_downtime
            + r_compromise
            + r_clean
            + r_restore_bonus
            + r_wasted_restore
            + r_investigate_success
            + r_invalid_action
            + r_investigate_cost
            + r_do_nothing_bonus
        )

        decomp = {
            "reward_step_penalty": r_step,
            "reward_clean_host": r_clean,
            "reward_compromise_penalty": r_compromise,
            "reward_downtime_penalty": r_downtime,
            "reward_restore_bonus": r_restore_bonus,
            "reward_wasted_restore": r_wasted_restore,
            "reward_investigate_success": r_investigate_success,
            "reward_invalid_action": r_invalid_action,
            "reward_investigate_cost": r_investigate_cost,
            "reward_do_nothing_bonus": r_do_nothing_bonus,
        }
        return float(total), decomp

    # ------------------------------------------------------------------ #
    # Action processing
    # ------------------------------------------------------------------ #
    def _apply_actions(
        self, actions: np.ndarray
    ) -> tuple[list[str], list[str], set[str], list[str], list[str]]:
        """Apply the per-host action vector and report its outcomes."""
        restored: list[str] = []
        wasted: list[str] = []
        new_invest: set[str] = set()
        true_positives: list[str] = []
        invalid: list[str] = []

        for i, host in enumerate(self.hosts):
            act = int(actions[i])
            if act == ACTION_DO_NOTHING:
                continue
            if act == ACTION_INVESTIGATE:
                if host in self.downtime:
                    invalid.append(host)
                else:
                    new_invest.add(host)
                    if host in self.compromised:
                        true_positives.append(host)
            elif act == ACTION_RESTORE:
                if host in self.downtime:
                    invalid.append(host)
                elif host in self.compromised:
                    self.compromised.discard(host)
                    self.compromise_age.pop(host, None)
                    self.downtime[host] = random.randint(DOWNTIME_MIN, DOWNTIME_MAX)
                    restored.append(host)
                else:
                    self.downtime[host] = random.randint(DOWNTIME_MIN, DOWNTIME_MAX)
                    wasted.append(host)

        return restored, wasted, new_invest, true_positives, invalid

    # ------------------------------------------------------------------ #
    # Attacker and recovery dynamics
    # ------------------------------------------------------------------ #
    def _red_spread(self) -> None:
        """Advance the stochastic kill-chain attacker by one step."""
        if not self.compromised:
            if random.random() < RED_REENTRY_PROB:
                self.compromised.add(random.choice(["Student_PC1", "Student_PC2"]))
            return

        reachable = [
            h for h in self.hosts if h not in self.compromised and h not in self.downtime
        ]
        if reachable and random.random() < SPREAD_PROB:
            has_student = any("Student" in h for h in self.compromised)
            server_targets = [h for h in reachable if "Server" in h]
            if has_student and server_targets:
                self.compromised.add(random.choice(server_targets))
            else:
                self.compromised.add(random.choice(reachable))

        for host in list(self.compromised):
            self.compromise_age[host] = self.compromise_age.get(host, 0) + 1

    def _tick_downtime(self) -> None:
        """Decrement cooldown counters and bring recovered hosts back online."""
        expired = [h for h, t in self.downtime.items() if t <= 1]
        for h in expired:
            del self.downtime[h]
        for h in self.downtime:
            self.downtime[h] -= 1

    # ------------------------------------------------------------------ #
    # Gymnasium interface
    # ------------------------------------------------------------------ #
    def step(self, action: np.ndarray):
        """Advance the environment by one timestep."""
        self.current_step += 1
        actions = np.asarray(action, dtype=np.int64)

        restored, wasted, new_invest, true_positives, invalid = self._apply_actions(
            actions
        )
        self._prev_investigated = new_invest
        self._tick_downtime()

        # Reward is computed after Blue acts but before Red spreads.
        reward, reward_decomp = self._compute_reward(
            actions, restored, wasted, true_positives, invalid
        )
        self._red_spread()
        obs = self._make_obs()
        truncated = self.current_step >= MAX_STEPS

        info = {
            "step": self.current_step,
            "true_compromised": len(self.compromised),
            "true_clean": self.n_hosts - len(self.compromised) - len(self.downtime),
            "hosts_in_downtime": len(self.downtime),
            "restored": len(restored),
            "wasted": len(wasted),
            "investigated": len(new_invest),
            "true_positives": len(true_positives),
            "invalid_actions": len(invalid),
            "max_compromise_age": max(self.compromise_age.values(), default=0),
        }
        info.update(reward_decomp)
        return obs, reward, False, truncated, info

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset the environment to its initial state."""
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.current_step = 0
        self.compromised = {RED_START_HOST}
        self._prev_investigated = set()
        self.downtime = {}
        self.compromise_age = {RED_START_HOST: 1}
        self.belief_estimator.reset()
        return self._make_obs(), {}

    def render(self) -> None:
        """Print a minimal text view of the current state for debugging."""
        print(f"\n-- Step {self.current_step} --")
        for host in self.hosts:
            if host in self.compromised:
                status = "COMPROMISED"
            elif host in self.downtime:
                status = f"DOWNTIME({self.downtime[host]})"
            else:
                status = "clean"
            print(f"  {host:<15} {status}  (age={self.compromise_age.get(host, 0)})")
