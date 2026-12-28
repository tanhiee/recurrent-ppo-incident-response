"""Central configuration for the IRS-RL incident-response simulator.

This module is the single source of truth for every tunable parameter used by
the environment, the agents, and the experiment scripts. All values below are
reproduced verbatim from the validated reference implementation (``config.py``,
v3 reward schedule) so that documentation, manuscript, and code remain mutually
consistent.

Notes
-----
The reward schedule recorded here is the *active* one used by the environment.
Earlier module docstrings in the original code base referenced a superseded
schedule (``investigate_cost = -2.0``, ``wasted_restore = -10.0``,
``restore_bonus = +8.0``); those values are obsolete and are corrected here.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Network topology
# --------------------------------------------------------------------------- #
HOSTS: list[str] = [
    "Admin_PC",
    "Teacher_PC",
    "Student_PC1",
    "Student_PC2",
    "File_Server",
    "Web_Server",
]

SUBNETS: dict[str, str] = {
    "Admin": "10.0.0.0/24",
    "Student": "10.0.1.0/24",
    "Server": "10.0.2.0/24",
}

#: Asset weight :math:`w_i` per host. Servers are weighted 10x a student
#: endpoint, so their compromise dominates the reward signal.
HOST_WEIGHTS: dict[str, float] = {
    "Admin_PC": 2.0,
    "Teacher_PC": 2.0,
    "Student_PC1": 1.0,
    "Student_PC2": 1.0,
    "File_Server": 10.0,
    "Web_Server": 10.0,
}

# --------------------------------------------------------------------------- #
# Episode settings
# --------------------------------------------------------------------------- #
MAX_STEPS: int = 200  # Hard truncation horizon T_max per episode.

# --------------------------------------------------------------------------- #
# Partial-observability and recovery mechanics
# --------------------------------------------------------------------------- #
#: Probability p_FP that a CLEAN, un-investigated host raises a false-positive
#: SIEM alert at a given step. This is the core source of partial observability.
FALSE_POSITIVE_RATE: float = 0.15

#: Restore places a host into a recovery cooldown sampled uniformly from
#: {DOWNTIME_MIN, ..., DOWNTIME_MAX} steps before it returns online.
DOWNTIME_MIN: int = 3
DOWNTIME_MAX: int = 5

# --------------------------------------------------------------------------- #
# Reward schedule (active v3 values)
# --------------------------------------------------------------------------- #
REWARD: dict[str, float] = {
    "step_penalty": -0.5,            # constant per-step overhead
    "clean_host": +1.0,             # per clean, online host per step (x weight)
    "compromise_base": 2.0,          # base coefficient of the exponential penalty
    "compromise_exp_scale": 0.15,    # growth rate of the exponential penalty
    "investigate_cost": -0.1,        # SOC-analyst cost per Investigate action
    "investigate_success": +3.0,     # bonus for investigating a TRUE positive
    "restore_bonus": +5.0,           # one-time bonus for a successful Restore
    "wasted_restore": -30.0,         # penalty for restoring a clean host
    "invalid_action": -15.0,         # penalty for acting on a host in downtime
    "downtime_penalty": -2.0,        # per-step penalty while a host is offline
    "do_nothing_bonus": +1.0,        # restraint bonus when the network is clean
}

#: Upper bound on the infection age used inside the exponential penalty. The cap
#: keeps the per-step penalty bounded at -compromise_base * exp(scale * 20) * w_i
#: (approx. -40.17 * w_i) and prevents numerical reward overflow.
COMPROMISE_AGE_CAP: int = 20

# --------------------------------------------------------------------------- #
# Red (attacker) parameters
# --------------------------------------------------------------------------- #
SPREAD_PROB: float = 0.35          # P(lateral spread to one neighbor per step)
RED_REENTRY_PROB: float = 0.10     # P(re-entry after full eradication)
RED_START_HOST: str = "Student_PC1"

# --------------------------------------------------------------------------- #
# RecurrentPPO hyper-parameters (validated configuration)
# --------------------------------------------------------------------------- #
RPPO_PARAMS: dict = {
    "policy": "MlpLstmPolicy",
    "learning_rate": 5e-4,
    "n_steps": 256,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.02,
    "seed": 42,
    "policy_kwargs": {
        "lstm_hidden_size": 64,
        "n_lstm_layers": 1,
        "shared_lstm": False,
        "enable_critic_lstm": True,
        # activation_fn is left at the sb3 default for MlpLstmPolicy (nn.Tanh).
    },
}

#: Memoryless on-policy baseline (MLP-PPO).
MLP_PPO_PARAMS: dict = {
    "policy": "MlpPolicy",
    "learning_rate": 5e-4,
    "n_steps": 256,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.02,
    "seed": 42,
}

# --------------------------------------------------------------------------- #
# Run configuration
# --------------------------------------------------------------------------- #
TOTAL_TIMESTEPS: int = 500_000     # full training budget (~25-35 min on CPU)
QUICK_TIMESTEPS: int = 20_000      # smoke-test budget
EVAL_EPISODES: int = 10
BENCHMARK_EPISODES: int = 50

#: Default seed set for multi-seed statistical reporting. The manuscript target
#: is K >= 10 seeds; extend this list accordingly before the final run.
SEED_SET: tuple[int, ...] = (0, 1, 2, 3, 4)

# --------------------------------------------------------------------------- #
# Observation-space switch (see CODE_REVIEW_REPORT.md, Finding F1)
# --------------------------------------------------------------------------- #
#: When True, the observation includes a fourth per-host channel carrying the
#: Bayesian compromise belief (4 * N = 24 dims). When False, only the three raw
#: channels are used (3 * N = 18 dims). Training and evaluation MUST use the
#: same value; mixing the two produces a dimension mismatch at model load time.
USE_BELIEF_CHANNEL: bool = False

# --------------------------------------------------------------------------- #
# Investigation reliability (response to review: noisy investigation)
# --------------------------------------------------------------------------- #
#: Investigation false-negative rate beta in [0, 1). With probability beta a deep
#: investigation of a genuinely compromised host fails to reveal the compromise
#: (anti-forensics, rootkits, living-off-the-land). beta = 0.0 recovers the
#: idealized noise-free investigation; beta > 0 models realistic SOC tooling.
INVESTIGATE_FN_RATE: float = 0.0

#: Alias kept for consistency with reviewer terminology (beta).
FALSE_NEGATIVE_RATE: float = INVESTIGATE_FN_RATE

# --------------------------------------------------------------------------- #
# Alert omission (second axis of the noise model g(p_FP, p_omit, D))
# --------------------------------------------------------------------------- #
#: Probability p_omit that a genuinely COMPROMISED, un-investigated host fails to
#: raise a SIEM alert at a given step (sensor gap, log tampering, dwell in a
#: blind spot). p_omit = 0.0 reproduces the idealized always-alerting sensor;
#: p_omit > 0 removes the guarantee that an alert-triggered playbook can see
#: every compromise, which is the regime where temporal memory can pay off.
OMISSION_RATE: float = 0.0
