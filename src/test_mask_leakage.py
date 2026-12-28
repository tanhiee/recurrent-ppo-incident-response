"""Script to measure and report the ground-truth leakage of the original action-masking implementation."""

import random
import numpy as np
from environment import SchoolIRSEnv
from scalable_env import ScalableIRSEnv

def simulate_and_measure_leakage(n_steps=1000, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    
    # Instantiate the environment
    env = ScalableIRSEnv(n_hosts=16, use_belief=False)
    obs, _ = env.reset(seed=seed)
    
    total_fps = 0
    leaked_fps = 0
    
    for step in range(n_steps):
        # Sample random action (mostly DoNothing to let compromise spread or remain clean)
        action = np.zeros(env.n_hosts, dtype=np.int64)
        for i in range(env.n_hosts):
            if random.random() < 0.05:
                action[i] = random.choice([1, 2])
                
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
            continue
            
        # Old leaky mask logic
        old_mask = np.ones((env.n_hosts, 3), dtype=bool)
        for i, host in enumerate(env._hosts):
            in_downtime = host in env.downtime
            alerting = (host in env.compromised) or (host in env._prev_investigated)
            active = alerting and not in_downtime
            if in_downtime or not active:
                old_mask[i, 1] = False
                old_mask[i, 2] = False
                
        # New observation-based mask logic
        # Extract alert signal and downtime fraction from observation
        new_mask = np.ones((env.n_hosts, 3), dtype=bool)
        for i, host in enumerate(env._hosts):
            base = i * 3 # 3 channels
            alert_signal = obs[base + 0]
            downtime_frac = obs[base + 2]
            
            in_downtime = downtime_frac > 0.0
            active = (alert_signal == 1.0) and not in_downtime
            if in_downtime or not active:
                new_mask[i, 1] = False
                new_mask[i, 2] = False
                
            # Check for False Positive alert
            is_compromised = host in env.compromised
            if alert_signal == 1.0 and not is_compromised and not in_downtime:
                total_fps += 1
                # If old mask says invalid but new mask says valid (alert_signal == 1.0), it is a leak!
                if not old_mask[i, 1]:
                    leaked_fps += 1
                    
    print("="*60)
    print("REGRESSION TEST: ACTION MASK LEAKAGE AUDIT")
    print("="*60)
    print(f"Total simulated steps: {n_steps}")
    print(f"Total False Positive Alerts observed: {total_fps}")
    print(f"Total False Positive Alerts hidden/blocked by old mask: {leaked_fps}")
    if total_fps > 0:
        leak_percentage = (leaked_fps / total_fps) * 100.0
        print(f"Ground-truth Information Leakage Rate: {leak_percentage:.2f}%")
    else:
        print("No False Positives observed.")
    print("="*60)

if __name__ == "__main__":
    simulate_and_measure_leakage()
