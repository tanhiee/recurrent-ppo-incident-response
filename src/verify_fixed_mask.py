"""Verification script for the corrected action masking in ScalableIRSEnv."""

import random
import numpy as np
from scalable_env import ScalableIRSEnv

def verify_fix(n_steps=1000, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    
    env = ScalableIRSEnv(n_hosts=16, use_belief=False)
    obs, _ = env.reset(seed=seed)
    
    mismatches = 0
    total_fps = 0
    leaked_fps = 0
    
    for step in range(n_steps):
        action = np.zeros(env.n_hosts, dtype=np.int64)
        for i in range(env.n_hosts):
            if random.random() < 0.05:
                action[i] = random.choice([1, 2])
                
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
            continue
            
        # Get the mask directly from the environment
        env_mask = env.action_masks().reshape(env.n_hosts, 3)
        
        # Manually compute correct non-leaking mask
        correct_mask = np.ones((env.n_hosts, 3), dtype=bool)
        for i, host in enumerate(env._hosts):
            base = i * 3
            alert_signal = obs[base + 0]
            downtime_frac = obs[base + 2]
            
            in_downtime = downtime_frac > 0.0
            active = (alert_signal == 1.0) and not in_downtime
            if in_downtime or not active:
                correct_mask[i, 1] = False
                correct_mask[i, 2] = False
                
        if not np.array_equal(env_mask, correct_mask):
            mismatches += 1
            
        # Count false positives and check if they are leaked/hidden
        for i, host in enumerate(env._hosts):
            base = i * 3
            alert_signal = obs[base + 0]
            downtime_frac = obs[base + 2]
            in_downtime = downtime_frac > 0.0
            
            if alert_signal == 1.0 and (host not in env.compromised) and not in_downtime:
                total_fps += 1
                if not env_mask[i, 1]:  # If env_mask blocks action on this FP
                    leaked_fps += 1
                    
    print("="*60)
    print("FIXED MASK VERIFICATION")
    print("="*60)
    print(f"Total simulated steps: {n_steps}")
    print(f"Mask mismatches (env vs manual): {mismatches}")
    print(f"Total False Positive Alerts observed: {total_fps}")
    print(f"Total False Positive Alerts hidden/blocked by fixed env mask: {leaked_fps}")
    if total_fps > 0:
        leak_rate = (leaked_fps / total_fps) * 100.0
        print(f"New Information Leakage Rate: {leak_rate:.2f}%")
    else:
        print("No False Positives observed.")
    print("="*60)

if __name__ == "__main__":
    verify_fix()
