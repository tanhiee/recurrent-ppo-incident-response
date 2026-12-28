"""Audit script to check for direct accesses to ground-truth state in agents and estimators."""

import os
import re

SUSPICIOUS_PATTERNS = [
    r"\.compromised",
    r"\.downtime",
    r"\.compromise_age",
    r"ground_truth",
]

FILES_TO_AUDIT = [
    "baseline_agent.py",
    "belief_estimator.py",
    "config.py",
    "seeding.py",
]

def audit():
    src_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"Auditing source directory: {src_dir}\n")
    
    leaks_found = 0
    for filename in FILES_TO_AUDIT:
        path = os.path.join(src_dir, filename)
        if not os.path.exists(path):
            print(f"[SKIP] {filename} does not exist.")
            continue
            
        print(f"Auditing {filename}...")
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
        for idx, line in enumerate(lines):
            # Ignore comments and docstrings
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                continue
                
            for pattern in SUSPICIOUS_PATTERNS:
                if re.search(pattern, line):
                    # Check if it's a false positive (e.g. self.downtime = {} inside estimators is fine, but in agents it might be a leak)
                    print(f"  > Line {idx+1}: {stripped}")
                    leaks_found += 1
                    
    print(f"\nAudit complete. Total suspicious accesses found: {leaks_found}")

if __name__ == "__main__":
    audit()
