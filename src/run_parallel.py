"""Script to run multiple training and evaluation seeds in parallel on multi-core systems."""

import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

def run_task(agent: str, hosts: int, mask: bool, seed: int, timesteps: int):
    # Set thread limit variables to prevent CPU oversubscription
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    
    cmd = [
        "python", "run.py", "train",
        "--agent", agent,
        "--hosts", str(hosts),
        "--seed", str(seed),
        "--timesteps", str(timesteps)
    ]
    if mask:
        cmd.append("--mask")
        
    log_name = f"train_log_{agent}_n{hosts}_seed{seed}.log"
    log_path = os.path.join("logs", log_name)
    os.makedirs("logs", exist_ok=True)
    
    print(f"[START] {agent} | N={hosts} | seed={seed} -> {log_path}")
    start_time = time.time()
    
    with open(log_path, "w", encoding="utf-8") as log_file:
        result = subprocess.run(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        
    duration = time.time() - start_time
    if result.returncode == 0:
        print(f"[COMPLETE] {agent} | N={hosts} | seed={seed} in {duration:.1f}s")
    else:
        print(f"[FAILED] {agent} | N={hosts} | seed={seed} (code {result.returncode}) in {duration:.1f}s")
        
    return agent, hosts, seed, result.returncode

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500000)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    
    timesteps = args.timesteps
    if args.smoke_test:
        timesteps = 1000
        args.seeds = 2
        print("Running in smoke-test mode...")
        
    # Generate tasks list
    tasks = []
    # Both agents (rppo, mlpppo) at N=16 and N=24
    for hosts in [16, 24]:
        for agent in ["rppo", "mlpppo"]:
            for seed in range(args.seeds):
                tasks.append((agent, hosts, True, seed, timesteps))
                
    print(f"Total tasks to run: {len(tasks)}")
    print(f"Parallel workers: {args.max_workers}")
    
    start_time = time.time()
    completed_count = 0
    failed_count = 0
    
    with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(run_task, agent, hosts, mask, seed, tsteps): (agent, hosts, seed)
            for agent, hosts, mask, seed, tsteps in tasks
        }
        
        for future in as_completed(futures):
            agent, hosts, seed, ret_code = future.result()
            completed_count += 1
            if ret_code != 0:
                failed_count += 1
            print(f"Progress: {completed_count}/{len(tasks)} tasks finished (Failed: {failed_count})")
            
    total_duration = time.time() - start_time
    print(f"\nAll tasks complete in {total_duration/60:.2f} minutes.")
    print(f"Total successful tasks: {completed_count - failed_count}")
    print(f"Total failed tasks: {failed_count}")

if __name__ == "__main__":
    main()
