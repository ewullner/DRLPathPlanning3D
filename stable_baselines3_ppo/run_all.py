import subprocess
import json
import time
import os
import itertools
import sys
import select
import tty
import termios
import signal
import datetime

def is_data():
    return select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], [])

def main():
    print(">>> DRL Path Planning 3D - Randomized Training & Evaluation Runner")
    print(">>> Press 'ESC' at any time to PAUSE/RESUME.")
    
    # Save terminal settings
    old_settings = termios.tcgetattr(sys.stdin)
    
    try:
        tty.setcbreak(sys.stdin.fileno())
        
        # 1. Load Runner Options
        runner_options_file = "../runner_options.json"
        if not os.path.exists(runner_options_file):
            print(f"Error: {runner_options_file} not found!")
            sys.exit(1)
            
        with open(runner_options_file, "r") as f:
            runner_data = json.load(f)["options"]
            
        # Determine strict MAX robots for padding consistency
        max_drones = max(runner_data["num_drones"])
        print(f">>> Max Drones found: {max_drones} (padding environment to this size)")
        
        param_file = "parameters.json"
        
        # ==================================================================================
        # PHASE 1: UNIFIED RANDOMIZED TRAINING (3M Steps)
        # ==================================================================================
        print("\n" + "="*60)
        print(">>> PHASE 1: Unified Randomized Training (3,000,000 Steps)")
        print("="*60)
        
        # Generate a unified RUN_ID
        timestamp = datetime.datetime.now().isoformat().replace(":", "_").replace(".", "_")
        TRAIN_RUN_ID = f"Randomized_5M_{timestamp}"
        
        with open(param_file, "r") as f:
            data = json.load(f)
            
        # Configure for Random Training
        data["agent"]["randomize_env_config"] = True
        data["agent"]["runner_options_path"] = runner_options_file
        data["agent"]["max_robots"] = max_drones
        data["train"]["total_train_timesteps"] = 3_000_000
        data["visualization"]["visualization"] = False # Force headless for speed
        
        # Use a generic map name for the log folder (actual map changes randomly)
        data["map"]["map_name"] = "Randomized_World" 
        
        with open(param_file, "w") as f:
            json.dump(data, f, indent=4)
            
        # Scripts to TRAIN
        train_scripts = [
            "ddpg_train.py",
            "dqn_train.py",
            "ppo_train.py"
            # A* is not trained
        ]
        
        processes = []
        log_files = []
        
        train_log_dir = f"logs_training/{TRAIN_RUN_ID}"
        os.makedirs(train_log_dir, exist_ok=True)
        
        env_vars = os.environ.copy()
        env_vars["RUN_ID"] = TRAIN_RUN_ID # Pass ID to scripts
        env_vars["TB_LOG_DIR"] = os.path.join(train_log_dir, "runs")
        
        print(f">>> Launching Training (Logs: {train_log_dir})...")
        
        for script in train_scripts:
            log_name = os.path.join(train_log_dir, f"{script.replace('.py', '')}.log")
            log = open(log_name, "w")
            log_files.append(log)
            p = subprocess.Popen([sys.executable, script], stdout=log, stderr=log, env=env_vars)
            processes.append(p)
            
        # Monitor Training
        monitor_process(processes, train_scripts, log_files, total_steps=3_000_000)
        
        print(">>> Training Complete!")
        
        # ==================================================================================
        # PHASE 2: EVALUATION (Grid Search on Permutations)
        # ==================================================================================
        print("\n" + "="*60)
        print(">>> PHASE 2: Evaluation (50,000 steps per permutation)")
        print("="*60)
        
        combinations = list(itertools.product(
            runner_data["target_distances"], 
            runner_data["num_moving_obstacles"], 
            runner_data["num_drones"], 
            runner_data.get("map_paths", ["../maps/map_10_obstable_600x600px.png"])
        ))
        
        total_evals = len(combinations)
        eval_steps = 50000
        
        # Evaluation Scripts
        # For RL, we use inference.py with flags
        # For A*, we use a_star_path_planner.py
        
        # We need to map script alias to actual command
        # Logic: 
        # PPO -> inference.py (configured for PPO)
        # DQN -> inference.py (configured for DQN)
        # DDPG -> inference.py (configured for DDPG)
        # A* -> a_star_path_planner.py
        
        base_eval_dir = f"logs_evaluation/{TRAIN_RUN_ID}"
        os.makedirs(base_eval_dir, exist_ok=True)
        
        for idx, (dist, obstacles, drones, map_path) in enumerate(combinations):
            map_name_file = os.path.splitext(os.path.basename(map_path))[0]
            
            print(f"\n>>> [Eval {idx+1}/{total_evals}] Map={map_name_file}, Dist={dist}, Obs={obstacles}, Drones={drones}")
            
            # Setup specific params
            with open(param_file, "r") as f:
                data = json.load(f)
                
            data["agent"]["randomize_env_config"] = False
            data["agent"]["target_spawn_distance"] = dist
            data["agent"]["num_random_robots"] = obstacles
            data["agent"]["num_robots"] = drones
            data["agent"]["max_robots"] = max_drones # Force padding match
            
            data["map"]["map_file_path"] = map_path
            data["map"]["map_name"] = map_name_file
            data["visualization"]["visualization"] = False
            
            data["infer"]["number_of_tests"] = eval_steps
            
            # Write temp config
            with open(param_file, "w") as f:
                json.dump(data, f, indent=4)
                
            # Launch Parallel Evaluation
            # We need multiple processes, but 'inference.py' reads 'parameters.json'.
            # RACE CONDITION: If we launch 3 inference scripts in parallel, they all read parameters.json.
            # parameters.json has 'algorithm_type' key? No, currently I put it there in my head but run_all needs to set it.
            # BUT if I set "algorithm_type"="PPO" in parameters.json, then launch DQN, DQN script will see PPO.
            # PROBLEM: Parallel execution of different algorithms requires different parameters if passed via single JSON file.
            
            # SOLUTION: Pass algorithm type via Environment Variable to inference.py?
            # inference.py currently reads: parameters["infer"].get("algorithm_type", "PPO")
            # Let's change inference.py to prefer Env Var 'ALGORITHM_TYPE'.
            # Or simpler: inference.py reads parameters, but we can't change parameters for parallel runs.
            
            # Hack: Serialize execution? No, user wants parallel.
            # Hack: Create separate temp parameter files? 'parameters_ppo.json', etc.
            # But scripts hardcode 'parameters.json'.
            
            # Actually, standard way: 
            # run_all sets up param file for shared entries (map, drones).
            # Scripts take args.
            
            # I must edit inference.py to accept arg/env var for Algo Type and Model Path?
            # Model path is unique per algo.
            
            # Let's rely on Env Vars for Algo Type and Model Path in inference.py.
            # I will assume inference.py prefers Env Vars if set.
            # I need to update inference.py AGAIN?
            # Yes, to make parallel execution safe.
            
            # Wait, run_all.py is "orchestrator". usage of single parameters.json is the legacy constraint.
            # If I modify inference.py to check os.getenv("ALGO") and os.getenv("MODEL_PATH"), solved.
            
            eval_processes = []
            eval_logs = []
            
            eval_run_dir = os.path.join(base_eval_dir, map_name_file, f"d{dist}_o{obstacles}_r{drones}")
            os.makedirs(eval_run_dir, exist_ok=True)
            
            tb_log_dir = os.path.join(eval_run_dir, "runs")
            
            algos_to_run = ["PPO", "DQN", "DDPG", "A_STAR"]
            
            for algo in algos_to_run:
                e_vars = os.environ.copy()
                e_vars["TB_LOG_DIR"] = tb_log_dir
                
                log_file = open(os.path.join(eval_run_dir, f"{algo}.log"), "w")
                eval_logs.append(log_file)
                
                if algo == "A_STAR":
                    # A* script
                    cmd = [sys.executable, "a_star_path_planner.py"]
                    p = subprocess.Popen(cmd, stdout=log_file, stderr=log_file, env=e_vars)
                else:
                    # RL Inference
                    # Construct correct model path
                    # Trained Output: trained_models/{ALGO}_train_{TRAIN_RUN_ID} (no .zip extension in save string, but file has .zip)
                    model_path = f"trained_models/{algo}_train_{TRAIN_RUN_ID}.zip"
                    vecnorm_path = f"vec_normalize/{algo}_train_{TRAIN_RUN_ID}_vecnormalize.pkl"
                    
                    e_vars["INFER_ALGO"] = algo
                    e_vars["INFER_MODEL_PATH"] = model_path
                    e_vars["INFER_VECNORM_PATH"] = vecnorm_path
                    
                    cmd = [sys.executable, "inference.py"]
                    p = subprocess.Popen(cmd, stdout=log_file, stderr=log_file, env=e_vars)
                    
                eval_processes.append(p)
                
            monitor_process(eval_processes, algos_to_run, eval_logs, total_steps=eval_steps)
            
    except KeyboardInterrupt:
        print("\n>>> Interrupted!")
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        print("\n>>> Done.")

def monitor_process(processes, names, log_files, total_steps):
    # Reuse valid polling logic
    percentages = {n: 0.0 for n in names}
    is_paused = False
    
    start_time = time.time()
    
    while True:
        if is_data():
            c = sys.stdin.read(1)
            if c == '\x1b': # ESC
                is_paused = not is_paused
                sig = signal.SIGSTOP if is_paused else signal.SIGCONT
                for p in processes:
                     if p.poll() is None: p.send_signal(sig)
        
        if is_paused:
            sys.stdout.write(f"\rPAUSED...")
            sys.stdout.flush()
            time.sleep(0.5)
            continue
            
        all_done = True
        
        for i, p in enumerate(processes):
            if p.poll() is None:
                all_done = False
                
                # Try read progress
                try:
                    with open(log_files[i].name, "r", errors="ignore") as f_read:
                        f_read.seek(0, 2)
                        size = f_read.tell()
                        f_read.seek(max(0, size - 8192)) # Read last 8KB
                        content = f_read.read()
                        
                        import re
                        # SB3 pattern: | total_timesteps | 1000 |
                        m_sb3 = list(re.finditer(r"\|\s*total_timesteps\s*\|\s*(\d+)\s*\|", content))
                        
                        # Inference/A* pattern (custom): | total_timesteps | 1000 |
                        
                        val = 0
                        if m_sb3:
                           val = int(m_sb3[-1].group(1))
                        
                        if val > 0:
                            pct = (val / total_steps) * 100.0
                            percentages[names[i]] = min(100.0, pct)
                except:
                    pass
        
        # Status Line
        status_items = []
        for n in names:
            p = percentages[n]
            short = n.replace("_train", "").replace(".py","")
            if "A_STAR" in short: short = "A*"
            status_items.append(f"{short}:{p:4.1f}%")
            
        sys.stdout.write(f"\rRunning... {int(time.time() - start_time)}s | " + " | ".join(status_items))
        sys.stdout.flush()
        
        if all_done:
            break
        time.sleep(1)
    print("")

if __name__ == "__main__":
    main()
