import os
import subprocess
import time
import signal
import sys
import json
import itertools
import threading
import re
from datetime import datetime

# --- CONFIGURAÇÃO GLOBAL ---
RUNNER_OPTIONS_PATH = "../runner_options.json"
PARAMETERS_PATH = "parameters.json"

ALGORITHMS = ["DQN"] 
PYTHON_CMD = sys.executable 

# Global state for monitoring
global_status = {algo: {"phase": "Starting", "perm": 0, "step": 0, "total": 1, "done": False} for algo in ALGORITHMS}
global_lock = threading.Lock()
stop_event = threading.Event()
active_subprocesses = []

def signal_handler(sig, frame):
    print("\n>>> Encerrando processos...")
    stop_event.set()
    for p in active_subprocesses:
        if p.poll() is None:
            p.terminate()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def get_latest_model(algo, run_id_prefix):
    """Encontra o modelo mais recente salvo para encadear o treino."""
    models_dir = "trained_models"
    vec_dir = "vec_normalize"
    if not os.path.exists(models_dir): return None, None
    pattern = f"{algo}_train_{run_id_prefix}"
    model_path = os.path.join(models_dir, f"{pattern}.zip")
    vec_path = os.path.join(vec_dir, f"{pattern}_vecnormalize.pkl")
    if os.path.exists(model_path):
        return model_path, vec_path
    return None, None

def run_single_algo_curriculum(algo, permutations):
    """
    Executa CURRICULUM PURO (Sem Bootstrap)
    - DQN: 200k steps
    - DDPG: 150k steps
    """
    
    session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    algo_log_dir = f"logs_curriculum/{algo}_PureSession_{session_timestamp}"
    unified_log_path = f"logs_training/{algo}_PureSession_{session_timestamp}.log"
    
    prev_run_id = None
    num_perms = len(permutations)
    
    for i, (dist, obs, drones, map_path) in enumerate(permutations):
        if stop_event.is_set(): return
        
        perm_id = f"Standard_Part{i}"
        
        current_steps = 250_000 
            
        # FIX: SMART RESUME. Skip if already done.
        final_model_path = f"trained_models/DQN_train_{perm_id}.zip"
        if os.path.exists(final_model_path):
            print(f">>> SKIPPING FASE {i} ({perm_id}). Modelo já existe em {final_model_path}.")
            prev_run_id = perm_id # Update prev_run_id so the next phase links to this one
            continue

        print(f">>> [{algo}] Configurando FASE {i} (Standard): {current_steps} steps")
        # ---------------------------

        with global_lock:
            global_status[algo]["phase"] = f"S-{i+1}/{num_perms}"
            global_status[algo]["perm"] = i
            global_status[algo]["total"] = current_steps
            global_status[algo]["step"] = 0
            
        env_vars = os.environ.copy()
        
        run_id = f"{perm_id}"
        env_vars["RUN_ID"] = run_id
        env_vars["TB_LOG_DIR"] = os.path.join(algo_log_dir, perm_id)
        
        env_vars["TOTAL_TIMESTEPS"] = str(current_steps)
        env_vars["TARGET_SPAWN_DISTANCE"] = str(dist)
        env_vars["NUM_RANDOM_ROBOTS"] = str(obs)
        env_vars["NUM_ROBOTS"] = str(drones)
        env_vars["MAP_FILE_PATH"] = map_path

        # --- OPTIMIZATION FOR PARALLEL TRAINING ---
        # Limit threads per process to prevent CPU contention/thrashing
        threads_limit = "6" 
        env_vars["OMP_NUM_THREADS"] = threads_limit
        env_vars["MKL_NUM_THREADS"] = threads_limit
        env_vars["OPENBLAS_NUM_THREADS"] = threads_limit
        env_vars["VECLIB_MAXIMUM_THREADS"] = threads_limit
        env_vars["VECLIB_MAXIMUM_THREADS"] = threads_limit
        env_vars["NUMEXPR_NUM_THREADS"] = threads_limit

        # FIX: Enforcing "Soft Mode" Physics for DQN (It collapsed with -1.0, needs -0.05)
        env_vars["LIVING_PENALTY"] = "-0.05"
        env_vars["TOWARDS_GOAL"] = "4.0"
        
        if prev_run_id:
            m_path, v_path = get_latest_model(algo, prev_run_id)
            if m_path: env_vars["STATE_DICT_PATH"] = m_path
            if v_path: env_vars["VECNORM_PATH"] = v_path
            
        script_name = f"{algo.lower()}_train.py"
        
        with open(unified_log_path, "a") as log_file:
            log_file.write(f"\n{'='*60}\n")
            log_file.write(f">>> STARTING STANDARD PERMUTATION {i+1}/{num_perms}: {perm_id}\n")
            log_file.write(f">>> Algorithm: {algo} | Steps: {current_steps}\n")
            log_file.write(f">>> Dist={dist}, Obs={obs}, Drones={drones}, Map={os.path.basename(map_path)}\n")
            log_file.write(f"{'='*60}\n")
            log_file.flush()
            
            p = subprocess.Popen(
                [PYTHON_CMD, script_name], 
                env=env_vars, 
                stdout=log_file, 
                stderr=log_file
            )
            active_subprocesses.append(p)
            
            monitor_single_process(p, unified_log_path, algo)
            
            p.wait()
            if p in active_subprocesses: active_subprocesses.remove(p)
            
        prev_run_id = run_id

    with global_lock:
        global_status[algo]["done"] = True
        global_status[algo]["phase"] = "Done"

def monitor_single_process(process, log_path, algo):
    regex_timesteps = re.compile(r"total_timesteps\s+\|\s+(\d+)")
    while not os.path.exists(log_path):
        if process.poll() is not None: return
        time.sleep(0.5)
        
    with open(log_path, "r") as f:
        f.seek(0, 2) 
        while process.poll() is None:
            if stop_event.is_set(): break
            line = f.readline()
            if not line:
                time.sleep(0.5)
                continue
            match = regex_timesteps.search(line)
            if match:
                steps = int(match.group(1))
                with global_lock:
                    global_status[algo]["step"] = steps
                    
def display_dashboard():
    print("\n" * (len(ALGORITHMS) + 2)) 
    start_time = datetime.now()
    
    while not stop_event.is_set():
        if all(s["done"] for s in global_status.values()): break
            
        sys.stdout.write(f"\x1b[{len(ALGORITHMS)+1}A")
        elapsed = datetime.now() - start_time
        elapsed_str = str(elapsed).split('.')[0]
        print(f"--- PURE CURRICULUM STATUS ({datetime.now().strftime('%H:%M:%S')} | Elapsed: {elapsed_str}) ---")
        with global_lock:
            for algo in ALGORITHMS:
                s = global_status[algo]
                pct = 0
                if s["total"] > 0: pct = (s["step"] / s["total"]) * 100
                if pct > 100: pct = 100
                bar_len = 20
                filled = int(bar_len * pct / 100)
                bar = "█" * filled + "-" * (bar_len - filled)
                print(f"{algo.ljust(5)} | {s['phase'].ljust(15)} | [{bar}] {pct:5.1f}% | Steps: {s['step']}/{s['total']}")
        time.sleep(1)

def main():
    if not os.path.exists("logs_training"): os.makedirs("logs_training")
    if not os.path.exists("trained_models"): os.makedirs("trained_models")
    if not os.path.exists("vec_normalize"): os.makedirs("vec_normalize")

    runner_ops = load_json(RUNNER_OPTIONS_PATH)["options"]
    
    # --- MANUAL CURRICULUM (Optimized for Gradient of Difficulty) ---
    # Format: (Target_Dist, Num_Obs, Num_Drones, Map_Path)
    
    # Define Map Paths
    MAP_EMPTY = "../maps/map_1_empty_600x600px.png"
    MAP_WALLS = "../maps/map_10_obstable_600x600px.png"

    permutations = [
        # 1. Warmup: Empty Map (Learn to Fly & Seek Target)
        (4, 0, 1, MAP_EMPTY),
        
        # 2. Transfer: Walls, No Dynamic Obstacles (Learn to Avoid Static Walls)
        (4, 0, 1, MAP_WALLS),
        
        # 3. Easy Dynamic: Walls + 4 Drones (Learn Low-Density Avoidance)
        (4, 4, 1, MAP_WALLS),
        
        # 4. Hard Dynamic: Walls + 10 Drones (Learn High-Density Avoidance)
        (4, 10, 1, MAP_WALLS),
        
        # 5. Long Range: Walls + 4 Drones (Extend Horizon)
        (7, 4, 1, MAP_WALLS),
        
        # 6. Expert: Walls + 10 Drones (Full Difficulty)
        (7, 10, 1, MAP_WALLS),
    ]

    print(f"=== PURE CURRICULUM TRAINING (DQN ONLY) ===")
    print(f"Total Standard Permutations: {len(permutations)}")
    print(f"DQN Steps: 250k")
    time.sleep(2)
    
    algo_threads = []
    for algo in ALGORITHMS:
        t = threading.Thread(target=run_single_algo_curriculum, args=(algo, permutations))
        t.start()
        algo_threads.append(t)
        
    try:
        display_dashboard()
    except KeyboardInterrupt:
        signal_handler(None, None)
        
    for t in algo_threads: t.join()
    print("\n>>> All Trainings Finished!")

if __name__ == "__main__":
    main()
