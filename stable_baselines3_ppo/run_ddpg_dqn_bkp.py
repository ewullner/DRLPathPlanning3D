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
# --- STEPS CONFIGURATION (MODIFIED FOR REQUEST) ---
STEPS_PER_ALGO = {
    "PPO": 400_000,
    "DDPG": 400_000, # REQUESTED 80K
    "DQN": 400_000,  # REQUESTED 80K
    "A_Star": 1_000
}
ALGORITHMS = ["DQN", "DDPG"] # REQUESTED ONLY DDPG AND DQN
PYTHON_CMD = sys.executable 

# Global state for progress monitoring
# status = { "PPO": {"phase": "...", "perm": 0, "step": 0, "total": 0}, ... }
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
    Executa todo o curriculum (fase 1 e fase 2) para UM algoritmo,
    de forma independente e assíncrona.
    """
    
    # Identificadores de Sessão Únicos (Timestamp fixo para toda a run deste algo)
    # Isso garante que todas as permutações fiquem na MESMA pasta do TensorBoard
    session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Ex: logs_curriculum/PPO_Session_20231027_153000
    algo_log_dir = f"logs_curriculum/{algo}_Session_{session_timestamp}"
    
    # Arquivo de LOG de TEXTO único para toda a sessão
    unified_log_path = f"logs_training/{algo}_Session_{session_timestamp}.log"
    
    # === FASE 1: PERMUTAÇÕES ===
    prev_run_id = None
    
    num_perms = len(permutations)
    
    # Get Steps for this algo
    phase1_steps = STEPS_PER_ALGO.get(algo, 200_000)
    
    for i, (dist, obs, drones, map_path) in enumerate(permutations):
        if stop_event.is_set(): return
        
        perm_id = f"Phase1_Part{i}"
        
        # Atualiza Status Global
        with global_lock:
            global_status[algo]["phase"] = f"P1-{i+1}/{num_perms}"
            global_status[algo]["perm"] = i
            global_status[algo]["total"] = phase1_steps
            global_status[algo]["step"] = 0
            
        # -- Configuração via ENV VARS --
        env_vars = os.environ.copy()
        
        run_id = f"{perm_id}"
        env_vars["RUN_ID"] = run_id
        env_vars["TB_LOG_DIR"] = os.path.join(algo_log_dir, perm_id)
        
        env_vars["TOTAL_TIMESTEPS"] = str(phase1_steps)
        env_vars["TARGET_SPAWN_DISTANCE"] = str(dist)
        env_vars["NUM_RANDOM_ROBOTS"] = str(obs)
        env_vars["NUM_ROBOTS"] = str(drones)
        env_vars["MAP_FILE_PATH"] = map_path
        
        if prev_run_id:
            m_path, v_path = get_latest_model(algo, prev_run_id)
            if m_path: env_vars["STATE_DICT_PATH"] = m_path
            if v_path: env_vars["VECNORM_PATH"] = v_path
            
        # Executa Script APPENDING ao log único
        script_name = f"{algo.lower()}_train.py"
        
        with open(unified_log_path, "a") as log_file:
            log_file.write(f"\n{'='*60}\n")
            log_file.write(f">>> STARTING PERMUTATION {i+1}/{num_perms}: {perm_id}\n")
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
        
    # === FASE 2 REMOVIDA A PEDIDO ===
    # O treino termina após completar todas as permutações.

    with global_lock:
        global_status[algo]["done"] = True
        global_status[algo]["phase"] = "Done"

def monitor_single_process(process, log_path, algo):
    """Lê log do processo e atualiza status global."""
    regex_timesteps = re.compile(r"total_timesteps\s+\|\s+(\d+)")
    
    # Abre arquivo em modo leitura (o processo está escrevendo)
    # Espera arquivo ser criado
    while not os.path.exists(log_path):
        if process.poll() is not None: return
        time.sleep(0.5)
        
    with open(log_path, "r") as f:
        f.seek(0, 2) # Seek to end to avoid reading previous permutations' logs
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
    """Thread de interface que mostra progresso de todos."""
    print("\n" * (len(ALGORITHMS) + 2)) # Espaço inicial
    start_time = datetime.now()
    
    while not stop_event.is_set():
        if all(s["done"] for s in global_status.values()):
            break
            
        # Move cursor UP
        sys.stdout.write(f"\x1b[{len(ALGORITHMS)+1}A")
        
        elapsed = datetime.now() - start_time
        elapsed_str = str(elapsed).split('.')[0] # Remove microsegundos
        print(f"--- ASYNC TRAINING STATUS ({datetime.now().strftime('%H:%M:%S')} | Elapsed: {elapsed_str}) ---")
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

    # Carregar Opções de Permutação
    runner_ops = load_json(RUNNER_OPTIONS_PATH)["options"]
    permutations = list(itertools.product(
        runner_ops["target_distances"],
        runner_ops["num_moving_obstacles"],
        runner_ops["num_drones"],
        runner_ops["map_paths"]
    ))
    
    # --- CURRICULUM ORDER OPTIMIZATION ---
    # Sort permutations to ensure logical progression difficulty:
    # 1. Number of Obstacles (Primary difficulty: 0 -> 6 -> 10)
    # 2. Target Distance (Secondary difficulty: 4 -> 7)
    permutations.sort(key=lambda p: (p[1], p[0]))
    
    print(f"=== ASYNC CURRICULUM TRAINING (DDPG & DQN ONLY) ===")
    print(f"Total Permutations: {len(permutations)}")
    print(f"Configuration Steps: {STEPS_PER_ALGO}")
    time.sleep(2)
    
    # Inicia Threads de Algoritmos
    algo_threads = []
    for algo in ALGORITHMS:
        t = threading.Thread(target=run_single_algo_curriculum, args=(algo, permutations))
        t.start()
        algo_threads.append(t)
        
    # Inicia Dashboard na Thread Principal
    try:
        display_dashboard()
    except KeyboardInterrupt:
        signal_handler(None, None)
        
    # Wait
    for t in algo_threads: t.join()
    print("\n>>> All Trainings Finished!")

if __name__ == "__main__":
    main()
