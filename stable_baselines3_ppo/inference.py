import os
import json
import time
import numpy as np
import torch as th
from stable_baselines3 import PPO, DQN, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from environment import SingleAgentEnv
from torch.utils.tensorboard import SummaryWriter
import datetime
import sys

# Define wrapper keys for flexibility
ALGO_MAP = {
    "PPO": PPO,
    "DQN": DQN,
    "DDPG": DDPG
}

def main():
    # 1. Load Parameters
    param_file = "parameters.json"
    if not os.path.exists(param_file):
        print(f"Error: {param_file} not found.")
        sys.exit(1)

    with open(param_file, "r") as f:
        parameters = json.load(f)

    # 2. Configuration
    algo_name = os.getenv("INFER_ALGO", parameters["infer"].get("algorithm_type", "PPO"))
    if algo_name not in ALGO_MAP:
        print(f"Error: Unknown algorithm {algo_name}")
        sys.exit(1)
    AlgoClass = ALGO_MAP[algo_name]

    model_path = os.getenv("INFER_MODEL_PATH", parameters["train"].get("state_dict_path", ""))
    vecnorm_path = os.getenv("INFER_VECNORM_PATH", parameters["train"].get("vecnorm_path", ""))
    
    n_tests = parameters["infer"].get("number_of_tests", 50000)
    
    map_name = parameters["map"]["map_name"]
    num_robots = parameters["agent"]["num_robots"]
    
    # Check Model
    if not os.path.exists(model_path):
        # Try finding zip
        if os.path.exists(model_path + ".zip"):
             model_path += ".zip"
        else:
             print(f"Error: Model file not found at {model_path}")
             sys.exit(1)

    print(f">>> Starting Inference for {algo_name} on map {map_name}...")
    print(f"    Model: {model_path}")
    print(f"    Robots: {num_robots} (Max: {parameters['agent'].get('max_robots', 'Auto')})")

    # 3. Create Environment
    # We pass explicit dqn/ddpg flags if needed (affects action space)
    dqn_flag = (algo_name == "DQN")
    ddpg_flag = (algo_name == "DDPG")
    
    # Create the Env
    # Note: DummyVecEnv is needed for SB3 integration
    raw_env = DummyVecEnv([lambda: SingleAgentEnv(dqn=dqn_flag, ddpg=ddpg_flag, inference=True)])
    
    # Load VecNormalize if exists
    if os.path.exists(vecnorm_path):
        env = VecNormalize.load(vecnorm_path, raw_env)
        env.training = False 
        env.norm_reward = False
        print(f"    VecNormalize loaded from {vecnorm_path}")
    else:
        env = raw_env
        print("    Warning: VecNormalize not found. Using raw env.")

    # 4. Load Model
    # custom_objects might be needed if python versions differ, but usually fine
    model = AlgoClass.load(model_path, env=env)
    
    # 5. Logging Setup
    date_time = datetime.datetime.now().isoformat().replace(":", "_").replace(".", "_")
    base_log_dir = os.environ.get("TB_LOG_DIR", f"runs/infer_{algo_name}_{map_name}_{date_time}")
    # Separate subfolder for this algorithm to avoid mixing in parallel runs
    log_dir = os.path.join(base_log_dir, algo_name)
    writer = SummaryWriter(log_dir)
    
    obs = env.reset()
    
    collisions_wall = np.zeros(num_robots)
    collisions_robots = np.zeros(num_robots)
    goals_reached = np.zeros(num_robots)
    
    # Stats accumulators
    total_goals = 0
    total_episodes = 0
    total_wall_hits = 0
    total_robot_hits = 0
    
    print(">>> Running Simulation...")
    
    # Initialize Accumulators
    acc_goals = 0
    acc_collisions_wall = 0
    acc_collisions_robot = 0
    acc_episodes = 0
    
    for step in range(n_tests):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        
        # info[0] is the dict from the single env
        env_info = info[0]
        
        # Log to TensorBoard
        # We can log granular per-robot info or aggregate
        # Let's log Aggregate for this run
        
        # Check for events by looking at counters in info?
        # Or better: check if episode done, then grab episode stats.
        # But SingleAgentEnv terminates frequently.
        
        # Using get_interval_stats logic manually:
        # get_interval_stats in env is convenient but requires access to 'original_env'
        original_env = raw_env.envs[0] # Access the SingleAgentEnv instance
        stats = original_env.get_interval_stats()
        
        # Sum up for this step (interval is 1 step if we call it every step? No, 
        # get_interval_stats resets interval. So we can call it every step or every N steps.
        # Calling every step is fine for 50k steps (cheap).
        
        # Aggregate stats from all robots (active ones)
        # Note: stats keys are 0..max_robots-1. We only care about 0..num_robots-1.
        
        step_goals = 0
        step_coll_wall = 0
        step_coll_robot = 0
        step_episodes = 0
        
        for i in range(num_robots):
            step_goals += stats['goals'].get(i, 0)
            step_coll_wall += stats['wall_collision'].get(i, 0)
            step_coll_robot += stats['robots_collision'].get(i, 0)
            step_episodes += stats['episodes'].get(i, 0) # Assuming 'episodes' counts finishes
            
        acc_goals += step_goals
        acc_collisions_wall += step_coll_wall
        acc_collisions_robot += step_coll_robot
        acc_episodes += step_episodes
        
        if step % 1000 == 0:
            print(f"|    total_timesteps  | {step}    |", flush=True)

            writer.add_scalar('Inference/Goals', acc_goals, step)
            writer.add_scalar('Inference/Collisions_Wall', acc_collisions_wall, step)
            writer.add_scalar('Inference/Collisions_Robot', acc_collisions_robot, step)
            writer.add_scalar('Inference/Episodes', acc_episodes, step)
            
            if acc_episodes > 0:
                sr = acc_goals / acc_episodes
                cr = (acc_collisions_wall + acc_collisions_robot) / acc_episodes
                writer.add_scalar('Inference/Success_Rate', sr, step)
                writer.add_scalar('Inference/Collision_Rate', cr, step)
            
            writer.flush()

    # FINAL SUMMARY
    print("\n=== Inference Summary ===")
    print(f"Total Steps: {n_tests}")
    print(f"Total Episodes: {acc_episodes}")
    print(f"Total Goals: {acc_goals}")
    print(f"Total Wall Collisions: {acc_collisions_wall}")
    print(f"Total Robot Collisions: {acc_collisions_robot}")
    
    if acc_episodes > 0:
        success_rate = (acc_goals / acc_episodes) * 100.0
        collision_rate = ((acc_collisions_wall + acc_collisions_robot) / acc_episodes) * 100.0
        print(f"Success Rate: {success_rate:.2f}%")
        print(f"Collision Rate: {collision_rate:.2f}%")
    else:
        print("No episodes completed.")

    raw_env.close()
    writer.close()
    print(">>> Context closed.")

if __name__ == "__main__":
    main()
