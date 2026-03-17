import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import DDPG, DQN
from environment import SingleAgentEnv
import time

# Force CPU for debug
th.device('cpu')

def run_debug_episode(algo_name, model_path):
    print(f"\n{'='*50}")
    print(f"DEBUGGING {algo_name} MODEL: {model_path}")
    print(f"{'='*50}")

    env = SingleAgentEnv(dqn=(algo_name=="DQN"), ddpg=(algo_name=="DDPG"))
    # Force 1.5m config
    env.target_spawn_distance = 1.5
    env.num_random_robots = 0
    env.num_robots = 1
    
    # Load Model
    if algo_name == "DQN":
        model = DQN.load(model_path, env=env)
    else:
        model = DDPG.load(model_path, env=env)

    obs, info = env.reset()
    
    print(f"Spawn Pos: {env.robots[0].agent_global_position}")
    print(f"Target Pos: {env.target_position}")
    print(f"Dist to Target: {np.linalg.norm(env.target_position - env.robots[0].agent_global_position)}")
    
    # Analyze Laser Map
    laser = obs["laser_map_robot0"]
    print(f"Laser Map Shape: {laser.shape}, Type: {laser.dtype}")
    print(f"Unique Values in Laser Map: {np.unique(laser)}")
    
    # Look for Target (Value 127)
    target_pixels = np.count_nonzero(laser == 127)
    print(f"Target Pixels Visible (127): {target_pixels}")
    
    print("\n--- STARTING 20 STEPS ---")
    for i in range(20):
        action, _states = model.predict(obs, deterministic=True)
        
        # Decode Action
        if algo_name == "DQN":
            direction = env._action_to_direction[int(action)]
        else:
            direction = action # DDPG outputs vector directly
            
        print(f"Step {i+1}: Action Raw={action} -> Dir={direction}")
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        agent_pos = env.robots[0].agent_global_position
        dist = np.linalg.norm(env.target_position - agent_pos)
        print(f"   -> Rew={reward:.4f}, NewPos={agent_pos}, NewDist={dist:.4f}")
        
        if terminated or truncated:
            print(f"!!! EPISODE ENDED (Term={terminated}, Trunc={truncated}) !!!")
            break
            
    env.close()

if __name__ == "__main__":
    # Point to the LATEST model you have. 
    # Since I don't know the exact hash, checking 'trained_models' dir
    import glob
    import os
    
    # Try find a DQN model
    dqn_models = sorted(glob.glob("trained_models/DQN_train_*.zip"), key=os.path.getmtime)
    if dqn_models:
        run_debug_episode("DQN", dqn_models[-1])
    else:
        print("No DQN models found in trained_models/")

    # Try find a DDPG model
    ddpg_models = sorted(glob.glob("trained_models/DDPG_train_*.zip"), key=os.path.getmtime)
    if ddpg_models:
        run_debug_episode("DDPG", ddpg_models[-1])
    else:
        print("No DDPG models found in trained_models/")
