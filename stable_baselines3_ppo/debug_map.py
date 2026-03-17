
import numpy as np
import pygame
import os
import json
from environment import SingleAgentEnv

def verify_map():
    map_path = "../maps/map_1_empty_600x600px.png"
    if not os.path.exists(map_path):
        print(f"Map file not found: {map_path}")
        return

    img = pygame.image.load(map_path)
    width, height = img.get_size()
    print(f"Map size: {width}x{height}")
    
    non_white_pixels = 0
    for x in range(width):
        for y in range(height):
            pixel = img.get_at((x, y))
            if pixel[0] != 255 or pixel[1] != 255 or pixel[2] != 255:
                # Ignore alpha if present
                non_white_pixels += 1
                if non_white_pixels < 5:
                    print(f"Non-white pixel at {x},{y}: {pixel}")

    print(f"Total non-white pixels: {non_white_pixels}")
    if non_white_pixels == 0:
        print("Map is clean.")
    else:
        print("Map HAS OBSTACLES.")

def test_env():
    print("\nTesting Environment...")
    # Force Env Vars
    os.environ["NUM_RANDOM_ROBOTS"] = "0"
    os.environ["TARGET_SPAWN_DISTANCE"] = "4"
    os.environ["MAP_FILE_PATH"] = "../maps/map_1_empty_600x600px.png"
    os.environ["NUM_ROBOTS"] = "1"

    env = SingleAgentEnv()
    obs, info = env.reset()
    print("Reset done.")
    
    total_reward = 0
    collisions = 0
    
    for i in range(100):
        # Random action
        action = [env.action_space.sample()] # MultiDiscrete
        # But SingleAgentEnv step expects list if MultiDiscrete?
        # Check environment step:
        # action is passed directly. 
        # env.action_space is MultiDiscrete([26] * 1) if not dqn/ddpg
        # sample returns array([int]). 
        
        # Override sample to be safe
        action = [np.random.randint(0, 26)]
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if terminated:
            print(f"Terminated at step {i}. Reward: {reward}")
            # Check collision details
            r0_info = info[0]
            print(f"Info: {r0_info}")
            collisions += 1
            obs, info = env.reset()
        
        if truncated:
             print(f"Truncated at step {i}.")
             obs, info = env.reset()
             
    print(f"Total Collisions in 100 steps: {collisions}")

if __name__ == "__main__":
    pygame.init()
    verify_map()
    test_env()
