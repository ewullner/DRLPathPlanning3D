import heapq
import numpy as np
import datetime
import json
import itertools
import os
import sys
from torch.utils.tensorboard import SummaryWriter
from environment import SingleAgentEnv, run_global_websocket 

"""
a_star_train.py
Wrapper script to run A* "training" (inference loops) within the new_run_all.py curriculum.
It logs metrics to TensorBoard so A* appears as a baseline in comparison plots.
"""

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])

def get_neighbors(pos, grid):
    deltas = list(itertools.product([-1, 0, 1], repeat=3))
    deltas.remove((0, 0, 0))
    neighbors = []
    g_shape = grid.shape
    x, y, z = pos
    for dx, dy, dz in deltas:
        nx, ny, nz = x + dx, y + dy, z + dz
        if 0 <= nx < g_shape[0] and 0 <= ny < g_shape[1] and 0 <= nz < g_shape[2]:
            if grid[nx][ny][nz] == 1:
                continue 
            neighbors.append((nx, ny, nz))
    return neighbors

def a_star_search(start, goal, grid):
    frontier = [(0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0}
    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal: break
        for neighbor in get_neighbors(current, grid):
            new_cost = cost_so_far[current] + 1
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                priority = new_cost + heuristic(goal, neighbor)
                heapq.heappush(frontier, (priority, neighbor))
                came_from[neighbor] = current
    path = []
    current = goal
    if current not in came_from: return []
    while current != start:
        path.append(current)
        current = came_from.get(current)
        if current is None: return [] 
    path.append(start)
    path.reverse()
    return path

def direction_to_action(delta):
    deltas = list(itertools.product([-1, 0, 1], repeat=3))
    # deltas.remove((0, 0, 0)) # IF environment has (0,0,0) we should include it?
    # environment.py NOW has (0,0,0) enabled.
    # But direction_to_action standard logic usually excludes it for movement direction.
    # Let's keep logic compatible with environment.
    # If delta is (0,0,0), action index is where (0,0,0) is in the list.
    try:
        idx = deltas.index(tuple(delta))
        return idx
    except ValueError:
        return 0 # Fallback

def main():
    with open("parameters.json", "r") as f:
        parameters = json.load(f)
    
    # Environment Setup
    # new_run_all.py passes env vars
    total_timesteps = int(os.getenv("TOTAL_TIMESTEPS", 10000))
    
    tb_base_dir = os.getenv("TB_LOG_DIR", "runs")
    run_id = os.getenv("RUN_ID")
    
    if run_id:
         writer = SummaryWriter(os.path.join(tb_base_dir, run_id))
    else:
         writer = SummaryWriter(os.path.join(tb_base_dir, "A_Star_Debug"))

    # Force Inference Mode? No, training mode env is fine, but A* is inference.
    # Using inference=True avoids some overhead maybe?
    env = SingleAgentEnv(inference=True)
    num_robots = env.num_robots

    step_counter = 0
    print(f"\n>>> Starting A* Baseline Run. Target Steps: {total_timesteps}")

    while step_counter < total_timesteps:
        obs, _ = env.reset()
        grid = env.grid_matrix
        goal_pos = env.target_position
        goal = tuple(goal_pos.astype(int))
        
        # Calculate Paths
        paths = {}
        for i in range(num_robots):
            start = tuple(env.robots[i].agent_global_position.astype(int))
            if start == goal: paths[i] = [start]
            else: paths[i] = a_star_search(start, goal, grid)
            
        step_idx = 1
        episode_ongoing = True
        
        while episode_ongoing:
            if step_counter >= total_timesteps:
                episode_ongoing = False
                break
            
            actions = []
            all_finished = True
            
            for i in range(num_robots):
                p = paths[i]
                if step_idx < len(p):
                    all_finished = False
                    curr = p[step_idx]
                    prev = p[step_idx-1]
                    delta = (curr[0]-prev[0], curr[1]-prev[1], curr[2]-prev[2])
                    act = direction_to_action(delta)
                    actions.append(act)
                else:
                    # Stay logic
                    # Find 'Stay' action index (0,0,0)
                    # It's usually known. 
                    # If environment has stay enabled, we send it.
                    # If not, we send anything, environment handles termination.
                    actions.append(direction_to_action((0,0,0))) 

            if all_finished:
                # If finished early, should we step?
                # Just break to next episode
                break

            # Execute Step
            obs, reward, terminated, truncated, info = env.step(actions)
            step_counter += 1
            step_idx += 1
            
            # LOGGING (Sampled)
            if step_counter % 1000 == 0:
                 print(f"| A* Steps: {step_counter}/{total_timesteps} |", flush=True)
                 
                 interval_stats = env.get_interval_stats()
                 robot0_info = info[0]
                 
                 metrics_to_sum = {'wall_collision':0, 'robots_collision':0, 'goals_target':0, 'episodes':0}
                 total_rewards = 0
                 
                 for i in range(num_robots):
                     ep_count = interval_stats['episodes'].get(i, 0)
                     if ep_count > 0:
                         succ = interval_stats['goals'][i] / ep_count
                         coll = (interval_stats['wall_collision'][i] + interval_stats['robots_collision'][i]) / ep_count
                     else:
                         succ = 0.0; coll = 0.0
                         
                     writer.add_scalar(f'Metrics/Robot_{i}/Success_Rate', succ, step_counter)
                     writer.add_scalar(f'Metrics/Robot_{i}/Collision_Rate', coll, step_counter)
                     writer.add_scalar(f'Metrics/Robot_{i}/rewards', interval_stats['rewards_sum'][i], step_counter)
                     
                     metrics_to_sum['wall_collision'] += interval_stats['wall_collision'][i]
                     metrics_to_sum['robots_collision'] += interval_stats['robots_collision'][i]
                     metrics_to_sum['goals_target'] += interval_stats['goals'][i]
                     metrics_to_sum['episodes'] += ep_count
                     total_rewards += interval_stats['rewards_sum'][i]

                 # General/Map Logs
                 map_name = parameters["map"]["map_name"]
                 tot_eps = metrics_to_sum['episodes']
                 if tot_eps > 0:
                     g_succ = metrics_to_sum['goals_target'] / tot_eps
                     g_coll = (metrics_to_sum['wall_collision'] + metrics_to_sum['robots_collision']) / tot_eps
                 else:
                     g_succ = 0.0; g_coll = 0.0
                     
                 writer.add_scalar(f'{map_name}/General/Success_Rate', g_succ, step_counter)
                 writer.add_scalar(f'{map_name}/General/Collision_Rate', g_coll, step_counter)
                 writer.add_scalar('General/Success_Rate', g_succ, step_counter)
                 writer.add_scalar('General/Collision_Rate', g_coll, step_counter)
                 writer.add_scalar('General/Rewards_Sum', total_rewards, step_counter)
                 
            if terminated or truncated:
                break
                
    writer.close()
    env.close()

if __name__ == "__main__":
    main()
