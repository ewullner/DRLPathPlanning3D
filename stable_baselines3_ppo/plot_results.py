import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.python.summary.summary_iterator import summary_iterator
from collections import defaultdict

# --- Configuration ---
LOG_DIR = "logs_grid_search"
OUTPUT_DIR = "plots"
METRICS_OF_INTEREST = [
    "General/Wall_Collision",
    "General/Robots_Collision",
    "General/Goals_Reached",
    "General/Rewards_Sum",
    "General/Reward_Mean_Avg",
    "General/Path_Length_Mean"
]
# Adding Map-Specific Average Robot Metrics if available in logs
# The script will dynamically detect them if precise names vary, 
# but we look for the pattern "*/Average_Robot/*" or "*/General/*"

ALGORITHMS = ["PPO", "DQN", "DDPG", "A_Star"]

def get_event_files(log_dir):
    """Recursively find all tfevents files in the log directory."""
    return glob.glob(os.path.join(log_dir, "**", "events.out.tfevents.*"), recursive=True)

def parse_event_file(path):
    """Extracts scalar values from a TensorBoard event file."""
    data = defaultdict(list)
    try:
        # Note: If tensorflow is not installed, this might fail. 
        # Ensure 'tensorboard' package is installed and accessible.
        # We use summary_iterator from tensorflow (or tensorboard.backend.event_processing.event_accumulator)
        # Using event_accumulator is safer if tensorflow is not full installed, but let's try summary_iterator first or switch.
        
        # Let's use EventAccumulator from tensorboard as it is more standard for reading without full TF
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        
        ea = EventAccumulator(path,
            size_guidance={ 
                'scalars': 0, # 0 = load all
            })
        ea.Reload()
        
        tags = ea.Tags()['scalars']
        
        for tag in tags:
            # We are interested in General/* and */Average_Robot/*
            # Filter broadly
            if "General/" in tag or "Average_Robot/" in tag:
                events = ea.Scalars(tag)
                for e in events:
                    data[tag].append({'step': e.step, 'value': e.value})
                    
    except Exception as e:
        print(f"Error parsing {path}: {e}")
        
    return data

def aggregate_data(log_dir):
    """
    Structure:
    logs_grid_search / MAP_NAME / RUN_ID / runs / ALGO_NAME / events...
    
    We want to aggregate by Algorithm.
    """
    
    # Storage: data[Algo][Metric] = list of DataFrames (one per run)
    raw_data = defaultdict(lambda: defaultdict(list))
    
    event_files = get_event_files(log_dir)
    print(f"Found {len(event_files)} event files.")
    
    for f in event_files:
        # Infer Algorithm from path
        # Path example: .../runs/PPO_1/events... or .../runs/PPO/events...
        # We need to be robust. 
        parts = f.split(os.sep)
        
        # Find which part matches an Algorithm name
        algo_name = "Unknown"
        for p in parts:
            for known_algo in ALGORITHMS:
                if known_algo in p: # Matches PPO, PPO_1, etc.
                    algo_name = known_algo
                    break
            if algo_name != "Unknown": break
            
        if algo_name == "Unknown":
            continue
            
        # Parse
        print(f"Parsing {f} for {algo_name}...")
        file_data = parse_event_file(f)
        
        for tag, values in file_data.items():
            # Simplify Tag name for Global Comparison
            # e.g. "map_1/General/Wall_Collision" -> "General/Wall_Collision"
            # e.g. "map_1/Average_Robot/Wall_Collision" -> "Average_Robot/Wall_Collision"
            
            clean_tag = tag
            if "/" in tag:
                # Remove map prefix if present (detected if 3 parts usually map/Cat/Metric or 2 parts Cat/Metric)
                # But current logic is: MapName/General/Metric
                # Or Global General/Metric
                
                segments = tag.split('/')
                if len(segments) == 3:
                     # e.g. map_10/General/Wall
                     clean_tag = f"{segments[1]}/{segments[2]}"
                elif len(segments) == 2:
                     # e.g. General/Wall
                     clean_tag = tag
                
            df = pd.DataFrame(values)
            if not df.empty:
                raw_data[algo_name][clean_tag].append(df)

    return raw_data

def plot_aggregates(raw_data):
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # Get all unique metrics found
    all_metrics = set()
    for algo in raw_data:
        for metric in raw_data[algo]:
            all_metrics.add(metric)
            
    print(f"Metrics found: {all_metrics}")

    for metric in all_metrics:
        plt.figure(figsize=(10, 6))
        
        has_data = False
        
        for algo in ALGORITHMS:
            if algo not in raw_data or metric not in raw_data[algo]:
                continue
                
            runs = raw_data[algo][metric]
            if not runs: continue
            
            # Interpolate to common x-axis if steps differ, or just group by step
            # Easiest: Concat all, group by step, mean/std
            
            combined = pd.concat(runs)
            # Round step to nearest say 1000 to align slight jitters
            combined['step_rounded'] = (combined['step'] // 1000) * 1000
            
            grouped = combined.groupby('step_rounded')['value'].agg(['mean', 'std', 'count', 'sem']).reset_index()
            
            # Plot
            # 95% CI = 1.96 * sem
            plt.plot(grouped['step_rounded'], grouped['mean'], label=algo)
            plt.fill_between(grouped['step_rounded'], 
                             grouped['mean'] - grouped['std'], # Using StdDev to show variability across maps
                             grouped['mean'] + grouped['std'], 
                             alpha=0.2)
            has_data = True
            
        if has_data:
            plt.title(f"Average of Averages: {metric}")
            plt.xlabel("Timesteps")
            plt.ylabel("Value")
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            safe_name = metric.replace("/", "_")
            plt.savefig(os.path.join(OUTPUT_DIR, f"{safe_name}.png"))
            print(f"Saved plot for {metric}")
        
        plt.close()

if __name__ == "__main__":
    data = aggregate_data(LOG_DIR)
    plot_aggregates(data)
    print("Done plotting.")
