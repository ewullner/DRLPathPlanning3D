
import sys
import os

# Add directory to path
sys.path.append("/home/arthurgroll/Documents/estudos/IC/bolsa-ia-drones/DRLPathPlanning3D/stable_baselines3_ppo")

try:
    import new_run_all
    print("STEPS_PER_ALGO:", new_run_all.STEPS_PER_ALGO)
    print("MAX_PHASE_2_STEPS:", new_run_all.MAX_PHASE_2_STEPS)
except Exception as e:
    print(e)
