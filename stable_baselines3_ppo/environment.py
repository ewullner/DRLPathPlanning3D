import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import gc
from robot import Robots
import json
from collections import Counter
import threading
import asyncio
import websockets
import itertools
import random
import os

# --- ESTADO GLOBAL (Compartilhado entre o Server e qualquer Agente) ---
GLOBAL_frame_data = {} 
SERVER_STARTED = False

def run_global_websocket():
    """Função para ser chamada uma única vez pelo script principal."""
    global SERVER_STARTED
    if SERVER_STARTED:
        return

    async def handler(websocket):
        while True:
            if GLOBAL_frame_data:
                # Envia o estado global atual
                await websocket.send(json.dumps(GLOBAL_frame_data, default=lambda x: x.tolist()))
            await asyncio.sleep(0.05) # 20Hz

    async def main():
        print(">>> Iniciando Servidor Global de Visualização 3D na porta 8765...")
        async with websockets.serve(handler, "0.0.0.0", 8765, ping_interval=None):
            await asyncio.Future()  # Roda para sempre

    def thread_target():
        asyncio.run(main())

    t = threading.Thread(target=thread_target, daemon=True)
    t.start()
    SERVER_STARTED = True

# ---------------------------------------------------------------------

class SingleAgentEnv(gym.Env):

    with open("parameters.json", "r") as parameters_file:
        parameters = json.load(parameters_file)

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": parameters["visualization"]["FPS"],
    }

    def __init__(self, n_steps=None, dqn=False, ddpg=False, inference=False):
        super(SingleAgentEnv, self).__init__()

        # --- Randomization Setup ---
        self.randomize_env = self.parameters["agent"].get("randomize_env_config", False)
        self.runner_options = None
        if self.randomize_env:
            # Load options if not provided in parameters (could be injected, but reading safe)
             runner_opts_path = self.parameters["agent"].get("runner_options_path", "../runner_options.json")
             if os.path.exists(runner_opts_path):
                 with open(runner_opts_path, "r") as f:
                     self.runner_options = json.load(f)["options"]
                 # Pre-calculate combinations for random picking
                 self.option_combinations = list(itertools.product(
                     self.runner_options["target_distances"],
                     self.runner_options["num_moving_obstacles"],
                     self.runner_options["num_drones"],
                     self.runner_options.get("map_paths", ["../maps/map_10_obstable_600x600px.png"])
                 ))
                 print(f">>> Randomized Env Mode Enabled. {len(self.option_combinations)} permutations loaded.")
             else:
                 print(f"Warning: Runner options not found at {runner_opts_path}. Disabling randomization.")
                 self.randomize_env = False

        # Determine Max Robots for State Space Padding
        if self.randomize_env:
            self.max_robots = max(self.runner_options["num_drones"])
            # Initial defaults (will be overwritten on first reset)
            self.num_robots = self.max_robots 
            self.active_robots = self.num_robots
        else:
            # If explicit max_robots is set (e.g. for inference with pretrained padded model), use it.
            # Otherwise default to num_robots.
            self.max_robots = self.parameters["agent"].get("max_robots", self.parameters["agent"]["num_robots"])
            self.num_robots = self.parameters["agent"]["num_robots"]
            self.active_robots = self.num_robots

        # Robot parameters
        self.start_safe_dist = self.parameters["agent"]["start_safe_dist"]
        
        # Override from Env Var if available (for Parallel execution)
        if os.getenv("TARGET_SPAWN_DISTANCE"):
            self.target_spawn_distance = float(os.getenv("TARGET_SPAWN_DISTANCE"))
        else:
            self.target_spawn_distance = self.parameters["agent"].get("target_spawn_distance", None)
        
        # Initialize Robots (Create MAX instances)
        self.robots = []
        for i in range(self.max_robots):
            self.robots.append(Robots(i))

        self.laser_map_size = self.parameters["agent"]["laser_map_size"]
        self.laser_map = None
        self.laser_map_buffers = [None] * self.max_robots # OPTIMIZATION: One buffer per robot
        self.trajectory_length = self.parameters["agent"]["trajectory_length"]
        self.all_rewards_episode = []
        
        if os.getenv("NUM_RANDOM_ROBOTS"):
             self.num_random_robots = int(os.getenv("NUM_RANDOM_ROBOTS"))
        else:
             self.num_random_robots = self.parameters["agent"]["num_random_robots"]

        # --- Map Override Logic ---
        # Ensure self.parameters["map"] reflects the actual map being used
        env_map_path = os.getenv("MAP_FILE_PATH")
        if env_map_path:
            if not os.path.exists(env_map_path):
                raise FileNotFoundError(f"CRITICAL ERROR: Map file not found at {env_map_path} provided by MAP_FILE_PATH env var.")
            
            self.parameters["map"]["map_path"] = env_map_path
            self.parameters["map"]["map_name"] = os.path.basename(env_map_path)
            print(f">>> ENVIRONMENT INITIALIZED WITH MAP: {self.parameters['map']['map_name']} (Obstacles: {self.num_random_robots})")
        else:
             print(f">>> ENVIRONMENT INITIALIZED WITH DEFAULT MAP: {self.parameters['map']['map_name']} (Obstacles: {self.num_random_robots})")
             
        self.robot_cells = 0.7
        self.safe_distance = self.parameters["agent"]["safe_distance"]
        
        # Max moving obstacles? 
        # If randomizing, we might need max obstacles too for arrays? 
        # But 'random_robots_positions' is a list, dynamic length is fine for internal logic.
        # However, if observation includes specific obstacle slots (it doesn't seems so, just laser map), it's fine.
        self.random_robots_positions = [np.zeros(2, dtype=np.int32) for _ in range(self.num_random_robots)]
        self.visible_random_robots = []
        self.collision_fix = {}
        self.collision_mov = {}
        for i in range(self.max_robots):
            self.collision_fix [i] = 0
            self.collision_mov [i] = 0
            
        self.initial_dist_to_target = {}

        self.n_goal_target = 0
        self.target_cell = 0.5
        self.path_len = 0
        self.total_step = 0
        
        # --- Interval Logging Accumulators ---
        self.log_goals = {i: 0 for i in range(self.max_robots)}
        self.log_coll_wall = {i: 0 for i in range(self.max_robots)}
        self.log_coll_rob = {i: 0 for i in range(self.max_robots)}
        self.log_rewards = {i: 0.0 for i in range(self.max_robots)}
        self.log_path_lens = {i: [] for i in range(self.max_robots)}
        # -------------------------------------

        # Render parameters
        self.visualization = self.parameters["visualization"]["visualization"]
        self.draw_agent = self.parameters["visualization"]["draw_agent"]
        self.draw_target = self.parameters["visualization"]["draw_target"]
        self.draw_trajectory = self.parameters["visualization"]["draw_trajectory"]
        self.visualization_text = self.parameters["visualization"]["text"]
        self.grid_lines = self.parameters["visualization"]["grid_lines"]
        self.inference = inference

        # Map variables
        if os.getenv("MAP_FILE_PATH"):
            self.map_file_path = os.getenv("MAP_FILE_PATH")
        else:
            self.map_file_path = self.parameters["map"]["map_file_path"]
            
        self.pix_square_size = self.parameters["map"]["pix_square_size"] 
        self.flip_map_horizontally = self.parameters["map"]["flip_map_horizontally"] 
        self.flip_map_vertically = self.parameters["map"]["flip_map_vertically"] 
        
        # Helper to load map
        self._load_map_image(self.map_file_path)

        # Training parameters
        if n_steps is not None:
            self.n_steps = n_steps
        else:
             self.n_steps = self.parameters["agent"].get("max_episode_steps", 60)

        self.current_step = 0
        self.next_print = self.n_steps
        self.all_paths_episode = []
        self.first_distance = 0.0
        if self.n_cells_x > self.n_cells_y: self.closest_distance = self.n_cells_x
        else: self.closest_distance = self.n_cells_y
        self.dqn = dqn
        self.ddpg = ddpg

        # Rewards
        self.collision_penalty = self.parameters["reward"]["collision"]
        self.walking = self.parameters["reward"]["walking"]
        self.goal_target_rw = self.parameters["reward"]["goal_target"]
        self.towards_goal = float(os.getenv("TOWARDS_GOAL", self.parameters["reward"]["towards_goal"])) # FIX: Allow Env Override
        self.repeated_pose = self.parameters["reward"]["repeated_pose"]
        self.distance_mobile = self.parameters["reward"]["distance_mobile"]
        self.collision_mobile = self.parameters["reward"]["collision_mobile"]
        self.living_penalty = float(os.getenv("LIVING_PENALTY", self.parameters["reward"].get("living_penalty", -0.05))) # FIX: Allow Env Override
        self.reward = 0.0

        # Action space setup (Use MAX robots)
        deltas = list(itertools.product([-1, 0, 1], repeat=3))
        # deltas.remove((0, 0, 0)) # Re-enabled 'Stay' action 
        self._action_to_direction = {i: np.array(d) for i, d in enumerate(deltas)}

        if self.dqn:
            self.action_space = spaces.Discrete(len(self._action_to_direction))
        elif self.ddpg:
            # DDPG single agent usually controls 1 robot. If we have multiple, logic in step needs adaptation (which we did partially).
            # But the Space must be fixed.
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        else:
            # MultiDiscrete for ALL possible robots
            self.action_space = spaces.MultiDiscrete([len(deltas)] * self.max_robots)
           
        # Observation space
        self.obs_laser_map = self.parameters["observation"]["laser_map"]
        self.obs_relative_position_target = self.parameters["observation"]["relative_position_target"]
        self.distance_goal_target = self.parameters["observation"]["distance_goal_target"]        
        self.observation_space = spaces.Dict({})

        if self.obs_laser_map:
            self.observation_space.spaces.update({
                f"laser_map_robot{i}": spaces.Box(
                    low=0, high=255, 
                    shape=(self.laser_map_size, self.laser_map_size, self.laser_map_size), 
                    dtype=np.uint8
                ) for i in range(self.max_robots)
            })
            
        if self.obs_relative_position_target:
            if self.n_cells_x > self.n_cells_y: highest = self.n_cells_x
            else: highest = self.n_cells_y    
            self.observation_space.spaces.update({
                f"relative_position_target{i}": spaces.Box(
                    low=-highest, high=highest, shape=(3,), dtype=np.float32
                ) for i in range(self.max_robots)
            })

        # Render setup
        if self.visualization:
            render_mode="human"
        else:
            render_mode=None
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.clock = None

        if self.render_mode == "human":
            pygame.init()
            self.clock = pygame.time.Clock()

        self._init_map()

        # NOTE: Robots initialized loop moved up
        # NOTE: Threading removed
        
    def _load_map_image(self, path):
        self.clean_canvas = pygame.image.load(path)
        self.canvas = self.clean_canvas.copy()
        self.window_width = self.canvas.get_width() 
        self.window_height = self.canvas.get_height() 
        self.n_cells_x = int(self.window_width / self.pix_square_size)
        self.n_cells_y = int(self.window_height / self.pix_square_size)
        self.occupied_cells = 1.0

    def _init_map(self):
        self.window_width = self.canvas.get_width()
        self.window_height = self.canvas.get_height()
        self.n_cells_z = self.parameters["map"].get("n_cells_z", 15)
        self.grid_matrix = np.zeros((self.n_cells_x, self.n_cells_y, self.n_cells_z), dtype=np.float32)
        wall_height = self.n_cells_z // 2

        for x in range(self.n_cells_x):
            for y in range(self.n_cells_y):
                found_obstacle = False
                for i in range(int(self.pix_square_size)):
                    if found_obstacle: break
                    for j in range(int(self.pix_square_size)):
                        pixel = self.canvas.get_at((int(i + x * self.pix_square_size), int(j + y * self.pix_square_size)))
                        if (pixel[0] != 255) or (pixel[1] != 255) or (pixel[2] != 255):
                            x_pos = self.n_cells_x - 1 - x if self.flip_map_horizontally else x
                            y_pos = self.n_cells_y - 1 - y if self.flip_map_vertically else y
                            
                            limit_bottom = self.n_cells_z - wall_height
                            for z in range(limit_bottom):
                                self.grid_matrix[x_pos][y_pos][z] = self.occupied_cells
                            
                            # Stalactites (Ceiling obstacles)
                            for z in range(self.n_cells_z - wall_height, self.n_cells_z):
                                self.grid_matrix[x_pos][y_pos][z] = self.occupied_cells
                            
                            found_obstacle = True
                            break
        
        # OPTIMIZATION: Cache static walls data once to avoid np.argwhere every frame
        walls_indices = np.argwhere(self.grid_matrix == self.occupied_cells)
        self.cached_walls_data = walls_indices.tolist()

    def get_laser_map(self, robot_id):
        robot_pos = self.robots[robot_id].agent_global_position.astype(int)
        half = self.laser_map_size // 2
        x_start = robot_pos[0] - half; x_end = x_start + self.laser_map_size
        y_start = robot_pos[1] - half; y_end = y_start + self.laser_map_size
        z_start = robot_pos[2] - half; z_end = z_start + self.laser_map_size

        # OPTIMIZATION: Use pre-allocated buffer for this robot
        if self.laser_map_buffers[robot_id] is None:
             self.laser_map_buffers[robot_id] = np.full((self.laser_map_size, self.laser_map_size, self.laser_map_size), self.occupied_cells * 255, dtype=np.uint8)
        else:
             self.laser_map_buffers[robot_id].fill(int(self.occupied_cells * 255))
        
        self.laser_map = self.laser_map_buffers[robot_id] # Reference

        src_x_start = max(0, x_start); src_x_end = min(self.n_cells_x, x_end)
        src_y_start = max(0, y_start); src_y_end = min(self.n_cells_y, y_end)
        src_z_start = max(0, z_start); src_z_end = min(self.n_cells_z, z_end)

        dst_x_start = src_x_start - x_start; dst_x_end = dst_x_start + (src_x_end - src_x_start)
        dst_y_start = src_y_start - y_start; dst_y_end = dst_y_start + (src_y_end - src_y_start)
        dst_z_start = src_z_start - z_start; dst_z_end = dst_z_start + (src_z_end - src_z_start)

        if (dst_x_end > dst_x_start) and (dst_y_end > dst_y_start) and (dst_z_end > dst_z_start):
            self.laser_map[dst_x_start:dst_x_end, dst_y_start:dst_y_end, dst_z_start:dst_z_end] = \
                (self.grid_matrix[src_x_start:src_x_end, src_y_start:src_y_end, src_z_start:src_z_end] * 255).astype(np.uint8)

        for obs_pos in self.random_robots_positions:
            ox, oy, oz = obs_pos.astype(int)
            if (x_start <= ox < x_end) and (y_start <= oy < y_end) and (z_start <= oz < z_end):
                lx = ox - x_start; ly = oy - y_start; lz = oz - z_start
                self.laser_map[lx, ly, lz] = int(self.robot_cells * 255)

        tx, ty, tz = self.target_position.astype(int)
        if (x_start <= tx < x_end) and (y_start <= ty < y_end) and (z_start <= tz < z_end):
            lx = tx - x_start; ly = ty - y_start; lz = tz - z_start
            self.laser_map[lx, ly, lz] = int(self.target_cell * 255)

        return self.laser_map

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None: self.np_random, seed = gym.utils.seeding.np_random(seed)
        
        # --- Randomization Logic ---
        if self.randomize_env and self.option_combinations:
            # Pick a random configuration
            dist, obs_count, drones, map_path = random.choice(self.option_combinations)
            
            # Update Active Configuration
            self.target_spawn_distance = dist
            self.num_random_robots = obs_count
            self.num_robots = drones # This sets 'active' robots for physics loop
            
            # Map switching
            if map_path != self.map_file_path:
                self.map_file_path = map_path
                self._load_map_image(self.map_file_path)
                self._init_map()
                if self.render_mode == "human":
                    self.canvas = self.clean_canvas.copy()

            # Update moving obstacles count
            # Ensure we have enough slots in random_robots_positions
            # (We init with initial num_random_robots which might be small)
            current_len = len(self.random_robots_positions)
            if self.num_random_robots > current_len:
                # Add more
                for _ in range(self.num_random_robots - current_len):
                    self.random_robots_positions.append(np.zeros(3, dtype=np.int32))
            elif self.num_random_robots < current_len:
                # Truncate (actually just use subset in loops, but resizing list is cleaner)
                self.random_robots_positions = self.random_robots_positions[:self.num_random_robots]

        # ---------------------------

        if self.render_mode == "human": self.canvas = self.clean_canvas.copy()
        
        self.reward = 0.0
        if self.n_cells_x > self.n_cells_y: self.closest_distance = self.n_cells_x
        else: self.closest_distance = self.n_cells_y   
        self.first_distance = 0.0
        self.current_step = 0
        self.path_len = 0

        self.n_goal_target = 0
        
        # Reset collisions for MAX robots to be safe
        self.collision_fix = {i: 0 for i in range(self.max_robots)}
        self.collision_mov = {i: 0 for i in range(self.max_robots)}
        
        # Reset ALL robots (even inactive ones, to be clean)
        for robo in self.robots: robo.reset()
     
        repeating = True
        self.target_position = np.zeros(3, dtype=np.int32)
        while repeating:
            repeating = False
            x = np.random.randint(self.start_safe_dist, self.n_cells_x - self.start_safe_dist)
            y = np.random.randint(self.start_safe_dist, self.n_cells_y - self.start_safe_dist)
            z = np.random.randint(0, self.n_cells_z)
            self.target_position = np.array([x, y, z], dtype=np.int32)
            if self.grid_matrix[x, y, z] == self.occupied_cells: repeating = True

        taken_positions = []
        self.initial_dist_to_target = {} # Reset
        
        # Spawn ACTIVE robots
        for i in range(self.num_robots):
            repeating = True
            curr_position = np.zeros(3, dtype=np.int32)
            
            attempts = 0 # Segurança contra loop infinito se não achar posição
            
            while repeating:
                repeating = False
                
                # --- NOVO: Lógica de Spawn com Distância Controlada ---
                if self.target_spawn_distance is not None:
                     # Tenta spawnar numa 'casca' ao redor do target
                     # Como é 3D, escolhemos um vetor aleatório direcional e multiplicamos pela distância
                    
                    found_good_spot = False
                    
                    # Tentamos 100 vezes achar um ponto válido na distancia correta
                    # Se não conseguir (ex: target perto da parede), fallback pro random normal
                    for _ in range(100):
                        # Ponto aleatório na esfera unitaria (aproximado)
                        # Geramos r, theta, phi
                        r = self.target_spawn_distance + np.random.uniform(-1.0, 1.0) # Distância com tolerância
                        if r < 1: r = 1
                        
                        theta = np.random.uniform(0, 2*np.pi)
                        phi = np.random.uniform(0, np.pi)
                        
                        dx = r * np.sin(phi) * np.cos(theta)
                        dy = r * np.sin(phi) * np.sin(theta)
                        dz = r * np.cos(phi)
                        
                        spawn_x = int(self.target_position[0] + dx)
                        spawn_y = int(self.target_position[1] + dy)
                        spawn_z = int(self.target_position[2] + dz)
                        
                        # Verifica bounds respeitando start_safe_dist para evitar paredes de borda
                        if (self.start_safe_dist <= spawn_x < self.n_cells_x - self.start_safe_dist) and \
                           (self.start_safe_dist <= spawn_y < self.n_cells_y - self.start_safe_dist) and \
                           (0 <= spawn_z < self.n_cells_z):
                             x, y, z = spawn_x, spawn_y, spawn_z
                             found_good_spot = True
                             break
                    
                    if not found_good_spot:
                        # Fallback
                        x = np.random.randint(self.start_safe_dist, self.n_cells_x - self.start_safe_dist)
                        y = np.random.randint(self.start_safe_dist, self.n_cells_y - self.start_safe_dist)
                        z = np.random.randint(0, self.n_cells_z)
                else:
                    x = np.random.randint(self.start_safe_dist, self.n_cells_x - self.start_safe_dist)
                    y = np.random.randint(self.start_safe_dist, self.n_cells_y - self.start_safe_dist)
                    z = np.random.randint(0, self.n_cells_z)
                # -----------------------------------------------------

                curr_position = np.array([x, y, z], dtype=np.int32)
                
                if self.grid_matrix[x, y, z] == self.occupied_cells: repeating = True; continue
                if np.array_equal(curr_position, self.target_position): repeating = True; continue
                for pos in taken_positions:
                    if np.array_equal(curr_position, pos): repeating = True; break
                
                attempts += 1
                if attempts > 1000: # Se travar, reseta tudo e tenta de novo (raro)
                     return self.reset(seed)

            taken_positions.append(curr_position)
            self.robots[i].set_agent_initial_global_position(taken_positions[i])
            self.robots[i].set_agent_global_position(taken_positions[i])
            
            # Salva distancia inicial real
            dist = np.linalg.norm(self.robots[i].agent_global_position - self.target_position)
            self.initial_dist_to_target[i] = dist


        self.last_distance = {}
        for i in range(self.num_robots):
            dist = np.linalg.norm(self.robots[i].agent_global_position - self.target_position)
            self.last_distance[i] = dist

        self.random_robots_positions = []
        for i in range(self.num_random_robots):
            repeating = True
            curr_position = np.zeros(3, dtype=np.int32)
            while repeating:
                repeating = False
                if self.target_spawn_distance is not None:
                     # Spawn near target to ensure interaction
                     r = self.target_spawn_distance * 2 + 5 # Margin (More space)
                     x_min = max(0, self.target_position[0] - int(r))
                     x_max = min(self.n_cells_x, self.target_position[0] + int(r))
                     y_min = max(0, self.target_position[1] - int(r))
                     y_max = min(self.n_cells_y, self.target_position[1] + int(r))
                     
                     x = np.random.randint(x_min, x_max) if x_max > x_min else x_min
                     y = np.random.randint(y_min, y_max) if y_max > y_min else y_min
                     z = np.random.randint(0, self.n_cells_z)
                else:
                    x = np.random.randint(0, self.n_cells_x)
                    y = np.random.randint(0, self.n_cells_y)
                    z = np.random.randint(0, self.n_cells_z)
                curr_position = np.array([x, y, z], dtype=np.int32)
                if self.grid_matrix[x, y, z] == self.occupied_cells: repeating = True; continue
                if np.array_equal(curr_position, self.target_position): repeating = True; continue
                if any(np.array_equal(curr_position, pos) for pos in taken_positions): repeating = True; continue
                if any(np.array_equal(curr_position, pos) for pos in self.random_robots_positions): repeating = True; continue
            self.random_robots_positions.append(curr_position)

        if self.render_mode == "human":
            self._render_frame(reset=True)

        return self.get_observations(), self.get_info()

    def step(self, action):
        self.current_step += 1 
        self.path_len += 1           
        self.total_step += 1   


        add_pos = [] 
        
        # --- LÓGICA DE MOVIMENTO CORRIGIDA (Threshold + Multi-Robot DQN Fix) ---
        
        # Se for DQN, ele envia apenas UM inteiro (ação)
        # Se tivermos > 1 robô, o DQN atual (SingleAgentEnv) não foi feito pra MultiAgent puro.
        # Correção: Aplicamos a ação do DQN no Robot 0 e "Paramos" (ou movemos aleatorio?) os outros.
        # Vamos assumir que os outros ficam parados (ação -1 ou None)
        
        dqn_action_for_r0 = None
        if self.dqn:
             # Robustly extract integer action, handling scalars, 0-d arrays, and 1-element arrays
             try:
                 dqn_action_for_r0 = int(np.array(action).item())
             except (ValueError, TypeError):
                 # Fail-safe (unlikely to reach if action is from SB3)
                 dqn_action_for_r0 = int(action[0]) if hasattr(action, '__getitem__') else 0

        for i in range(self.num_robots):
            direction = np.zeros(3, dtype=np.int32)

            if self.ddpg:
                raw_action = np.array(action).flatten()
                # Para ddpg single agent, assume-se que controla Robot 0
                # Robot > 0 fica parado
                if i == 0 and len(raw_action) >= 3:
                    ax, ay, az = raw_action[0], raw_action[1], raw_action[2]
                    dx = 1 if ax > 0.05 else (-1 if ax < -0.05 else 0)
                    dy = 1 if ay > 0.05 else (-1 if ay < -0.05 else 0)
                    dz = 1 if az > 0.15 else (-1 if az < -0.15 else 0)
                    direction = np.array([dx, dy, dz], dtype=np.int32)
                else:
                    direction = np.zeros(3, dtype=np.int32)
                
            elif self.dqn:
                if i == 0:
                     direction = self._action_to_direction[dqn_action_for_r0]
                else:
                    # Robôs extras no modo DQN ficam parados
                     direction = np.zeros(3, dtype=np.int32)
            else:
                # PPO / A*: Recebe lista de ações, uma pra cada robô (MultiDiscrete)
                actions = np.array(action).flatten().astype(int).tolist()
                if i < len(actions):
                    action_item = actions[i]
                    direction = self._action_to_direction[action_item]
                else:
                    direction = np.zeros(3, dtype=np.int32)

            # Executa o movimento 3D
            curr_pos = self.robots[i].move(direction, self.n_cells_x, self.n_cells_y, self.n_cells_z)
            add_pos.append(curr_pos)
            self.robots[i].update_trajectory(self.trajectory_length, add_pos[i])

        for i in range(self.num_random_robots):
            dx = np.random.choice([-1, 0, 1]); dy = np.random.choice([-1, 0, 1]); dz = np.random.choice([-1, 0, 1])
            current_pos = self.random_robots_positions[i]
            new_x = np.clip(current_pos[0] + dx, 0, self.n_cells_x - 1)
            new_y = np.clip(current_pos[1] + dy, 0, self.n_cells_y - 1)
            new_z = np.clip(current_pos[2] + dz, 0, self.n_cells_z - 1)
            if self.grid_matrix[new_x, new_y, new_z] != self.occupied_cells:
                self.random_robots_positions[i] = np.array([new_x, new_y, new_z], dtype=np.int32)

        self.visible_random_robots = {}
        for i in range(self.num_robots):
            robot_pos = self.robots[i].agent_global_position.astype(int)
            half = self.laser_map_size // 2
            x_start = robot_pos[0] - half; y_start = robot_pos[1] - half; z_start = robot_pos[2] - half
            x_end = x_start + self.laser_map_size; y_end = y_start + self.laser_map_size; z_end = z_start + self.laser_map_size
            visibles = []
            for obs_pos in self.random_robots_positions:
                ox, oy, oz = obs_pos.astype(int)
                if (x_start <= ox < x_end) and (y_start <= oy < y_end) and (z_start <= oz < z_end):
                    visibles.append(obs_pos.copy())
            self.visible_random_robots[i] = visibles

        terminated = False; truncated = False 
        
        # FIX 33: Memory Safeguard
        # If the runner (callback) forgets to call get_interval_stats(), these lists grow infinitely.
        # We force a clear if they get too big to prevent linear slowdown.
        if len(self.log_path_lens[0]) > 5000:
            self.get_interval_stats() # Clears the lists

        # --- UNIFIED COLLISION & GOAL LOGIC ---
        # We iterate robots and check conditions in priority order:
        # 1. Wall Collision (Most critical)
        # 2. Robot-Robot Collision
        # 3. Mobile Obstacle Collision
        # 4. Goal Reached
        
        # Pre-calculate counts for Robot-Robot collision
        positions_list = [tuple(pos.tolist()) for pos in add_pos]
        pos_counts = Counter(positions_list)

        for i in range(self.num_robots):
            # If episode already terminated by another robot (in shared mission), skip or break?
            # For now, if any robot terminates, the episode ends.
            if terminated: break

            # 1. Wall Collision
            _x, _y, _z = map(int, add_pos[i])  
            if self.grid_matrix[_x, _y, _z] == self.occupied_cells:
                if len(self.robots[i].trajectory) >= 1: self.robots[i].trajectory.pop() 
                if len(self.robots[i].trajectory) >= 1: self.robots[i].set_agent_global_position(np.array(self.robots[i].trajectory[-1], dtype=np.float32))
                self.reward += self.collision_penalty; self.collision_fix[i] += 1
                self.log_coll_wall[i] += 1
                self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                self.all_paths_episode.append(self.path_len); self.all_rewards_episode.append(self.reward)
                self.log_path_lens[i].append(self.path_len); self.log_rewards[i] += self.reward
                self.path_len = 0; terminated = True
                continue # Skip other checks for this robot

            # 2. Robot-Robot Collision (Self-collision or with others)
            if self.num_robots > 1 and pos_counts[positions_list[i]] > 1:
                self.reward += self.collision_penalty; self.collision_mov[i] += 1
                self.log_coll_rob[i] += 1 
                self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                self.all_paths_episode.append(self.path_len); self.all_rewards_episode.append(self.reward)
                self.log_path_lens[i].append(self.path_len); self.log_rewards[i] += self.reward
                self.path_len = 0; terminated = True
                continue

            # 3. Mobile Obstacle Collision
            hit_mobile = False
            for obs_pos in self.random_robots_positions:
                if np.array_equal(obs_pos, [int(_x), int(_y), int(_z)]):
                    self.reward += self.collision_mobile; self.collision_mov[i] += 1
                    self.log_coll_rob[i] += 1
                    self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                    self.all_paths_episode.append(self.path_len); self.all_rewards_episode.append(self.reward)
                    self.log_path_lens[i].append(self.path_len); self.log_rewards[i] += self.reward
                    self.path_len = 0; terminated = True; hit_mobile = True
                    break
            if hit_mobile: continue

            # 4. Goal Check (Only if no collision occurred)
            # Use current position (which matches add_pos[i] since no wall collision)
            # Actually use robots[i].agent_global_position which was updated in move()
            relative_position = self.target_position - self.robots[i].agent_global_position 
            abs_position = np.abs(relative_position)
            if (abs_position[0] < self.distance_goal_target and abs_position[1] < self.distance_goal_target and abs_position[2] < self.distance_goal_target):
                self.reward += 100.0 # Force High Reward
                self.n_goal_target += 1
                self.log_goals[i] += 1
                self.robots[i].update_goal_target()
                self.all_paths_episode.append(self.path_len); self.all_rewards_episode.append(self.reward)
                self.log_path_lens[i].append(self.path_len); self.log_rewards[i] += self.reward
                self.path_len = 0; terminated = True
                continue



            # -------------------------------------------------------
            # If we are here, NO termination happened for this robot.
            # Apply Shaping Reward
            
            # Movement/Shape Reward (Simplified)
            # Only reward actual progress, penalize stagnation lightly
            distance = np.linalg.norm(abs_position.astype(np.float32))
            if self.first_distance == 0.0: self.first_distance = distance
            
            # Reward for getting closer (Dense Reward)
            # Scale: 1 unit closer = +self.towards_goal point. 
            diff = self.last_distance[i] - distance
            multiplier = self.towards_goal if self.towards_goal != 0 else 1.0
            self.reward += diff * multiplier 
            
            self.last_distance[i] = distance
 
        if self.current_step >= self.n_steps:
             truncated = True
             # Log Timeout as a valid episode for denominator count
             # Since it's a timeout, we append current path len and rewards
             for i in range(self.num_robots):
                 self.log_path_lens[i].append(self.path_len)
                 # Note: self.reward accumulator is already up to date
                 self.log_rewards[i] += self.reward 
                 self.all_paths_episode.append(self.path_len)
                 self.all_rewards_episode.append(self.reward)
                 
             self.path_len = 0

        # 3. Living Penalty (Force speed)
        if not terminated and not truncated:
            self.reward += self.living_penalty # FIX: Stronger penalty (-1.0) to force efficiency.

        if self.all_rewards_episode:
            if isinstance(self.all_rewards_episode, list): rewards_array = np.array(self.all_rewards_episode, dtype=np.float32)
            else: rewards_array = self.all_rewards_episode
            mean_reward = float(np.mean(rewards_array))
        else: mean_reward = 0.0

        self.robots[0].update_rewards(self.reward, mean_reward)

        if self.total_step >= self.next_print: 
            self.next_print = self.total_step + self.n_steps

            if isinstance(self.all_paths_episode, list): values = np.array(self.all_paths_episode, dtype=np.float32)
            else: values = self.all_paths_episode
            mean_path_len = float(np.mean(values))
            for robo in self.robots:
                robo.update_path_len(mean_path_len)
            self.all_paths_episode = []; self.all_rewards_episode = []
            
        # Chama a visualização padrão (que por padrão usa reset=False, o que está correto para um step)
        if self.render_mode == "human": 
            self._render_frame()
        
        #if self.total_step % 10000 == 0: gc.collect() # OPTIMIZATION: Removed manual GC. handled by Python.
        return self.get_observations(), float(self.reward), terminated, truncated, self.get_info()

    def get_info(self):
        info = {}
        for i in range(self.max_robots):
             # Obtem info base
            r_info = self.robots[i].get_information() if i < self.num_robots else {}
            
            # Adiciona stats extras pedidos
            r_info["initial_dist_to_target"] = self.initial_dist_to_target.get(i, 0.0)
            r_info["num_mobile_obstacles"] = self.num_random_robots
            r_info["active"] = (i < self.num_robots)
            
            info[i] = r_info
        return info
    
    def get_observations(self):
        observations = {}
        for i in range(self.max_robots):
            is_active = i < self.num_robots
            
            if self.obs_laser_map: 
                if is_active:
                     observations[f"laser_map_robot{i}"] = self.get_laser_map(i)
                else:
                     # Padding with zeros (empty map) or occupied?
                     # Zeros = Empty. Occupied = 1.0. 
                     # Let's return Zeros (empty space) to minimize network activation, 
                     # OR return same shape.
                     observations[f"laser_map_robot{i}"] = np.zeros(
                         (self.laser_map_size, self.laser_map_size, self.laser_map_size), 
                         dtype=np.uint8
                     )

            if self.obs_relative_position_target:
                if is_active:
                    relative_position = self.target_position - self.robots[i].agent_global_position
                    observations[f"relative_position_target{i}"] = relative_position.astype(np.float32)
                else:
                    observations[f"relative_position_target{i}"] = np.zeros(3, dtype=np.float32)
                    
        return observations

    def render(self):
        if self.render_mode == "rgb_array": return self._render_frame()

    def _render_frame(self, reset=False):
        global GLOBAL_frame_data # <--- USA A VARIAVEL GLOBAL AGORA

        robots_data = []
        for i, robot in enumerate(self.robots):
            pos = robot.agent_global_position
            robots_data.append({"id": i, "position": [float(pos[0]), float(pos[1]), float(pos[2])] })

        obstacles_data = []
        for pos in self.random_robots_positions:
            obstacles_data.append([float(pos[0]), float(pos[1]), float(pos[2])])

        target_data = [float(self.target_position[0]), float(self.target_position[1]), float(self.target_position[2])]

        target_data = [float(self.target_position[0]), float(self.target_position[1]), float(self.target_position[2])]

        # OPTIMIZATION: Use cached walls data (Zero allocation/computation per frame)
        # walls_indices = np.argwhere(self.grid_matrix == self.occupied_cells) # REMOVED
        walls_data = self.cached_walls_data 

        # Atualiza a global em vez da local
        GLOBAL_frame_data = {
            "robots": robots_data,
            "obstacles": obstacles_data,
            "walls": walls_data,
            "target": target_data
        }

        # OPTIMIZATION: Process Pygame event queue to prevent "Not Responding" / Memory accumulation
        if self.render_mode == "human":
            pygame.event.pump()

        if self.clock is not None:
            self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.render_mode == "human": pygame.quit()
        super().close()

    def get_interval_stats(self):
        """
        Returns accumulated stats since the last call and resets them.
        Used for accurate logging of events that happen between log intervals.
        """
        stats = {
            'goals': self.log_goals.copy(),
            'wall_collision': self.log_coll_wall.copy(),
            'robots_collision': self.log_coll_rob.copy(),
            'rewards_sum': self.log_rewards.copy(),
            'path_len_mean': {},
            'reward_mean': {},
            'episodes': {}
        }

        # Calculate mean path length and reward for completed episodes
        for i in range(self.max_robots):
            # Using get() to be safe if keys missing (though they shouldn't be with fix)
            vals = self.log_path_lens.get(i, [])
            count = len(vals)
            stats['episodes'][i] = count
            if count > 0:
                stats['path_len_mean'][i] = float(np.mean(vals))
                stats['reward_mean'][i] = float(self.log_rewards.get(i, 0.0) / count)
            else:
                stats['path_len_mean'][i] = 0.0 
                stats['reward_mean'][i] = 0.0

        # Reset accumulators with MAX ROBOTS to cover future permutations
        self.log_goals = {i: 0 for i in range(self.max_robots)}
        self.log_coll_wall = {i: 0 for i in range(self.max_robots)}
        self.log_coll_rob = {i: 0 for i in range(self.max_robots)}
        self.log_rewards = {i: 0.0 for i in range(self.max_robots)}
        self.log_path_lens = {i: [] for i in range(self.max_robots)}

        return stats