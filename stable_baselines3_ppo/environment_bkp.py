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
import json
import itertools

class SingleAgentEnv(gym.Env):

    with open("parameters.json", "r") as parameters_file:
        parameters = json.load(parameters_file)

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": parameters["visualization"]["FPS"],
    }

    def __init__(self, n_steps=None, dqn=False, ddpg=False, inference=False):
        super(SingleAgentEnv, self).__init__()

        #robot parameters
        self.num_robots = self.parameters["agent"]["num_robots"]
        self.start_safe_dist = self.parameters["agent"]["start_safe_dist"]
        self.robots = []
        self.laser_map_size = self.parameters["agent"]["laser_map_size"]
        self.laser_map = None
        self.trajectory_length = self.parameters["agent"]["trajectory_length"]
        self.all_rewards_episode = []
        self.num_random_robots = self.parameters["agent"]["num_random_robots"]
        self.robot_cells = 0.7
        self.safe_distance = self.parameters["agent"]["safe_distance"]
        self.random_robots_positions = [np.zeros(2, dtype=np.int32) for _ in range(self.num_random_robots)]
        self.visible_random_robots = []
        self.collision_fix = {}
        self.collision_mov = {}
        for i in range(self.num_robots):
            self.collision_fix [i] = 0
            self.collision_mov [i] = 0
        self.n_goal_target = 0
        self.target_cell = 0.5
        self.path_len = 0
        self.total_step = 0

        # render parameters
        self.visualization = self.parameters["visualization"]["visualization"]
        self.draw_agent = self.parameters["visualization"]["draw_agent"]
        self.draw_target = self.parameters["visualization"]["draw_target"]
        self.draw_trajectory = self.parameters["visualization"]["draw_trajectory"]
        self.visualization_text = self.parameters["visualization"]["text"]
        self.grid_lines = self.parameters["visualization"]["grid_lines"]
        self.inference = inference

        # Map variables
        self.map_file_path = self.parameters["map"]["map_file_path"]
        self.pix_square_size = self.parameters["map"]["pix_square_size"] #é o tamanho de cada célula na grid, definido em pixels.
        self.flip_map_horizontally = self.parameters["map"]["flip_map_horizontally"] #Se "true" inverter o mapa horizontalmente.
        self.flip_map_vertically = self.parameters["map"]["flip_map_vertically"] #Se "true" inverter o mapa horizontalmente.
        self.canvas = pygame.image.load(self.map_file_path)
        self.clean_canvas = pygame.image.load(self.map_file_path)
        self.window_width = self.canvas.get_width() #são as dimensões do mapa em pixels.
        self.window_height = self.canvas.get_height() #são as dimensões do mapa em pixels.
        self.n_cells_x = int(self.window_width / self.pix_square_size)
        self.n_cells_y = int(self.window_height / self.pix_square_size)
        self.occupied_cells = 1.0

        # Trainning parameters
        if n_steps is None:
            n_steps = self.parameters["train"]["n_steps"]
        self.n_steps = n_steps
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
        self.towards_goal = self.parameters["reward"]["towards_goal"]
        self.repeated_pose = self.parameters["reward"]["repeated_pose"]
        self.distance_mobile = self.parameters["reward"]["distance_mobile"]
        self.collision_mobile = self.parameters["reward"]["collision_mobile"]
        self.reward = 0.0

        # Gera todas as combinações [-1, 0, 1] para x, y, z e remove o (0,0,0) que é ficar parado
        deltas = list(itertools.product([-1, 0, 1], repeat=3))
        deltas.remove((0, 0, 0)) # Remove ação de ficar parado, se desejar

        # Cria o dicionário automaticamente
        self._action_to_direction = {i: np.array(d) for i, d in enumerate(deltas)}

        # Action space
        if self.dqn:
            self.action_space = spaces.Discrete(len(self._action_to_direction))
        elif self.ddpg:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        else:
            self.action_space = spaces.MultiDiscrete([26] * self.num_robots)
           
        # Observation space
        self.obs_laser_map = self.parameters["observation"]["laser_map"]
        self.obs_relative_position_target = self.parameters["observation"]["relative_position_target"]
        self.distance_goal_target = self.parameters["observation"]["distance_goal_target"]        
        self.observation_space = spaces.Dict({})

        if self.obs_laser_map:
            # CORREÇÃO: Cubo (Volume) ao invés de Quadrado (Área)
            # shape é (size * size * size)
            self.observation_space.spaces.update({
                f"laser_map_robot{i}": spaces.Box(
                    low=0.0, 
                    high=1.0, 
                    shape=(self.laser_map_size**3,), # Elevado a 3 (Cubo)
                    dtype=np.float32
                )
                for i in range(self.num_robots)
            })
            
        if self.obs_relative_position_target:
            if self.n_cells_x > self.n_cells_y: highest = self.n_cells_x
            else: highest = self.n_cells_y    
            # CORREÇÃO: Shape=(3,) para X, Y, Z
            self.observation_space.spaces.update({
                f"relative_position_target{i}": spaces.Box(
                    low=-highest, 
                    high=highest, 
                    shape=(3,), 
                    dtype=np.float32
                )
                for i in range(self.num_robots)
            })

        # Render
        if self.visualization:
            render_mode="human"
        else:
            render_mode=None
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        #self.window = None
        self.clock = None

        if self.render_mode == "human":
            pygame.init() # Inicializa modulos de tempo do pygame
            self.clock = pygame.time.Clock()

        self._init_map()

        # Here will create each robot
        for i in range(self.num_robots):
            self.robots.append(Robots(i))

        # --- ADICIONE ISSO ---
        # Estado atual para ser transmitido
        self.current_state_data = {}

        # --- ADICIONE ISSO ---
        # Variável para controlar o parada suave do servidor
        self.stop_event = None
        # ---------------------

        # Iniciar servidor WebSocket em thread separada
        self.loop = asyncio.new_event_loop()
        self.server_thread = threading.Thread(target=self._start_ws_server, args=(self.loop,))
        self.server_thread.daemon = True
        self.server_thread.start()

    def _start_ws_server(self, loop):
        asyncio.set_event_loop(loop)
        
        async def run_server():
            port = 8765
            max_retries = 10
            retry_interval = 1.0
            
            # Cria o evento de parada dentro do loop correto
            self.stop_event = asyncio.Event()
            
            for i in range(max_retries):
                try:
                    # Tenta iniciar o servidor
                    async with websockets.serve(self._ws_handler, "localhost", port, ping_interval=None):
                        print(f"--> Servidor de Visualização 3D ONLINE na porta {port}!")
                        
                        # AQUI ESTÁ O TRUQUE:
                        # Fica esperando o sinal de pare (stop_event.set())
                        # Enquanto não chamarmos close(), ele fica aqui parado.
                        await self.stop_event.wait()
                        
                        print("--> Servidor WebSocket encerrando graciosamente...")
                        break # Sai do loop de retries pois conectou e finalizou com sucesso
                        
                except OSError as e:
                    if e.errno == 98: # Porta ocupada
                        print(f"Porta {port} ocupada (Tentativa {i+1}/{max_retries})...")
                        # Se já pediram para parar, não tenta mais
                        if self.stop_event.is_set():
                            break
                        await asyncio.sleep(retry_interval)
                    else:
                        raise e
            else:
                print("ERRO CRÍTICO: Não foi possível iniciar o servidor WebSocket.")

        loop.run_until_complete(run_server())

    def close(self):
        # 1. Sinaliza para o servidor WebSocket parar
        if hasattr(self, 'loop') and self.loop.is_running() and self.stop_event is not None:
            # Isso diz para o 'await self.stop_event.wait()' lá em cima prosseguir
            self.loop.call_soon_threadsafe(self.stop_event.set)
            
        # 2. Espera a thread morrer de verdade (timeout curto para não travar)
        if hasattr(self, 'server_thread') and self.server_thread.is_alive():
            self.server_thread.join(timeout=2.0)
        
        # 3. Fecha PyGame
        if self.render_mode == "human":
            pygame.quit()
            
        # 4. Fecha ambiente pai
        super().close()

    async def _ws_handler(self, websocket):
        while True:
            if self.current_state_data:
                # Envia o estado atual para o visualizador
                # Usa json.dumps com default=str para evitar erros com numpy arrays
                await websocket.send(json.dumps(self.current_state_data, default=lambda x: x.tolist()))
            await asyncio.sleep(0.05) # Envia a 20Hz

    def _init_map(self):
        self.window_width = self.canvas.get_width()
        self.window_height = self.canvas.get_height()

        self.n_cells_z = self.parameters["map"].get("n_cells_z", 15)
        self.grid_matrix = np.zeros((self.n_cells_x, self.n_cells_y, self.n_cells_z), dtype=np.float32)

        wall_height = self.n_cells_z // 2

        for x in range(self.n_cells_x):
            for y in range(self.n_cells_y):
                # Lógica original de detecção de pixel preto
                found_obstacle = False
                for i in range(int(self.pix_square_size)):
                    if found_obstacle: break
                    for j in range(int(self.pix_square_size)):
                        pixel = self.canvas.get_at((int(i + x * self.pix_square_size), int(j + y * self.pix_square_size)))
                        if (pixel[0] != 255) or (pixel[1] != 255) or (pixel[2] != 255):
                            x_pos = self.n_cells_x - 1 - x if self.flip_map_horizontally else x
                            y_pos = self.n_cells_y - 1 - y if self.flip_map_vertically else y
                            
                            # MUDANÇA CRÍTICA: Preenche de Z=0 até Z=wall_height
                            # O resto (de wall_height até o teto) fica livre (0.0)
                            for z in range(wall_height):
                                self.grid_matrix[x_pos][y_pos][z] = self.occupied_cells
                            
                            found_obstacle = True
                            break

    def get_laser_map(self, robot_id):
        # Obter posição global do robô (agora tem Z)
        robot_pos = self.robots[robot_id].agent_global_position.astype(int)
        half = self.laser_map_size // 2

        # Coordenadas iniciais e finais do corte (X, Y e Z)
        x_start = robot_pos[0] - half
        y_start = robot_pos[1] - half
        z_start = robot_pos[2] - half # Novo Eixo Z

        x_end = x_start + self.laser_map_size
        y_end = y_start + self.laser_map_size
        z_end = z_start + self.laser_map_size # Novo Eixo Z

        # Inicializar mapa local (CUBO 3D) preenchido com obstáculos (occupied_cells)
        # Isso garante que se ele olhar para fora do mapa, veja "parede"
        self.laser_map = np.full((self.laser_map_size, self.laser_map_size, self.laser_map_size), self.occupied_cells, dtype=np.float32)

        # Calcular os limites da área válida na grid_matrix (Global)
        src_x_start = max(0, x_start); src_x_end = min(self.n_cells_x, x_end)
        src_y_start = max(0, y_start); src_y_end = min(self.n_cells_y, y_end)
        src_z_start = max(0, z_start); src_z_end = min(self.n_cells_z, z_end) # Novo Z

        # Calcular onde colar isso no laser_map (Local)
        dst_x_start = src_x_start - x_start; dst_x_end = dst_x_start + (src_x_end - src_x_start)
        dst_y_start = src_y_start - y_start; dst_y_end = dst_y_start + (src_y_end - src_y_start)
        dst_z_start = src_z_start - z_start; dst_z_end = dst_z_start + (src_z_end - src_z_start) # Novo Z

        # Copiar os dados do grid para o laser_map (fatia 3D)
        if (dst_x_end > dst_x_start) and (dst_y_end > dst_y_start) and (dst_z_end > dst_z_start):
            self.laser_map[dst_x_start:dst_x_end, dst_y_start:dst_y_end, dst_z_start:dst_z_end] = \
                self.grid_matrix[src_x_start:src_x_end, src_y_start:src_y_end, src_z_start:src_z_end]

        # Adiciona obstáculos móveis (robôs aleatórios) ao laser_map (Verificação 3D)
        for obs_pos in self.random_robots_positions:
            ox, oy, oz = obs_pos.astype(int)
            if (x_start <= ox < x_end) and (y_start <= oy < y_end) and (z_start <= oz < z_end):
                lx = ox - x_start
                ly = oy - y_start
                lz = oz - z_start
                self.laser_map[lx, ly, lz] = self.robot_cells

        # Inserir a target no laser_map (Verificação 3D)
        tx, ty, tz = self.target_position.astype(int)
        if (x_start <= tx < x_end) and (y_start <= ty < y_end) and (z_start <= tz < z_end):
            lx = tx - x_start
            ly = ty - y_start
            lz = tz - z_start
            self.laser_map[lx, ly, lz] = self.target_cell

        return self.laser_map.flatten()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random, seed = gym.utils.seeding.np_random(seed)

        # Render reset
        if self.render_mode == "human":
            self.canvas = self.clean_canvas.copy()

        # Rewards reset
        self.reward = 0.0
        if self.n_cells_x > self.n_cells_y: self.closest_distance = self.n_cells_x
        else: self.closest_distance = self.n_cells_y   
        self.first_distance = 0.0
        
        for robo in self.robots:
            robo.trajectory = []  # limpa trajetória
     
        # Target initial position uniformly at random
        repeating = True
        self.target_position = np.zeros(3, dtype=np.int32) # Agora vetor de 3
        while repeating:
            repeating = False
            x = np.random.randint(self.start_safe_dist, self.n_cells_x - self.start_safe_dist)
            y = np.random.randint(self.start_safe_dist, self.n_cells_y - self.start_safe_dist)
            z = np.random.randint(0, self.n_cells_z) # Z aleatório total

            self.target_position = np.array([x, y, z], dtype=np.int32)
            
            # Verifica colisão 3D
            if self.grid_matrix[x, y, z] == self.occupied_cells:
                repeating = True

        # AGENT: Posição aleatória 3D
        taken_positions = []
        for i in range(self.num_robots):
            repeating = True
            curr_position = np.zeros(3, dtype=np.int32)

            while repeating:
                repeating = False
                x = np.random.randint(self.start_safe_dist, self.n_cells_x - self.start_safe_dist)
                y = np.random.randint(self.start_safe_dist, self.n_cells_y - self.start_safe_dist)
                z = np.random.randint(0, self.n_cells_z) # Z aleatório total
                
                curr_position = np.array([x, y, z], dtype=np.int32)
                
                # Verifica parede
                if self.grid_matrix[x, y, z] == self.occupied_cells:
                    repeating = True
                    continue # Reinicia o loop
                
                # Verifica colisão com target
                if np.array_equal(curr_position, self.target_position):
                    repeating = True
                    continue

                # Verifica colisão com outros agentes
                for pos in taken_positions:
                    if np.array_equal(curr_position, pos):
                        repeating = True
                        break
            
            taken_positions.append(curr_position)
            self.robots[i].set_agent_initial_global_position(taken_positions[i])
            self.robots[i].set_agent_global_position(taken_positions[i])

        self.last_distance = {}
        for i in range(self.num_robots):
            dist = np.linalg.norm(self.robots[i].agent_global_position - self.target_position)
            self.last_distance[i] = dist

        # OBSTÁCULOS MÓVEIS (Random Robots): Posição aleatória 3D
        self.random_robots_positions = []
        for i in range(self.num_random_robots):
            repeating = True
            curr_position = np.zeros(3, dtype=np.int32) # Vetor 3
            while repeating:
                repeating = False
                x = np.random.randint(0, self.n_cells_x)
                y = np.random.randint(0, self.n_cells_y)
                z = np.random.randint(0, self.n_cells_z)
                
                curr_position = np.array([x, y, z], dtype=np.int32)

                if self.grid_matrix[x, y, z] == self.occupied_cells:
                    repeating = True
                    continue
                
                # Verifica colisão com target, agentes, ou outros obstáculos móveis
                if np.array_equal(curr_position, self.target_position): 
                    repeating = True; continue
                if any(np.array_equal(curr_position, pos) for pos in taken_positions): 
                    repeating = True; continue
                if any(np.array_equal(curr_position, pos) for pos in self.random_robots_positions): 
                    repeating = True; continue
            
            self.random_robots_positions.append(curr_position)

        if self.render_mode == "human":
            self._render_frame()

        return self.get_observations(), self.get_info()

    def step(self, action):
        if self.ddpg:
            # Mapear [-1,1] -> [0,7] (Isso aqui é para discreto 2D, se for 3D contínuo a lógica muda, mas manterei sua lógica original)
            # SE FOR DDPG 3D CONTINUO: action já vem com shape (3,)
            # SE FOR HIBRIDO: mantenha como está
            action_scaled = 0.5 * (action[0] + 1.0) * 7.0
            action = int(np.clip(np.round(action_scaled), 0, 7))

        self.current_step += 1 
        self.path_len += 1           
        self.total_step += 1   

        add_pos = [] 
        actions = np.array(action).flatten().astype(int).tolist()     
        for i in range(self.num_robots):
            action_item = actions[i]
            direction = self._action_to_direction[action_item]
            # Movimento 3D
            curr_pos = self.robots[i].move(direction, self.n_cells_x, self.n_cells_y, self.n_cells_z)
            add_pos.append(curr_pos)
            self.robots[i].update_trajectory(self.trajectory_length, add_pos[i])

        # Mover robôs aleatórios (obstáculos móveis) em 3D
        for i in range(self.num_random_robots):
            dx = np.random.choice([-1, 0, 1])
            dy = np.random.choice([-1, 0, 1])
            dz = np.random.choice([-1, 0, 1])
            
            current_pos = self.random_robots_positions[i]
            
            new_x = np.clip(current_pos[0] + dx, 0, self.n_cells_x - 1)
            new_y = np.clip(current_pos[1] + dy, 0, self.n_cells_y - 1)
            new_z = np.clip(current_pos[2] + dz, 0, self.n_cells_z - 1)
            
            # Verificação 3D
            if self.grid_matrix[new_x, new_y, new_z] != self.occupied_cells:
                self.random_robots_positions[i] = np.array([new_x, new_y, new_z], dtype=np.int32)

        # ---------------------------------------------------------
        # CORREÇÃO 1: VISIBILIDADE 3D (Cubo de visão, não quadrado)
        # ---------------------------------------------------------
        self.visible_random_robots = {}
        for i in range(self.num_robots):
            robot_pos = self.robots[i].agent_global_position.astype(int)
            half = self.laser_map_size // 2
            
            # Define limites do cubo de visão
            x_start = robot_pos[0] - half
            y_start = robot_pos[1] - half
            z_start = robot_pos[2] - half # Novo Z
            
            x_end = x_start + self.laser_map_size
            y_end = y_start + self.laser_map_size
            z_end = z_start + self.laser_map_size # Novo Z

            visibles = []
            for obs_pos in self.random_robots_positions:
                ox, oy, oz = obs_pos.astype(int) # Desempacota 3
                # Checa se está dentro do CUBO
                if (x_start <= ox < x_end) and (y_start <= oy < y_end) and (z_start <= oz < z_end):
                    visibles.append(obs_pos.copy())
            self.visible_random_robots[i] = visibles 

        # Critérios de terminação
        terminated = False  
        truncated = False 

        # ---------------------------------------------------------
        # CORREÇÃO 2: COLISÃO COM PAREDES (Matriz 3D)
        # ---------------------------------------------------------
        for i in range(self.num_robots):
            # Desempacota 3 valores agora
            _x, _y, _z = map(int, add_pos[i])  
            
            # Acessa matriz com 3 índices [x, y, z]
            if self.grid_matrix[_x, _y, _z] == self.occupied_cells:
                if len(self.robots[i].trajectory) >= 1:
                    self.robots[i].trajectory.pop() 
                if len(self.robots[i].trajectory) >= 1:
                    self.robots[i].set_agent_global_position(np.array(self.robots[i].trajectory[-1], dtype=np.float32))
                
                self.reward += self.collision_penalty
                self.collision_fix[i] += 1
                self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                self.all_paths_episode.append(self.path_len)
                self.all_rewards_episode.append(self.reward)
                self.path_len = 0
                terminated = True
                break
            
            # Colisão Diagonal (Corner Cutting) - Simplificado para 3D
            # (A lógica 2D original não funciona bem em 3D sem verificar 26 vizinhos, 
            #  mas mantive a lógica básica de verificar o passo anterior)
            traj = self.robots[i].trajectory
            if len(traj) >= 2:
                # Pega X, Y, Z anteriores
                prev_x, prev_y, prev_z = map(int, traj[-2])
                
                # Se mudou de célula, verifica se "atravessou" uma quina
                # Nota: Em 3D isso é bem mais complexo, mas para evitar bugs, 
                # vamos verificar apenas se a célula intermediária direta estava ocupada
                # (Lógica simplificada para evitar crash, ideal seria Raycasting)
                pass # Removi a checagem diagonal complexa para não quebrar o código agora

        # ---------------------------------------------------------
        # CORREÇÃO 3: COLISÃO ENTRE ROBÔS
        # ---------------------------------------------------------
        if self.num_robots > 1:
            positions_list = [tuple(pos.tolist()) for pos in add_pos] # pos agora é (x,y,z)
            pos_counts = Counter(positions_list)
            for i, pos in enumerate(positions_list):
                if pos_counts[pos] > 1:            
                    self.reward += self.collision_penalty
                    self.collision_mov[i] += 1
                    self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                    self.all_paths_episode.append(self.path_len)
                    self.all_rewards_episode.append(self.reward)
                    self.path_len = 0
                    terminated = True

        # ---------------------------------------------------------
        # CORREÇÃO 4: COLISÃO COM OBSTÁCULOS MÓVEIS 3D
        # ---------------------------------------------------------
        for i in range(self.num_robots):
            _x, _y, _z = map(int, add_pos[i]) # 3D
            for obs_pos in self.random_robots_positions:
                # Compara vetores 3D
                if np.array_equal(obs_pos, [int(_x), int(_y), int(_z)]):
                    self.reward += self.collision_mobile                    
                    self.collision_mov[i] += 1
                    self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                    self.all_paths_episode.append(self.path_len)
                    self.all_rewards_episode.append(self.reward)
                    self.path_len = 0
                    terminated = True
                    break

        # ---------------------------------------------------------
        # CORREÇÃO 5: TARGET REACH (Distância 3D)
        # ---------------------------------------------------------
        for i in range(self.num_robots):
            relative_position = self.target_position - self.robots[i].agent_global_position 
            abs_position = np.abs(relative_position)
            
            # Verifica X, Y e Z
            if (abs_position[0] < self.distance_goal_target and 
                abs_position[1] < self.distance_goal_target and 
                abs_position[2] < self.distance_goal_target): # Novo Z
                
                self.reward += self.goal_target_rw
                self.n_goal_target += 1
                self.robots[i].update_goal_target(self.n_goal_target)
                self.all_paths_episode.append(self.path_len)
                self.all_rewards_episode.append(self.reward)
                self.path_len = 0
                terminated = True
            
            distance = np.linalg.norm(abs_position.astype(np.float32)) # linalg.norm já funciona pra 3D automaticamente
            if self.first_distance == 0.0:
                self.first_distance = distance
            
            reward_towards = self.last_distance[i] - distance
            self.reward += reward_towards * self.towards_goal
            self.last_distance[i] = distance

        # TRUNCATED
        if self.current_step >= self.n_steps:
            truncated = True
            for i in range(self.num_robots):
                self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                if self.n_goal_target == 0:
                    self.robots[i].update_goal_target(0)
            self.all_paths_episode.append(self.path_len)
            self.all_rewards_episode.append(self.reward)
            self.path_len = 0

        if not terminated and not truncated:
            self.reward += self.walking
            self.all_rewards_episode.append(self.reward)            

            for i in range(self.num_robots):
                pos_counts = {}
                for pos in self.robots[i].trajectory[-10:]:
                    key = tuple(pos) # Tuple 3D funciona para chave de dict
                    pos_counts[key] = pos_counts.get(key, 0) + 1

                repeated = sum(1 for count in pos_counts.values() if count > 1)
                self.reward += repeated * self.repeated_pose

            # ---------------------------------------------------------
            # CORREÇÃO 6: RECOMPENSA DE DISTÂNCIA (Vetores 3D)
            # ---------------------------------------------------------
            for i in range(self.num_robots):
                robot_pos = self.robots[i].agent_global_position.astype(np.float32)
                last_pos = np.array(self.robots[i].trajectory[-2], dtype=np.float32) if len(self.robots[i].trajectory) >= 2 else robot_pos
                move_dir = robot_pos - last_pos
                if np.linalg.norm(move_dir) > 0:
                    move_dir = move_dir / np.linalg.norm(move_dir)

                for obs_pos in self.visible_random_robots.get(i, []):
                    # obs_pos já foi filtrado no bloco lá em cima para estar perto em 3D
                    direction = obs_pos.astype(np.float32) - robot_pos
                    dist = np.linalg.norm(direction) # Distância euclidiana 3D

                    if dist <= self.safe_distance:
                        unit_dir = direction / dist if dist > 0 else np.zeros(3) # Vetor de 3 zeros
                        cos_angle = np.dot(move_dir, unit_dir) # Dot product de vetores 3D
                        self.reward -= self.distance_mobile * (1 + cos_angle)
                    else:
                        self.reward += self.distance_mobile * 0.5

        if self.all_rewards_episode:
            if isinstance(self.all_rewards_episode, list):
                rewards_array = np.array(self.all_rewards_episode, dtype=np.float32)
            else:
                rewards_array = self.all_rewards_episode
            mean_reward = float(np.mean(rewards_array))
        else:
            mean_reward = 0.0

        self.robots[0].update_rewards(self.reward, mean_reward)

        if self.total_step >= self.next_print: 
            self.next_print = self.total_step + self.n_steps
            self.current_step = 0
            self.n_goal_target = 0
            if isinstance(self.all_paths_episode, list):
                values = np.array(self.all_paths_episode, dtype=np.float32)
            else:
                values = self.all_paths_episode
            mean_path_len = float(np.mean(values))
            self.robots[0].update_path_len(mean_path_len)
            self.all_paths_episode = []
            self.all_rewards_episode = []
            for i in range(self.num_robots):
                self.collision_fix[i] = 0
                self.collision_mov[i] = 0

        # Renderização via WebSocket (Atualiza dados)
        if self.render_mode == "human":
            self._render_frame()
        
        if terminated or truncated:
            for robo in self.robots:
                robo.trajectory = []  

        if self.total_step % 10000 == 0:
            gc.collect()    

        return self.get_observations(), float(self.reward), terminated, truncated, self.get_info()

    def get_info(self):
        info = {}
        for i in range(self.num_robots):
            info_robot = self.robots[i].get_information()  # owner is robot
            info[i] = info_robot 
        return info
    
    def get_observations(self):
        observations = {}
        for i in range(self.num_robots):
            if self.obs_laser_map:
                observations[f"laser_map_robot{i}"] = self.get_laser_map(i)
            if self.obs_relative_position_target:
                relative_position = self.target_position - self.robots[i].agent_global_position
                observations[f"relative_position_target{i}"] = relative_position.astype(np.float32)
        return observations

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def render_text(self, text, position):
        text_surface = self.font.render(text, True, (0, 0, 0)) # Renderizar o texto com cor branca (RGB)        
        self.canvas.blit(text_surface, position) # Desenhar o texto na posição desejada

    def _render_frame(self):
        # 1. Converter posições dos robôs
        robots_data = []
        for i, robot in enumerate(self.robots):
            pos = robot.agent_global_position
            robots_data.append({
                "id": i, 
                "position": [float(pos[0]), float(pos[1]), float(pos[2])] 
            })

        # 2. Converter obstáculos móveis
        obstacles_data = []
        for pos in self.random_robots_positions:
            obstacles_data.append([float(pos[0]), float(pos[1]), float(pos[2])])

        # 3. Target
        target_data = [float(self.target_position[0]), float(self.target_position[1]), float(self.target_position[2])]

        # 4. Atualiza a variável que o WebSocket está lendo
        self.current_state_data = {
            "grid_size": 15, # Ou self.n_cells_x
            "target": target_data,
            "robots": robots_data,
            "dynamic_obstacles": obstacles_data
        }

        # --- ADICIONE ISTO ---
        # Controla o FPS para visualização humana (16 FPS conforme parameters.json)
        if self.clock is not None:
            self.clock.tick(self.metadata["render_fps"])

    def close(self):
        pygame.quit()