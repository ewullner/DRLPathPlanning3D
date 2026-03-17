import heapq
import numpy as np
import datetime
import json
import itertools
import os
from torch.utils.tensorboard import SummaryWriter
from environment import SingleAgentEnv, run_global_websocket # Importa função do websocket


# Função heurística: distância de Manhattan (agora 3D) usada pelo A*
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])

# Retorna os vizinhos válidos de uma célula, considerando obstáculos, em 3D
def get_neighbors(pos, grid):
    # Gera todas as direções (dx, dy, dz) em {-1, 0, 1}, exceto (0,0,0)
    deltas = list(itertools.product([-1, 0, 1], repeat=3))
    deltas.remove((0, 0, 0))
    
    neighbors = []
    # Grid shape: (X, Y, Z)
    g_shape = grid.shape
    
    x, y, z = pos
    
    for dx, dy, dz in deltas:
        nx, ny, nz = x + dx, y + dy, z + dz
        
        # Verifica limites do mapa
        if 0 <= nx < g_shape[0] and 0 <= ny < g_shape[1] and 0 <= nz < g_shape[2]:
            
            # Verifica se o grid está ocupado
            # Nota: grid[nx][ny][nz] == 1.0 (ou qualquer valor > 0) significa obstáculo
            if grid[nx][ny][nz] == 1:
                continue  # obstáculo
            
            # (Opcional) Verificações de "corner cutting" em 3D podem ser complexas.
            # Para simplificar e manter consistência com o ambiente que permite
            # movimentos em 26 direções se o destino estiver livre (salvo colisão direta),
            # vamos apenas checar o destino final por enquanto.
            
            neighbors.append((nx, ny, nz))
            
    return neighbors

# Algoritmo A*: calcula o caminho mais curto de start até goal
def a_star_search(start, goal, grid):
    frontier = [(0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            break
        
        for neighbor in get_neighbors(current, grid):
            new_cost = cost_so_far[current] + 1
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                priority = new_cost + heuristic(goal, neighbor)
                heapq.heappush(frontier, (priority, neighbor))
                came_from[neighbor] = current

    path = []
    current = goal
    
    # Se não chegamos no goal (caminho não encontrado), retornamos vazio
    if current not in came_from:
        return []
        
    while current != start:
        path.append(current)
        current = came_from.get(current)
        if current is None:
            return [] # Caminho quebrado
    path.append(start)
    path.reverse()
    return path

# Converte um delta de posição (dx, dy, dz) em uma ação compatível com o ambiente
# O ambiente gera as ações usando itertools.product([-1, 0, 1], repeat=3) removendo (0,0,0)
# A ordem é importante para mapear corretamente o índice da ação.
def direction_to_action(delta):
    # Recria a mesma lista de deltas do environment.py
    deltas = list(itertools.product([-1, 0, 1], repeat=3))
    deltas.remove((0, 0, 0))
    
    # Cria o mapa inverso: (dx, dy, dz) -> índice
    # Convertendo para numpy array ou tupla para garantir match
    action_map = {tuple(d): i for i, d in enumerate(deltas)}
    
    return action_map.get(delta, None)

# ... (imports and helper functions remain unchanged)

# Executa o planejamento A* e registra no TensorBoard
def main():
    with open("parameters.json", "r") as f:
        parameters = json.load(f)
    
    # Ajuste de steps para teste
    total_steps = parameters["infer"]["number_of_tests"]
    num_robots = parameters["agent"]["num_robots"]

    # --- INICIA O SERVIDOR DE VISUALIZAÇÃO AGORA (UMA VEZ SÓ) ---
    if parameters["visualization"]["visualization"]:
        print(">>> Iniciando servidor de visualização global...")
        run_global_websocket() 
    # -----------------------------------------------------------

    tb_base_dir = os.getenv("TB_LOG_DIR", "runs")
    writer = SummaryWriter(os.path.join(tb_base_dir, "A_Star"))

    env = SingleAgentEnv(inference=True)

    step_counter = 0
    
    # Stats dictionaries for all robots
    collisions_wall = {i: 0 for i in range(num_robots)}
    collisions_robots = {i: 0 for i in range(num_robots)}
    
    # Listas para guardar médias por episódio/step
    path_len_robots = []
    goal_target_values = []
    
    n_terminated = 0
    total_collision_wall = 0
    total_collision_robots = 0

    print(f"\n>>> Starting A* Inference with {num_robots} robots.")
    print(f">>> Target Spawn Distance: {env.target_spawn_distance if env.target_spawn_distance else 'Random'}")

    while step_counter < total_steps:
        obs, _ = env.reset()

        grid = env.grid_matrix
        goal_pos = env.target_position
        goal = tuple(goal_pos.astype(int))

        # Calcula caminho para CADA robô
        paths = {}
        for i in range(num_robots):
            start_pos = env.robots[i].agent_global_position
            start = tuple(start_pos.astype(int))
            
            # Se já nasce no target (raro), path vazio
            if start == goal:
                 paths[i] = [start]
            else:
                 paths[i] = a_star_search(start, goal, grid)
        
        # Max path length para o loop
        max_len = 0
        for i in range(num_robots):
             if len(paths[i]) > max_len: max_len = len(paths[i])
        
        # Se max_len for 0 ou 1, reseta logo (não há movimento util)
        if max_len <= 1:
             # Force reset via logic flow or just continue
             # But we need to count collisions if any?
             pass

        # Executa passo a passo seguindo os caminhos
        # Começamos do indice 1 (o 0 é a posição atual)
        step_idx = 1 
        
        episode_ongoing = True
        
        while episode_ongoing:
            if step_counter >= total_steps:
                episode_ongoing = False
                break
            
            actions = []
            
            # Constrói lista de ações para todos os robôs
            all_finished = True
            
            for i in range(num_robots):
                p = paths[i]
                
                # Se ainda tem passo nesse caminho
                if step_idx < len(p):
                    all_finished = False
                    prev = p[step_idx - 1]
                    curr = p[step_idx]
                    
                    dx = curr[0] - prev[0]
                    dy = curr[1] - prev[1]
                    dz = curr[2] - prev[2]
                    
                    act = direction_to_action((dx, dy, dz))
                    if act is not None:
                        actions.append(act)
                    else:
                        actions.append(0) # Stop/Wait se der erro de logica
                else:
                    # Acabou o caminho, fica parado (assumindo que ação 0 não move se não tiver direção? 
                    # Na verdade action 0 no environment depende do mapeamento.
                    # Mas se olharmos o 'direction_to_action' original, não tem (0,0,0).
                    # Environment espera um inteiro correspondente a direção.
                    # Vamos assumir que se mandarmos algo inválido ou repetirmos a posição, ele tenta ficar?
                    # O environment step usa: direction = self._action_to_direction[action_item]
                    # As direções são [-1,0,1]^3 removendo (0,0,0). 
                    # Então SEMPRE move.
                    # Para "ficar parado", teríamos que ter uma ação (0,0,0).
                    # O environment atual FORÇA movimento (all deltas have len > 0).
                    # Então vamos hackear: mover vai e volta? Ou apenas repetir a ultima ação invalida?
                    # Como é A*, ele vai chegar no target. Se chegar, ganha reward e reseta se todos chegarem?
                    # Environment reseta se ALGUEM chegar no target?
                    # "if (abs_position < ...) terminated = True".
                    # Sim, se UM robô chegar, terminated = True.
                    # Então não precisamos nos preocupar muito com "ficar parado" pois o episodio acaba.
                    # Mas e se Robot 0 chega no passo 10 e Robot 1 precisa de 20 passos?
                    # Environment: "terminated = True" assim que UM chega.
                    # Então o loop acaba.
                    
                    # Vamos mandar ação 0 (qualquer uma) pois vai ser ignorada se terminated já tiver ocorrido
                    actions.append(0) 

            if all_finished:
                break

            # Envia ações combinadas
            obs, reward, terminated, truncated, info = env.step(actions)
            step_counter += 1
            step_idx += 1

            # Define info shortcut EVERY step (needed for termination logic)
            robot0_info = info[0]

            if step_counter % 1000 == 0:
                print(f"|    total_timesteps  | {step_counter}    |", flush=True)

                # Log Stats (Throttled to match print interval)
                
                # Info 0 tem métricas do Robot 0, mas info[i] tem do Robot i
                # --- Per-Robot & General Metrics ---
                metrics_to_sum = {
                    'wall_collision': 0, 
                    'robots_collision': 0, 
                    'goals_target': 0,
                    'episodes': 0
                }
                total_path_len_mean = 0
                
                # Consultar Interval Stats do ambiente
                interval_stats = env.get_interval_stats()
                
                # Log Global Metrics (usando Robot 0 como referencia para ambiente)
                writer.add_scalar('Metrics/num_mobile_obstacles', robot0_info.get("num_mobile_obstacles", 0), step_counter)
                
                for i in range(num_robots):
                    episodes_count = interval_stats['episodes'].get(i, 0)

                    # Calculate Rates
                    if episodes_count > 0:
                        success_rate = interval_stats['goals'][i] / episodes_count
                        collision_rate = (interval_stats['wall_collision'][i] + interval_stats['robots_collision'][i]) / episodes_count
                    else:
                        success_rate = 0.0
                        collision_rate = 0.0

                    # Log Metrics for this robot
                    writer.add_scalar(f'Metrics/Robot_{i}/wall_collision', interval_stats['wall_collision'][i], step_counter)
                    writer.add_scalar(f'Metrics/Robot_{i}/robots_collision', interval_stats['robots_collision'][i], step_counter)
                    writer.add_scalar(f'Metrics/Robot_{i}/goals_target', interval_stats['goals'][i], step_counter)
                    writer.add_scalar(f'Metrics/Robot_{i}/path_lenght_mean', interval_stats['path_len_mean'][i], step_counter)
                    writer.add_scalar(f'Metrics/Robot_{i}/initial_dist', robot0_info.get("initial_dist_to_target", 0), step_counter) 
                    writer.add_scalar(f'Metrics/Robot_{i}/Success_Rate', success_rate, step_counter)
                    writer.add_scalar(f'Metrics/Robot_{i}/Collision_Rate', collision_rate, step_counter)

                    # Accumulate for General
                    metrics_to_sum['wall_collision'] += interval_stats['wall_collision'][i]
                    metrics_to_sum['robots_collision'] += interval_stats['robots_collision'][i]
                    metrics_to_sum['goals_target'] += interval_stats['goals'][i]
                    metrics_to_sum['episodes'] += episodes_count
                    total_path_len_mean += interval_stats['path_len_mean'][i]

                    # Update collision logic for final report
                    collisions_wall[i] += interval_stats['wall_collision'][i]
                    collisions_robots[i] += interval_stats['robots_collision'][i]
                    
                # Log General (Sum) -> Used for comparing algorithms per MAP
                map_name = parameters["map"]["map_name"]
                
                # 1. Map-Specific General (Sum)
                writer.add_scalar(f'{map_name}/General/Wall_Collision', metrics_to_sum['wall_collision'], step_counter)
                writer.add_scalar(f'{map_name}/General/Robots_Collision', metrics_to_sum['robots_collision'], step_counter)
                writer.add_scalar(f'{map_name}/General/Goals_Reached', metrics_to_sum['goals_target'], step_counter)
                
                # 2. Map-Specific Average per Robot
                if num_robots > 0:
                     writer.add_scalar(f'{map_name}/Average_Robot/Wall_Collision', metrics_to_sum['wall_collision'] / num_robots, step_counter)
                     writer.add_scalar(f'{map_name}/Average_Robot/Robots_Collision', metrics_to_sum['robots_collision'] / num_robots, step_counter)
                     writer.add_scalar(f'{map_name}/Average_Robot/Goals_Reached', metrics_to_sum['goals_target'] / num_robots, step_counter)
                     
                     # Path Length Mean
                     avg_path_len = total_path_len_mean / num_robots
                     writer.add_scalar(f'{map_name}/General/Path_Length_Mean', avg_path_len, step_counter)
                     writer.add_scalar(f'{map_name}/Average_Robot/Path_Length_Mean', avg_path_len, step_counter)
                     writer.add_scalar('General/Path_Length_Mean', avg_path_len, step_counter)

                # Global & Average Rates
                total_episodes = metrics_to_sum['episodes']
                if total_episodes > 0:
                    global_success_rate = metrics_to_sum['goals_target'] / total_episodes
                    global_collision_rate = (metrics_to_sum['wall_collision'] + metrics_to_sum['robots_collision']) / total_episodes
                else:
                    global_success_rate = 0.0
                    global_collision_rate = 0.0

                if num_robots > 0:
                     writer.add_scalar(f'{map_name}/General/Success_Rate', global_success_rate, step_counter)
                     writer.add_scalar(f'{map_name}/General/Collision_Rate', global_collision_rate, step_counter)

                # 3. Global General (All Maps)
                writer.add_scalar('General/Wall_Collision', metrics_to_sum['wall_collision'], step_counter)
                writer.add_scalar('General/Robots_Collision', metrics_to_sum['robots_collision'], step_counter)
                writer.add_scalar('General/Goals_Reached', metrics_to_sum['goals_target'], step_counter)
                writer.add_scalar('General/Success_Rate', global_success_rate, step_counter)
                writer.add_scalar('General/Collision_Rate', global_collision_rate, step_counter)
                
                # Log path length mean (global - from Robot 0 or Average?)
                # Legacy compatibility (keeping as Robot 0? Or changing to Avg?)
                # User asked for mean. I will keep logging 'Metrics/path_lenght_mean' as legacy (Robot 0) or Avg?
                # The prompt implies "add... to other charts".
                writer.add_scalar('Metrics/path_lenght_mean', robot0_info["path_lenght_mean"], step_counter)
                path_len_robots.append(robot0_info["path_lenght_mean"])
                
                # Ensure flush
                writer.flush()
            
            # Goal reached?
            # Se terminated, checa quem chegou
            if terminated or truncated:
                 n_terminated += 1
                 goal_value = robot0_info["goals_target"] # Global accumulated?
                 goal_target_values.append(goal_value)
                 episode_ongoing = False
                 break

    writer.flush()
    writer.close()
    env.close()

    print("\n=== A* 3D Results (Multi-Robot) ===")
    for i in range(num_robots):
        print(f"--- Robot {i} ---")
        print(f"  Final Wall Collisions: {collisions_wall[i]}")
        print(f"  Final Robot Collisions: {collisions_robots[i]}")

    print(f"\nTotal Episodes Terminated/Truncated looked at: {n_terminated}")
    if path_len_robots:
        print(f"PATH LEN MEAN (Global): {round(np.mean(path_len_robots),3)}")
    else:
         print("PATH LEN MEAN: N/A")
         
    if goal_target_values:
        print(f"GOAL TARGET MEAN: {round(np.mean(goal_target_values), 3)}")
    else:
        print("GOAL TARGET MEAN: 0.0")

if __name__ == "__main__":
    main()