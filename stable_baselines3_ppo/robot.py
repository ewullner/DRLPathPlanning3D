import numpy as np

class Robots:

    def __init__(self, robotID) -> None:
        self.collision_wall = 0
        self.collision_robots = 0
        self.n_goal_target = 0
        self.path_lenght_mean = 0.0
        self.rewards = 0.0
        self.reward_mean = 0.0
        
        # MUDANÇA 1: Vetores agora são tamanho 3 (X, Y, Z)
        self._initial_global_position = np.zeros(3, dtype=np.float32)
        self.agent_global_position = np.zeros(3, dtype=np.float32)
        self.trajectory = []

    def reset(self):
        # MUDANÇA 2: Resetar para tamanho 3
        self._initial_global_position = np.zeros(3, dtype=np.float32)
        self.agent_global_position = np.zeros(3, dtype=np.float32)
        self.trajectory = []
        self.n_goal_target = 0
        self.collision_wall = 0
        self.collision_robots = 0

    def set_agent_initial_global_position(self, a_g_p):
        # Certifica-se de que a entrada é tratada como array float32
        self._initial_global_position = np.array(a_g_p, dtype=np.float32)

    def set_agent_global_position(self, c_p):
        self.agent_global_position = np.array(c_p, dtype=np.float32)

    # MUDANÇA 3: Adicionado parâmetro n_cells_z
    def move(self, direction, n_cells_x, n_cells_y, n_cells_z):
        # Atualizar a posição global do agente
        new_position = self.agent_global_position + direction # Soma vetorial direta
        
        # MUDANÇA 4: Clip (limite) para X, Y e Z
        new_position[0] = np.clip(new_position[0], 0, n_cells_x - 1)
        new_position[1] = np.clip(new_position[1], 0, n_cells_y - 1)
        new_position[2] = np.clip(new_position[2], 0, n_cells_z - 1)
        
        self.agent_global_position = new_position
        return self.agent_global_position

    def update_collision(self, _wall_collission, _robots_collision):
        self.collision_wall = _wall_collission
        self.collision_robots = _robots_collision

    def update_goal_target(self):
        self.n_goal_target += 1   

    def update_path_len(self, _path_lenght):
        self.path_lenght_mean = _path_lenght

    def update_rewards(self, _rewards, _reward_mean):
        self.rewards = _rewards
        self.reward_mean = _reward_mean

    def get_information(self):
        return {
            "path_lenght_mean": self.path_lenght_mean,
            "wall_collision": self.collision_wall,
            "robots_collision": self.collision_robots,
            "goals_target": self.n_goal_target,
            "rewards": self.rewards,
            "reward_mean": self.reward_mean
        }

    def update_trajectory(self, _trajectory_length, pos_update_traj):
        # Garante que salva X, Y, Z como inteiros na lista
        pos_update_traj = np.array(pos_update_traj).astype(int).tolist() 
        self.trajectory.append(pos_update_traj)
        if len(self.trajectory) > _trajectory_length:
            self.trajectory.pop(0)