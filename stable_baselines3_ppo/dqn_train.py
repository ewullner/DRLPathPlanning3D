import os
import json
import datetime
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from environment import SingleAgentEnv, run_global_websocket # Importa função do websocket
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch as th
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import gc # OPTIMIZATION: For periodic garbage collection in callback

class CustomCNN(BaseFeaturesExtractor):
    """
    True 3D CNN for 15x15x15 voxel grids.
    Input is treated as (Batch, Channel=1, Depth=15, Height=15, Width=15).
    """
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        # Expected input: (15, 15, 15) -> We will unsqueeze to (1, 15, 15, 15)
        n_input_channels = 1 
        
        self.cnn = nn.Sequential(
            # Input: (B, 1, 15, 15, 15)
            # Stride=2 to downsample (15 -> 8)
            nn.Conv3d(n_input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # (B, 32, 8, 8, 8)
            # Stride=2 to downsample (8 -> 4)
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # (B, 64, 4, 4, 4)
            nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            # (B, 64, 4, 4, 4)
            nn.Flatten(),
        )
        # Compute shape by doing one forward pass
        with th.no_grad():
            # Sample (15, 15, 15) -> Unsqueeze to (1, 1, 15, 15, 15)
            sample = th.as_tensor(observation_space.sample()[None]).float()
            sample = sample.unsqueeze(1) # Add Channel Dim
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        # observations shape: (Batch, 15, 15, 15)
        # We need (Batch, 1, 15, 15, 15) for Conv3d
        input_tensor = observations.unsqueeze(1)
        return self.linear(self.cnn(input_tensor))

class CustomCombinedExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict):
        super().__init__(observation_space, features_dim=1)

        extractors = {}
        total_concat_size = 0
        
        for key, subspace in observation_space.spaces.items():
            if "laser" in key:
                # Use Custom CNN for 3D grids
                extractors[key] = CustomCNN(subspace, features_dim=256)
                total_concat_size += 256
            else:
                # Use Flatten MLP for vectors
                extractors[key] = nn.Flatten()
                total_concat_size += int(np.prod(subspace.shape))

        self.extractors = nn.ModuleDict(extractors)
        self._features_dim = total_concat_size

    def forward(self, observations) -> th.Tensor:
        encoded_tensor_list = []
        for key, extractor in self.extractors.items():
            encoded_tensor_list.append(extractor(observations[key]))
        return th.cat(encoded_tensor_list, dim=1)

# Carregar parâmetros
with open("parameters.json", "r") as parameters_file:
    parameters = json.load(parameters_file)

# --- INICIA O SERVIDOR DE VISUALIZAÇÃO AGORA (UMA VEZ SÓ) ---
if parameters["visualization"]["visualization"]:
    print(">>> Iniciando servidor de visualização global...")
    run_global_websocket() 
# -----------------------------------------------------------

total_timesteps = int(os.getenv("TOTAL_TIMESTEPS", parameters["train"]["total_train_timesteps"]))
learning_rate = parameters["train"]["learning_rate"]
batch_size = parameters["train"]["batch_size"]
gamma = parameters["train"]["gamma"]
verbose = parameters["train"]["verbose"]
state_dict_path = os.getenv("STATE_DICT_PATH", parameters["train"].get("state_dict_path", ""))
vecnorm_path = os.getenv("VECNORM_PATH", parameters["train"].get("vecnorm_path", ""))
buffer_size = parameters["train"]["buffer_size"]
learning_starts = parameters["train"]["learning_starts"]
exploration_fraction = parameters["train"]["exploration_fraction"]
exploration_final_eps = parameters["train"]["exploration_final_eps"]
train_freq = parameters["train"]["train_freq"]
target_update_interval = parameters["train"]["target_update_interval"]
gradient_steps = parameters["train"]["gradient_steps"]

# Configuração do TensorBoard
# Configuração do TensorBoard
tensor_board_name = "DQN"

# Use TB_LOG_DIR env var if set (by run_all.py), else default to 'runs'
tb_base_dir = os.getenv("TB_LOG_DIR", "runs")
writer = SummaryWriter(os.path.join(tb_base_dir, tensor_board_name))

# Variável de controle para verificar se o modelo foi inicializado
model_initialized = False

# Crie o ambiente
env = SingleAgentEnv(dqn=True)

# Verifique se o ambiente está funcionando corretamente
check_env(env)

# Check if we are loading a model (Transfer Learning)
if state_dict_path and os.path.exists(state_dict_path):
    # If continuing curriculum, don't reset to 100% random. Start with low exploration.
    # If continuing curriculum, don't reset to 100% random.
    # FIX 19: Set to 0.05 (Minimal Exploration). Trust the pre-trained 'Empty Map' policy.
    # FIX 25: Increased to 0.10. 0.05 was too greedy, causing the agent to get stuck in "Fly Straight" mode against walls.
    initial_eps = 0.10 
    print(f">>> CARREGANDO MODELO: Modo 'Fine-Tuning' ativado (Exploration={initial_eps}, LR=5e-5)")
    current_lr = 5e-5 # FIX 25: Restored to 5e-5. 1e-5 was too weak to overcome Buffer Bias. 
else:
    # First run: Start with full exploration
    initial_eps = 1.0
    current_lr = 1e-4 # FIX 29: Restored to 1e-4 (Standard) for Phase 0. 5e-5 was too slow for empty map.

# Definir hiperparâmetros personalizados (opção de diminuir: lambda f: learning_rate * f )
# FIX 39: Removed Linear Schedule. Constant LR is required to overwrite "Garbage" in Buffer.
# FIX 39: Buffer 200k. 1M was too sticky (kept initial random 75k steps forever).

custom_hyperparameters = {
    'learning_rate': current_lr, 
    'batch_size': 256, # FIX 53: Reverted to 256 (Speed). 512 was too slow.
    'gamma': gamma,
    'verbose': verbose,
    'buffer_size': 100000, # FIX 58: EXTREME SAFETY. 100k = ~5.4GB (if max_robots=2). Prevents Freeze while keeping Compatibility. 
    'learning_starts': 2500, 
    'train_freq': 4, 
    'target_update_interval': 250, # FIX 55: SOFT UPDATE (Proven Interval). Hard Updates (Fix 54) stifled learning.
    'tau': 0.005, # FIX 55: DAMPENED SOFT. 0.5% (Slower than 1%). Prevents the "Parabola/Drift" while allowing learning.
    'exploration_fraction': 1.0, 
    'exploration_final_eps': 0.15, # FIX 55: REQUIRED NOISE. The agent needs 15% noise to reach 90%+. 5% is too low. 
    'gradient_steps': 1, # FIX 42: Standard Gradient Step.
    'max_grad_norm': 0.5, 
    'policy_kwargs': dict(
        features_extractor_class=CustomCombinedExtractor,
    )
}

# Cria o ambiente bruto
env = DummyVecEnv([lambda: SingleAgentEnv(dqn=True)])

# Carrega VecNormalize
if os.path.exists(vecnorm_path):
    env = VecNormalize.load(vecnorm_path, env)
    print(f"VecNormalize carregado de {vecnorm_path}")
else:
    env = VecNormalize(env, norm_obs=True, norm_reward=True)
    print("Novo--->VecNormalize criado (norm_reward=True).")

# Verificar se há um modelo existente para ser carregado
if state_dict_path and os.path.exists(state_dict_path):
    # Remove policy_kwargs from load to avoid mismatch error (use stored ones)
    load_params = custom_hyperparameters.copy()
    if 'policy_kwargs' in load_params:
        del load_params['policy_kwargs']
    model = DQN.load(state_dict_path, env, **load_params)
    print(f"Modelo carregado de {state_dict_path}")
    
    # LOAD REPLAY BUFFER (Fix for Catastrophic Forgetting)
    rb_path = state_dict_path.replace(".zip", "_rb.pkl")
    if os.path.exists(rb_path):
        print(f">>> CARREGANDO REPLAY BUFFER: {rb_path}")
        model.load_replay_buffer(rb_path)
    else:
        print(f">>> AVISO: Replay Buffer não encontrado em {rb_path}. Começando com buffer vazio.")
else:
    # Crie o modelo DQN usando MultiInputPolicy com hiperparâmetros personalizados
    model = DQN("MultiInputPolicy", env, **custom_hyperparameters)
    print(f"Novo--->Criando Modelo DQN usando MultiInputPolicy.")

# Após inicializar o modelo, alterar a variável de controle
model_initialized = True

class TensorboardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TensorboardCallback, self).__init__(verbose)
        # Use TB_LOG_DIR env var if set
        tb_base_dir = os.getenv("TB_LOG_DIR", "runs")
        run_id = os.getenv("RUN_ID")
        if run_id:
             self.writer = SummaryWriter(os.path.join(tb_base_dir, run_id))
        else:
             self.writer = SummaryWriter(os.path.join(tb_base_dir, tensor_board_name))

    def _on_step(self) -> bool:
        # OPTIMIZATION: Explicit GC every 10k steps to prevent slow leaks/fragmentation
        if self.num_timesteps % 10000 == 0:
            gc.collect()

        if self.num_timesteps % 1000 == 0:
            original_env = self.training_env.envs[0]
            
            # --- Per-Robot & General Metrics ---
            metrics_to_sum = {
                'wall_collision': 0, 
                'robots_collision': 0, 
                'goals_target': 0,
                'episodes': 0
            }
            total_rewards = 0
            total_reward_mean = 0
            total_path_len_mean = 0
            
            if hasattr(original_env, 'get_interval_stats'):
                interval_stats = original_env.get_interval_stats()
                
                num_robots = original_env.num_robots
                for i in range(num_robots):
                    episodes_count = interval_stats['episodes'].get(i, 0)

                    # Calculate Rates
                    if episodes_count > 0:
                        success_rate = interval_stats['goals'][i] / episodes_count
                        collision_rate = (interval_stats['wall_collision'][i] + interval_stats['robots_collision'][i]) / episodes_count
                    else:
                        success_rate = 0.0
                        collision_rate = 0.0

                    # Log Per-Robot
                    self.writer.add_scalar(f'Metrics/Robot_{i}/wall_collision', interval_stats['wall_collision'][i], self.num_timesteps)
                    self.writer.add_scalar(f'Metrics/Robot_{i}/robots_collision', interval_stats['robots_collision'][i], self.num_timesteps)
                    self.writer.add_scalar(f'Metrics/Robot_{i}/goals_target', interval_stats['goals'][i], self.num_timesteps)
                    self.writer.add_scalar(f'Metrics/Robot_{i}/rewards', interval_stats['rewards_sum'][i], self.num_timesteps)
                    self.writer.add_scalar(f'Metrics/Robot_{i}/reward_mean', interval_stats['reward_mean'][i], self.num_timesteps)
                    self.writer.add_scalar(f'Metrics/Robot_{i}/path_lenght_mean', interval_stats['path_len_mean'][i], self.num_timesteps)
                    self.writer.add_scalar(f'Metrics/Robot_{i}/Success_Rate', success_rate, self.num_timesteps)
                    self.writer.add_scalar(f'Metrics/Robot_{i}/Collision_Rate', collision_rate, self.num_timesteps)
                    
                    # Accumulate for General
                    metrics_to_sum['wall_collision'] += interval_stats['wall_collision'][i]
                    metrics_to_sum['robots_collision'] += interval_stats['robots_collision'][i]
                    metrics_to_sum['goals_target'] += interval_stats['goals'][i]
                    metrics_to_sum['episodes'] += episodes_count
                    total_rewards += interval_stats['rewards_sum'][i]
                    total_reward_mean += interval_stats['reward_mean'][i]
                    total_path_len_mean += interval_stats['path_len_mean'][i]
            
            elif hasattr(original_env, 'robots'):
                # Fallback code
                pass
                
            # Log General (Sum)
            map_name = original_env.parameters["map"]["map_name"]

            # 1. Map-Specific General (Sum)
            self.writer.add_scalar(f'{map_name}/General/Wall_Collision', metrics_to_sum['wall_collision'], self.num_timesteps)
            self.writer.add_scalar(f'{map_name}/General/Robots_Collision', metrics_to_sum['robots_collision'], self.num_timesteps)
            self.writer.add_scalar(f'{map_name}/General/Goals_Reached', metrics_to_sum['goals_target'], self.num_timesteps)
            self.writer.add_scalar(f'{map_name}/General/Rewards_Sum', total_rewards, self.num_timesteps)

            # 2. Map-Specific Average per Robot
            if num_robots > 0:
                self.writer.add_scalar(f'{map_name}/Average_Robot/Wall_Collision', metrics_to_sum['wall_collision'] / num_robots, self.num_timesteps)
                self.writer.add_scalar(f'{map_name}/Average_Robot/Robots_Collision', metrics_to_sum['robots_collision'] / num_robots, self.num_timesteps)
                self.writer.add_scalar(f'{map_name}/Average_Robot/Goals_Reached', metrics_to_sum['goals_target'] / num_robots, self.num_timesteps)
                self.writer.add_scalar(f'{map_name}/Average_Robot/Reward', total_rewards / num_robots, self.num_timesteps)
                
                # Path Length Mean
                avg_path_len = total_path_len_mean / num_robots
                self.writer.add_scalar(f'{map_name}/General/Path_Length_Mean', avg_path_len, self.num_timesteps)
                self.writer.add_scalar(f'{map_name}/Average_Robot/Path_Length_Mean', avg_path_len, self.num_timesteps)
                self.writer.add_scalar('General/Path_Length_Mean', avg_path_len, self.num_timesteps)

            # Global & Average Rates
            total_episodes = metrics_to_sum['episodes']
            if total_episodes > 0:
                global_success_rate = metrics_to_sum['goals_target'] / total_episodes
                global_collision_rate = (metrics_to_sum['wall_collision'] + metrics_to_sum['robots_collision']) / total_episodes
            else:
                global_success_rate = 0.0
                global_collision_rate = 0.0

            if num_robots > 0:
                self.writer.add_scalar(f'{map_name}/General/Reward_Mean_Avg', total_reward_mean / num_robots, self.num_timesteps)
                self.writer.add_scalar(f'{map_name}/General/Success_Rate', global_success_rate, self.num_timesteps)
                self.writer.add_scalar(f'{map_name}/General/Collision_Rate', global_collision_rate, self.num_timesteps)
                
            # 3. Global General (All Maps)
            self.writer.add_scalar('General/Wall_Collision', metrics_to_sum['wall_collision'], self.num_timesteps)
            self.writer.add_scalar('General/Robots_Collision', metrics_to_sum['robots_collision'], self.num_timesteps)
            self.writer.add_scalar('General/Goals_Reached', metrics_to_sum['goals_target'], self.num_timesteps)
            self.writer.add_scalar('General/Rewards_Sum', total_rewards, self.num_timesteps)
            self.writer.add_scalar('General/Success_Rate', global_success_rate, self.num_timesteps)
            self.writer.add_scalar('General/Collision_Rate', global_collision_rate, self.num_timesteps)
            
            if num_robots > 0:
                self.writer.add_scalar('General/Reward_Mean_Avg', total_reward_mean / num_robots, self.num_timesteps)

            # Original Custom Metrics (Legacy compatibility)
            if hasattr(original_env, 'robots') and len(original_env.robots) > 0:
                robot0_info = original_env.robots[0].get_information()
                custom_metrics = ['path_lenght_mean', 'wall_collision', 'robots_collision', 'goals_target', 'reward_mean' ]
                for metric in custom_metrics:
                    value = robot0_info.get(metric, 0)
                    self.logger.record(f'custom/{metric}', value)
        

        
            train_metrics = ['loss']
            for metric in train_metrics:
                value = self.logger.name_to_value.get(f'train/{metric}', 0)
                self.writer.add_scalar(f'train/{metric}', value, self.num_timesteps)

        return True

    def _on_training_end(self) -> None:
        self.writer.close()

# Antes de executar qualquer passo, verificar se o modelo está inicializado
if not model_initialized:
    raise RuntimeError("O modelo ainda não foi inicializado.")

# Treinamento do modelo
tensorboard_callback = TensorboardCallback()
model.learn(total_timesteps=total_timesteps, callback=tensorboard_callback)

# Fechar o escritor do TensorBoard
writer.close()

# Salve o modelo
date_time = datetime.datetime.now().isoformat()
date_time = date_time.replace(":", "_")
date_time = date_time.replace(".", "_")

# Use RUN_ID if passed by run_all.py
run_id = os.getenv("RUN_ID")
if run_id:
    run_name = f"DQN_train_{run_id}"
else:
    run_name = f"DQN_train_{parameters['map']['map_name']}_{date_time}"

# Salve o modelo DQN
model.save(f"trained_models/{run_name}")
# Salve o Replay Buffer (CRUCIAL para Curriculum Learning)
model.save_replay_buffer(f"trained_models/{run_name}_rb") # Adds .pkl automatically
# Salve o VecNormalize (muito importante para inferência correta)
env.save(f"vec_normalize/{run_name}_vecnormalize.pkl")