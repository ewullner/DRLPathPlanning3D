import os
import json
import datetime
from stable_baselines3 import DDPG
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
import numpy as np
import torch as th
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch.utils.tensorboard import SummaryWriter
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

# Importa o ambiente e a função que roda o servidor
from environment import SingleAgentEnv, run_global_websocket

# Carregar parâmetros
with open("parameters.json", "r") as parameters_file:
    parameters = json.load(parameters_file)

# --- INICIA O SERVIDOR DE VISUALIZAÇÃO AGORA (UMA VEZ SÓ) ---
if parameters["visualization"]["visualization"]:
    print(">>> Iniciando servidor de visualização global...")
    run_global_websocket() 
# -----------------------------------------------------------

total_timesteps = int(os.getenv("TOTAL_TIMESTEPS", parameters["train"]["total_train_timesteps"]))
verbose = parameters["train"]["verbose"]
state_dict_path = os.getenv("STATE_DICT_PATH", parameters["train"].get("state_dict_path", ""))
vecnorm_path = os.getenv("VECNORM_PATH", parameters["train"].get("vecnorm_path", ""))
learning_rate = parameters["train"]["learning_rate"]
gamma = parameters["train"]["gamma"]
tau = parameters["train"]["tau"]
batch_size = parameters["train"]["batch_size"]
buffer_size = parameters["train"]["buffer_size"]
learning_starts = parameters["train"]["learning_starts"]
train_freq = tuple(parameters["train"]["train_freq_ddpg"])
gradient_steps = parameters["train"]["gradient_steps"]
action_noise_sigma = parameters["train"].get("action_noise_sigma", 0.1)
action_noise_theta = parameters["train"].get("action_noise_theta", 0.15)

# Configuração do TensorBoard
# Configuração do TensorBoard
tensor_board_name = "DDPG"

# Use TB_LOG_DIR env var if set (by run_all.py), else default to 'runs'
tb_base_dir = os.getenv("TB_LOG_DIR", "runs")
writer = SummaryWriter(os.path.join(tb_base_dir, tensor_board_name))

model_initialized = False

# --- FASE 1: Verificação do Ambiente ---
print(">>> Criando ambiente para validação (check_env)...")
env = SingleAgentEnv(ddpg=True)
check_env(env)
print(">>> Ambiente validado com sucesso!")
# Nota: env.close() aqui só fecha o pygame se estiver aberto, mas NÃO mexe no WebSocket global.
env.close() 

# --- FASE 2: Configuração do Treino ---
n_actions = 3 
action_noise = OrnsteinUhlenbeckActionNoise(
    mean=np.zeros(n_actions),
    sigma=action_noise_sigma * np.ones(n_actions),
    theta=action_noise_theta
)

# FIX 28: Phase-Aware Learning Rate
# If loading a model (Transfer), use Lower LR (2e-5) to prevent catastrophic unlearning.
# If starting fresh, use Standard LR (1e-4).
current_lr = 2e-5 if (state_dict_path and os.path.exists(state_dict_path)) else 1e-4
if state_dict_path and os.path.exists(state_dict_path):
    print(f">>> CARREGANDO MODELO: Modo 'Fine-Tuning' ativado (LR={current_lr})")

custom_hyperparameters = {
    'learning_rate': current_lr, # FIX 28
    'batch_size': 256,
    'gamma': gamma,
    'verbose': verbose,
    'tau': 0.001, 
    'batch_size': 256, 
    'buffer_size': 25000 if "Part0" not in os.getenv("RUN_ID", "Part0") else 100000, # FIX 42: Flush "Empty Map" memories on transfer. Prevent Negative Transfer.
    'learning_starts': learning_starts,
    'train_freq': (200, "step"), # Aggressive optimization for FPS
    'gradient_steps': 3, # OPTIMIZATION: Kept at 3 (Ratio 0.015) for FPS.
    'action_noise': action_noise,
    'policy_kwargs': dict(
        features_extractor_class=CustomCombinedExtractor,
        n_critics=1,
        net_arch=[400, 300],
        optimizer_kwargs=dict(weight_decay=1e-4)
    )
}

print(">>> Inicializando ambiente de treino real...")
env = DummyVecEnv([lambda: SingleAgentEnv(ddpg=True)])

if os.path.exists(vecnorm_path):
    env = VecNormalize.load(vecnorm_path, env)
    print(f"VecNormalize carregado de {vecnorm_path}")
else:
    env = VecNormalize(env, norm_obs=True, norm_reward=True)
    print("Novo--->VecNormalize criado (norm_reward=True).")

if state_dict_path and os.path.exists(state_dict_path):
    # Avoid policy_kwargs mismatch error during load
    load_params = custom_hyperparameters.copy()
    if 'policy_kwargs' in load_params:
        del load_params['policy_kwargs']
    model = DDPG.load(state_dict_path, env, **load_params)
    print(f"Modelo carregado de {state_dict_path}")

    # LOAD REPLAY BUFFER (Fix for Catastrophic Forgetting)
    rb_path = state_dict_path.replace(".zip", "_rb.pkl")
    if os.path.exists(rb_path):
        print(f">>> CARREGANDO REPLAY BUFFER: {rb_path}")
        try:
            model.load_replay_buffer(rb_path)
        except Exception as e:
            print(f">>> AVISO: ARQUIVO DE BUFFER CORROMPIDO ({e}).")
            print(">>> Ignorando buffer antigo e iniciando com Buffer Vazio (Pesos do modelo preservados).")
    else:
        print(f">>> AVISO: Replay Buffer não encontrado em {rb_path}. Começando com buffer vazio.")
else:
    model = DDPG("MultiInputPolicy", env, **custom_hyperparameters)
    print(f"Novo--->Criando Modelo DDPG usando MultiInputPolicy.")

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

            elif hasattr(original_env, 'robots') and len(original_env.robots) > 0:
                # Fallback code
                pass
                
            # Log General (Sum)
            map_name = original_env.parameters["map"]["map_name"]
            
            # 1. Map-Specific General (Sum)
            self.writer.add_scalar(f'{map_name}/General/Wall_Collision', metrics_to_sum['wall_collision'], self.num_timesteps)
            self.writer.add_scalar(f'{map_name}/General/Robots_Collision', metrics_to_sum['robots_collision'], self.num_timesteps)
            self.writer.add_scalar(f'{map_name}/General/Goals_Reached', metrics_to_sum['goals_target'], self.num_timesteps)
            self.writer.add_scalar(f'{map_name}/General/Rewards_Sum', total_rewards, self.num_timesteps)
            if num_robots > 0:
                self.writer.add_scalar(f'{map_name}/General/Reward_Mean_Avg', total_reward_mean / num_robots, self.num_timesteps)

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

            # Original Custom Metrics (Legacy)
            if hasattr(original_env, 'robots') and len(original_env.robots) > 0:
                 info_metrics = ['wall_collision', 'robots_collision', 'path_lenght_mean', 'goals_target', 'rewards', 'reward_mean' ]
                 # Note: Code structure here was slightly different in previous view (loop logic).
                 # I will simplify to match the PPO structure which we overwrite cleanly.
                 robot0_info = original_env.robots[0].get_information()
                 custom_metrics = ['path_lenght_mean', 'wall_collision', 'robots_collision', 'goals_target', 'reward_mean' ]
                 for metric in custom_metrics:
                     value = robot0_info.get(metric, 0)
                     self.logger.record(f'custom/{metric}', value)
    
            train_metrics = ['actor_loss', 'critic_loss']
            for metric in train_metrics:
                value = self.logger.name_to_value.get(f'train/{metric}', 0)
                self.writer.add_scalar(f'train/{metric}', value, self.num_timesteps)
        
        # --- Noise Decay Logic ---
        # Linearly decay sigma from initial to 0.05
        # We access the noise object via the model
        if hasattr(self.model, 'action_noise') and self.model.action_noise is not None:
            # Setup initial sigma if not stored
            if not hasattr(self, 'initial_sigma'):
                self.initial_sigma = self.model.action_noise._sigma.copy()
            
            progress = self.num_timesteps / self.locals['total_timesteps']
            current_sigma = self.initial_sigma * (1 - progress) + 0.1 * progress
            self.model.action_noise._sigma = current_sigma
            # Log sigma (Only every 1000 steps to save performance)
            if self.num_timesteps % 1000 == 0:
                self.writer.add_scalar('Train/Action_Noise_Sigma', np.mean(current_sigma), self.num_timesteps)

        return True

    def _on_training_end(self) -> None:
        self.writer.close()

if not model_initialized:
    raise RuntimeError("O modelo ainda não foi inicializado.")

print(">>> Iniciando loop de aprendizado...")
tensorboard_callback = TensorboardCallback()
model.learn(total_timesteps=total_timesteps, callback=tensorboard_callback)

writer.close()

date_time = datetime.datetime.now().isoformat()
date_time = date_time.replace(":", "_")
date_time = date_time.replace(".", "_")

# Use RUN_ID if passed by run_all.py
run_id = os.getenv("RUN_ID")
if run_id:
    run_name = f"DDPG_train_{run_id}"
else:
    run_name = f"DDPG_train_{parameters['map']['map_name']}_{date_time}"

# Salve o modelo DDPG
model.save(f"trained_models/{run_name}")
print(f"Modelo salvo em trained_models/{run_name}")
# Salve o Replay Buffer (Sinergia com DQN)
model.save_replay_buffer(f"trained_models/{run_name}_rb")
# Salve o VecNormalize (muito importante para inferência correta)
env.save(f"vec_normalize/{run_name}_vecnormalize.pkl")
print(f"VecNormalize salvo em vec_normalize/{run_name}_vecnormalize.pkl")

env.close()