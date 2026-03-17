import os
import json
import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from environment import SingleAgentEnv, run_global_websocket # Importa função do websocket
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
#from stable_baselines3.common.vec_env import SubprocVecEnv
import torch as th
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch.utils.tensorboard import SummaryWriter
import numpy as np

class CustomCNN(BaseFeaturesExtractor):
    """
    CNN for 15x15x15 grids (treated as 15 channels of 15x15 images).
    """
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0] # Expects (15, 15, 15) -> 15 Channels
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        # Compute shape by doing one forward pass
        with th.no_grad():
            sample = th.as_tensor(observation_space.sample()[None]).float()
            # SB3 relies on channel-first. Gym Box is usually (H,W,C) or (C,H,W). 
            # If shape is (15,15,15), PyTorch takes it as (N, 15, 15, 15).
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))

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
                # Calculate size: e.g. Box(3,) -> 3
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
n_steps = parameters["train"]["n_steps"]
batch_size = parameters["train"]["batch_size"]
n_epochs = parameters["train"]["n_epochs"]
gamma = parameters["train"]["gamma"]
clip_range = parameters["train"]["clip_range"]
gae_lambda = parameters["train"]["gae_lambda"]
verbose = parameters["train"]["verbose"]
state_dict_path = os.getenv("STATE_DICT_PATH", parameters["train"].get("state_dict_path", ""))
vecnorm_path = os.getenv("VECNORM_PATH", parameters["train"].get("vecnorm_path", ""))

# Configuração do TensorBoard
# Configuração do TensorBoard
# Configuração do TensorBoard
tensor_board_name = "PPO"

# Use TB_LOG_DIR env var if set (by run_all.py), else default to 'runs'
tb_base_dir = os.getenv("TB_LOG_DIR", "runs")
# writer = SummaryWriter(os.path.join(tb_base_dir, tensor_board_name)) # REMOVIDO PARA EVITAR DUPLICIDADE

# Variável de controle para verificar se o modelo foi inicializado
model_initialized = False

# Crie o ambiente
env = SingleAgentEnv()

# Verifique se o ambiente está funcionando corretamente
check_env(env)

# Definir hiperparâmetros personalizados (opção de diminuir: lambda f: learning_rate * f )
# Definir hiperparâmetros personalizados (opção de diminuir: lambda f: learning_rate * f )
custom_hyperparameters = {
    'learning_rate': learning_rate,
    'n_steps': 2048, # Garante buffer cheio suficiente
    'batch_size': 1024, # Aumentado para 1024 para treino mais estável e rápido
    'n_epochs': n_epochs,
    'gamma': gamma,
    'clip_range': clip_range,
    'gae_lambda': gae_lambda,
    'ent_coef': 0.01, # Força exploração
    'verbose': verbose,
    'policy_kwargs': dict(
        features_extractor_class=CustomCombinedExtractor,
    )
}

# Helper para criar ambiente
def make_env():
    # Retorna uma função que cria o ambiente
    # Necessário para SubprocVecEnv funcionar corretamente
    def _init():
        e = SingleAgentEnv()
        return e
    return _init

# Cria o ambiente vetorizado com 4 processos para maior diversidade de amostras
from stable_baselines3.common.vec_env import SubprocVecEnv
# Usa make_env() para gerar as factories
if __name__ == "__main__":
    env = SubprocVecEnv([make_env() for _ in range(4)])
else:
    # Fallback se importado (não deveria acontecer, mas evita erro de indentação solta)
    env = DummyVecEnv([lambda: SingleAgentEnv()])

# Carrega VecNormalize
if os.path.exists(vecnorm_path):
    env = VecNormalize.load(vecnorm_path, env)
    print(f"VecNormalize carregado de {vecnorm_path}")
else:
    env = VecNormalize(env, norm_obs=False, norm_reward=True)
    print("Novo--->VecNormalize criado (norm_obs=False).")

# Verificar se há um modelo existente para ser carregado
if state_dict_path and os.path.exists(state_dict_path):
    # Fix for 'ValueError: specified policy kwargs do not equal stored' due to __mp_main__ mismatch
    load_params = custom_hyperparameters.copy()
    if 'policy_kwargs' in load_params:
        del load_params['policy_kwargs']
    model = PPO.load(state_dict_path, env, **load_params)
    print(f"Modelo carregado de {state_dict_path}")
else:
    # Crie o modelo PPO usando MultiInputPolicy com hiperparâmetros personalizados
    model = PPO("MultiInputPolicy", env, **custom_hyperparameters)
    print(f"Novo--->Criando Modelo PPO usando MultiInputPolicy.")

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
        if self.num_timesteps % 1000 == 0:

            # Use env_method to be compatible with both DummyVecEnv and SubprocVecEnv
            try:
                # Get stats from the first environment (index 0)
                interval_stats_list = self.training_env.env_method("get_interval_stats", indices=[0])
                interval_stats = interval_stats_list[0]
            except Exception as e:
                print(f"Error getting stats: {e}")
                interval_stats = None
            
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
            
            if interval_stats:
                # interval_stats = original_env.get_interval_stats() 
                # ^ Already fetched above
                
                # We need num_robots. Can get via get_attr or assume from stats size
                # num_robots = original_env.num_robots
                try:
                    num_robots = self.training_env.get_attr("num_robots", indices=[0])[0]
                except:
                    num_robots = 1 # Fallback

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
            

                
            # Log General (Sum) -> Runs regardless of data source
            # STRICT ERROR HANDLING: If we can't get the parameters, we MUST fail.
            env_parameters_list = self.training_env.get_attr("parameters", indices=[0])
            if not env_parameters_list:
                raise RuntimeError("CRITICAL: Could not retrieve environment parameters from worker 0. Map name unknown.")
            
            env_parameters = env_parameters_list[0]
            if "map" not in env_parameters or "map_name" not in env_parameters["map"]:
                raise ValueError(f"CRITICAL: Environment parameters missing 'map_name'. Params: {env_parameters}")
                
            map_name = env_parameters["map"]["map_name"]
            print(f"[DEBUG] Logging metrics for Map: {map_name}") # Explicit debug log
            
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
            # Note: Average Rate = (Sum Goals / Sum Episodes) OR (Sum Rates / Num Robots)?
            # Mathematically, "Global Success Rate" usually means Total Goals / Total Episodes across all robots.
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

            # Original Custom Metrics (Maybe redundant now, but keeping for compatibility)
            # Just taking Robot 0 as representative for "custom/" or maybe average?
            # Existing code took Robot 0. I will keep it but maybe it's less useful now.
            # Actually, standardizing on Robot 0 for "custom/" is fine for legacy views.
            # Original Custom Metrics logic removed as original_env is not available in SubprocVecEnv.
            # All relevant metrics are already logged via the detailed writers above.
    
            train_metrics = ['approx_kl', 'entropy_loss', 'explained_variance', 'loss', 'policy_gradient_loss', 'value_loss']
            for metric in train_metrics:
                value = self.logger.name_to_value.get(f'train/{metric}', 0)
                self.writer.add_scalar(f'train/{metric}', value, self.num_timesteps)
        
        return True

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
# writer.close() # Removido

# Salve o modelo
date_time = datetime.datetime.now().isoformat()
date_time = date_time.replace(":", "_")
date_time = date_time.replace(".", "_")

# Use RUN_ID if passed by run_all.py
run_id = os.getenv("RUN_ID")
if run_id:
    run_name = f"PPO_train_{run_id}"
else:
    run_name = f"PPO_train_{parameters['map']['map_name']}_{date_time}"

# Salve o modelo PPO
model.save(f"trained_models/{run_name}")
# Salve o VecNormalize (muito importante para inferência correta)
env.save(f"vec_normalize/{run_name}_vecnormalize.pkl")