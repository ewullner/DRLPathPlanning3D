
import json
import numpy as np
import time
from environment import SingleAgentEnv

def test_environment_sanity():
    print(">>> Iniciando Teste de Sanidade do Ambiente (debug_env_sanity.py)...")
    
    # Forçar visualização OFF para ser rápido, ou ON? Vamos deixar OFF e confiar nos logs
    # Mas se eu pudesse salvar frames seria bom. Vamos apenas logar texto.
    
    env = SingleAgentEnv()
    
    n_episodes = 20
    survival_steps = []
    termination_causes = {"wall": 0, "robot": 0, "mobile": 0, "goal": 0, "timeout": 0}
    
    print(f"\n running {n_episodes} random episodes with randomized_env_config={env.randomize_env}...")
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        steps = 0
        cause = "timeout"
        
        # Leitura inicial
        robot_pos = env.robots[0].agent_global_position
        target_pos = env.target_position
        dist = np.linalg.norm(robot_pos - target_pos)
        print(f"Ep {ep}: Start Pos {robot_pos}, Target {target_pos}, Dist {dist:.2f}")
        
        # Check colisão imediata no spawn
        x,y,z = robot_pos.astype(int)
        if env.grid_matrix[x,y,z] == env.occupied_cells:
            print("!!! ALERTA: ROBOT NASCEU EM COLISAO !!!")
        
        while not done:
            # Ação aleatória válida para o SingleAgentEnv (que espera lista se for PPO ou int se for DQN)
            # Vamos simular PPO (MultiDiscrete array) pois é o padrão
            action = [np.random.randint(0, 26)] # 1 robot
            
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            
            if terminated:
                # Descobrir causa
                # Hack: verificar logs internos do env ou inferir pelo reward
                if reward <= -1.0: # Colisão
                     if env.log_coll_wall[0] > 0: cause = "wall"
                     elif env.log_coll_rob[0] > 0: cause = "robot"
                     # mobile log nao ta facil acesso direto no env.log_coll... na vdd ta no info?
                     else: cause = "collision_unknown"
                elif reward >= 10.0:
                    cause = "goal"
                done = True
            elif truncated:
                cause = "timeout"
                done = True
                
            if done:
                print(f"   -> Fim Ep {ep}: Steps={steps}, Cause={cause}, Reward={reward:.2f}")
                survival_steps.append(steps)
                if cause in termination_causes: termination_causes[cause] += 1
                else: termination_causes["wall"] += 1 # Assume wall default se collision unknown

    print("\n=== RELATÓRIO DE SANIDADE ===")
    print(f"Média de Steps de Sobrevivência: {np.mean(survival_steps):.2f}")
    print(f"Causas de Término: {termination_causes}")
    
    if np.mean(survival_steps) < 2.0:
        print(">>> DIAGNÓSTICO: O ambiente está matando o agente instantaneamente. Verifique o SPAWN.")
    elif termination_causes["goal"] == 0:
        print(">>> DIAGNÓSTICO: Nenhum objetivo alcançado no random walk (Esperado se for difícil, mas 0% é duro).")
    else:
        print(">>> DIAGNÓSTICO: O ambiente parece funcional. O problema deve ser o Treino.")

if __name__ == "__main__":
    test_environment_sanity()
