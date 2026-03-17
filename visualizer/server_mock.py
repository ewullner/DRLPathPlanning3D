import asyncio
import websockets
import json
import math

# Configurações do Grid
GRID_SIZE = 15

async def environment_handler(websocket):
    print("Cliente conectado! Enviando dados de simulação...")
    
    # Estado inicial simulado
    drone_pos = [0.0, 0.0, 0.0]
    target_pos = [12, 12, 10]
    
    # Obstáculos móveis simulados
    obstacles = [
        {"pos": [5, 5, 5], "dir": 1},
        {"pos": [10, 2, 8], "dir": -1}
    ]

    t = 0
    try:
        while True:
            # 1. Simula movimento do drone (uma espiral ascendente)
            t += 0.1
            drone_pos[0] = 7 + 6 * math.cos(t)  # X circular
            drone_pos[1] = 7 + 6 * math.sin(t)  # Y circular
            drone_pos[2] = (drone_pos[2] + 0.1) % GRID_SIZE # Z subindo
            
            # 2. Simula obstaculos se movendo
            for obs in obstacles:
                obs["pos"][0] += 0.1 * obs["dir"]
                if obs["pos"][0] > 14 or obs["pos"][0] < 1: obs["dir"] *= -1

            # 3. Monta o pacote JSON
            data = {
                "grid_size": GRID_SIZE,
                "target": target_pos,
                "robots": [
                    {"id": 0, "position": drone_pos}
                ],
                "dynamic_obstacles": [o["pos"] for o in obstacles]
            }

            await websocket.send(json.dumps(data))
            await asyncio.sleep(0.05) # 20 FPS

    except websockets.exceptions.ConnectionClosed:
        print("Cliente desconectado.")

async def main():
    async with websockets.serve(environment_handler, "localhost", 8765):
        print("Servidor WebSocket rodando em ws://localhost:8765")
        # CORREÇÃO AQUI: Future com 'F' maiúsculo bloqueia a execução para sempre
        await asyncio.Future()  

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nServidor parado.")
