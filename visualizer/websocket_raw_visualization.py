import asyncio
import websockets
import json

async def monitor_environment():
    uri = "ws://localhost:8765"
    print(f"Connecting to {uri}...")
    try:
        async with websockets.connect(uri) as websocket:
            print("Connected! Waiting for data...")
            while True:
                message = await websocket.recv()
                data = json.loads(message)
                
                # Check structure
                if "robots" in data:
                    robots = data["robots"]
                    for robot in robots:
                        rid = robot["id"]
                        pos = robot["position"]
                        # Format output as requested: "Posição atual do drone: (X, Y)"
                        print(f"Posição atual do drone {rid}: ({pos[0]:.2f}, {pos[1]:.2f})")
                        
                if "dynamic_obstacles" in data:
                    dyn = data["dynamic_obstacles"]
                    if len(dyn) > 0:
                        print(f"  Dynamic Objects visible: {len(dyn)}")

    except ConnectionRefusedError:
        print("Connection failed. Is the environment running?")
    except websockets.exceptions.ConnectionClosed as e:
        print(f"Connection closed: {e}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    try:
        asyncio.run(monitor_environment())
    except KeyboardInterrupt:
        print("\nExiting...")
