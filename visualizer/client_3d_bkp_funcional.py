import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import asyncio
import websockets
import json
import threading
import math

# Configurações Visuais
WINDOW_SIZE = (1000, 800)
GRID_DIM = 15
SCALE_FACTOR = 2.0  # Fator para aumentar o tamanho visual dos objetos

class Visualizer3D:
    def __init__(self):
        self.data = None
        self.drone_path = []
        self.lock = threading.Lock()
        self.running = True

        # Cores (R, G, B)
        self.COLOR_BG = (1.0, 1.0, 1.0) # Fundo Branco (como livro)
        self.COLOR_GRID = (0.7, 0.7, 0.7)
        self.COLOR_DRONE = (0.0, 0.0, 1.0) # Azul
        self.COLOR_TARGET = (1.0, 0.0, 0.0) # Vermelho
        self.COLOR_OBSTACLE = (1.0, 0.6, 0.0) # Laranja

    def init_opengl(self):
        pygame.init()
        pygame.display.set_mode(WINDOW_SIZE, DOUBLEBUF | OPENGL)
        pygame.display.set_caption("Drone 3D Path Planning Visualization")
        
        # Configuração da Câmera (Perspectiva)
        glMatrixMode(GL_PROJECTION)
        gluPerspective(45, (WINDOW_SIZE[0]/WINDOW_SIZE[1]), 0.1, 100.0)
        
        glMatrixMode(GL_MODELVIEW)
        glEnable(GL_DEPTH_TEST)
        
        # Habilitar iluminação simples para as esferas ficarem 3D
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        
        # Posicionar a luz
        glLightfv(GL_LIGHT0, GL_POSITION, (10, 10, 10, 1))

        # Posicionamento da Câmera (Estilo Livro de Cálculo)
        # Olhando para o centro do cubo (7.5, 7.5, 7.5)
        # De uma posição elevada e diagonal
        gluLookAt(
            -10, -10, 25,  # Posição da Câmera (X, Y, Z)
            7.5, 7.5, 7.5, # Ponto para onde olha (Centro do Grid)
            0, 0, 1        # Vetor Up (Z é para cima)
        )

    def draw_sphere(self, x, y, z, radius, color):
        glPushMatrix()
        glTranslatef(x, y, z)
        glColor3f(*color)
        sphere = gluNewQuadric()
        gluSphere(sphere, radius, 16, 16)
        glPopMatrix()

    def draw_grid_box(self):
        glDisable(GL_LIGHTING) # Grid deve ser cor sólida
        
        # --- PARTE 1: Desenhar a Caixa (Linhas Finas) ---
        glColor3f(*self.COLOR_GRID)
        glLineWidth(1)
        
        glBegin(GL_LINES)
        # Desenha apenas a caixa delimitadora principal
        corners = [
            (0,0,0), (15,0,0), (15,15,0), (0,15,0), # Base
            (0,0,15), (15,0,15), (15,15,15), (0,15,15) # Topo
        ]
        edges = [
            (0,1), (1,2), (2,3), (3,0), # Base lines
            (4,5), (5,6), (6,7), (7,4), # Top lines
            (0,4), (1,5), (2,6), (3,7)  # Vertical pillars
        ]
        
        for e in edges:
            glVertex3f(*corners[e[0]])
            glVertex3f(*corners[e[1]])
        glEnd() # <--- OBRIGATÓRIO fechar aqui antes de mudar o glLineWidth

        # --- PARTE 2: Desenhar Eixos (Linhas Grossas) ---
        glLineWidth(3) # Agora podemos mudar a espessura
        glBegin(GL_LINES)
        
        # Eixo X (Vermelho)
        glColor3f(1, 0, 0); glVertex3f(0, 0, 0); glVertex3f(5, 0, 0)
        # Eixo Y (Verde)
        glColor3f(0, 1, 0); glVertex3f(0, 0, 0); glVertex3f(0, 5, 0)
        # Eixo Z (Azul)
        glColor3f(0, 0, 1); glVertex3f(0, 0, 0); glVertex3f(0, 0, 5)
        
        glEnd()
        glLineWidth(1) # Reseta para o padrão

        # --- PARTE 3: Grid "Chão" transparente ---
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(0.8, 0.8, 0.8, 0.3)
        
        glBegin(GL_LINES)
        for i in range(GRID_DIM + 1):
            glVertex3f(i, 0, 0); glVertex3f(i, GRID_DIM, 0)
            glVertex3f(0, i, 0); glVertex3f(GRID_DIM, i, 0)
        glEnd()
        
        glDisable(GL_BLEND)
        glEnable(GL_LIGHTING)

    def draw_path(self):
        if len(self.drone_path) < 2: return
        glDisable(GL_LIGHTING)
        glColor3f(*self.COLOR_DRONE)
        glLineWidth(2)
        glBegin(GL_LINE_STRIP)
        for p in self.drone_path:
            glVertex3f(p[0], p[1], p[2])
        glEnd()
        glEnable(GL_LIGHTING)

    async def websocket_listener(self):
        uri = "ws://localhost:8765"
        print(f"Tentando conectar a {uri}...")
        try:
            async with websockets.connect(uri) as websocket:
                print("Conectado ao servidor!")
                while self.running:
                    msg = await websocket.recv()
                    data = json.loads(msg)
                    
                    with self.lock:
                        self.data = data
                        # Atualizar rastro
                        if "robots" in data and len(data["robots"]) > 0:
                            pos = data["robots"][0]["position"]
                            # Só adiciona se moveu (para não lotar memória)
                            if not self.drone_path or self.drone_path[-1] != pos:
                                self.drone_path.append(pos)
        except Exception as e:
            print(f"Erro no WebSocket: {e}")

    def run(self):
        self.init_opengl()
        
        # Iniciar thread do websocket
        ws_thread = threading.Thread(target=lambda: asyncio.run(self.websocket_listener()))
        ws_thread.daemon = True
        ws_thread.start()

        clock = pygame.time.Clock()

        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False

            # Limpar tela
            glClearColor(*self.COLOR_BG, 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            self.draw_grid_box()

            with self.lock:
                if self.data:
                    # Desenhar Target
                    tgt = self.data.get("target")
                    if tgt:
                        self.draw_sphere(tgt[0], tgt[1], tgt[2], 0.5, self.COLOR_TARGET)
                    
                    # Desenhar Obstáculos Móveis
                    obs_list = self.data.get("dynamic_obstacles", [])
                    for obs in obs_list:
                         # Assume obs é [x,y,z]
                         # Se no JSON vier diferente, ajuste aqui
                         self.draw_sphere(obs[0], obs[1], obs[2], 0.4, self.COLOR_OBSTACLE)

                    # Desenhar Rastro
                    self.draw_path()

                    # Desenhar Drone
                    robots = self.data.get("robots", [])
                    for r in robots:
                        pos = r["position"]
                        self.draw_sphere(pos[0], pos[1], pos[2], 0.4, self.COLOR_DRONE)

            pygame.display.flip()
            clock.tick(30) # 30 FPS na renderização

        pygame.quit()

if __name__ == "__main__":
    viz = Visualizer3D()
    viz.run()
