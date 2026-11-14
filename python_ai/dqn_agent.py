"""
Agente DDQN para la decision "que hago con el balon" en CacharranesFC.

Espacio de estado: 10 valores normalizados (ver construir_vector_estado en ai_server.py)
Espacio de acciones (5, discretas):
    0 = disparar_arco
    1 = pasar_companero_mas_cercano
    2 = pasar_companero_mas_adelantado
    3 = driblar_frente
    4 = driblar_hacia_banda
"""

import random
import collections
import torch
import torch.nn as nn
import torch.optim as optim

ESTADO_DIM = 10
NUM_ACCIONES = 5
NOMBRES_ACCIONES = [
    "disparar_arco",
    "pasar_companero_mas_cercano",
    "pasar_companero_mas_adelantado",
    "driblar_frente",
    "driblar_hacia_banda",
]


class QNetwork(nn.Module):
    """Red simple: 10 entradas -> 2 capas ocultas -> 5 valores Q (uno por accion)."""

    def __init__(self, estado_dim=ESTADO_DIM, num_acciones=NUM_ACCIONES):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(estado_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_acciones),
        )

    def forward(self, x):
        return self.red(x)


class ReplayBuffer:
    """Almacena transiciones (estado, accion, recompensa, estado_siguiente, terminado)."""

    def __init__(self, capacidad=50000):
        self.buffer = collections.deque(maxlen=capacidad)

    def guardar(self, estado, accion, recompensa, estado_siguiente, terminado):
        self.buffer.append((estado, accion, recompensa, estado_siguiente, terminado))

    def muestrear(self, batch_size):
        lote = random.sample(self.buffer, batch_size)
        estados, acciones, recompensas, estados_sig, terminados = zip(*lote)
        return (
            torch.tensor(estados, dtype=torch.float32),
            torch.tensor(acciones, dtype=torch.int64),
            torch.tensor(recompensas, dtype=torch.float32),
            torch.tensor(estados_sig, dtype=torch.float32),
            torch.tensor(terminados, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DDQNAgent:
    def __init__(
        self,
        estado_dim=ESTADO_DIM,
        num_acciones=NUM_ACCIONES,
        gamma=0.99,
        lr=1e-3,
        epsilon_inicial=1.0,
        epsilon_final=0.05,
        epsilon_decay_pasos=3000,
        batch_size=32,
        pasos_entre_sync_target=500,
    ):
        self.num_acciones = num_acciones
        self.gamma = gamma
        self.batch_size = batch_size
        self.pasos_entre_sync_target = pasos_entre_sync_target

        self.epsilon = epsilon_inicial
        self.epsilon_final = epsilon_final
        self.epsilon_decay = (epsilon_inicial - epsilon_final) / epsilon_decay_pasos

        self.red_online = QNetwork(estado_dim, num_acciones)
        self.red_target = QNetwork(estado_dim, num_acciones)
        self.red_target.load_state_dict(self.red_online.state_dict())
        self.red_target.eval()

        self.optimizador = optim.Adam(self.red_online.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.pasos_dados = 0

    def seleccionar_accion(self, vector_estado, entrenando=True):
        """epsilon-greedy. vector_estado: lista de 10 floats."""
        if entrenando and random.random() < self.epsilon:
            return random.randint(0, self.num_acciones - 1)

        with torch.no_grad():
            x = torch.tensor([vector_estado], dtype=torch.float32)
            q_valores = self.red_online(x)
            return int(torch.argmax(q_valores, dim=1).item())

    def guardar_transicion(self, estado, accion, recompensa, estado_siguiente, terminado):
        self.buffer.guardar(estado, accion, recompensa, estado_siguiente, terminado)

    def actualizar_epsilon(self):
        self.epsilon = max(self.epsilon_final, self.epsilon - self.epsilon_decay)

    def entrenar_paso(self):
        """Un paso de entrenamiento DDQN. No hace nada si el buffer aun no tiene
        suficientes muestras. Devuelve la perdida (float) o None si no entreno."""
        if len(self.buffer) < self.batch_size:
            return None

        estados, acciones, recompensas, estados_sig, terminados = self.buffer.muestrear(
            self.batch_size
        )

        # Q(s,a) actual, segun la red online
        q_actual = self.red_online(estados).gather(1, acciones.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: la red ONLINE elige la mejor accion siguiente...
            mejor_accion_siguiente = torch.argmax(self.red_online(estados_sig), dim=1)
            # ...pero la red TARGET evalua cuanto vale esa accion (evita sobreestimacion)
            q_siguiente = self.red_target(estados_sig).gather(
                1, mejor_accion_siguiente.unsqueeze(1)
            ).squeeze(1)
            y = recompensas + self.gamma * q_siguiente * (1.0 - terminados)

        perdida = nn.functional.mse_loss(q_actual, y)

        self.optimizador.zero_grad()
        perdida.backward()
        self.optimizador.step()

        self.pasos_dados += 1
        if self.pasos_dados % self.pasos_entre_sync_target == 0:
            self.red_target.load_state_dict(self.red_online.state_dict())

        self.actualizar_epsilon()
        return float(perdida.item())

    def guardar_modelo(self, ruta):
        checkpoint = {
            "pesos": self.red_online.state_dict(),
            "epsilon": self.epsilon,
            "pasos_dados": self.pasos_dados,
        }
        torch.save(checkpoint, ruta)

    def cargar_modelo(self, ruta):
        checkpoint = torch.load(ruta, map_location="cpu")
        self.red_online.load_state_dict(checkpoint["pesos"])
        self.red_target.load_state_dict(checkpoint["pesos"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon)
        self.pasos_dados = checkpoint.get("pasos_dados", 0)
