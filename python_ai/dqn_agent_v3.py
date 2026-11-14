"""
dqn_agent_v3.py -- Agente DDQN con mascara de acciones invalidas (igual que v2)
mas persistencia del buffer de experiencia para aprendizaje continuo.

Estado: 29 valores. Acciones (5): tirar, pase_seguro, pase_adelante, conducir, proteger
"""

import os
import pickle
import random
import collections
import threading
import torch
import torch.nn as nn
import torch.optim as optim

ESTADO_DIM = 29
NUM_ACCIONES = 5
NOMBRES_ACCIONES = ["tirar", "pase_seguro", "pase_adelante", "conducir", "proteger"]


class QNetwork(nn.Module):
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
    """Guarda (estado, accion, recompensa, estado_sig, terminado, mascara_sig)."""

    def __init__(self, capacidad=50000):
        self.buffer = collections.deque(maxlen=capacidad)
        self.lock = threading.Lock()

    def guardar(self, *transicion):
        with self.lock:
            self.buffer.append(transicion)

    def muestrear(self, n):
        with self.lock:
            lote = random.sample(list(self.buffer), n)
        e, a, r, es, t, m = zip(*lote)
        return (
            torch.tensor(e, dtype=torch.float32),
            torch.tensor(a, dtype=torch.int64),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(es, dtype=torch.float32),
            torch.tensor(t, dtype=torch.float32),
            torch.tensor(m, dtype=torch.bool),
        )

    def volcar(self):
        with self.lock:
            return list(self.buffer)

    def cargar(self, lista):
        with self.lock:
            self.buffer.clear()
            self.buffer.extend(lista)

    def __len__(self):
        return len(self.buffer)


class DDQNAgent:
    def __init__(
        self,
        gamma=0.95,
        lr=1e-3,
        epsilon_inicial=1.0,
        epsilon_final=0.05,
        epsilon_decay_pasos=8000,
        batch_size=32,
        pasos_entre_sync_target=500,
    ):
        self.gamma = gamma
        self.batch_size = batch_size
        self.pasos_entre_sync_target = pasos_entre_sync_target

        self.epsilon = epsilon_inicial
        self.epsilon_final = epsilon_final
        self.epsilon_decay = (epsilon_inicial - epsilon_final) / epsilon_decay_pasos

        self.red_online = QNetwork()
        self.red_target = QNetwork()
        self.red_target.load_state_dict(self.red_online.state_dict())
        self.red_target.eval()

        self.optimizador = optim.Adam(self.red_online.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.pasos_dados = 0
        self.total_guardadas = 0
        self.lock_red = threading.Lock()

    def seleccionar_accion(self, vector_estado, mascara, entrenando=True):
        """epsilon-greedy solo entre las acciones validas (mascara = lista de bool)."""
        validas = [i for i, ok in enumerate(mascara) if ok]
        if not validas:
            return None
        if entrenando and random.random() < self.epsilon:
            return random.choice(validas)
        with self.lock_red, torch.no_grad():
            q = self.red_online(torch.tensor([vector_estado], dtype=torch.float32))[0]
            return max(validas, key=lambda i: float(q[i]))

    def guardar_transicion(self, estado, accion, recompensa, estado_sig, terminado, mascara_sig):
        self.buffer.guardar(estado, accion, recompensa, estado_sig, float(terminado), list(mascara_sig))
        self.total_guardadas += 1

    def entrenar_paso(self):
        if len(self.buffer) < self.batch_size:
            return None

        e, a, r, es, t, m = self.buffer.muestrear(self.batch_size)

        with self.lock_red:
            q_actual = self.red_online(e).gather(1, a.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                # Double DQN: la red online elige (solo entre acciones validas), la target evalua
                q_sig_online = self.red_online(es).masked_fill(~m, -1e9)
                mejor = torch.argmax(q_sig_online, dim=1)
                q_sig = self.red_target(es).gather(1, mejor.unsqueeze(1)).squeeze(1)
                y = r + self.gamma * q_sig * (1.0 - t)

            perdida = nn.functional.smooth_l1_loss(q_actual, y)
            self.optimizador.zero_grad()
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(self.red_online.parameters(), 10.0)
            self.optimizador.step()

            self.pasos_dados += 1
            if self.pasos_dados % self.pasos_entre_sync_target == 0:
                self.red_target.load_state_dict(self.red_online.state_dict())

        self.epsilon = max(self.epsilon_final, self.epsilon - self.epsilon_decay)
        return float(perdida.item())

    def guardar_modelo(self, ruta):
        with self.lock_red:
            torch.save(
                {
                    "pesos": self.red_online.state_dict(),
                    "epsilon": self.epsilon,
                    "pasos_dados": self.pasos_dados,
                },
                ruta,
            )

    def cargar_modelo(self, ruta):
        ck = torch.load(ruta, map_location="cpu")
        self.red_online.load_state_dict(ck["pesos"])
        self.red_target.load_state_dict(ck["pesos"])
        self.epsilon = ck.get("epsilon", self.epsilon)
        self.pasos_dados = ck.get("pasos_dados", 0)

    def guardar_buffer(self, ruta):
        datos = self.buffer.volcar()
        tmp = ruta + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(datos, f, protocol=4)
        os.replace(tmp, ruta)   # escritura atomica: nunca queda un archivo a medias

    def cargar_buffer(self, ruta):
        with open(ruta, "rb") as f:
            self.buffer.cargar(pickle.load(f))
