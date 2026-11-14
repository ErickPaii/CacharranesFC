from dqn_agent import DDQNAgent, NOMBRES_ACCIONES
import socket
import json
import math
import threading
import time
import threading
import time
HOST = "127.0.0.1"
PORT = 5000

import os

agente = DDQNAgent()
RUTA_MODELO = "modelo_ddqn.pt"
MODO_EVALUACION = False  # cambiar a True para evaluar sin exploracion ni entrenamiento
if os.path.exists(RUTA_MODELO):
    agente.cargar_modelo(RUTA_MODELO)
    print(f"Modelo cargado: epsilon={agente.epsilon:.3f} pasos_dados={agente.pasos_dados}")
else:
    print("No hay modelo previo, arrancando desde cero.")

def bucle_entrenamiento():
    ultimo_tamano_buffer = 0
    ultimo_reporte = time.time()
    ultimo_guardado = time.time()
    while True:
        tamano_actual = len(agente.buffer)
        if tamano_actual > ultimo_tamano_buffer:
            try:
                perdida = agente.entrenar_paso()
            except Exception as e:
                print(f"[ERROR entrenamiento] {e!r}")
                perdida = None
            if perdida is not None:
                print(f"[RL] perdida={perdida:.4f} epsilon={agente.epsilon:.3f} buffer={tamano_actual}")
            ultimo_tamano_buffer = tamano_actual

        if time.time() - ultimo_reporte > 10.0:
            print(f"[ESTADO] buffer_actual={tamano_actual} epsilon={agente.epsilon:.3f}")
            ultimo_reporte = time.time()

        if time.time() - ultimo_guardado > 300.0:  # cada 5 minutos
            agente.guardar_modelo("modelo_ddqn.pt")
            print(f"[GUARDADO] modelo guardado en modelo_ddqn.pt (buffer={tamano_actual})")
            ultimo_guardado = time.time()

        time.sleep(0.05)

hilo_entrenamiento = threading.Thread(target=bucle_entrenamiento, daemon=True)
hilo_entrenamiento.start()

# Guardamos el ultimo (estado, accion) por jugador, para poder asignar
# la recompensa cuando sepamos el resultado de esa accion.
ultima_transicion = {}
ultimo_marcador = {"nuestro": 0, "rival": 0}

LOG_PATH = "dataset_behavior_cloning.jsonl"
log_lock = threading.Lock()

def construir_vector_estado(estado):
    jugador_x = estado["jugador_x"] / 52.5
    jugador_y = estado["jugador_y"] / 34.0
    body_angle = estado.get("body_angle", 0.0) / 180.0
    pelota_x = estado["pelota_x"] / 52.5
    pelota_y = estado["pelota_y"] / 34.0
    dist_pelota = min(estado.get("dist_pelota", 100.0), 100.0) / 100.0
    tengo_balon = float(estado.get("tengo_balon", 0))
    dist_arco = min(estado.get("dist_arco_rival", 120.0), 120.0) / 120.0

    companeros = estado.get("companeros", [])
    rivales = estado.get("rivales", [])

    def mas_cercano(lista):
        if not lista:
            return 1.0  # sin datos = "lejos" por defecto
        d = min(distancia_a_pelota(estado["jugador_x"], estado["jugador_y"], p["x"], p["y"])
                for p in lista)
        return min(d, 100.0) / 100.0

    dist_companero_cercano = mas_cercano(companeros)
    dist_rival_cercano = mas_cercano(rivales)

    return [
        jugador_x, jugador_y, body_angle,
        pelota_x, pelota_y, dist_pelota, tengo_balon,
        dist_arco, dist_companero_cercano, dist_rival_cercano
    ]

def registrar_experiencia(estado, decision):
    entrada = {
        "timestamp": time.time(),
        "estado": estado,
        "accion": decision
    }
    with log_lock:
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(entrada) + "\n")

KICKABLE_DIST = 1.0
RADIO_APOYO = 15.0
SESGO_ATAQUE = 8.0       # cuánto se desplaza el apoyo hacia el campo rival (+x)
DIST_MIN_PASE = 6.0
DIST_MAX_PASE = 25.0
DIST_TIRO = 20.0          # si estoy a menos de esto del arco, disparo en vez de pasar
DEFENSA_NUMS = {2, 3, 4, 5}
MEDIO_NUMS = {6, 7, 8}
DELANTERO_NUMS = {9, 10, 11}
GK_POS = (-50.0, 0.0)
RIVAL_PRESION_DIST = 5.0   # si un rival está a menos de esto, paso el balón
LIMITE_DEFENSA_X = -1.0    # los defensas nunca cruzan más allá de esto (mitad ~0)
POTENCIA_CONDUCCION = 25.0  # patada suave para "conducir" el balón mientras avanza
GOAL_X = 52.5   # arco rival (lado derecho del campo)
GOAL_Y = 0.0
# Posiciones base de formación (equipo defendiendo lado izquierdo, atacando hacia +X)
FORMACION = {
    1:  (-50.0,   0.0),   # portero
    2:  (-20.0, -15.0),   # defensa lateral izq
    3:  (-20.0,  -5.0),   # defensa central izq
    4:  (-20.0,   5.0),   # defensa central der
    5:  (-20.0,  15.0),   # defensa lateral der
    6:  (-5.0,  -10.0),   # mediocampo izq
    7:  (-5.0,    0.0),   # mediocampo centro
    8:  (-5.0,   10.0),   # mediocampo der
    9:  (10.0,  -10.0),   # delantero izq
    10: (10.0,    0.0),   # delantero centro
    11: (10.0,   10.0),   # delantero der
}

ATRACCION_PELOTA = 0.25  # qué tanto se desplaza la formación hacia la pelota

def posicion_formacion_dinamica(unum, pelota_x, pelota_y):
    base_x, base_y = FORMACION.get(unum, (0.0, 0.0))
    obj_x = base_x + (pelota_x - base_x) * ATRACCION_PELOTA * 0.5
    obj_y = base_y + (pelota_y - base_y) * ATRACCION_PELOTA

    if unum in DEFENSA_NUMS:
        obj_x = min(obj_x, LIMITE_DEFENSA_X)  # nunca cruzan la mitad de cancha

    return obj_x, obj_y

def distancia_a_pelota(px, py, bx, by):
    return ((bx - px) ** 2 + (by - py) ** 2) ** 0.5

def dist_balon_a_arco(pelota_x, pelota_y):
    return distancia_a_pelota(pelota_x, pelota_y, GOAL_X, GOAL_Y)

def decidir(estado):
    vector = construir_vector_estado(estado)
    mi_unum = estado["jugador"]

    pelota_x = estado["pelota_x"]
    pelota_y = estado["pelota_y"]
    companeros = estado.get("companeros", [])
    game_mode = estado.get("game_mode", "play_on")

    nuestro_marcador = estado.get("nuestro_marcador", 0)
    marcador_rival = estado.get("marcador_rival", 0)

    # ---------- Cerrar la transicion anterior, si existe ----------
    if mi_unum in ultima_transicion and not MODO_EVALUACION:
        prev = ultima_transicion[mi_unum]

        recompensa = -0.01

        if nuestro_marcador > ultimo_marcador["nuestro"]:
            recompensa = 100.0
        elif marcador_rival > ultimo_marcador["rival"]:
            recompensa = -100.0
        else:
            dist_balon_actual = dist_balon_a_arco(pelota_x, pelota_y)
            dist_balon_previa = prev.get("dist_balon_arco", dist_balon_actual)
            avance = dist_balon_previa - dist_balon_actual
            recompensa += avance * 0.2

            if game_mode != "play_on":
                recompensa -= 5.0

        agente.guardar_transicion(prev["estado"], prev["accion"], recompensa, vector, False)

    ultimo_marcador["nuestro"] = nuestro_marcador
    ultimo_marcador["rival"] = marcador_rival

    # ---------- Elegir la nueva accion ----------
    accion_id = agente.seleccionar_accion(vector, entrenando=not MODO_EVALUACION)
    nombre_accion = NOMBRES_ACCIONES[accion_id]

    GOAL_X, GOAL_Y = 52.5, 0.0

    if nombre_accion == "disparar_arco":
        direccion = math.degrees(math.atan2(GOAL_Y - pelota_y, GOAL_X - pelota_x))
        potencia = 100.0

    elif nombre_accion == "pasar_companero_mas_cercano" and companeros:
        objetivo = min(companeros, key=lambda c: distancia_a_pelota(pelota_x, pelota_y, c["x"], c["y"]))
        direccion = math.degrees(math.atan2(objetivo["y"] - pelota_y, objetivo["x"] - pelota_x))
        potencia = 60.0

    elif nombre_accion == "pasar_companero_mas_adelantado" and companeros:
        objetivo = max(companeros, key=lambda c: c["x"])
        direccion = math.degrees(math.atan2(objetivo["y"] - pelota_y, objetivo["x"] - pelota_x))
        potencia = 70.0

    elif nombre_accion == "driblar_hacia_banda":
        signo = 1 if (mi_unum % 2 == 0) else -1
        direccion = math.degrees(math.atan2(signo * 10, GOAL_X - pelota_x))
        potencia = 25.0

    else:  # driblar_frente, o fallback si no hay companeros para pasar
        direccion = math.degrees(math.atan2(GOAL_Y - pelota_y, GOAL_X - pelota_x))
        potencia = 25.0

    ultima_transicion[mi_unum] = {
        "estado": vector,
        "accion": accion_id,
        "dist_balon_arco": dist_balon_a_arco(pelota_x, pelota_y),
    }

    return {"accion": nombre_accion, "direccion": direccion, "potencia": potencia}

def manejar_cliente(conn, addr):
    print(f"Jugador conectado: {addr}")
    try:
        while True:
            data = conn.recv(4096)
            if not data:
                break
            try:
                estado = json.loads(data.decode("utf-8"))
                respuesta = decidir(estado)
                if abs(estado["jugador_x"]) <= 1000 and abs(estado["jugador_y"]) <= 1000:
                    registrar_experiencia(estado, respuesta)
            except Exception as e:
                print(f"[ERROR decidir] {addr}: {e!r}")
                respuesta = {"accion": "kick_arco", "direccion": 0.0, "potencia": 60.0}
            conn.sendall((json.dumps(respuesta) + "\n").encode("utf-8"))
    except Exception as e:
        print(f"Error con {addr}: {e}")
    finally:
        conn.close()
        print(f"Jugador desconectado: {addr}")

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(16)  # hasta 16 conexiones en cola (11 jugadores + margen)
print(f"IA esperando conexiones en {HOST}:{PORT}")

while True:
    conn, addr = server.accept()
    hilo = threading.Thread(target=manejar_cliente, args=(conn, addr), daemon=True)
    hilo.start()
