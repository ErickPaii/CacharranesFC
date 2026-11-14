"""
ai_server_v2.py -- Servidor de decisiones RL (v2).

La red elige UNA de 5 habilidades cuando un jugador tiene el balon;
C++ (HELIOS Base) la ejecuta con Body_SmartKick / Body_Dribble2008 / etc.
Respuesta especial {"accion": "helios"}: C++ deja decidir a HELIOS.
"""

import socket
import json
import math
import threading
import time
import os
import csv

from dqn_agent_v2 import DDQNAgent, NOMBRES_ACCIONES

HOST, PORT = "127.0.0.1", 5000
MODO_EVALUACION = False          # True: sin exploracion ni entrenamiento
RUTA_MODELO = "modelo_ddqn_v2.pt"
RUTA_METRICAS = "metricas_v2.csv"

GOAL_X, GOAL_Y = 52.5, 0.0
VENTANA_CICLOS = 25              # si nadie de los nuestros toca el balon en este plazo, se perdio
RADIO_PRESION = 5.0              # rival a menos de esto = "proteger" disponible
DIST_MAX_TIRO = 30.0
HOLGURA_MIN = 2.5                # distancia minima de un rival a la linea del pase
PASE_MIN, PASE_MAX = 4.0, 30.0
R_GOL = 20.0
RL_UNUMS = {9, 10, 11}   # delanteros con RL; igual que en sample_player.cpp

# ---------------------------------------------------------------- agente
agente = DDQNAgent()
if os.path.exists(RUTA_MODELO):
    try:
        agente.cargar_modelo(RUTA_MODELO)
        print(f"Modelo cargado: epsilon={agente.epsilon:.3f} pasos_dados={agente.pasos_dados}")
    except Exception as ex:
        print(f"No se pudo cargar {RUTA_MODELO}: {ex!r}. Arrancando desde cero.")
else:
    print("No hay modelo previo, arrancando desde cero.")

if not os.path.exists(RUTA_METRICAS):
    with open(RUTA_METRICAS, "w", newline="") as f:
        csv.writer(f).writerow(
            ["t", "buffer", "epsilon", "pasos", "rec_media", "loss_media", "n_trans",
             "perdidas_balon", "pases_ok", "goles", "goles_contra"] + NOMBRES_ACCIONES
        )

lock = threading.Lock()
G = {"pendiente": None}
VENT = {"acciones": [0] * 5, "recompensas": [], "perdidas": 0, "pases_ok": 0,
        "goles": 0, "goles_contra": 0}
ERR = {"n": 0}


# ------------------------------------------------------------- geometria
def dist(ax, ay, bx, by):
    return math.hypot(bx - ax, by - ay)


def dist_balon_a_arco(bx, by):
    return dist(bx, by, GOAL_X, GOAL_Y)


def dist_a_segmento(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    l2 = abx * abx + aby * aby
    if l2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / l2))
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def holgura_pase(bx, by, c, rivales):
    if not rivales:
        return 99.0
    return min(dist_a_segmento(r["x"], r["y"], bx, by, c["x"], c["y"]) for r in rivales)


# ----------------------------------------------------------------- estado
def _clip(v, lim=1.0):
    return max(-lim, min(lim, v))


def _vecinos(lista, x, y, n):
    cercanos = sorted(lista, key=lambda p: math.hypot(p["x"] - x, p["y"] - y))[:n]
    out = []
    for i in range(n):
        if i < len(cercanos):
            out += [_clip((cercanos[i]["x"] - x) / 20.0),
                    _clip((cercanos[i]["y"] - y) / 20.0), 1.0]
        else:
            out += [0.0, 0.0, 0.0]
    return out


def construir_vector_estado(e):
    """29 valores: 8 propios + 3 rivales x3 + 4 companeros x3."""
    x, y = e["jugador_x"], e["jugador_y"]
    body = e.get("body_angle", 0.0)
    b = math.radians(body)
    dx_g, dy_g = GOAL_X - x, GOAL_Y - y
    dist_g = math.hypot(dx_g, dy_g)
    ang_g = (math.degrees(math.atan2(dy_g, dx_g)) - body + 180.0) % 360.0 - 180.0
    v = [x / 52.5, y / 34.0, math.cos(b), math.sin(b),
         _clip(e.get("pelota_vx", 0.0) / 3.0), _clip(e.get("pelota_vy", 0.0) / 3.0),
         min(dist_g, 120.0) / 120.0, ang_g / 180.0]
    v += _vecinos(e.get("rivales", []), x, y, 3)
    v += _vecinos(e.get("companeros", []), x, y, 4)
    return v


# ------------------------------------------------- acciones y mascara
def objetivo_pase(t):
    c, d, _ = t
    velocidad = min(3.0, 0.8 + 0.06 * d)   # llega con ~0.8 m/s (ball_decay 0.94)
    return (c["x"], c["y"], velocidad)


def objetivo_conduccion(e):
    x, y = e["jugador_x"], e["jugador_y"]
    rivales = e.get("rivales", [])
    base = math.atan2(GOAL_Y - y, GOAL_X - x)
    mejor, mejor_puntaje = (x, y), -1e9
    for giro in (-50, -25, 0, 25, 50):
        ang = base + math.radians(giro)
        tx = max(-50.0, min(50.0, x + 7.0 * math.cos(ang)))
        ty = max(-32.0, min(32.0, y + 7.0 * math.sin(ang)))
        libre = min((dist(tx, ty, r["x"], r["y"]) for r in rivales), default=20.0)
        puntaje = min(libre, 12.0) - 0.03 * abs(giro)
        if puntaje > mejor_puntaje:
            mejor, mejor_puntaje = (tx, ty), puntaje
    return mejor


def analizar(e):
    x, y = e["jugador_x"], e["jugador_y"]
    bx, by = e["pelota_x"], e["pelota_y"]
    rivales = e.get("rivales", [])
    companeros = e.get("companeros", [])

    candidatos = []
    for c in companeros:
        d = dist(bx, by, c["x"], c["y"])
        if c.get("unum") != 1 and PASE_MIN <= d <= PASE_MAX:
            h = holgura_pase(bx, by, c, rivales)
            if h >= HOLGURA_MIN:
                candidatos.append((c, d, h))

    seguros = [t for t in candidatos if t[0]["x"] <= x + 3.0]
    adelante = [t for t in candidatos if t[0]["x"] > x + 3.0]

    plan = {}
    if seguros:
        plan["seguro"] = objetivo_pase(max(seguros, key=lambda t: (min(t[2], 8.0), -t[1])))
    if adelante:
        plan["adelante"] = objetivo_pase(max(adelante, key=lambda t: t[0]["x"]))
    plan["conducir"] = objetivo_conduccion(e)

    dist_g = dist(x, y, GOAL_X, GOAL_Y)
    presion = any(dist(x, y, r["x"], r["y"]) <= RADIO_PRESION for r in rivales)
    plan["mascara"] = [dist_g <= DIST_MAX_TIRO, bool(seguros), bool(adelante), True, presion]
    return plan


def respuesta_para(nombre, plan):
    if nombre == "pase_seguro":
        tx, ty, v = plan["seguro"]
        return {"accion": nombre, "x": tx, "y": ty, "velocidad": v}
    if nombre == "pase_adelante":
        tx, ty, v = plan["adelante"]
        return {"accion": nombre, "x": tx, "y": ty, "velocidad": v}
    if nombre == "conducir":
        tx, ty = plan["conducir"]
        return {"accion": nombre, "x": tx, "y": ty}
    return {"accion": nombre}   # tirar / proteger


# ------------------------------------------------------------ recompensa
def cerrar_pendiente(e, vector_nuevo, mascara_nueva):
    """Cierra la transicion anterior con lo que paso desde la ultima jugada."""
    p = G["pendiente"]
    G["pendiente"] = None
    por_observador = vector_nuevo is None

    nuestro = e.get("nuestro_marcador", 0)
    rival = e.get("marcador_rival", 0)
    transcurridos = e.get("ciclo", 0) - p["ciclo"]
    terminado = False

    if nuestro > p["nuestro"]:
        r, terminado = R_GOL, True
        VENT["goles"] += 1
    elif rival > p["rival"]:
        r, terminado = -R_GOL, True
        VENT["goles_contra"] += 1
    elif transcurridos > VENTANA_CICLOS:
        r = -3.0                                   # los nuestros perdieron el balon
        VENT["perdidas"] += 1
    else:
        progreso = max(-5.0, min(5.0, p["dist_balon_arco"] - dist_balon_a_arco(e["pelota_x"], e["pelota_y"])))
        r = 0.2 * progreso - 0.01
        es_pase = NOMBRES_ACCIONES[p["accion"]].startswith("pase")
        if es_pase and e["jugador"] != p["jugador"]:
            pass  # sin bono: solo se cuenta como metrica
            VENT["pases_ok"] += 1

    VENT["recompensas"].append(r)
    if por_observador:   # el receptor es de HELIOS: la jugada termina aqui
        vector_nuevo, mascara_nueva, terminado = p["estado"], [True] * 5, True
    agente.guardar_transicion(p["estado"], p["accion"], r, vector_nuevo, terminado, mascara_nueva)


# --------------------------------------------------------------- decision
def decidir(e):
    if e.get("observador"):
        with lock:
            if G["pendiente"] is not None and not MODO_EVALUACION:
                cerrar_pendiente(e, None, None)
        return {"accion": "helios"}

    if abs(e["jugador_x"]) > 1000 or abs(e["jugador_y"]) > 1000:
        return {"accion": "helios"}

    vector = construir_vector_estado(e)
    plan = analizar(e)

    with lock:
        if G["pendiente"] is not None:
            if MODO_EVALUACION:
                G["pendiente"] = None
            else:
                cerrar_pendiente(e, vector, plan["mascara"])

        accion_id = agente.seleccionar_accion(vector, plan["mascara"], entrenando=not MODO_EVALUACION)
        if accion_id is None:
            return {"accion": "helios"}
        VENT["acciones"][accion_id] += 1

        if not MODO_EVALUACION:
            G["pendiente"] = {
                "estado": vector,
                "accion": accion_id,
                "ciclo": e.get("ciclo", 0),
                "jugador": e["jugador"],
                "nuestro": e.get("nuestro_marcador", 0),
                "rival": e.get("marcador_rival", 0),
                "dist_balon_arco": dist_balon_a_arco(e["pelota_x"], e["pelota_y"]),
            }

    return respuesta_para(NOMBRES_ACCIONES[accion_id], plan)


# ------------------------------------------------------------------- red
def manejar_cliente(conn, addr):
    print(f"Jugador conectado: {addr}")
    try:
        while True:
            data = conn.recv(16384)
            if not data:
                break
            try:
                respuesta = decidir(json.loads(data.decode("utf-8")))
            except Exception as ex:
                ERR["n"] += 1
                if ERR["n"] <= 5 or ERR["n"] % 500 == 0:
                    print(f"[ERROR decidir] #{ERR['n']} {addr}: {ex!r}")
                respuesta = {"accion": "helios"}
            conn.sendall((json.dumps(respuesta) + "\n").encode("utf-8"))
    except Exception as ex:
        print(f"Error con {addr}: {ex}")
    finally:
        conn.close()
        print(f"Jugador desconectado: {addr}")


# ---------------------------------------------------- entrenamiento / log
def bucle_entrenamiento():
    ultimo_total = 0
    perdidas = []
    t_rep = t_gua = time.time()

    while True:
        total = agente.total_guardadas
        if not MODO_EVALUACION and total > ultimo_total:
            for _ in range(min(total - ultimo_total, 5)):
                try:
                    p = agente.entrenar_paso()
                except Exception as ex:
                    print(f"[ERROR entrenamiento] {ex!r}")
                    p = None
                if p is not None:
                    perdidas.append(p)
            ultimo_total = total

        ahora = time.time()
        if ahora - t_rep > 30.0:
            with lock:
                acc = VENT["acciones"][:]
                rec = VENT["recompensas"][:]
                perd, ok = VENT["perdidas"], VENT["pases_ok"]
                g, gc = VENT["goles"], VENT["goles_contra"]
                VENT["acciones"] = [0] * 5
                VENT["recompensas"] = []
                VENT["perdidas"] = VENT["pases_ok"] = VENT["goles"] = VENT["goles_contra"] = 0
            rec_media = sum(rec) / len(rec) if rec else 0.0
            loss_media = sum(perdidas) / len(perdidas) if perdidas else 0.0
            print(f"[ESTADO] buffer={len(agente.buffer)} eps={agente.epsilon:.3f} pasos={agente.pasos_dados} "
                  f"acciones={dict(zip(NOMBRES_ACCIONES, acc))} rec_media={rec_media:.3f} "
                  f"perdidas_balon={perd} pases_ok={ok} goles={g}/{gc} loss={loss_media:.3f}")
            with open(RUTA_METRICAS, "a", newline="") as f:
                csv.writer(f).writerow([int(ahora), len(agente.buffer), round(agente.epsilon, 4),
                                        agente.pasos_dados, round(rec_media, 4), round(loss_media, 4),
                                        len(rec), perd, ok, g, gc] + acc)
            perdidas = []
            t_rep = ahora

        if not MODO_EVALUACION and ahora - t_gua > 120.0:
            agente.guardar_modelo(RUTA_MODELO)
            print(f"[GUARDADO] {RUTA_MODELO} eps={agente.epsilon:.3f} pasos={agente.pasos_dados}")
            t_gua = ahora

        time.sleep(0.05)


threading.Thread(target=bucle_entrenamiento, daemon=True).start()

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(16)
print(f"IA v2 esperando conexiones en {HOST}:{PORT}")

while True:
    conn, addr = server.accept()
    threading.Thread(target=manejar_cliente, args=(conn, addr), daemon=True).start()
