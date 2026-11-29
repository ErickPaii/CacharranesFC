"""
ai_server_v31.py -- Servidor de decisiones RL (v3.1, aprendizaje continuo).

Respecto a v3:
  * castigo (-1.0) al pase que cierra una secuencia A-B-A (3 toques entre dos jugadores)
  * credito de asistencia (+5.0, retroactivo sobre el pase) si un delantero con IA marca
    tras recibir un pase de un companero con IA en los ultimos 60 ciclos
  * metricas de tiros segun la apertura del arco (<10, 10-25, >=25 grados)

Usa el mismo agente (dqn_agent_v3.py), el mismo modelo y el mismo buffer que la v3.

Uso:
    python3 -u python_ai/ai_server_v31.py          entrena sin parar
    python3 -u python_ai/ai_server_v31.py --eval   solo evalua: sin explorar ni entrenar
"""

import socket
import json
import math
import threading
import time
import os
import csv
import sys

from dqn_agent_v3 import DDQNAgent, NOMBRES_ACCIONES

# Con 10 jugadores consultando a la vez en una VM de pocos nucleos, los hilos
# internos de PyTorch compiten con los procesos de los jugadores. La red es
# diminuta (64x64, batch 32), asi que el multihilo no ayuda y si anade
# contencion: lo limitamos a 1 hilo.
try:
    import torch
    torch.set_num_threads(1)
except Exception as _ex:
    print(f"[AVISO] no se pudo fijar torch.set_num_threads(1): {_ex!r}")

HOST, PORT = "127.0.0.1", 5000
MODO_EVALUACION = "--eval" in sys.argv

RUTA_MODELO = "modelo_ddqn_v3.pt"
RUTA_MODELO_PREVIO = "modelo_ddqn_v2.pt"      # se migra desde aqui si no existe el v3
RUTA_BUFFER = "buffer_v3.pkl"
DIR_SNAPSHOTS = "snapshots_v3"
RUTA_METRICAS = "metricas_v31_eval.csv" if MODO_EVALUACION else "metricas_v31.csv"

INTERVALO_MODELO = 120.0
INTERVALO_BUFFER = 600.0
INTERVALO_SNAPSHOT = 1800.0

GOAL_X, GOAL_Y = 52.5, 0.0
VENTANA_CICLOS = 25              # si nadie de los nuestros toca el balon en este plazo, se perdio
RADIO_PRESION = 5.0
DIST_MAX_TIRO = 30.0
DIST_TIRO_CERCA = 20.0
# --- Ajustes de comportamiento por reglas (NO tocan el modelo entrenado) ---
# Se fijan por variable de entorno para poder probarlos sin editar el codigo.
#
# HOLGURA_MIN: distancia minima (m) del rival mas cercano a la linea del pase
#   para considerarlo disponible. Mas alto = solo pasa cuando esta mas limpio
#   (pases mas seguros, menos perdidas, pero menos opciones de pase).
HOLGURA_MIN = float(os.environ.get("HOLGURA_MIN", "2.5"))
#
# CONDUCCION_HISTERESIS: bonus al rumbo de conduccion elegido en el ciclo
#   anterior, para que el jugador no "baile" cambiando de direccion cada ciclo.
#   0.0 = desactivado (comportamiento validado). Probar 1.5 a 3.0.
CONDUCCION_HISTERESIS = float(os.environ.get("CONDUCCION_HISTERESIS", "0.0"))
#
# ZONA DE REMATE: la red aprendio a tirar poco (cada tiro sin gol la castiga,
# mientras conducir casi siempre suma), asi que duda frente al arco abierto.
# Esta regla FUERZA el tiro cuando hay una ocasion clara, sin preguntarle a la
# red: dentro de REMATE_DIST metros del arco, con la porteria vista a mas de
# REMATE_ANGULO grados, y sin rival a menos de REMATE_PRESION metros del balon.
# Es determinista (como HELIOS: si ve el arco, dispara) y no toca el modelo.
# 1 = activado, 0 = desactivado (default, comportamiento validado).
# --- Equipo agresivo: nada de aguantar el balon ---
# AGRESIVO: con 1, 'proteger' deja de estar disponible salvo presion MUY cercana
#   (PROTEGER_SOLO_SI < RADIO_PRESION), y si un rival esta a punto de robar y hay
#   un pase seguro, se da ese pase automatico (como un "detector de proximidad").
#   Resultado: el equipo conduce/pasa/tira, no se queda protegiendo.
AGRESIVO = os.environ.get("AGRESIVO", "0") == "1"
PROTEGER_SOLO_SI = float(os.environ.get("PROTEGER_SOLO_SI", "1.5"))  # m; proteger solo si rival mas cerca que esto
PASE_AUTO_SI = float(os.environ.get("PASE_AUTO_SI", "2.5"))         # m; rival encima del balon -> pasa ya

ZONA_REMATE = os.environ.get("ZONA_REMATE", "0") == "1"
REMATE_DIST = float(os.environ.get("REMATE_DIST", "16.5"))     # ~borde del area grande
# 25 grados por los datos: con 10-25 grados de arco visible se convirtieron 21
# de 183 tiros (11%); con 25 o mas, 476 de 1445 (33%).
REMATE_ANGULO = float(os.environ.get("REMATE_ANGULO", "25.0")) # arco visible (grados)
REMATE_PRESION = float(os.environ.get("REMATE_PRESION", "2.5"))# rival mas cercano al balon
#
# --- Entrenamiento ---
# SHAPING_DIST_MIN: radio (m) alrededor del arco dentro del cual acercarse mas
#   ya no da recompensa. 0 = comportamiento anterior. Para entrenar: 16.5.
SHAPING_DIST_MIN = float(os.environ.get("SHAPING_DIST_MIN", "0.0"))
# LR: tasa de aprendizaje. 1e-3 es la de siempre; para ajustar un modelo que ya
#   juega bien conviene mas baja (p.ej. 3e-4) para que no se desvie rapido.
LR = float(os.environ.get("LR", "1e-3"))
# PASES_HELIOS: 1 = los pases disponibles salen de la lista que manda el C++
#   (planificador de HELIOS): punto de recepcion adelantado al receptor,
#   velocidad de salida de HELIOS y descartados los que un rival corta antes.
#   0 = pase viejo: al punto donde esta el companero ahora, llegando a ~0.8 m/ciclo,
#   con un chequeo solo por distancia a la linea del pase.
PASES_HELIOS = os.environ.get("PASES_HELIOS", "0") == "1"
# BUFFER_MIN_ENTRENAR: no entrenar hasta tener estas transiciones. Con un buffer
#   recien vaciado evita aprender de un puñado de jugadas. 32 = como antes.
BUFFER_MIN_ENTRENAR = int(os.environ.get("BUFFER_MIN_ENTRENAR", "32"))

PASE_MIN, PASE_MAX = 4.0, 30.0
R_GOL = 20.0
R_TIRO_CERCA = -0.5              # tiro sin gol a menos de 20 m
R_TIRO_LEJOS = -1.5              # tiro sin gol desde mas lejos
R_PERDIDA = -3.0
# Castigo al pase que completa A-B-A. Puesto a 0: el ping-pong deja de
# penalizarse (esos pases pueden ser necesarios para no perder el balon) y
# solo se cuenta como metrica. Configurable por si se quiere reactivar.
R_PINGPONG = float(os.environ.get("R_PINGPONG", "0.0"))
R_ASISTENCIA = 0.0               # sin premio: la asistencia solo se cuenta como metrica
ASIST_CICLOS = 60                # maximo entre el pase completado y la jugada del gol

# ---------------------------------------------------------------- agente
agente = DDQNAgent(lr=LR)

origen = None
# En --eval se puede elegir el modelo con MODELO=archivo.pt sin copiar nada,
# porque en eval nunca se guarda. En entrenamiento se ignora: siempre se carga y
# se guarda modelo_ddqn_v3.pt, para no sobrescribir por error otro archivo.
MODELO_EVAL = os.environ.get("MODELO", "")
if MODO_EVALUACION and MODELO_EVAL:
    if not os.path.exists(MODELO_EVAL):
        print(f"ERROR: no existe el modelo {MODELO_EVAL}")
        sys.exit(1)
    origen = MODELO_EVAL
elif os.path.exists(RUTA_MODELO):
    origen = RUTA_MODELO
elif os.path.exists(RUTA_MODELO_PREVIO):
    origen = RUTA_MODELO_PREVIO

if origen:
    try:
        agente.cargar_modelo(origen)
        print(f"Modelo cargado de {origen}: epsilon={agente.epsilon:.3f} pasos_dados={agente.pasos_dados}")
    except Exception as ex:
        print(f"No se pudo cargar {origen}: {ex!r}. Arrancando desde cero.")
else:
    print("No hay modelo previo, arrancando desde cero.")

if not MODO_EVALUACION and os.path.exists(RUTA_BUFFER):
    try:
        agente.cargar_buffer(RUTA_BUFFER)
        print(f"Buffer cargado: {len(agente.buffer)} transiciones")
    except Exception as ex:
        print(f"No se pudo cargar el buffer: {ex!r}. Buffer vacio.")

if MODO_EVALUACION:
    print("*** MODO EVALUACION: sin exploracion, sin entrenamiento, sin guardar ***")

print(f"[CONFIG] modo={'eval' if MODO_EVALUACION else 'entrenamiento'} "
      f"ZONA_REMATE={int(ZONA_REMATE)} REMATE_DIST={REMATE_DIST} REMATE_ANGULO={REMATE_ANGULO} "
      f"HOLGURA_MIN={HOLGURA_MIN} CONDUCCION_HISTERESIS={CONDUCCION_HISTERESIS} "
      f"R_PINGPONG={R_PINGPONG} SHAPING_DIST_MIN={SHAPING_DIST_MIN} LR={LR} "
      f"BUFFER_MIN_ENTRENAR={BUFFER_MIN_ENTRENAR} PASES_HELIOS={int(PASES_HELIOS)} "
      f"AGRESIVO={int(AGRESIVO)}")

CAMPOS_CSV = (["t", "buffer", "epsilon", "pasos", "rec_media", "loss_media", "n_trans",
               "perdidas_balon", "pases_ok", "goles", "goles_contra",
               "tiros_sin_gol", "goles_de_tiro", "pingpong", "asistencias",
               "tiros_ang_lt10", "goles_ang_lt10", "tiros_ang_10_25", "goles_ang_10_25",
               "tiros_ang_ge25", "goles_ang_ge25",
               "timeouts_descartados", "lat_media_ms", "lat_max_ms", "lat_n",
               "reconexiones", "pases_intentados", "pct_pases_ok",
               "perd_conducir", "perd_pase", "perd_proteger",
               "stamina_media", "stamina_min", "pct_cambio_rumbo", "remates_forzados",
               "sin_lista_helios", "pases_auto"]
              + NOMBRES_ACCIONES)
if not os.path.exists(RUTA_METRICAS):
    with open(RUTA_METRICAS, "w", newline="") as f:
        csv.writer(f).writerow(CAMPOS_CSV)

lock = threading.Lock()
G = {"pendiente": None, "holds": {}, "secuencia": [], "ultimo_toque": -10 ** 9, "ultimo_pase": None}
VENT = {"acciones": [0] * 5, "recompensas": [], "perdidas": 0, "pases_ok": 0,
        "goles": 0, "goles_contra": 0, "tiros_sin_gol": 0, "goles_de_tiro": 0,
        "pingpong": 0, "asistencias": 0, "tiros_b": [0, 0, 0], "goles_b": [0, 0, 0],
        "timeouts_descartados": 0, "reconexiones": 0,
        "pases_intentados": 0, "perd_conducir": 0, "perd_pase": 0, "perd_proteger": 0,
        "stamina_suma": 0.0, "stamina_n": 0, "stamina_min": None, "remates_forzados": 0,
        "sin_lista_helios": 0, "pases_auto": 0}
LAT = {"suma": 0.0, "n": 0, "max": 0.0}   # latencia de decidir() por ventana
ERR = {"n": 0}
# contador de conexiones aceptadas: las primeras ~11 son el arranque (un jugador
# cada una) y se imprimen; las siguientes son reconexiones por timeout y se
# cuentan en silencio para no ensuciar el log.
CONEX = {"total": 0}
JUGADORES_ESPERADOS = 11


# ------------------------------------------------------------- geometria
def dist(ax, ay, bx, by):
    return math.hypot(bx - ax, by - ay)


def dist_balon_a_arco(bx, by):
    return dist(bx, by, GOAL_X, GOAL_Y)


def apertura_arco(bx, by):
    """Angulo (grados) bajo el que se ve la porteria desde el balon."""
    dx = max(GOAL_X - bx, 0.1)
    return abs(math.degrees(math.atan2(7.01 - by, dx) - math.atan2(-7.01 - by, dx)))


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


# Rumbo de conduccion elegido la vez anterior, por jugador. Cada jugador tiene
# su propio hilo/conexion, asi que cada clave la escribe un solo hilo.
ULTIMO_GIRO = {}
CAMBIOS_RUMBO = {"n": 0, "total": 0}   # metrica: cuantas veces cambia de rumbo


def objetivo_conduccion(e):
    x, y = e["jugador_x"], e["jugador_y"]
    rivales = e.get("rivales", [])
    jugador = e.get("jugador")
    base = math.atan2(GOAL_Y - y, GOAL_X - x)
    giro_previo = ULTIMO_GIRO.get(jugador)

    mejor, mejor_puntaje, mejor_giro = (x, y), -1e9, None
    for giro in (-50, -25, 0, 25, 50):
        ang = base + math.radians(giro)
        tx = max(-50.0, min(50.0, x + 7.0 * math.cos(ang)))
        ty = max(-32.0, min(32.0, y + 7.0 * math.sin(ang)))
        libre = min((dist(tx, ty, r["x"], r["y"]) for r in rivales), default=20.0)
        puntaje = min(libre, 12.0) - 0.03 * abs(giro)
        # Histeresis: premiamos mantener el rumbo anterior para que la
        # conduccion sea decidida en vez de oscilar entre dos angulos
        # parecidos. Con CONDUCCION_HISTERESIS=0 no cambia nada.
        if giro_previo is not None and giro == giro_previo:
            puntaje += CONDUCCION_HISTERESIS
        if puntaje > mejor_puntaje:
            mejor, mejor_puntaje, mejor_giro = (tx, ty), puntaje, giro

    if mejor_giro is not None:
        CAMBIOS_RUMBO["total"] += 1
        if giro_previo is not None and mejor_giro != giro_previo:
            CAMBIOS_RUMBO["n"] += 1
        ULTIMO_GIRO[jugador] = mejor_giro
    return mejor


def analizar(e):
    x, y = e["jugador_x"], e["jugador_y"]
    bx, by = e["pelota_x"], e["pelota_y"]
    rivales = e.get("rivales", [])
    companeros = e.get("companeros", [])

    plan = {}
    lista_helios = e.get("pases_helios") if PASES_HELIOS else None
    if PASES_HELIOS and lista_helios is None:
        VENT["sin_lista_helios"] += 1   # el C++ no la manda: falta recompilar

    if lista_helios is not None:
        # Pases del planificador de HELIOS. 'espacio' = distancia del punto de
        # recepcion al rival mas cercano.
        candidatos = []
        for p in lista_helios:
            d = dist(bx, by, p["x"], p["y"])
            if p.get("unum") == 1 or not (PASE_MIN <= d <= PASE_MAX):
                continue
            espacio = min((dist(p["x"], p["y"], r["x"], r["y"]) for r in rivales), default=20.0)
            candidatos.append((p, d, espacio))
        seguros = [t for t in candidatos if t[0]["x"] <= x + 3.0]
        adelante = [t for t in candidatos if t[0]["x"] > x + 3.0]
        if seguros:
            p, _, _ = max(seguros, key=lambda t: (min(t[2], 8.0), -t[1]))
            plan["seguro"] = (p["x"], p["y"], min(3.0, float(p["v"])))
        if adelante:
            p, _, _ = max(adelante, key=lambda t: t[0]["x"])
            plan["adelante"] = (p["x"], p["y"], min(3.0, float(p["v"])))
    else:
        candidatos = []
        for c in companeros:
            d = dist(bx, by, c["x"], c["y"])
            if c.get("unum") != 1 and PASE_MIN <= d <= PASE_MAX:
                h = holgura_pase(bx, by, c, rivales)
                if h >= HOLGURA_MIN:
                    candidatos.append((c, d, h))
        seguros = [t for t in candidatos if t[0]["x"] <= x + 3.0]
        adelante = [t for t in candidatos if t[0]["x"] > x + 3.0]
        if seguros:
            plan["seguro"] = objetivo_pase(max(seguros, key=lambda t: (min(t[2], 8.0), -t[1])))
        if adelante:
            plan["adelante"] = objetivo_pase(max(adelante, key=lambda t: t[0]["x"]))
    plan["conducir"] = objetivo_conduccion(e)

    dist_g = dist(x, y, GOAL_X, GOAL_Y)
    presion = any(dist(x, y, r["x"], r["y"]) <= RADIO_PRESION for r in rivales)

    # distancia del rival mas cercano AL BALON (no al jugador): es el que roba.
    rival_al_balon = min((dist(bx, by, r["x"], r["y"]) for r in rivales), default=99.0)

    if AGRESIVO:
        # 'proteger' casi nunca: solo si un rival esta pegadisimo. Asi la red no
        # puede refugiarse en aguantar el balon.
        proteger_ok = rival_al_balon <= PROTEGER_SOLO_SI
        plan["mascara"] = [dist_g <= DIST_MAX_TIRO, bool(seguros), bool(adelante), True, proteger_ok]
        # Detector de proximidad: rival a punto de robar y hay pase seguro ->
        # pase automatico (preferimos adelante; si no, el seguro). No aplica si
        # ya es ocasion de remate (eso lo decide la zona de remate aparte).
        plan["pase_auto"] = None
        if rival_al_balon <= PASE_AUTO_SI:
            if adelante:
                plan["pase_auto"] = "pase_adelante"
            elif seguros:
                plan["pase_auto"] = "pase_seguro"
    else:
        plan["mascara"] = [dist_g <= DIST_MAX_TIRO, bool(seguros), bool(adelante), True, presion]
        plan["pase_auto"] = None

    # Zona de remate: ocasion clara de gol -> tirar sin consultar a la red.
    # Se mide desde el balon (bx,by), que es donde se patea.
    if ZONA_REMATE:
        dist_balon_g = dist(bx, by, GOAL_X, GOAL_Y)
        angulo = apertura_arco(bx, by)
        rival_cerca = min((dist(bx, by, r["x"], r["y"]) for r in rivales), default=99.0)
        plan["rematar"] = (dist_balon_g <= REMATE_DIST
                           and angulo >= REMATE_ANGULO
                           and rival_cerca >= REMATE_PRESION)
    else:
        plan["rematar"] = False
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


# --------------------------------------------- toques, tiros y asistencias
def registrar_toque(jugador, ciclo):
    """Secuencia de quienes tocan el balon (sin repetir seguidos). Se reinicia si pasa un rato."""
    s = G["secuencia"]
    if s and ciclo - G["ultimo_toque"] > VENTANA_CICLOS:
        s.clear()
    G["ultimo_toque"] = ciclo
    if not s or s[-1] != jugador:
        s.append(jugador)
        del s[:-4]


def registrar_tiro(p, gol):
    ang = apertura_arco(p["bx"], p["by"])
    b = 0 if ang < 10.0 else (1 if ang < 25.0 else 2)
    VENT["tiros_b"][b] += 1
    if gol:
        VENT["goles_b"][b] += 1


def acreditar(marca, delta):
    """Suma delta a la recompensa de una transicion ya guardada en el buffer."""
    buf = agente.buffer
    with buf.lock:
        n = len(buf.buffer)
        desde_el_final = agente.total_guardadas - marca
        if 0 <= desde_el_final < n:
            i = n - 1 - desde_el_final
            t = list(buf.buffer[i])
            t[2] += delta
            buf.buffer[i] = tuple(t)


# ------------------------------------------------------------ recompensa
def cerrar_pendiente(e, vector_nuevo, mascara_nueva):
    """Cierra la jugada anterior con lo que paso desde entonces.
    vector_nuevo=None significa que quien reporta es un 'observador' (jugador sin IA)."""
    p = G["pendiente"]
    G["pendiente"] = None

    por_observador = vector_nuevo is None
    nuestro = e.get("nuestro_marcador", 0)
    rival = e.get("marcador_rival", 0)
    ciclo = e.get("ciclo", 0)
    transcurridos = ciclo - p["ciclo"]
    nombre = NOMBRES_ACCIONES[p["accion"]]
    terminado = False
    pase_completado = False

    if nuestro > p["nuestro"]:
        r, terminado = R_GOL, True
        # Contamos por DIFERENCIA de marcador, no +1: si entraron varios goles
        # entre dos consultas de este jugador, antes se perdian del conteo (por
        # eso el CSV marcaba menos goles que el marcador real del servidor).
        # La recompensa sigue siendo R_GOL: premia esta jugada, no el acumulado.
        VENT["goles"] += (nuestro - p["nuestro"])
        if nombre == "tirar":
            VENT["goles_de_tiro"] += 1
            registrar_tiro(p, True)
        ap = G["ultimo_pase"]
        if ap and ap["receptor"] == p["jugador"] and 0 <= p["ciclo"] - ap["ciclo"] <= ASIST_CICLOS:
            VENT["asistencias"] += 1
            if ap["marca"] is not None:
                acreditar(ap["marca"], R_ASISTENCIA)
        G["ultimo_pase"] = None
    elif rival > p["rival"]:
        r, terminado = -R_GOL, True
        VENT["goles_contra"] += (rival - p["rival"])   # por diferencia, ver arriba
        G["ultimo_pase"] = None
    elif transcurridos > VENTANA_CICLOS:
        terminado = True
        if nombre == "tirar":
            abierto = apertura_arco(p["bx"], p["by"]) >= 25.0
            r = R_TIRO_CERCA if (p["dist_balon_arco"] <= DIST_TIRO_CERCA and abierto) else R_TIRO_LEJOS
            VENT["tiros_sin_gol"] += 1
            registrar_tiro(p, False)
        else:
            r = R_PERDIDA
            VENT["perdidas"] += 1
            # Desglose: saber si el balon se pierde conduciendo o pasando.
            if nombre == "conducir":
                VENT["perd_conducir"] += 1
            elif nombre.startswith("pase"):
                VENT["perd_pase"] += 1
            elif nombre == "proteger":
                VENT["perd_proteger"] += 1
        G["ultimo_pase"] = None
    else:
        # Recompensa por avanzar hacia el arco. Con SHAPING_DIST_MIN > 0, la
        # distancia se cuenta solo hasta ese radio: dentro de el, acercarse mas
        # no suma. Sin ese tope, cada metro hacia el portero pagaba +0.2 y tirar
        # cortaba esa ganancia, asi que a la red le convenia conducir hasta
        # pegarse al portero (con angulo cerrado) antes de tirar.
        d_antes = max(p["dist_balon_arco"], SHAPING_DIST_MIN)
        d_ahora = max(dist_balon_a_arco(e["pelota_x"], e["pelota_y"]), SHAPING_DIST_MIN)
        progreso = max(-5.0, min(5.0, d_antes - d_ahora))
        r = 0.2 * progreso - 0.01
        if nombre.startswith("pase") and e["jugador"] != p["jugador"]:
            VENT["pases_ok"] += 1            # metrica
            pase_completado = True
            s = G["secuencia"]
            if len(s) >= 3 and s[-1] == s[-3] and s[-1] != s[-2] and s[-2] == p["jugador"]:
                r -= R_PINGPONG              # 3 toques entre los mismos dos jugadores
                VENT["pingpong"] += 1
        if nombre == "proteger":
            r -= min(0.5, 0.05 * p.get("holds", 1))

    VENT["recompensas"].append(r)

    marca = None
    if not MODO_EVALUACION:
        if por_observador:   # el receptor es de HELIOS: la jugada termina aqui
            vector_nuevo, mascara_nueva, terminado = p["estado"], [True] * 5, True
        agente.guardar_transicion(p["estado"], p["accion"], r, vector_nuevo, terminado, mascara_nueva)
        marca = agente.total_guardadas

    if pase_completado:
        G["ultimo_pase"] = {"receptor": e["jugador"], "ciclo": ciclo, "marca": marca}


# --------------------------------------------------------------- decision
def descartar_pendiente_si_timeout(e):
    """Si el jugador avisa timeout_previo, su consulta anterior se perdio y la
    respuesta llego tarde (el cliente ya reconecto). La jugada pendiente de ESE
    jugador no se puede cerrar con este estado, que viene de un ciclo posterior
    con un salto temporal: la descartamos sin generar transicion ni recompensa.
    Devuelve True si la descarto (el llamador no debe cerrar la pendiente)."""
    if not e.get("timeout_previo"):
        return False
    with lock:
        VENT["timeouts_descartados"] += 1
        p = G["pendiente"]
        if p is not None and p.get("jugador") == e.get("jugador"):
            G["pendiente"] = None
            G["ultimo_pase"] = None   # cualquier cadena de pase queda invalidada
            return True
    return False


def decidir(e):
    if e.get("observador"):
        descartado = descartar_pendiente_si_timeout(e)
        with lock:
            registrar_toque(e["jugador"], e.get("ciclo", 0))
            if not descartado and G["pendiente"] is not None:
                cerrar_pendiente(e, None, None)
        return {"accion": "helios"}

    if abs(e["jugador_x"]) > 1000 or abs(e["jugador_y"]) > 1000:
        return {"accion": "helios"}

    descartado = descartar_pendiente_si_timeout(e)
    vector = construir_vector_estado(e)
    plan = analizar(e)

    with lock:
        registrar_toque(e["jugador"], e.get("ciclo", 0))
        if not descartado and G["pendiente"] is not None:
            cerrar_pendiente(e, vector, plan["mascara"])

        if plan.get("rematar"):
            # Ocasion clara de gol: tiramos sin consultar a la red, que aprendio
            # a dudar. 'tirar' es la accion 0. La mascara ya permite tirar aqui
            # (estamos dentro de DIST_MAX_TIRO), pero forzamos por si acaso.
            accion_id = NOMBRES_ACCIONES.index("tirar")
            VENT["remates_forzados"] = VENT.get("remates_forzados", 0) + 1
        elif plan.get("pase_auto"):
            # Detector de proximidad: rival a punto de robar y hay pase seguro.
            # Soltamos el balon ya, en vez de perderlo protegiendo o conduciendo.
            accion_id = NOMBRES_ACCIONES.index(plan["pase_auto"])
            VENT["pases_auto"] = VENT.get("pases_auto", 0) + 1
        else:
            accion_id = agente.seleccionar_accion(vector, plan["mascara"], entrenando=not MODO_EVALUACION)
        if accion_id is None:
            return {"accion": "helios"}
        nombre = NOMBRES_ACCIONES[accion_id]
        VENT["acciones"][accion_id] += 1
        if nombre.startswith("pase"):
            VENT["pases_intentados"] += 1   # para % de pases completados
        # Stamina: solo metrica. NO entra al vector de estado (son 29 valores y
        # cambiarlo invalidaria el modelo entrenado). Sirve para ver si el
        # equipo se agota en partidos con cansancio activado.
        st = e.get("stamina")
        if st is not None:
            VENT["stamina_suma"] += float(st)
            VENT["stamina_n"] += 1
            if VENT["stamina_min"] is None or st < VENT["stamina_min"]:
                VENT["stamina_min"] = float(st)

        j = e["jugador"]
        holds = G["holds"].get(j, 0) + 1 if nombre == "proteger" else 0
        G["holds"][j] = holds

        G["pendiente"] = {
            "estado": vector,
            "accion": accion_id,
            "ciclo": e.get("ciclo", 0),
            "jugador": j,
            "nuestro": e.get("nuestro_marcador", 0),
            "rival": e.get("marcador_rival", 0),
            "dist_balon_arco": dist_balon_a_arco(e["pelota_x"], e["pelota_y"]),
            "bx": e["pelota_x"],
            "by": e["pelota_y"],
            "holds": holds,
        }

    return respuesta_para(nombre, plan)


# ------------------------------------------------------------------- red
def registrar_latencia(dt):
    """Acumula la latencia (s) de una consulta para el resumen por ventana."""
    with lock:
        LAT["suma"] += dt
        LAT["n"] += 1
        if dt > LAT["max"]:
            LAT["max"] = dt


def manejar_cliente(conn, addr):
    with lock:
        CONEX["total"] += 1
        n_conex = CONEX["total"]
        arranque = n_conex <= JUGADORES_ESPERADOS
        if not arranque:
            VENT["reconexiones"] += 1
    if arranque:
        print(f"Jugador conectado: {addr}")   # solo durante el arranque
    buf = b""   # TCP es un stream: acumulamos hasta tener una linea ('\n') completa.
    try:
        while True:
            data = conn.recv(16384)
            if not data:
                break
            buf += data
            # Pueden venir varios mensajes pegados o uno partido: procesamos
            # todas las lineas completas y dejamos el resto para la proxima.
            while b"\n" in buf:
                linea, buf = buf.split(b"\n", 1)
                if not linea.strip():
                    continue
                t0 = time.perf_counter()
                try:
                    respuesta = decidir(json.loads(linea.decode("utf-8")))
                except Exception as ex:
                    ERR["n"] += 1
                    if ERR["n"] <= 5 or ERR["n"] % 500 == 0:
                        print(f"[ERROR decidir] #{ERR['n']} {addr}: {ex!r}")
                    respuesta = {"accion": "helios"}
                registrar_latencia(time.perf_counter() - t0)
                conn.sendall((json.dumps(respuesta) + "\n").encode("utf-8"))
    except Exception as ex:
        print(f"Error con {addr}: {ex}")
    finally:
        conn.close()
        if arranque:
            print(f"Jugador desconectado: {addr}")   # silencioso tras el arranque


# ---------------------------------------------------- guardado y metricas
def guardar_snapshot():
    os.makedirs(DIR_SNAPSHOTS, exist_ok=True)
    ruta = os.path.join(DIR_SNAPSHOTS, f"modelo_{time.strftime('%Y%m%d_%H%M')}_p{agente.pasos_dados}.pt")
    agente.guardar_modelo(ruta)
    print(f"[SNAPSHOT] {ruta}")


def guardar_todo():
    if MODO_EVALUACION:
        return
    try:
        agente.guardar_modelo(RUTA_MODELO)
        agente.guardar_buffer(RUTA_BUFFER)
        print(f"[GUARDADO FINAL] {RUTA_MODELO} + {RUTA_BUFFER} ({len(agente.buffer)} transiciones)")
    except Exception as ex:
        print(f"[ERROR guardado final] {ex!r}")


def leer_ventana():
    with lock:
        v = {k: (val[:] if isinstance(val, list) else val) for k, val in VENT.items()}
        VENT["acciones"] = [0] * 5
        VENT["recompensas"] = []
        VENT["tiros_b"] = [0, 0, 0]
        VENT["goles_b"] = [0, 0, 0]
        for k in ("perdidas", "pases_ok", "goles", "goles_contra", "tiros_sin_gol",
                  "goles_de_tiro", "pingpong", "asistencias", "timeouts_descartados",
                  "reconexiones", "pases_intentados", "perd_conducir", "perd_pase",
                  "perd_proteger", "stamina_n", "remates_forzados", "sin_lista_helios", "pases_auto"):
            VENT[k] = 0
        VENT["stamina_suma"] = 0.0
        VENT["stamina_min"] = None
        v["lat_media_ms"] = (LAT["suma"] / LAT["n"] * 1000.0) if LAT["n"] else 0.0
        v["lat_max_ms"] = LAT["max"] * 1000.0
        v["lat_n"] = LAT["n"]
        LAT["suma"], LAT["n"], LAT["max"] = 0.0, 0, 0.0
        # derivados utiles
        v["stamina_media"] = (v["stamina_suma"] / v["stamina_n"]) if v["stamina_n"] else 0.0
        v["pct_pases_ok"] = (100.0 * v["pases_ok"] / v["pases_intentados"]) if v["pases_intentados"] else 0.0
        v["pct_cambio_rumbo"] = (100.0 * CAMBIOS_RUMBO["n"] / CAMBIOS_RUMBO["total"]) if CAMBIOS_RUMBO["total"] else 0.0
        CAMBIOS_RUMBO["n"], CAMBIOS_RUMBO["total"] = 0, 0
    return v


def bucle_entrenamiento():
    ultimo_total = 0
    perdidas = []
    ahora = time.time()
    t_rep = t_mod = t_buf = t_snap = ahora

    while True:
        total = agente.total_guardadas
        if not MODO_EVALUACION and total > ultimo_total and len(agente.buffer) < BUFFER_MIN_ENTRENAR:
            ultimo_total = total   # aun calentando el buffer: no entrenar todavia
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

        if ahora - t_rep > INTERVALO_REPORTE:
            w = leer_ventana()
            rec = w["recompensas"]
            rec_media = sum(rec) / len(rec) if rec else 0.0
            loss_media = sum(perdidas) / len(perdidas) if perdidas else 0.0
            print(f"[ESTADO] buffer={len(agente.buffer)} eps={agente.epsilon:.3f} pasos={agente.pasos_dados} "
                  f"acciones={dict(zip(NOMBRES_ACCIONES, w['acciones']))} rec_media={rec_media:.3f} "
                  f"perdidas={w['perdidas']} tiros_sin_gol={w['tiros_sin_gol']} pases_ok={w['pases_ok']} "
                  f"pingpong={w['pingpong']} asist={w['asistencias']} "
                  f"goles={w['goles']}/{w['goles_contra']} (de_tiro={w['goles_de_tiro']}) loss={loss_media:.3f} "
                  f"lat={w['lat_media_ms']:.1f}/{w['lat_max_ms']:.1f}ms(n={w['lat_n']}) "
                  f"timeouts_desc={w['timeouts_descartados']} reconex={w['reconexiones']} "
                  f"pases_ok={w['pases_ok']}/{w['pases_intentados']}({w['pct_pases_ok']:.0f}%) "
                  f"perd(cond/pase/prot)={w['perd_conducir']}/{w['perd_pase']}/{w['perd_proteger']} "
                  f"stamina={w['stamina_media']:.0f}(min {w['stamina_min'] if w['stamina_min'] is not None else '-'}) "
                  f"cambio_rumbo={w['pct_cambio_rumbo']:.0f}% remates_forzados={w['remates_forzados']} sin_lista_helios={w['sin_lista_helios']} pases_auto={w['pases_auto']}")
            fila = {"t": int(ahora), "buffer": len(agente.buffer), "epsilon": round(agente.epsilon, 4),
                    "pasos": agente.pasos_dados, "rec_media": round(rec_media, 4),
                    "loss_media": round(loss_media, 4), "n_trans": len(rec),
                    "perdidas_balon": w["perdidas"], "pases_ok": w["pases_ok"],
                    "goles": w["goles"], "goles_contra": w["goles_contra"],
                    "tiros_sin_gol": w["tiros_sin_gol"], "goles_de_tiro": w["goles_de_tiro"],
                    "pingpong": w["pingpong"], "asistencias": w["asistencias"],
                    "tiros_ang_lt10": w["tiros_b"][0], "goles_ang_lt10": w["goles_b"][0],
                    "tiros_ang_10_25": w["tiros_b"][1], "goles_ang_10_25": w["goles_b"][1],
                    "tiros_ang_ge25": w["tiros_b"][2], "goles_ang_ge25": w["goles_b"][2],
                    "timeouts_descartados": w["timeouts_descartados"],
                    "lat_media_ms": round(w["lat_media_ms"], 2),
                    "lat_max_ms": round(w["lat_max_ms"], 2), "lat_n": w["lat_n"],
                    "reconexiones": w["reconexiones"],
                    "pases_intentados": w["pases_intentados"],
                    "pct_pases_ok": round(w["pct_pases_ok"], 1),
                    "perd_conducir": w["perd_conducir"], "perd_pase": w["perd_pase"],
                    "perd_proteger": w["perd_proteger"],
                    "stamina_media": round(w["stamina_media"], 1),
                    "stamina_min": round(w["stamina_min"], 1) if w["stamina_min"] is not None else "",
                    "pct_cambio_rumbo": round(w["pct_cambio_rumbo"], 1),
                    "remates_forzados": w["remates_forzados"],
                    "sin_lista_helios": w["sin_lista_helios"],
                    "pases_auto": w["pases_auto"]}
            fila.update(dict(zip(NOMBRES_ACCIONES, w["acciones"])))
            with open(RUTA_METRICAS, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=CAMPOS_CSV).writerow(fila)
            perdidas = []
            t_rep = ahora

        if not MODO_EVALUACION:
            if ahora - t_mod > INTERVALO_MODELO:
                agente.guardar_modelo(RUTA_MODELO)
                print(f"[GUARDADO] {RUTA_MODELO} eps={agente.epsilon:.3f} pasos={agente.pasos_dados}")
                t_mod = ahora
            if ahora - t_buf > INTERVALO_BUFFER:
                try:
                    agente.guardar_buffer(RUTA_BUFFER)
                    print(f"[GUARDADO] {RUTA_BUFFER} ({len(agente.buffer)} transiciones)")
                except Exception as ex:
                    print(f"[ERROR guardando buffer] {ex!r}")
                t_buf = ahora
            if ahora - t_snap > INTERVALO_SNAPSHOT:
                guardar_snapshot()
                t_snap = ahora

        time.sleep(0.05)


INTERVALO_REPORTE = float(os.environ.get("INTERVALO_REPORTE", "30"))   # solo se cambia para pruebas

threading.Thread(target=bucle_entrenamiento, daemon=True).start()

# SIGTERM (p.ej. desde sesion.sh) se trata igual que Ctrl+C: sale del bucle y
# guarda modelo y buffer antes de cerrar.
import signal


def _salir_por_senal(signum, frame):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, _salir_por_senal)

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(16)
print(f"IA v3.1 esperando conexiones en {HOST}:{PORT}")

try:
    while True:
        conn, addr = server.accept()
        threading.Thread(target=manejar_cliente, args=(conn, addr), daemon=True).start()
except KeyboardInterrupt:
    print("\nCerrando: guardando modelo y buffer...")
finally:
    guardar_todo()
