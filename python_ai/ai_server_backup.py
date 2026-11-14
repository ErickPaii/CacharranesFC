import socket
import json
import math
import threading
import time
HOST = "127.0.0.1"
PORT = 5000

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

def decidir(estado):
    mi_unum = estado["jugador"]
    jugador_x = estado["jugador_x"]
    jugador_y = estado["jugador_y"]
    pelota_x = estado["pelota_x"]
    pelota_y = estado["pelota_y"]
    companeros = estado.get("companeros", [])
    rivales = estado.get("rivales", [])
    pelota_pos_count = estado.get("pelota_pos_count", 0)

    if abs(jugador_x) > 1000 or abs(jugador_y) > 1000:
        return {"accion": "idle", "potencia": 0.0, "direccion": 0.0}

    game_mode = estado.get("game_mode", "play_on")

    if game_mode != "play_on":
        # Fuera de juego: ir a la posición de formación fija (no depende del balón)
        pos_x, pos_y = FORMACION.get(mi_unum, (0.0, 0.0))
	pos_x = min(pos_x, -1.0)
        dist_a_posicion = distancia_a_pelota(jugador_x, jugador_y, pos_x, pos_y)
        if dist_a_posicion <= 1.5:
            return {"accion": "idle", "potencia": 0.0, "direccion": 0.0}
        direccion = math.degrees(math.atan2(pos_y - jugador_y, pos_x - jugador_x))
        return {"accion": "dash", "potencia": 60.0, "direccion": direccion}

    # A partir de aquí SÍ necesitamos que el balón sea confiable
    pelota_confiable = pelota_pos_count <= 3
    if not pelota_confiable:
        return {"accion": "idle", "potencia": 0.0, "direccion": 0.0}

    mi_distancia = distancia_a_pelota(jugador_x, jugador_y, pelota_x, pelota_y)
    yo_tengo_balon = mi_distancia <= KICKABLE_DIST
    # ... el resto sigue igual

    # ---------- PORTERO: caso especial ----------
    if mi_unum == 1:
        if yo_tengo_balon:
            # Pase rápido al defensa más cercano
            defensor_cercano = None
            mejor_d = None
            for c in companeros:
                if c["unum"] in DEFENSA_NUMS:
                    d = distancia_a_pelota(jugador_x, jugador_y, c["x"], c["y"])
                    if mejor_d is None or d < mejor_d:
                        mejor_d = d
                        defensor_cercano = c
            if defensor_cercano is not None:
                dir_pase = math.degrees(math.atan2(
                    defensor_cercano["y"] - pelota_y, defensor_cercano["x"] - pelota_x))
                print(f">>> PORTERO pasando a J{defensor_cercano['unum']}")
                return {"accion": "kick", "potencia": 60.0, "direccion": dir_pase}
            # No hay defensa visible: despeje simple hacia adelante
            return {"accion": "kick", "potencia": 50.0, "direccion": 0.0}

        # Sin balón: estático en su posición, solo mirando la jugada
        dist_a_posicion = distancia_a_pelota(jugador_x, jugador_y, GK_POS[0], GK_POS[1])
        if dist_a_posicion > 2.0:
            dir_regreso = math.degrees(math.atan2(
                GK_POS[1] - jugador_y, GK_POS[0] - jugador_x))
            return {"accion": "dash", "potencia": 40.0, "direccion": dir_regreso}
        dir_mirar = math.degrees(math.atan2(pelota_y - jugador_y, pelota_x - jugador_x))
        return {"accion": "mirar_pelota", "potencia": 0.0, "direccion": dir_mirar}

    # ---------- JUGADORES DE CAMPO ----------
    companero_con_balon = None
    for c in companeros:
        d = distancia_a_pelota(c["x"], c["y"], pelota_x, pelota_y)
        if d <= KICKABLE_DIST:
            companero_con_balon = c
            break

    # CASO 1: YO tengo el balón
    if yo_tengo_balon:
        rival_cercano = any(
            distancia_a_pelota(jugador_x, jugador_y, r["x"], r["y"]) <= RIVAL_PRESION_DIST
            for r in rivales
        )
        dist_al_arco = distancia_a_pelota(jugador_x, jugador_y, GOAL_X, GOAL_Y)

        if dist_al_arco <= DIST_TIRO:
            dir_arco = math.degrees(math.atan2(GOAL_Y - pelota_y, GOAL_X - pelota_x))
            print(f">>> J{mi_unum} DISPARANDO al arco")
            return {"accion": "kick", "potencia": 100.0, "direccion": dir_arco}

        if rival_cercano:
            # Bajo presión: pase más cercano para asegurar posesión
            receptor_cercano = None
            mejor_d = None
            for c in companeros:
                d = distancia_a_pelota(jugador_x, jugador_y, c["x"], c["y"])
                if mejor_d is None or d < mejor_d:
                    mejor_d = d
                    receptor_cercano = c
            if receptor_cercano is not None:
                dir_pase = math.degrees(math.atan2(
                    receptor_cercano["y"] - pelota_y, receptor_cercano["x"] - pelota_x))
                print(f">>> J{mi_unum} bajo presión, pasando a J{receptor_cercano['unum']}")
                return {"accion": "kick", "potencia": 60.0, "direccion": dir_pase}

        # Sin presión y lejos del arco: CONDUCIR el balón hacia el arco
        dir_avance = math.degrees(math.atan2(GOAL_Y - jugador_y, GOAL_X - jugador_x))
        return {"accion": "kick", "potencia": POTENCIA_CONDUCCION, "direccion": dir_avance}

    # CASO 2: un compañero tiene el balón -> apoyo
    if companero_con_balon is not None:
        cx, cy = companero_con_balon["x"], companero_con_balon["y"]
        signo = 1 if (mi_unum % 2 == 0) else -1
        obj_x = cx + SESGO_ATAQUE
        obj_y = cy + signo * (RADIO_APOYO * 0.5)

        if mi_unum in DEFENSA_NUMS:
            obj_x = min(obj_x, LIMITE_DEFENSA_X)

        d_obj = distancia_a_pelota(jugador_x, jugador_y, obj_x, obj_y)
        if d_obj <= 2.0:
            dir_mirar = math.degrees(math.atan2(pelota_y - jugador_y, pelota_x - jugador_x))
            return {"accion": "mirar_pelota", "potencia": 0.0, "direccion": dir_mirar}

        dir_apoyo = math.degrees(math.atan2(obj_y - jugador_y, obj_x - jugador_x))
        return {"accion": "dash", "potencia": 50.0, "direccion": dir_apoyo}

    # CASO 3: balón suelto
    soy_el_mas_cercano = True
    for c in companeros:
        if c["unum"] == 1:
            continue  # el portero no compite por el balón suelto en general
        d = distancia_a_pelota(c["x"], c["y"], pelota_x, pelota_y)
        if d < mi_distancia:
            soy_el_mas_cercano = False
            break

    if soy_el_mas_cercano:
        direccion = math.degrees(math.atan2(pelota_y - jugador_y, pelota_x - jugador_x))
        potencia = 40.0 if mi_distancia <= 3.0 else 100.0
        return {"accion": "dash", "potencia": potencia, "direccion": direccion}

    pos_x, pos_y = posicion_formacion_dinamica(mi_unum, pelota_x, pelota_y)
    direccion_formacion = math.degrees(math.atan2(pos_y - jugador_y, pos_x - jugador_x))
    return {"accion": "dash", "potencia": 35.0, "direccion": direccion_formacion}

    # ---------- CASO 3: balón suelto (nadie lo tiene) ----------
    soy_el_mas_cercano = True
    for c in companeros:
        d = distancia_a_pelota(c["x"], c["y"], pelota_x, pelota_y)
        if d < mi_distancia:
            soy_el_mas_cercano = False
            break

    if soy_el_mas_cercano:
        direccion = math.degrees(math.atan2(pelota_y - jugador_y, pelota_x - jugador_x))
        potencia = 40.0 if mi_distancia <= 3.0 else 100.0
        return {"accion": "dash", "potencia": potencia, "direccion": direccion}

    # No soy el más cercano y el balón sigue suelto: seguir el bloque, sin congelarse del todo
    pos_x, pos_y = posicion_formacion_dinamica(mi_unum, pelota_x, pelota_y)
    direccion_formacion = math.degrees(math.atan2(pos_y - jugador_y, pos_x - jugador_x))
    return {"accion": "dash", "potencia": 35.0, "direccion": direccion_formacion}

def manejar_cliente(conn, addr):
    print(f"Jugador conectado: {addr}")
    try:
        while True:
            data = conn.recv(4096)
            if not data:
                break

            raw = data.decode("utf-8")
            try:
                estado = json.loads(raw)
            except json.JSONDecodeError as e:
                print(f"JSON INVÁLIDO de {addr}: {e}")
                print(f"RAW: {raw}")
                continue

            respuesta = decidir(estado)

            if estado.get("jugador") == 9:
                vector = construir_vector_estado(estado)
                print(f"Vector estado J9: {[round(v, 3) for v in vector]}")

            if abs(estado["jugador_x"]) <= 1000 and abs(estado["jugador_y"]) <= 1000:
                registrar_experiencia(estado, respuesta)

            conn.sendall(
                (json.dumps(respuesta) + "\n").encode("utf-8")
            )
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
