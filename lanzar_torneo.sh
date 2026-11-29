#!/bin/bash
# lanzar_torneo.sh -- Arranca Cacharranes FC para un partido de torneo.
#
# Levanta el servidor de IA en modo evaluacion (--eval: no explora, no entrena,
# no guarda) y despues los 11 jugadores. NO levanta rcssserver: en un torneo lo
# levanta el organizador. Para probar en local usa ./sesion.sh partido.
#
# Uso:
#     ./lanzar_torneo.sh                     juega con modelo_torneo.pt
#     HOST=192.168.1.50 ./lanzar_torneo.sh   rcssserver en otra maquina
#     MODELO=otro.pt ./lanzar_torneo.sh      otro modelo
#
# Configuracion de torneo por defecto (cada una se puede cambiar por entorno):
#     ZONA_REMATE=1      tira en ocasiones claras sin preguntar a la red
#     RL_TIRO_HELIOS=1   el tiro apunta donde no esta el portero
#     RL_DASH_HELIOS=1   conduce administrando la stamina (partidos con cansancio)
#     PASES_HELIOS=1     los pases salen del planificador de HELIOS
#     HOLGURA_MIN=2.5    despeje minimo para pasar (m)
#     CONDUCCION_HISTERESIS=0.0
#
# Para detenerlo: Ctrl+C (este script mata todo lo que levanto).

set -u

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "${DIR}"

HOST="${HOST:-localhost}"
export MODELO="${MODELO:-modelo_torneo.pt}"
export ZONA_REMATE="${ZONA_REMATE:-1}"
export RL_TIRO_HELIOS="${RL_TIRO_HELIOS:-1}"
export RL_DASH_HELIOS="${RL_DASH_HELIOS:-1}"
export HOLGURA_MIN="${HOLGURA_MIN:-2.5}"
export CONDUCCION_HISTERESIS="${CONDUCCION_HISTERESIS:-0.0}"
export PASES_HELIOS="${PASES_HELIOS:-1}"
export AGRESIVO="${AGRESIVO:-1}"
export RL_PASES_HELIOS="${RL_PASES_HELIOS:-1}"
EQUIPO="${EQUIPO:-CacharranesFC}"

LOG_IA="/tmp/cacharranes_ia.log"

echo "=== Cacharranes FC: arranque de torneo ==="

# --- comprobaciones previas ---
if [ ! -f "${MODELO}" ]; then
    echo "ERROR: no encuentro el modelo '${MODELO}'."
    echo "       Crealo con: cp modelo_ddqn_v3_10ia_9h.pt modelo_torneo.pt"
    exit 1
fi

if [ ! -f "src/sample_player" ]; then
    echo "ERROR: no encuentro src/sample_player. Compila primero:  make -j\$(nproc)"
    exit 1
fi

# --- limpieza al salir ---
limpiar() {
    echo ""
    echo "Cerrando Cacharranes FC..."
    pkill -f "ai_server_v31.py" 2>/dev/null
    pkill -9 sample_player 2>/dev/null
    pkill -9 sample_coach 2>/dev/null
    echo "Listo."
}
trap limpiar EXIT INT TERM

# --- 1) servidor de IA, en evaluacion (carga MODELO sin copiar nada) ---
PY="python3"
if [ -x ".venv/bin/python3" ]; then
    PY=".venv/bin/python3"
    echo "Usando el entorno virtual .venv"
fi

echo "Arrancando la IA (modo --eval) con ${MODELO}..."
${PY} -u python_ai/ai_server_v31.py --eval > "${LOG_IA}" 2>&1 &

# esperar a que escuche en el puerto 5000 (hasta 20 s)
for i in $(seq 1 40); do
    if grep -q "esperando conexiones" "${LOG_IA}" 2>/dev/null; then
        break
    fi
    sleep 0.5
done

if ! grep -q "esperando conexiones" "${LOG_IA}" 2>/dev/null; then
    echo "ERROR: la IA no arranco. Ultimas lineas de ${LOG_IA}:"
    tail -20 "${LOG_IA}"
    exit 1
fi
echo "IA lista. Log en ${LOG_IA}"
grep -m1 "Modelo cargado" "${LOG_IA}" || true
grep -m1 "\[CONFIG\]" "${LOG_IA}" || true
echo "C++: RL_TIRO_HELIOS=${RL_TIRO_HELIOS} RL_DASH_HELIOS=${RL_DASH_HELIOS} RL_PASES_HELIOS=${RL_PASES_HELIOS}"

# --- 2) los 11 jugadores (heredan RL_TIRO_HELIOS y RL_DASH_HELIOS) ---
echo "Arrancando los 11 jugadores como '${EQUIPO}' (servidor rcss en ${HOST})..."
( cd src && ./start.sh -h "${HOST}" -t "${EQUIPO}" ) &

echo ""
echo "=== Cacharranes FC en el campo. Ctrl+C para detener. ==="
echo "Para ver la IA en vivo:   tail -f ${LOG_IA}"
wait
