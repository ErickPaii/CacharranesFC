#!/bin/bash
# sesion.sh -- Levanta una sesion completa en un solo comando (reemplaza las 5
# terminales): rcssserver, trainer, la IA, Cacharranes FC y los rivales HELIOS.
#
# Modos:
#   ./sesion.sh entrenar   la IA entrena (guarda modelo, buffer y snapshots)
#   ./sesion.sh evaluar    la IA juega en --eval (no entrena, no guarda)
#   ./sesion.sh partido    como evaluar, pero con reglas de servidor por defecto
#                          (dos tiempos y cansancio), parecido al torneo
#   ./sesion.sh control    sin IA: Cacharranes juega como HELIOS puro
#
# Variables (todas opcionales):
#   RIVALES=7              cuantos jugadores HELIOS rivales (default 7; 11 = completo)
#   MODELO=archivo.pt      modelo a usar en evaluar/partido (default modelo_torneo.pt)
#   HELIOS_DIR=...         carpeta con start_reducido.sh de HELIOS
#                          (default ~/RoboCup/helios-base/src)
#   MONITOR=1              abre rcssmonitor si esta instalado
#   y los ajustes de la IA: ZONA_REMATE, RL_TIRO_HELIOS, RL_DASH_HELIOS,
#   HOLGURA_MIN, CONDUCCION_HISTERESIS, SHAPING_DIST_MIN, LR, BUFFER_MIN_ENTRENAR
#
# Ctrl+C detiene todo. En modo entrenar, la IA guarda modelo y buffer antes de
# cerrar. Los logs quedan en logs/<fecha_hora>_<modo>/.

set -u

MODO="${1:-}"
case "${MODO}" in
    entrenar|evaluar|partido|control) ;;
    *)
        echo "Uso: ./sesion.sh entrenar|evaluar|partido|control"
        echo "Ejemplo: RIVALES=9 ./sesion.sh entrenar"
        exit 1
        ;;
esac

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "${DIR}"

RIVALES="${RIVALES:-7}"
HELIOS_DIR="${HELIOS_DIR:-$HOME/RoboCup/helios-base/src}"
MONITOR="${MONITOR:-0}"

# Configuracion recomendada (la misma para entrenar y para el torneo, para que
# la red aprenda con las mismas reglas con las que va a jugar).
export ZONA_REMATE="${ZONA_REMATE:-1}"
export RL_TIRO_HELIOS="${RL_TIRO_HELIOS:-1}"
export RL_DASH_HELIOS="${RL_DASH_HELIOS:-1}"
export HOLGURA_MIN="${HOLGURA_MIN:-2.5}"
export CONDUCCION_HISTERESIS="${CONDUCCION_HISTERESIS:-0.0}"
export PASES_HELIOS="${PASES_HELIOS:-1}"
export AGRESIVO="${AGRESIVO:-1}"
export RL_PASES_HELIOS="${RL_PASES_HELIOS:-1}"
# Solo afectan al entrenamiento:
export SHAPING_DIST_MIN="${SHAPING_DIST_MIN:-16.5}"
export LR="${LR:-3e-4}"
export BUFFER_MIN_ENTRENAR="${BUFFER_MIN_ENTRENAR:-2000}"

LOGS="logs/$(date +%Y%m%d_%H%M)_${MODO}"
mkdir -p "${LOGS}"

# --- comprobaciones ---
if [ ! -f "src/sample_player" ]; then
    echo "ERROR: falta src/sample_player. Compila:  make -j\$(nproc)"; exit 1
fi
RIVAL_SH="${HELIOS_DIR}/start_reducido.sh"
if [ ! -f "${RIVAL_SH}" ]; then
    echo "ERROR: no encuentro ${RIVAL_SH}. Fija HELIOS_DIR=..."; exit 1
fi
if ! grep -q -- "--number" "${RIVAL_SH}"; then
    echo "ERROR: ${RIVAL_SH} no acepta -n/--number; no puedo fijar RIVALES."; exit 1
fi
if pgrep -x rcssserver >/dev/null || pgrep sample_player >/dev/null; then
    echo "ERROR: ya hay rcssserver o jugadores corriendo. Detenlos antes:"
    echo "  pkill -9 sample_player; pkill -9 sample_coach; pkill -9 rcssserver; pkill -f auto_trainer.py"
    exit 1
fi

PY="python3"
[ -x ".venv/bin/python3" ] && PY=".venv/bin/python3"

if [ "${MODO}" = "evaluar" ] || [ "${MODO}" = "partido" ]; then
    export MODELO="${MODELO:-modelo_torneo.pt}"
    if [ ! -f "${MODELO}" ]; then
        echo "ERROR: no existe ${MODELO}"; exit 1
    fi
fi

if [ "${MODO}" = "entrenar" ]; then
    # respaldo del modelo con el que se empieza a entrenar
    cp modelo_ddqn_v3.pt "${LOGS}/modelo_al_empezar.pt" 2>/dev/null
fi

PID_IA=""
limpiar() {
    trap - EXIT INT TERM
    echo ""
    echo "Deteniendo la sesion..."
    if [ -n "${PID_IA}" ] && kill -0 "${PID_IA}" 2>/dev/null; then
        kill -TERM "${PID_IA}" 2>/dev/null       # la IA guarda antes de salir
        for i in $(seq 1 30); do
            kill -0 "${PID_IA}" 2>/dev/null || break
            sleep 0.5
        done
    fi
    pkill -9 sample_player 2>/dev/null
    pkill -9 sample_coach 2>/dev/null
    pkill -f "python_ai/auto_trainer.py" 2>/dev/null
    pkill -x rcssserver 2>/dev/null
    pkill -x rcssmonitor 2>/dev/null
    echo "Listo. Logs en ${LOGS}/"
    [ -f "${LOGS}/ia.log" ] && grep "GUARDADO FINAL" "${LOGS}/ia.log" | tail -1
    exit 0
}
trap limpiar EXIT INT TERM

echo "=== Sesion '${MODO}' con ${RIVALES} rivales HELIOS ==="

# --- 1) la IA (antes que los jugadores, que se conectan una sola vez) ---
if [ "${MODO}" != "control" ]; then
    ARG_EVAL=""
    [ "${MODO}" != "entrenar" ] && ARG_EVAL="--eval"
    ${PY} -u python_ai/ai_server_v31.py ${ARG_EVAL} > "${LOGS}/ia.log" 2>&1 &
    PID_IA=$!
    for i in $(seq 1 40); do
        grep -q "esperando conexiones" "${LOGS}/ia.log" 2>/dev/null && break
        sleep 0.5
    done
    if ! grep -q "esperando conexiones" "${LOGS}/ia.log"; then
        echo "ERROR: la IA no arranco:"; tail -20 "${LOGS}/ia.log"; exit 1
    fi
    grep -m1 "Modelo cargado\|No hay modelo" "${LOGS}/ia.log"
    grep -m1 "Buffer cargado" "${LOGS}/ia.log" || true
    grep -m1 "\[CONFIG\]" "${LOGS}/ia.log"
else
    echo "Modo control: sin IA, los jugadores juegan como HELIOS puro."
fi
echo "C++: RL_TIRO_HELIOS=${RL_TIRO_HELIOS} RL_DASH_HELIOS=${RL_DASH_HELIOS} RL_PASES_HELIOS=${RL_PASES_HELIOS}"

# --- 2) rcssserver ---
if [ "${MODO}" = "partido" ]; then
    # reglas por defecto: dos tiempos de 5 min y cansancio. El trainer sigue
    # haciendo los saques.
    rcssserver server::coach=on server::coach_w_referee=on \
        server::game_logging=off server::text_logging=off \
        > "${LOGS}/rcssserver.log" 2>&1 &
else
    rcssserver server::coach=on server::coach_w_referee=on \
        server::half_time=999999 server::game_logging=off server::text_logging=off \
        server::stamina_capacity=-1 \
        > "${LOGS}/rcssserver.log" 2>&1 &
fi
sleep 2
if ! pgrep -x rcssserver >/dev/null; then
    echo "ERROR: rcssserver no arranco:"; tail -20 "${LOGS}/rcssserver.log"; exit 1
fi

if [ "${MONITOR}" = "1" ] && command -v rcssmonitor >/dev/null; then
    rcssmonitor > /dev/null 2>&1 &
fi

# --- 3) trainer (fuerza play_on) ---
${PY} -u python_ai/auto_trainer.py > "${LOGS}/trainer.log" 2>&1 &
sleep 1

# --- 4) Cacharranes FC ---
( cd src && ./start.sh -t CacharranesFC ) > "${LOGS}/jugadores.log" 2>&1 &
sleep 3

# --- 5) rivales HELIOS ---
( cd "${HELIOS_DIR}" && ./start_reducido.sh -n "${RIVALES}" ) > "${LOGS}/rivales.log" 2>&1 &

echo ""
echo "=== En marcha. Ctrl+C para detener. ==="
echo "Ver la IA:        tail -f ${LOGS}/ia.log"
echo "Ver jugadores:    grep IA-JUGADOR ${LOGS}/jugadores.log | tail -11"
if [ "${MODO}" = "entrenar" ]; then
    echo "Resumen:          python3 python_ai/resumen_v31.py metricas_v31.csv 2"
elif [ "${MODO}" != "control" ]; then
    echo "Resumen:          python3 python_ai/resumen_v31.py metricas_v31_eval.csv 1"
fi
wait
