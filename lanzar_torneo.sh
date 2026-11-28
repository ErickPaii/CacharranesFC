#!/bin/bash
# lanzar_torneo.sh -- Arranca Cacharranes FC para un partido de torneo.
#
# Levanta el servidor de IA en modo evaluacion (--eval: no explora, no entrena,
# no guarda) y despues los 11 jugadores. NO levanta rcssserver: en un torneo lo
# levanta el organizador. Si quieres probar en local, arranca rcssserver aparte.
#
# Uso:
#     ./lanzar_torneo.sh                 juega con el modelo de torneo
#     HOST=192.168.1.50 ./lanzar_torneo.sh   servidor rcss en otra maquina
#
# Variables opcionales (todas tienen valor por defecto):
#     HOST                  donde corre rcssserver (default localhost)
#     MODELO                modelo a usar (default modelo_torneo.pt)
#     HOLGURA_MIN           holgura minima para pasar, en metros (default 2.5)
#     CONDUCCION_HISTERESIS bonus a mantener el rumbo (default 0 = apagado)
#
# Para detenerlo: Ctrl+C (este script mata todo lo que levanto).

set -u

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "${DIR}"

HOST="${HOST:-localhost}"
MODELO="${MODELO:-modelo_torneo.pt}"
export HOLGURA_MIN="${HOLGURA_MIN:-2.5}"
export CONDUCCION_HISTERESIS="${CONDUCCION_HISTERESIS:-0.0}"

MODELO_ACTIVO="modelo_ddqn_v3.pt"
LOG_IA="/tmp/cacharranes_ia.log"

echo "=== Cacharranes FC: arranque de torneo ==="

# --- comprobaciones previas ---
if [ ! -f "${MODELO}" ]; then
    echo "ERROR: no encuentro el modelo '${MODELO}'."
    echo "       Crealo con: cp modelo_ddqn_v3_10ia_9h.pt modelo_torneo.pt"
    exit 1
fi

if [ ! -x "src/sample_player" ] && [ ! -f "src/sample_player" ]; then
    echo "ERROR: no encuentro src/sample_player. Compila primero:  make -j\$(nproc)"
    exit 1
fi

# El servidor de IA siempre carga modelo_ddqn_v3.pt, asi que copiamos el de
# torneo encima. En --eval nunca se sobrescribe, asi que el original no corre
# riesgo, pero guardamos una copia de seguridad por si acaso.
if [ -f "${MODELO_ACTIVO}" ] && ! cmp -s "${MODELO}" "${MODELO_ACTIVO}"; then
    cp "${MODELO_ACTIVO}" "${MODELO_ACTIVO}.antes_torneo"
    echo "Respaldo del modelo que estaba activo -> ${MODELO_ACTIVO}.antes_torneo"
fi
cp "${MODELO}" "${MODELO_ACTIVO}"
echo "Modelo de torneo cargado:  ${MODELO}"
echo "Ajustes:  HOLGURA_MIN=${HOLGURA_MIN}  CONDUCCION_HISTERESIS=${CONDUCCION_HISTERESIS}"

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

# --- 1) servidor de IA, en evaluacion ---
PY="python3"
if [ -x ".venv/bin/python3" ]; then
    PY=".venv/bin/python3"
    echo "Usando el entorno virtual .venv"
fi

echo "Arrancando la IA (modo --eval)..."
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

# --- 2) los 11 jugadores ---
EQUIPO="${EQUIPO:-CacharranesFC}"
echo "Arrancando los 11 jugadores como '${EQUIPO}' (servidor rcss en ${HOST})..."
cd src
./start.sh -h "${HOST}" -t "${EQUIPO}" &
cd ..

echo ""
echo "=== Cacharranes FC en el campo. Ctrl+C para detener. ==="
echo "Para ver la IA en vivo:   tail -f ${LOG_IA}"
wait
