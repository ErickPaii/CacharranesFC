# Guía completa para montar Cacharranes FC y jugar (desde cero)

Para la persona que va a CORRER los equipos y el partido en su máquina
(Ubuntu/Linux). Copia y pega cada comando tal cual, en una terminal.

Idea general (para no perderse):
- El equipo Cacharranes = IA en Python + jugadores en C++. Van JUNTOS en la
  misma máquina.
- Para jugar hace falta: el simulador (rcssserver), su librería (librcsc), el
  visor (rcssmonitor) y un equipo rival (helios-base) para probar.
- Todo se instala una sola vez. Después, jugar es solo lanzar comandos.

Carpetas que vamos a crear:  ~/RoboCup/  (todo vive aquí dentro)

--------------------------------------------------------------------------
  PASO 0 — ¿Ya está instalado el simulador?
--------------------------------------------------------------------------

    which rcssserver rcssmonitor

- Si imprime DOS rutas: ya está instalado. Salta al PASO 4.
- Si no imprime nada (o solo una): sigue con el PASO 1.

--------------------------------------------------------------------------
  PASO 1 — Programas base (dependencias)
--------------------------------------------------------------------------

    sudo apt update
    sudo apt install -y build-essential automake autoconf libtool pkg-config \
        libboost-all-dev zlib1g-dev flex bison libfontconfig1-dev \
        nlohmann-json3-dev git python3 python3-venv python3-pip \
        qtbase5-dev qt5-qmake libqt5widgets5

    mkdir -p ~/RoboCup
    cd ~/RoboCup

--------------------------------------------------------------------------
  PASO 2 — Instalar el simulador (rcssserver) y el visor (rcssmonitor)
--------------------------------------------------------------------------

rcssserver:

    cd ~/RoboCup
    git clone https://github.com/rcsoccersim/rcssserver.git
    cd rcssserver
    ./bootstrap
    ./configure
    make -j$(nproc)
    sudo make install
    sudo ldconfig

rcssmonitor (el visor del campo):

    cd ~/RoboCup
    git clone https://github.com/rcsoccersim/rcssmonitor.git
    cd rcssmonitor
    ./bootstrap
    ./configure
    make -j$(nproc)
    sudo make install
    sudo ldconfig

Comprobar:

    which rcssserver rcssmonitor

Debe imprimir dos rutas. Si rcssserver no arranca luego por falta de
librerías, correr:  sudo ldconfig

--------------------------------------------------------------------------
  PASO 3 — Instalar librcsc (la librería que usan los equipos)
--------------------------------------------------------------------------

    cd ~/RoboCup
    git clone https://github.com/helios-base/librcsc.git
    cd librcsc
    ./bootstrap
    ./configure --prefix=/usr/local
    make -j$(nproc)
    sudo make install
    sudo ldconfig

(Esta es la pieza más importante: sin librcsc, ni Cacharranes ni helios-base
compilan. Si algo falla aquí, resolverlo antes de seguir.)

--------------------------------------------------------------------------
  PASO 4 — Descargar y compilar el RIVAL de prueba (helios-base)
--------------------------------------------------------------------------

helios-base es un equipo de ejemplo. Sirve para probar que Cacharranes juega,
antes del torneo.

    cd ~/RoboCup
    git clone https://github.com/helios-base/helios-base.git
    cd helios-base
    ./bootstrap
    ./configure
    make -j$(nproc)

Comprobar que se creó el jugador:

    ls -la src/sample_player

--------------------------------------------------------------------------
  PASO 5 — Descargar y compilar CACHARRANES FC (nuestro equipo)
--------------------------------------------------------------------------

    cd ~/RoboCup
    git clone https://github.com/ErickPaii/CacharranesFC.git
    cd CacharranesFC
    git checkout feat/torneo
    ./bootstrap
    ./configure
    make -j$(nproc)

Comprobar el jugador y el modelo entrenado:

    ls -la src/sample_player modelo_torneo.pt

Los dos deben aparecer. Si falta modelo_torneo.pt, avisar a Erick.

--------------------------------------------------------------------------
  PASO 6 — Preparar la IA de Cacharranes (Python + PyTorch)
--------------------------------------------------------------------------

    cd ~/RoboCup/CacharranesFC
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install torch --index-url https://download.pytorch.org/whl/cpu

Comprobar:

    python3 -c "import torch; print('torch OK')"

Debe imprimir  torch OK.  (Versión CPU, no hace falta tarjeta gráfica.)

--------------------------------------------------------------------------
  PASO 7 — PRUEBA: Cacharranes contra helios-base (5 terminales)
--------------------------------------------------------------------------

Abrir 5 terminales. Un comando en cada una, EN ESTE ORDEN.

TERMINAL 1 — el simulador (servidor del partido):

    rcssserver server::coach=on server::coach_w_referee=on server::half_time=999999 server::game_logging=off server::text_logging=off server::stamina_capacity=-1

TERMINAL 2 — el visor:

    rcssmonitor

TERMINAL 3 — la IA de Cacharranes (ESPERAR a que diga "esperando conexiones"):

    cd ~/RoboCup/CacharranesFC && source .venv/bin/activate && ZONA_REMATE=1 AGRESIVO=1 PASES_HELIOS=1 python3 -u python_ai/ai_server_v31.py --eval

TERMINAL 4 — los 11 jugadores de Cacharranes:

    cd ~/RoboCup/CacharranesFC/src && ./start.sh -t CacharranesFC

TERMINAL 5 — el rival helios-base:

    cd ~/RoboCup/helios-base/src && ./start.sh -t HELIOS

En el visor aparecen los dos equipos (CacharranesFC vs HELIOS). Para que el
partido empiece, en la ventana del rcssmonitor pulsar  Kick Off  (o la tecla K).

PARAR TODO antes del siguiente partido:

    pkill -9 sample_player; pkill -9 sample_coach; pkill -9 rcssserver; pkill -9 rcssmonitor; pkill -f ai_server_v31.py

--------------------------------------------------------------------------
  PASO 8 — PARTIDO DEL TORNEO contra el equipo de otro compañero
--------------------------------------------------------------------------

El servidor (TERMINAL 1) y el visor (TERMINAL 2) se montan UNA sola vez en una
máquina. Cada equipo se conecta a ese servidor.

CASO A — el servidor está en ESTA misma máquina:
  - Cacharranes: TERMINAL 3 y 4 igual que el PASO 7.
  - El rival: lanza su equipo desde su carpeta.

CASO B — el servidor está en OTRA máquina (hay que saber su IP, ej. 192.168.1.50):
  - La IA de Cacharranes (TERMINAL 3) va IGUAL (siempre local, 127.0.0.1).
  - Los jugadores apuntan a la IP del servidor con -h:

      cd ~/RoboCup/CacharranesFC/src && ./start.sh -h 192.168.1.50 -t CacharranesFC

ATAJO (hace TERMINAL 3 + 4 de una vez), con el servidor ya levantado:

    cd ~/RoboCup/CacharranesFC && ./lanzar_torneo.sh                 # servidor local
    cd ~/RoboCup/CacharranesFC && HOST=192.168.1.50 ./lanzar_torneo.sh   # servidor remoto

--------------------------------------------------------------------------
  COMPROBACIONES ANTES DE CADA PARTIDO (30 segundos)
--------------------------------------------------------------------------

  - La IA imprime:  Modelo cargado de modelo_torneo.pt
  - La IA imprime  [CONFIG] ... AGRESIVO=1 PASES_HELIOS=1 ZONA_REMATE=1
  - Salen 11 líneas  "Jugador conectado"
  - En el visor el equipo se llama  CacharranesFC  (no HELIOS_base)

--------------------------------------------------------------------------
  SI ALGO FALLA
--------------------------------------------------------------------------

- "sample_player: No such file": falta compilar (PASO 5) o falta librcsc (PASO 3).
- "error while loading shared libraries": correr  sudo ldconfig.
- "no encuentro modelo_torneo.pt": no se descargó el modelo; avisar a Erick.
- Los jugadores NO se conectan: la IA (TERMINAL 3) no estaba arriba antes.
  Parar todo y arrancar en orden: servidor, IA, jugadores.
- El equipo aparece como "HELIOS_base": faltó  -t CacharranesFC  en start.sh.
- "torch" no se instala: ¿se activó el entorno?  source .venv/bin/activate
- El equipo se congela a mitad de partido: el servidor se montó con cansancio.
  Pedir que se use  server::stamina_capacity=-1  (como en TERMINAL 1).
- rcssserver o librcsc no compilan: suele faltar una dependencia del PASO 1.
  Copiar el error y mandárselo a Erick.
