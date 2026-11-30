# Guía para montar y probar Cacharranes FC (paso a paso, desde cero)

Esta guía es para la máquina donde van a CORRER los equipos y el partido
(la laptop de la amiga o el PC del profesor). Sigue los pasos en orden.

Importante de entrada:
- El equipo Cacharranes = IA en Python + jugadores en C++. Las dos cosas
  corren JUNTAS en la misma máquina (los jugadores hablan con la IA en
  127.0.0.1:5000). No se pueden separar.
- Hace falta tener instalado el stack de RoboCup: rcssserver, librcsc y
  rcssmonitor. Si esta máquina ya los tiene (del curso), salta el PASO 0.

Todo esto es en Ubuntu/Linux, en una terminal.


## PASO 0 — Instalar el stack de RoboCup (solo si la máquina NO lo tiene)

Comprobar si ya está:

    which rcssserver rcssmonitor

- Si imprime dos rutas, YA está instalado -> salta al PASO 1.
- Si no imprime nada, hay que instalarlo. Esto puede tardar. Sigue el orden:
  librcsc primero, luego rcssserver y rcssmonitor, desde
  https://github.com/rcsoccersim . Es la parte más lenta; si es la máquina
  del profesor, lo normal es que ya esté lista.

Dependencias base (por si acaso):

    sudo apt update
    sudo apt install -y build-essential automake autoconf libtool pkg-config \
        libboost-all-dev nlohmann-json3-dev python3 python3-venv python3-pip


## PASO 1 — Descargar Cacharranes FC

    cd ~
    git clone https://github.com/ErickPaii/CacharranesFC.git
    cd CacharranesFC
    git checkout feat/torneo

Comprobar que bajó el modelo entrenado:

    ls -la modelo_torneo.pt

Debe aparecer el archivo. Si no, avisar a Erick (no se subió el modelo).


## PASO 2 — Compilar los jugadores (C++)

    cd ~/CacharranesFC
    ./bootstrap
    ./configure
    make -j$(nproc)

Al terminar debe existir el binario:

    ls -la src/sample_player

Si `make` muestra errores, copiarlos y mandárselos a Erick. Lo más común es
que falte librcsc: entonces falta el PASO 0.


## PASO 3 — Preparar Python (la IA)

    cd ~/CacharranesFC
    python3 -m venv .venv
    source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu

Comprobar:

    python3 -c "import torch; print('torch OK')"

Debe imprimir "torch OK". (La versión CPU basta; no hace falta GPU.)


## PASO 4 — Prueba en solitario (Cacharranes contra un rival HELIOS)

Esto confirma que todo funciona ANTES de enfrentar a otro equipo. Son 5
terminales, en este orden. Cada comando en su propia terminal.

TERMINAL 1 — el servidor del partido:

    rcssserver server::coach=on server::coach_w_referee=on server::half_time=999999 server::game_logging=off server::text_logging=off server::stamina_capacity=-1

TERMINAL 2 — el monitor (la ventana del campo):

    rcssmonitor

TERMINAL 3 — la IA de Cacharranes (PRIMERO, antes de los jugadores):

    cd ~/CacharranesFC && source .venv/bin/activate && ZONA_REMATE=1 AGRESIVO=1 PASES_HELIOS=1 python3 -u python_ai/ai_server_v31.py --eval

  Esperar a que diga:  IA v3.1 esperando conexiones en 127.0.0.1:5000

TERMINAL 4 — los 11 jugadores de Cacharranes:

    cd ~/CacharranesFC/src && ./start.sh -t CacharranesFC

TERMINAL 5 — un rival de prueba HELIOS (el helios-base normal, el equipo
del curso). Si el rival está en este mismo repo como start_reducido:

    cd ~/CacharranesFC/scripts && ./start_reducido.sh

Qué mirar:
- En TERMINAL 3 salen 11 líneas "Jugador conectado" y una línea [CONFIG]
  con AGRESIVO=1 PASES_HELIOS=1 ZONA_REMATE=1.
- En el monitor, un equipo se llama CacharranesFC.
- El partido empieza solo con saque de medio cuando el árbitro lo indica.

Para PARAR todo antes de otro partido:

    pkill -9 sample_player; pkill -9 sample_coach; pkill -9 rcssserver; pkill -9 rcssmonitor; pkill -f ai_server_v31.py


## PASO 5 — Partido real contra el equipo de otro compañero

El servidor y el monitor se montan UNA sola vez (TERMINAL 1 y 2 del PASO 4).
Cada equipo se conecta a ese servidor.

a) SI EL SERVIDOR ESTÁ EN ESTA MISMA MÁQUINA:
   - Cacharranes: TERMINAL 3 y 4 igual que el PASO 4.
   - El rival: lanza su equipo desde su carpeta (su propio comando).

b) SI EL SERVIDOR ESTÁ EN OTRA MÁQUINA (hay que saber su IP, ej. 192.168.1.50):
   - La IA de Cacharranes va LOCAL igual (TERMINAL 3 sin cambios).
   - Los jugadores de Cacharranes apuntan a la IP del servidor:

       cd ~/CacharranesFC/src && ./start.sh -h 192.168.1.50 -t CacharranesFC

Regla de oro: la IA de Cacharranes SIEMPRE corre en la misma máquina que sus
jugadores. El -h solo le dice a los jugadores dónde está el servidor del
partido, NO mueve la IA.


## ATAJO — un solo comando para Cacharranes (en vez de TERMINAL 3 y 4)

Con el servidor ya levantado (por quien sea):

  Servidor en la misma máquina:
    cd ~/CacharranesFC && ./lanzar_torneo.sh

  Servidor en otra máquina (IP 192.168.1.50):
    cd ~/CacharranesFC && HOST=192.168.1.50 ./lanzar_torneo.sh

Levanta la IA y los 11 jugadores juntos. Ctrl+C para detener.


## SI ALGO FALLA

- "no encuentro src/sample_player": falta compilar (PASO 2) o falta librcsc.
- "no encuentro modelo_torneo.pt": no se descargó el modelo; avisar a Erick.
- Los jugadores no se conectan: la IA (TERMINAL 3) no estaba arriba antes.
  Parar todo y arrancar en orden: servidor, IA, jugadores.
- El equipo aparece como "HELIOS_base": faltó  -t CacharranesFC  en start.sh.
- "torch" no se instala: revisar que se activó el .venv (source .venv/bin/activate).
- El equipo se congela a mitad de partido: el servidor se montó con cansancio.
  Pedir que se use  server::stamina_capacity=-1  (como en TERMINAL 1).
