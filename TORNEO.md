# Cacharranes FC — guía de torneo y migración

Equipo para RoboCup Soccer Simulator 2D: HELIOS Base + capa de decisión DDQN
(PyTorch). Los 10 jugadores de campo deciden con la red; el arquero juega con
HELIOS.

---

## 1. Instalar en una VM nueva

Requisitos (Ubuntu):

```bash
sudo apt update
sudo apt install -y build-essential automake autoconf libtool pkg-config \
    libboost-all-dev nlohmann-json3-dev python3 python3-venv python3-pip
```

Hace falta además **librcsc** y **rcssserver 19** instalados (son los de
RoboCup; se compilan aparte siguiendo sus propias instrucciones).

Clonar y compilar:

```bash
git clone https://github.com/ErickPaii/CacharranesFC.git
cd CacharranesFC
./bootstrap
./configure
make -j$(nproc)
```

Entorno de Python (CPU basta):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Comprobar que el modelo de torneo está presente:

```bash
ls -la modelo_torneo.pt
# si no está, créalo desde el modelo validado:
cp modelo_ddqn_v3_10ia_9h.pt modelo_torneo.pt
```

## 2. Jugar un partido de torneo

Un solo comando (levanta la IA en `--eval` y los 11 jugadores):

```bash
./lanzar_torneo.sh
```

Si el `rcssserver` corre en otra máquina:

```bash
HOST=192.168.1.50 ./lanzar_torneo.sh
```

Para detener: **Ctrl+C** (el script mata lo que levantó).
Log de la IA en vivo: `tail -f /tmp/cacharranes_ia.log`

### Prueba local completa

En otra terminal, antes de lanzar el equipo:

```bash
rcssserver
```

Y para tener un rival de prueba, en una tercera terminal, HELIOS Base.

## 3. Verificación rápida (smoke test, 2 minutos)

Después de instalar, confirma estas cuatro cosas:

1. `./lanzar_torneo.sh` imprime `Modelo cargado de modelo_ddqn_v3.pt`.
2. En `/tmp/cacharranes_ia.log` salen **11** líneas `Jugador conectado`.
3. En el monitor, el equipo aparece como **CacharranesFC** (no `HELIOS_base`).
4. No hay líneas `[ERROR` en el log.

## 4. Ajustes de comportamiento (sin reentrenar)

Son reglas, no afectan al modelo. Se fijan por variable de entorno:

| Variable | Default | Qué hace |
|---|---|---|
| `HOLGURA_MIN` | 2.5 | Metros mínimos de despeje para considerar un pase. Más alto = pases más seguros, menos opciones |
| `CONDUCCION_HISTERESIS` | 0.0 | Bonus a mantener el rumbo al conducir. Evita que "baile" cambiando de dirección. Probar 1.5–3.0 |
| `R_PINGPONG` | 0.0 | Castigo al pase A→B→A. Desactivado: esos pases pueden ser necesarios |
| `ZONA_REMATE` | 0 | `1` = fuerza el tiro en ocasión clara de gol (cerca del arco, ángulo abierto, sin rival encima), sin preguntar a la red. Corrige que el modelo dude frente al arco |
| `REMATE_DIST` | 16.5 | Distancia máx. al arco (m) para la zona de remate. ~borde del área |
| `REMATE_ANGULO` | 18.0 | Ángulo mínimo del arco visible (grados) para rematar |
| `REMATE_PRESION` | 2.5 | Si hay un rival a menos de esto (m) del balón, no fuerza el remate |

Ejemplo (pases más seguros y conducción más decidida):

```bash
HOLGURA_MIN=4.5 CONDUCCION_HISTERESIS=2.0 ./lanzar_torneo.sh
```

En `src/player/sample_player.cpp` hay dos constantes más (requieren recompilar):

| Constante | Default | Qué hace |
|---|---|---|
| `RL_TODOS_LOS_DE_CAMPO` | `true` | `true` = los 10 de campo usan IA. `false` = solo 7–11 |
| `RL_ZONA_SEGURA_X` | -25.0 | Con el balón en el tercio propio decide HELIOS. -60 lo desactiva |
| `RL_STAMINA_MIN` | 0.0 | Si la stamina baja de este valor, decide HELIOS. 0 = apagado. Probar 2500–3000 |

## 5. Limitaciones conocidas (honestas)

- **El modelo no conoce el cansancio.** Se entrenó con `stamina_capacity=-1`
  (sin cansancio) y el vector de estado tiene 29 valores que no incluyen la
  stamina. Añadirla invalidaría el modelo entrenado. La stamina **se mide**
  (métrica `stamina_media`/`stamina_min`) y hay un repliegue opcional a HELIOS
  (`RL_STAMINA_MIN`), pero el modelo no la tiene en cuenta al decidir.
- **Conduce mucho** (~90% de las acciones) y pasa poco (~6%). Es coherente con
  haber entrenado contra rivales que se replegaban y dejaban espacio.
- **Contra HELIOS Base completo (11 jugadores) pierde con holgura.** Medido:
  0.4% de goles por posesión y 84% de pérdidas en 1225 posesiones. El modelo
  compite bien contra 5 rivales (16.4% de goles, 46.6% de pérdidas).
- **El ping-pong (pases A→B→A) no se penaliza.** Era ~22% de los pases
  completados.
- **Los goles del CSV eran aproximados** en versiones anteriores (sumaban +1 por
  cambio de marcador, perdiendo los goles en racha). Corregido: ahora se cuentan
  por diferencia de marcador.

## 6. Modelos

| Archivo | Qué es |
|---|---|
| `modelo_torneo.pt` | El que se usa en el torneo |
| `modelo_ddqn_v3_10ia_9h.pt` | Validado: 10 IAs vs 5 rivales, 1261 posesiones, 16.4% goles |
| `modelo_ddqn_v3_11rivales_degradado.pt` | Resultado del experimento con 11 rivales. No usar |
| `modelo_ddqn_v3.pt` | El que carga el servidor (se sobrescribe al lanzar) |

**En el torneo la IA va siempre en `--eval`**: no explora, no entrena y no
guarda, así que un mal partido no puede estropear el modelo.
