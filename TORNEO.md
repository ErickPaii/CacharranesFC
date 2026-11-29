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

### Prueba local completa (un solo comando)

`sesion.sh` levanta rcssserver, el trainer, la IA, el equipo y los rivales:

```bash
RIVALES=7  ./sesion.sh entrenar   # la IA entrena (guarda modelo, buffer y snapshots)
RIVALES=11 ./sesion.sh evaluar    # juega en --eval con modelo_torneo.pt
RIVALES=11 ./sesion.sh partido    # --eval con reglas por defecto (dos tiempos, cansancio)
RIVALES=11 ./sesion.sh control    # sin IA: el equipo juega como HELIOS puro
MODELO=snapshots_v3/xxx.pt RIVALES=11 ./sesion.sh evaluar   # evaluar otro modelo
```

Los rivales se fijan con `-n`, sin editar `start_reducido.sh`. Logs en
`logs/<fecha>_<modo>/`. Ctrl+C detiene todo (en `entrenar`, la IA guarda antes).

## 3. Verificación rápida (smoke test, 2 minutos)

Después de instalar, confirma estas cuatro cosas:

1. `./lanzar_torneo.sh` imprime `Modelo cargado de modelo_torneo.pt` y la línea `[CONFIG]`.
2. En `/tmp/cacharranes_ia.log` salen **11** líneas `Jugador conectado`.
3. En el monitor, el equipo aparece como **CacharranesFC** (no `HELIOS_base`).
4. No hay líneas `[ERROR` en el log.

## 4. Ajustes de comportamiento (sin reentrenar ni recompilar)

Son reglas, no cambian el modelo. Se fijan por variable de entorno. La columna
"torneo" es lo que usan `lanzar_torneo.sh` y `sesion.sh` por defecto.

| Variable | Código | Torneo | Qué hace |
|---|---|---|---|
| `AGRESIVO` | 0 | 1 | Equipo agresivo: `proteger` solo se permite con un rival pegadísimo al balón, y si un rival está por robar y hay pase libre, se da el pase automático. Nada de aguantar el balón |
| `PROTEGER_SOLO_SI` | 1.5 | 1.5 | Con `AGRESIVO=1`, solo deja proteger si el rival está a menos de esto (m) del balón |
| `PASE_AUTO_SI` | 2.5 | 2.5 | Con `AGRESIVO=1`, si un rival está a menos de esto (m) del balón y hay pase libre, pasa automático |
| `ZONA_REMATE` | 0 | 1 | Fuerza el tiro en ocasión clara (cerca del arco, ángulo abierto, sin rival encima) |
| `REMATE_DIST` | 16.5 | 16.5 | Distancia máx. al arco (m) para la zona de remate |
| `REMATE_ANGULO` | 25 | 25 | Ángulo mínimo de arco visible. Con 10–25° se convirtió el 11% de los tiros (21/183); con ≥25°, el 33% (476/1445) |
| `REMATE_PRESION` | 2.5 | 2.5 | Si hay un rival a menos de esto (m) del balón, no fuerza el remate |
| `RL_TIRO_HELIOS` (C++) | 1 | 1 | El tiro usa `Bhv_StrictCheckShoot` (busca el hueco). Antes `Body_ForceShoot` apuntaba siempre al centro del arco |
| `RL_DASH_HELIOS` (C++) | 0 | 1 | Conduce con la potencia que administra HELIOS según la stamina |
| `RL_STAMINA_MIN` (C++) | 0 | 0 | Si la stamina baja de este valor, decide HELIOS. 0 = apagado |
| `PASES_HELIOS` | 0 | 1 | Los pases salen del planificador de HELIOS: recepción adelantada al receptor, su velocidad, y sin los que un rival corta antes. Si HELIOS no ve pase seguro, no hay pase disponible |
| `RL_PASES_HELIOS` (C++) | 1 | 1 | El C++ manda a Python esa lista de pases. Si falta, el resumen avisa `sin lista de pases de HELIOS` |
| `HOLGURA_MIN` | 2.5 | 2.5 | Solo con el pase viejo (`PASES_HELIOS=0`): metros de despeje mínimos |
| `CONDUCCION_HISTERESIS` | 0 | 0 | Bonus a mantener el rumbo al conducir. Probar 1.5–3.0 |
| `R_PINGPONG` | 0 | 0 | Castigo al pase A→B→A. Desactivado |

Solo para entrenar (`sesion.sh entrenar` los fija):

| Variable | Código | Entrenar | Qué hace |
|---|---|---|---|
| `SHAPING_DIST_MIN` | 0 | 16.5 | Dentro de este radio, acercarse más al arco ya no da recompensa |
| `LR` | 1e-3 | 3e-4 | Tasa de aprendizaje (más baja = el modelo cambia más despacio) |
| `BUFFER_MIN_ENTRENAR` | 32 | 2000 | No entrena hasta tener estas transiciones |

Constantes en `src/player/sample_player.cpp` (requieren recompilar):

| Constante | Default | Qué hace |
|---|---|---|
| `RL_TODOS_LOS_DE_CAMPO` | `true` | `true` = los 10 de campo usan IA. `false` = solo 7–11 |
| `RL_ZONA_SEGURA_X` | -25.0 | Con el balón en el tercio propio decide HELIOS. -60 lo desactiva |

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
- **Hasta el 28 nov, la zona segura funcionaba al revés jugando del lado
  derecho.** El código invertía la x del balón, pero librcsc ya la normaliza.
  Corregido. Todas las pruebas anteriores fueron del lado izquierdo.
- **Hasta el 28 nov, el tiro de la IA apuntaba al centro del arco**
  (`Body_ForceShoot`). Corregido con `RL_TIRO_HELIOS`. Los porcentajes de
  conversión medidos antes de esa fecha son con el tiro viejo.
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
