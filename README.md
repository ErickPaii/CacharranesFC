# CacharranesFC

Agente para RoboCup Soccer Simulator 2D: HELIOS Base + capa de decisión DDQN (PyTorch).

Basado en HELIOS Base (LGPL-2.1+): https://github.com/helios-base/helios-base

## Contenido
- `src/player/sample_player.cpp`: estado, ejecución de habilidades y jugadores observadores
- `python_ai/`: `ai_server_v31.py`, `dqn_agent_v3.py`, `auto_trainer.py`, `resumen_v31.py`
- `scripts/start_reducido.sh`: rival HELIOS reducido
- `metricas_*.csv`, `modelo_*.pt`: resultados y modelos entrenados

## Ejecución (5 terminales, en este orden)
1. `python3 -u python_ai/ai_server_v31.py`
2. `rcssserver server::coach=on server::coach_w_referee=on server::half_time=999999 server::game_logging=off server::text_logging=off server::stamina_capacity=-1`
3. `python3 python_ai/auto_trainer.py`
4. `cd src && ./start.sh`
5. `scripts/start_reducido.sh`

Requiere rcssserver 19.0.0, librcsc, nlohmann-json3-dev y PyTorch (CPU).
