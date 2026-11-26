"""
graficas.py -- Graficas para el informe a partir de metricas_v31.csv.

Genera un PNG con tres paneles por bloques de tiempo:
  1. % de posesiones terminadas que acaban en gol, y % de balones perdidos
  2. tiros segun apertura del arco (cerrado <25 vs abierto >=25), en % de tiros
  3. latencia media y maxima del servidor (ms), si el CSV la trae

Uso:
    python3 python_ai/graficas.py metricas_v31.csv [bloques] [salida.png]

Por defecto: 10 bloques y salida 'graficas_v31.png' junto al CSV.
Tolera CSV viejos: los paneles sin datos se omiten con un aviso.
"""
import sys
import os
import csv

import matplotlib
matplotlib.use("Agg")   # sin display: guarda a archivo
import matplotlib.pyplot as plt


def num(x, d=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def main():
    if len(sys.argv) < 2:
        print("Uso: python3 python_ai/graficas.py metricas_v31.csv [bloques] [salida.png]")
        sys.exit(1)

    ruta = sys.argv[1]
    n_bloques = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    salida = sys.argv[3] if len(sys.argv) > 3 else os.path.join(
        os.path.dirname(os.path.abspath(ruta)), "graficas_v31.png")

    with open(ruta) as f:
        filas = list(csv.DictReader(f))
    if not filas:
        print("CSV vacio.")
        sys.exit(1)

    tiene_lat = "lat_media_ms" in filas[0]
    tiene_ang = "tiros_ang_ge25" in filas[0]

    n = len(filas)
    tam = max(1, n // n_bloques)
    bloques = [filas[i:i + tam] for i in range(0, n, tam)]

    etiquetas, pct_gol, pct_perd, pct_cerr = [], [], [], []
    lat_med, lat_max = [], []

    for b in bloques:
        goles = sum(num(x.get("goles")) for x in b)
        perd = sum(num(x.get("perdidas_balon")) for x in b)
        tiros_sin = sum(num(x.get("tiros_sin_gol")) for x in b)
        gol_tiro = sum(num(x.get("goles_de_tiro")) for x in b)
        term = goles + perd + tiros_sin   # posesiones terminadas
        etiquetas.append(str(len(etiquetas) + 1))
        pct_gol.append(100.0 * goles / term if term else 0.0)
        pct_perd.append(100.0 * perd / term if term else 0.0)

        if tiene_ang:
            t_lt10 = sum(num(x.get("tiros_ang_lt10")) for x in b)
            t_1025 = sum(num(x.get("tiros_ang_10_25")) for x in b)
            t_ge25 = sum(num(x.get("tiros_ang_ge25")) for x in b)
            tot_t = t_lt10 + t_1025 + t_ge25
            pct_cerr.append(100.0 * (t_lt10 + t_1025) / tot_t if tot_t else 0.0)

        if tiene_lat:
            med = [num(x.get("lat_media_ms")) for x in b if num(x.get("lat_n")) > 0]
            mx = [num(x.get("lat_max_ms")) for x in b if num(x.get("lat_n")) > 0]
            lat_med.append(sum(med) / len(med) if med else 0.0)
            lat_max.append(max(mx) if mx else 0.0)

    n_paneles = 1 + (1 if tiene_ang else 0) + (1 if tiene_lat else 0)
    fig, axes = plt.subplots(n_paneles, 1, figsize=(10, 3.2 * n_paneles), squeeze=False)
    ax = [row[0] for row in axes]
    i = 0

    ax[i].plot(etiquetas, pct_gol, "o-", label="% posesiones -> gol", color="tab:green")
    ax[i].plot(etiquetas, pct_perd, "s-", label="% balones perdidos", color="tab:red")
    ax[i].axhline(12, ls="--", c="gray", lw=0.8)   # umbral de gol
    ax[i].axhline(55, ls="--", c="gray", lw=0.8)   # umbral de perdidas
    ax[i].set_ylabel("%")
    ax[i].set_title("Resultado por bloque")
    ax[i].legend(fontsize=8)
    ax[i].grid(alpha=0.3)
    i += 1

    if tiene_ang:
        ax[i].plot(etiquetas, pct_cerr, "^-", color="tab:orange",
                   label="% de tiros con angulo cerrado (<25 grados)")
        ax[i].set_ylabel("% de tiros")
        ax[i].set_title("Tiros de angulo cerrado (hipotesis linea de fondo)")
        ax[i].legend(fontsize=8)
        ax[i].grid(alpha=0.3)
        i += 1

    if tiene_lat:
        ax[i].plot(etiquetas, lat_med, "o-", label="latencia media (ms)", color="tab:blue")
        ax[i].plot(etiquetas, lat_max, "x-", label="latencia maxima (ms)", color="tab:purple")
        ax[i].axhline(50, ls="--", c="gray", lw=0.8)   # timeout por defecto
        ax[i].set_ylabel("ms")
        ax[i].set_title("Latencia del servidor (linea gris = timeout 50 ms)")
        ax[i].legend(fontsize=8)
        ax[i].grid(alpha=0.3)
        i += 1

    ax[-1].set_xlabel("bloque")
    fig.tight_layout()
    fig.savefig(salida, dpi=120)
    print(f"Guardado: {salida}")
    if not tiene_lat:
        print("Aviso: el CSV no trae columnas de latencia (lat_*); panel omitido.")
    if not tiene_ang:
        print("Aviso: el CSV no trae columnas de apertura del arco; panel omitido.")


if __name__ == "__main__":
    main()
