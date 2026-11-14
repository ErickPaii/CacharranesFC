"""
resumen_v3.py -- Resume metricas_v3.csv en N bloques de tiempo para ver la evolucion.

Uso:  python3 python_ai/resumen_v3.py metricas_v3.csv [bloques]
      python3 python_ai/resumen_v3.py metricas_v3_eval.csv 1
"""
import csv
import sys
import time

ACC = ["tirar", "pase_seguro", "pase_adelante", "conducir", "proteger"]

if len(sys.argv) < 2:
    print("Uso: python3 python_ai/resumen_v3.py archivo.csv [bloques]")
    sys.exit(1)

ruta = sys.argv[1]
n_bloques = int(sys.argv[2]) if len(sys.argv) > 2 else 4

filas = []
with open(ruta) as f:
    for fila in csv.DictReader(f):
        try:
            x = {k: float(v) for k, v in fila.items()}
        except (ValueError, TypeError):
            continue
        if x.get("n_trans", 0) > 0:
            filas.append(x)

if not filas:
    print("Sin datos todavia.")
    sys.exit(0)

n_bloques = max(1, min(n_bloques, len(filas)))
tam = len(filas) // n_bloques


def g(sel, k):
    return sum(x.get(k, 0.0) for x in sel)


for i in range(n_bloques):
    sel = filas[i * tam:(i + 1) * tam] if i < n_bloques - 1 else filas[i * tam:]
    n = g(sel, "n_trans")
    goles, contra = g(sel, "goles"), g(sel, "goles_contra")
    perdidas, tiros = g(sel, "perdidas_balon"), g(sel, "tiros_sin_gol")
    de_tiro = g(sel, "goles_de_tiro")
    fin_posesion = goles + contra + perdidas + tiros     # posesiones que terminaron
    tot_acc = sum(g(sel, a) for a in ACC) or 1.0
    rec = sum(x["rec_media"] * x["n_trans"] for x in sel) / n
    desde = time.strftime("%d %H:%M", time.localtime(sel[0]["t"]))
    hasta = time.strftime("%d %H:%M", time.localtime(sel[-1]["t"]))

    print(f"\nBloque {i + 1}/{n_bloques}  ({desde} -> {hasta})  {int(n)} jugadas, "
          f"{len(sel)} ventanas activas, epsilon={sel[-1]['epsilon']:.2f}")
    print(f"  posesiones terminadas: {int(fin_posesion)}  "
          f"(goles {int(goles)}, en contra {int(contra)}, perdidas {int(perdidas)}, tiros sin gol {int(tiros)})")
    if fin_posesion:
        print(f"  % de posesiones terminadas que acaban en gol: {100 * goles / fin_posesion:.1f}%")
    if de_tiro + tiros:
        print(f"  tiros: {int(de_tiro)} goles de {int(de_tiro + tiros)} tiros que terminaron la jugada")
    print(f"  pases completados por 100 jugadas: {100 * g(sel, 'pases_ok') / n:.1f}")
    print(f"  recompensa media: {rec:.3f}")
    print("  acciones: " + "  ".join(f"{a}={100 * g(sel, a) / tot_acc:.0f}%" for a in ACC))
