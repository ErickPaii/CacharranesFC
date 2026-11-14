"""
resumen_v31.py -- Resume metricas_v31.csv (tambien sirve para metricas_v3.csv) en N bloques.

Uso:  python3 python_ai/resumen_v31.py metricas_v31.csv [bloques]
      python3 python_ai/resumen_v31.py metricas_v31_eval.csv 1
"""
import csv
import sys
import time

ACC = ["tirar", "pase_seguro", "pase_adelante", "conducir", "proteger"]

if len(sys.argv) < 2:
    print("Uso: python3 python_ai/resumen_v31.py archivo.csv [bloques]")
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

hay_angulos = "tiros_ang_lt10" in filas[0]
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
    fin = goles + contra + perdidas + tiros          # posesiones que terminaron
    tot_acc = sum(g(sel, a) for a in ACC) or 1.0
    rec = sum(x["rec_media"] * x["n_trans"] for x in sel) / n
    desde = time.strftime("%d %H:%M", time.localtime(sel[0]["t"]))
    hasta = time.strftime("%d %H:%M", time.localtime(sel[-1]["t"]))

    print(f"\nBloque {i + 1}/{n_bloques}  ({desde} -> {hasta})  {int(n)} jugadas, "
          f"{len(sel)} ventanas activas, epsilon={sel[-1]['epsilon']:.2f}")
    print(f"  posesiones terminadas: {int(fin)}  "
          f"(goles {int(goles)}, en contra {int(contra)}, perdidas {int(perdidas)}, tiros sin gol {int(tiros)})")
    if fin:
        print(f"  como terminan: gol {100 * goles / fin:.1f}%  |  balon perdido {100 * perdidas / fin:.1f}%  "
              f"|  tiro sin gol {100 * tiros / fin:.1f}%")
    if de_tiro + tiros:
        print(f"  tiros: {int(de_tiro)} goles de {int(de_tiro + tiros)} tiros que terminaron la jugada")
    if hay_angulos:
        partes = []
        for etiqueta, kt, kg in (("<10", "tiros_ang_lt10", "goles_ang_lt10"),
                                 ("10-25", "tiros_ang_10_25", "goles_ang_10_25"),
                                 (">=25", "tiros_ang_ge25", "goles_ang_ge25")):
            t, gl = g(sel, kt), g(sel, kg)
            partes.append(f"{etiqueta}: {int(gl)}/{int(t)}")
        print("  goles/tiros segun apertura del arco (grados):  " + "   ".join(partes))
    print(f"  pases completados por 100 jugadas: {100 * g(sel, 'pases_ok') / n:.1f}"
          f"   ping-pong: {int(g(sel, 'pingpong'))}   asistencias: {int(g(sel, 'asistencias'))}")
    print(f"  recompensa media: {rec:.3f}")
    print("  acciones: " + "  ".join(f"{a}={100 * g(sel, a) / tot_acc:.0f}%" for a in ACC))
