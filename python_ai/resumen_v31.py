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

def _num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


filas = []
with open(ruta) as f:
    for fila in csv.DictReader(f):
        # Campo por campo: un campo vacio (p.ej. stamina_min sin datos) ya no
        # descarta la fila entera, como pasaba antes.
        x = {k: _num(v) for k, v in fila.items() if k is not None}
        if x.get("t") is None or not x.get("n_trans"):
            continue
        x = {k: (0.0 if v is None else v) for k, v in x.items()}
        x["_stamina_min_ok"] = _num(fila.get("stamina_min")) is not None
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

    # --- metricas nuevas (solo si el CSV las trae) ---
    if "pases_intentados" in sel[0]:
        intent = g(sel, "pases_intentados")
        ok = g(sel, "pases_ok")
        pct = f"{100 * ok / intent:.0f}%" if intent else "-"
        print(f"  pases: {int(ok)} completados de {int(intent)} intentados ({pct})")
        print(f"  balones perdidos por accion: conducir {int(g(sel, 'perd_conducir'))}  "
              f"pase {int(g(sel, 'perd_pase'))}  proteger {int(g(sel, 'perd_proteger'))}")
    if g(sel, "sin_lista_helios") > 0:
        print(f"  AVISO: {int(g(sel, 'sin_lista_helios'))} consultas sin lista de pases de HELIOS "
              f"(el C++ no esta recompilado o RL_PASES_HELIOS=0): se uso el pase viejo")
    if "remates_forzados" in sel[0]:
        print(f"  remates forzados por la zona de remate: {int(g(sel, 'remates_forzados'))}")
    if "stamina_media" in sel[0]:
        con_dato = [x for x in sel if x.get("_stamina_min_ok")]
        if con_dato:
            st_min = min(x["stamina_min"] for x in con_dato)
            st_med = sum(x["stamina_media"] for x in con_dato) / len(con_dato)
            print(f"  stamina del que decide: media {st_med:.0f}   minima {st_min:.0f}")
    if "lat_max_ms" in sel[0]:
        print(f"  latencia maxima: {max(x.get('lat_max_ms', 0.0) for x in sel):.1f} ms   "
              f"reconexiones: {int(g(sel, 'reconexiones'))}")
