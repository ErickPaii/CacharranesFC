import csv, sys

ACC = ["tirar", "pase_seguro", "pase_adelante", "conducir", "proteger"]
BANDAS = [("epsilon >= 0.8 (casi azar)", lambda x: x >= 0.8),
          ("0.3 <= epsilon < 0.8", lambda x: 0.3 <= x < 0.8),
          ("epsilon < 0.3 (entrenado)", lambda x: x < 0.3)]

filas = []
with open(sys.argv[1]) as f:
    for fila in csv.DictReader(f):
        if fila.get("modo", "train") != "train":
            continue
        try:
            filas.append({k: float(v) for k, v in fila.items() if k != "modo"})
        except ValueError:
            pass

for nombre, cond in BANDAS:
    sel = [x for x in filas if cond(x["epsilon"]) and x["n_trans"] > 0]
    n = sum(x["n_trans"] for x in sel)
    if n == 0:
        print(f"\n{nombre}: sin datos")
        continue
    tot_acc = sum(x[a] for x in sel for a in ACC) or 1
    rec = sum(x["rec_media"] * x["n_trans"] for x in sel) / n
    print(f"\n{nombre}: {int(n)} jugadas en {len(sel)} ventanas")
    print(f"  perdidas de balon por 100 jugadas: {100*sum(x['perdidas_balon'] for x in sel)/n:.1f}")
    print(f"  pases completados por 100 jugadas: {100*sum(x['pases_ok'] for x in sel)/n:.1f}")
    print(f"  goles a favor/en contra: {int(sum(x['goles'] for x in sel))}/{int(sum(x['goles_contra'] for x in sel))}")
    print(f"  recompensa media: {rec:.3f}")
    print("  acciones: " + "  ".join(f"{a}={100*sum(x[a] for x in sel)/tot_acc:.0f}%" for a in ACC))
