"""
Reparte entre las sesiones de Colab las corridas V2 de las redes neuronales (FCNN, LSTM residual,
LSTM directa y Ensemble STL), equilibrando el tiempo estimado. Escribe docs/asignacion_v2/<TRABAJADOR>.csv
(columnas ventana, nivel, run_name, trabajador, modelo, regiones, duracion_estimada_min), que lee la
celda de lanzamiento de notebooks/run_v2.ipynb.

    python scripts/generar_asignacion_v2.py                    # PRINCIPAL, W2, W3
    python scripts/generar_asignacion_v2.py --trabajadores PRINCIPAL W2
    python scripts/generar_asignacion_v2.py --nivel T30        # experimento de 30 trials -> docs/asignacion_t30/

Minutos por region en Colab con GPU (corridas de octubre de 2026, docs/asignacion/manifiesto.json):
FCNN 3.06, LSTM residual 1.50, Ensemble STL 1.05 (ya con 3600 h) y LSTM directa 7.46 con 2160 h,
escalada a 3600 h en proporcion a los datos (x 1.67 = 12.4). Son estimaciones para repartir, no medidas.
"""

import argparse
import csv
import json
import os
import sys
from unittest import mock

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(RAIZ, "src"))
for _n in ["tensorflow", "tensorflow.keras", "tensorflow.keras.models", "tensorflow.keras.layers",
           "tensorflow.keras.callbacks", "tensorflow.keras.optimizers", "tensorflow.keras.backend"]:
    sys.modules[_n] = mock.MagicMock()

from tesis_forecast import ventanas_tools as vt  # noqa: E402
from tesis_forecast.runner import resolve_run  # noqa: E402

MIN_POR_REGION = {"fcnn": 3.06, "lstm_resid": 1.50, "ensemble_stl": 1.05, "lstm_direct": 7.46 * 3600 / 2160}
# T30: el tiempo del ajuste crece con los trials (el entrenamiento final no). Se toma ~80 % de la corrida como ajuste;
# LSTM directa pasa de 10 a 30 trials, las demas de 5 a 30. Estimaciones gruesas, solo para repartir.
FACTOR_T30 = {"fcnn": 0.2 + 0.8 * 6, "lstm_resid": 0.2 + 0.8 * 6, "ensemble_stl": 0.2 + 0.8 * 6, "lstm_direct": 0.2 + 0.8 * 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trabajadores", nargs="+", default=["PRINCIPAL", "W2", "W3"])
    ap.add_argument("--pc-modelos", nargs="*", default=[], help="modelos que se fijan al trabajador PC (CPU, sin GPU)")
    ap.add_argument("--factor-cpu", type=float, default=3.0, help="cuantas veces mas lenta se supone la PC (CPU) que Colab con GPU")
    ap.add_argument("--nivel", default=vt.NIVEL_V2, choices=[vt.NIVEL_V2, vt.NIVEL_T30])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    nivel = args.nivel
    args.out = args.out or os.path.join(RAIZ, "docs", "asignacion_v2" if nivel == vt.NIVEL_V2 else "asignacion_t30")
    escala = FACTOR_T30 if nivel == vt.NIVEL_T30 else {m: 1.0 for m in MIN_POR_REGION}

    filas = []
    for v in sorted(vt.windows.VENTANAS):
        for c in vt.filtrar_por_entorno(vt.construir_configs(nivel, v), "colab"):
            r = resolve_run(c)
            filas.append({"ventana": v, "nivel": nivel, "run_name": r.run_name, "modelo": c.modelo,
                          "regiones": "-".join(r.regiones), "duracion_estimada_min": round(MIN_POR_REGION[c.modelo] * escala[c.modelo] * len(r.regiones), 1)})

    # Reparto equilibrado: la corrida mas larga pendiente va al trabajador con menos carga.
    trabajadores = list(args.trabajadores) + (["PC"] if args.pc_modelos else [])
    carga = {t: 0.0 for t in trabajadores}
    por_trab = {t: [] for t in trabajadores}
    for f in sorted(filas, key=lambda x: -x["duracion_estimada_min"]):
        if f["modelo"] in args.pc_modelos:
            t = "PC"
            f["duracion_estimada_min"] = round(f["duracion_estimada_min"] * args.factor_cpu, 1)
        else:
            t = min((k for k in carga if k != "PC"), key=carga.get)
        f["trabajador"] = t
        por_trab[t].append(f)
        carga[t] += f["duracion_estimada_min"]

    os.makedirs(args.out, exist_ok=True)
    orden = {(f["ventana"], f["run_name"]): i for i, f in enumerate(filas)}  # orden natural: semana y paso
    if nivel == vt.NIVEL_T30:  # la LSTM directa (la mas lenta) al final: si falta tiempo, es lo que se sacrifica
        orden = {k: i + (10_000 if next(f["modelo"] for f in filas if (f["ventana"], f["run_name"]) == k) == "lstm_direct" else 0)
                 for k, i in orden.items()}
    campos = ["ventana", "nivel", "run_name", "trabajador", "modelo", "regiones", "duracion_estimada_min"]
    manifiesto = {"total_corridas": len(filas), "por_trabajador": {}, "min_por_region": {m: round(MIN_POR_REGION[m] * escala[m], 2) for m in MIN_POR_REGION}, "nivel": nivel}
    for t, lista in por_trab.items():
        lista.sort(key=lambda f: orden[(f["ventana"], f["run_name"])])
        with open(os.path.join(args.out, t + ".csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            w.writerows(lista)
        manifiesto["por_trabajador"][t] = {"corridas": len(lista), "horas_estimadas": round(carga[t] / 60, 1)}
        print("%-10s %3d corridas, ~%.1f h estimadas" % (t, len(lista), carga[t] / 60))
    with open(os.path.join(args.out, "manifiesto.json"), "w", encoding="utf-8") as fh:
        json.dump(manifiesto, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
