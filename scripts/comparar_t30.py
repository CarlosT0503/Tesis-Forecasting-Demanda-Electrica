"""Compara las redes con 30 trials de Optuna (T30) contra las mismas corridas con 5 trials (V2), pareando por
semana x modelo x region, en la configuracion comun (temperatura + IGAE + generacion).

Entradas: archivos CSV (con columnas semana, config, modelo, region, MAPE...) y/o carpetas con S*/<run>/metricas.csv.
    python scripts/comparar_t30.py resultados_locales/Pipeline_Resultados_T30_PC otra_carpeta/metricas_T30_W2.csv ...
Salida: resultados_locales/analisis_t30/{pares_t30.csv, resumen_por_familia.csv, resumen_por_semana.csv, vs_referencias.csv}
"""
import glob
import os
import sys

import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(RAIZ, "scripts"))
from consolidar_v2 import FAMILIA  # noqa: E402

V2 = os.path.join(RAIZ, "resultados_locales", "consolidado_v2", "metricas_largas_v2.csv")
SAL = os.path.join(RAIZ, "resultados_locales", "analisis_t30")


def leer_entrada(ruta):
    if os.path.isdir(ruta):
        filas = []
        for f in glob.glob(os.path.join(ruta, "S*", "*", "metricas.csv")):
            p = os.path.normpath(f).split(os.sep)
            m = pd.read_csv(f)
            m["semana"], m["config"] = p[-3], p[-2]
            filas.append(m)
        return pd.concat(filas, ignore_index=True)
    return pd.read_csv(ruta)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    t = pd.concat([leer_entrada(r) for r in sys.argv[1:]], ignore_index=True)
    t = t[t.config.str.endswith("_t30")].drop_duplicates(["semana", "config", "modelo", "region"]).copy()
    t["familia"] = t.modelo.map(FAMILIA)
    v = pd.read_csv(V2, encoding="utf-8-sig")
    base = v[v.exog == "Temp-IGAE-Gen"][["semana", "familia", "region", "MAPE", "MAE"]].rename(columns={"MAPE": "MAPE_5", "MAE": "MAE_5"})
    p = t.rename(columns={"MAPE": "MAPE_30", "MAE": "MAE_30"})[["semana", "familia", "region", "MAPE_30", "MAE_30"]].merge(
        base, on=["semana", "familia", "region"], how="left")
    p["dif"] = p.MAPE_30 - p.MAPE_5
    os.makedirs(SAL, exist_ok=True)
    p.to_csv(os.path.join(SAL, "pares_t30.csv"), index=False)

    def resumen(g):
        return pd.Series({"pares": len(g), "MAPE_5": g.MAPE_5.mean(), "MAPE_30": g.MAPE_30.mean(), "dif_media": g["dif"].mean(),
                          "dif_mediana": g["dif"].median(), "mejora_en": int((g["dif"] < 0).sum())})

    por_fam = p.groupby("familia").apply(resumen).round(2)
    por_sem = p.groupby(["familia", "semana"]).apply(resumen).round(2)
    por_fam.to_csv(os.path.join(SAL, "resumen_por_familia.csv"))
    por_sem.to_csv(os.path.join(SAL, "resumen_por_semana.csv"))

    # contra las referencias, en las MISMAS semanas y regiones que tiene cada familia con 30 trials
    ref = v[(v.exog == "Temp-IGAE-Gen") | (v.exog == "base") & v.familia.isin(["AR", "AR-STL", "Naive-Trend-Seasonal"])]
    filas = []
    for fam, g in p.groupby("familia"):
        claves = g[["semana", "region"]].drop_duplicates()
        fila = {"familia": fam, "pares": len(g), "MAPE_30_trials": round(g.MAPE_30.mean(), 2), "MAPE_5_trials": round(g.MAPE_5.mean(), 2)}
        for r in ["AR", "SARIMAX", "XGBoost", "LightGBM"]:
            x = ref[ref.familia == r].merge(claves, on=["semana", "region"])
            fila["MAPE_" + r] = round(x.MAPE.mean(), 2)
        filas.append(fila)
    vs = pd.DataFrame(filas)
    vs.to_csv(os.path.join(SAL, "vs_referencias.csv"), index=False)
    pd.set_option("display.width", 220)
    print("Pares:", len(p), "| sin pareja de 5 trials:", int(p.MAPE_5.isna().sum()))
    print("\nPor familia (MAPE, mismas semanas y regiones):\n", por_fam.to_string())
    print("\nPor semana:\n", por_sem.to_string())
    print("\nContra referencias en las mismas semanas y regiones:\n", vs.to_string(index=False))


if __name__ == "__main__":
    main()
