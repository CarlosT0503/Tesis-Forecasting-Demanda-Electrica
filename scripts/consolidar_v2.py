"""Reune en una tabla larga las metricas de la campana V2. Solo lectura.

Fuentes:
  1. PC     resultados_locales/Pipeline_Resultados_V2/<S#>/<run>/metricas.csv   (SARIMAX, XGBoost, LightGBM)
  2. Colab  metricas_consolidadas_V2.csv (la tabla que se armo en el Drive al juntar PRINCIPAL, W2 y W3)
  3. Octubre, reutilizado sin repetir (todo a 3600 h):
       - los 5 modelos de referencia: Naive, Naive_Trend, Naive_Trend_Seasonal, AR, AR_Resid_Trend_Seasonal
         (resultados_locales/Pipeline_Resultados_Ventanas/<S#>/<run>)
       - "Generacion sola" de FCNN, LSTM_Resid y Ensemble_STL
         (resultados_locales/distribuido/staging/<trabajador>/<S#>/<run>)

Salida (resultados_locales/consolidado_v2/):
  metricas_largas_v2.csv   una fila por semana x modelo x exogenas x region
  cobertura_v2.csv         filas esperadas vs encontradas por semana x modelo x exogenas
Uso: python scripts/consolidar_v2.py <metricas_consolidadas_V2.csv>
"""
import csv
import glob
import math
import os
import sys
from collections import Counter, defaultdict

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(RAIZ, "resultados_locales")
LOCAL_V2 = os.path.join(RES, "Pipeline_Resultados_V2")
VENT_OLD = os.path.join(RES, "Pipeline_Resultados_Ventanas")
STAGING = os.path.join(RES, "distribuido", "staging")
SALIDA = os.path.join(RES, "consolidado_v2")
SEMANAS = ["S1", "S2", "S3", "S4"]
REGIONES = ["BCA", "CEN", "NES", "NOR", "NTE", "OCC", "ORI", "PEN"]
METRICAS = ("MAE", "RMSE", "MAPE", "sMAPE")

# regiones esperadas segun las exogenas de la configuracion (diseno incremental V2)
REGIONES_POR_EXOG = {"base": 8, "Temp": 8, "IGAE": 8, "Gen": 8, "Temp-IGAE": 8, "Temp-IGAE-Gen": 8,
                     "Imp": 3, "Exp": 4, "Temp-IGAE-Gen-Imp-Exp": 3, "Temp-IGAE-Gen-Exp": 1}

# etiqueta de modelo (columna 'modelo' de metricas.csv) -> familia
FAMILIA = {
    "SARIMAX_1_1_0__1_0_0_168": "SARIMAX", "XGBoost_Tuned": "XGBoost", "LightGBM_Tuned": "LightGBM",
    "FCNN_Multivariada_EXOG_Lag168": "FCNN", "STL_FCNN_Multivariada_Residuos_EXOG_Lag168": "STL-FCNN",
    "LSTM_Resid_Trend_Seasonal": "LSTM-Resid", "LSTM_Directa": "LSTM-Directa",
    "ENSEMBLE_STL_LSTMtrend_FCNNseason_ARresid_EXOG_ALL_Lag168": "Ensemble-STL",
    "Naive": "Naive", "Naive_Trend": "Naive-Trend", "Naive_Trend_Seasonal": "Naive-Trend-Seasonal",
    "AR": "AR", "AR_Resid_Trend_Seasonal": "AR-STL",
}
BASELINES = ["Naive_train3600h_fh168h", "Naive_Trend_train3600h_fh168h", "Naive_Trend_Seasonal_train3600h_fh168h",
             "AR_train3600h_fh168h", "AR_Resid_Trend_Seasonal_train3600h_fh168h"]
GEN_SOLA_VIEJA = ["FCNN_train3600h_fh168h_Gen", "LSTM_Resid_Trend_Seasonal_train3600h_fh168h_Gen",
                  "Ensemble_STL_train3600h_fh168h_Gen"]


def leer(ruta):
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def exog_de(run):
    resto = run.split("fh168h")[-1].lstrip("_")
    return resto or "base"


def finita(fila):
    try:
        return all(math.isfinite(float(fila[m])) for m in METRICAS)
    except (KeyError, ValueError):
        return False


def fila_salida(semana, run, fila, origen):
    modelo = fila["modelo"]
    return {"semana": semana, "run": run, "exog": exog_de(run), "modelo": modelo,
            "familia": FAMILIA.get(modelo, "?"), "region": fila["region"],
            **{m: float(fila[m]) for m in METRICAS}, "origen": origen}


def desde_carpeta(base, semana, run, origen, filas, avisos):
    ruta = os.path.join(base, semana, run, "metricas.csv")
    if not os.path.exists(ruta):
        avisos.append("falta %s/%s (%s)" % (semana, run, origen))
        return
    for r in leer(ruta):
        filas.append(fila_salida(semana, run, r, origen))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    colab_csv = sys.argv[1]
    filas, avisos = [], []

    # 1. PC (V2)
    for ruta in sorted(glob.glob(os.path.join(LOCAL_V2, "S*", "*", "metricas.csv"))):
        p = ruta.replace("\\", "/").split("/")
        for r in leer(ruta):
            filas.append(fila_salida(p[-3], p[-2], r, "PC-V2"))
    # 2. Colab (V2)
    for r in leer(colab_csv):
        filas.append(fila_salida(r["semana"], r["config"], r, "Colab-V2"))
    # 3. Octubre reutilizado
    for s in SEMANAS:
        for run in BASELINES:
            desde_carpeta(VENT_OLD, s, run, "oct-referencia", filas, avisos)
        for run in GEN_SOLA_VIEJA:
            hallados = [d for d in glob.glob(os.path.join(STAGING, "*", s, run))
                        if os.path.exists(os.path.join(d, "metricas.csv"))]
            if len(hallados) != 1:
                avisos.append("gen-sola %s/%s: %d copias" % (s, run, len(hallados)))
                if not hallados:
                    continue
            d = sorted(hallados)[0]
            for r in leer(os.path.join(d, "metricas.csv")):
                filas.append(fila_salida(s, run, r, "oct-gen-sola"))

    # validar
    malas = [f for f in filas if not all(math.isfinite(f[m]) for m in METRICAS)]
    claves = Counter((f["semana"], f["run"], f["modelo"], f["region"]) for f in filas)
    repetidas = {k: v for k, v in claves.items() if v > 1}
    desconocidos = sorted({f["modelo"] for f in filas if f["familia"] == "?"})

    os.makedirs(SALIDA, exist_ok=True)
    cols = ["semana", "run", "exog", "familia", "modelo", "region"] + list(METRICAS) + ["origen"]
    with open(os.path.join(SALIDA, "metricas_largas_v2.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for fila in sorted(filas, key=lambda x: (x["semana"], x["familia"], x["exog"], REGIONES.index(x["region"]))):
            w.writerow({c: fila[c] for c in cols})

    # cobertura: por semana x familia x exog, regiones encontradas vs esperadas
    hallado = defaultdict(set)
    for f in filas:
        hallado[(f["semana"], f["familia"], f["exog"])].add(f["region"])
    familias = sorted({f["familia"] for f in filas})
    BASE_ONLY = {"Naive", "Naive-Trend", "Naive-Trend-Seasonal", "AR", "AR-STL"}
    cob, faltan = [], 0
    for s in SEMANAS:
        for fam in familias:
            for ex, esp in REGIONES_POR_EXOG.items():
                if fam in BASE_ONLY and ex != "base":
                    continue
                n = len(hallado.get((s, fam, ex), ()))
                cob.append({"semana": s, "familia": fam, "exog": ex, "esperadas": esp, "encontradas": n,
                            "ok": int(n == esp)})
                faltan += int(n != esp)
    with open(os.path.join(SALIDA, "cobertura_v2.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["semana", "familia", "exog", "esperadas", "encontradas", "ok"])
        w.writeheader()
        w.writerows(cob)

    print("Filas:", len(filas), "| por origen:", dict(Counter(f["origen"] for f in filas)))
    print("Familias:", familias)
    print("Con valores no finitos:", len(malas), "| filas repetidas:", len(repetidas),
          "| modelos sin familia:", desconocidos)
    print("Celdas de cobertura incompletas:", faltan, "de", len(cob))
    for c in cob:
        if not c["ok"]:
            print("  falta:", c)
    for a in avisos:
        print("AVISO:", a)


if __name__ == "__main__":
    main()
