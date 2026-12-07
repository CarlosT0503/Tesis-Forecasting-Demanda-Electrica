"""Tablas descriptivas del Capitulo 6 con la campana V2. Solo lectura.

Entrada:  resultados_locales/consolidado_v2/metricas_largas_v2.csv   (scripts/consolidar_v2.py)
Salida:   resultados_locales/analisis_cap6_v2/tablas/*.csv

Decisiones (las D1-D6 de tablas_cap6.py, adaptadas al diseno V2):
  D1  ranking principal con UNA configuracion por modelo: la comun (temperatura + IGAE + generacion, las 8 regiones)
      en los 8 modelos que usan exogenas; sin exogenas en los 5 modelos de referencia (Naive x3, AR, AR-STL).
      Los 7 modelos con exogenas usan exactamente las mismas variables y 3600 h de entrenamiento.
  D2  empate si el MAPE coincide a dos decimales; desempata el MAE; si tambien coincide, posicion compartida.
  D3  agregacion entre regiones con media Y mediana (nunca una sola); se agrega el numero de casos con MAPE > 30 %
      porque unas pocas explosiones de las redes distorsionan la media.
  D4  resultados identicos (MAPE y MAE exactos) = configuraciones equivalentes.
  Nuevo: el diseno incremental incluye la version SIN exogenas de cada modelo, de modo que el efecto de las exogenas
      se mide contra ella (y cada paso contra el anterior).
Solo estadisticos descriptivos; no se hacen pruebas de significancia.
"""
import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from tablas_cap6 import posiciones  # noqa: E402  (regla D2)

LARGAS = os.path.join(RAIZ, "resultados_locales", "consolidado_v2", "metricas_largas_v2.csv")
SALIDA = os.path.join(RAIZ, "resultados_locales", "analisis_cap6_v2", "tablas")
REGIONES = ["BCA", "CEN", "NES", "NOR", "NTE", "OCC", "ORI", "PEN"]
SEMANAS = ["S1", "S2", "S3", "S4"]
DEC = 2
UMBRAL = 30.0   # MAPE (%) a partir del cual se cuenta un caso como "explosion"

COMUN = "Temp-IGAE-Gen"
# familia (consolidar_v2) -> (nombre en la tesis, familia de modelos, configuracion de referencia)
MODELOS = {
    "Naive": ("Naive", "Referencia", "base"),
    "Naive-Trend": ("Naive + tendencia", "Referencia", "base"),
    "Naive-Trend-Seasonal": ("Naive + tendencia + estacionalidad", "Referencia", "base"),
    "AR": ("AR", "Estadístico", "base"),
    "SARIMAX": ("SARIMAX", "Estadístico", COMUN),
    "XGBoost": ("XGBoost", "Aprendizaje automático", COMUN),
    "LightGBM": ("LightGBM", "Aprendizaje automático", COMUN),
    "FCNN": ("FCNN directa", "Aprendizaje profundo", COMUN),
    "LSTM-Directa": ("LSTM directa", "Aprendizaje profundo", COMUN),
    "AR-STL": ("AR sobre residuo STL", "Híbrido con STL", "base"),
    "STL-FCNN": ("FCNN sobre residuo STL", "Híbrido con STL", COMUN),
    "LSTM-Resid": ("LSTM sobre residuo STL", "Híbrido con STL", COMUN),
    "Ensemble-STL": ("Ensemble STL", "Híbrido con STL", COMUN),
}
NOMBRE = {k: v[0] for k, v in MODELOS.items()}
FAMILIA = {v[0]: v[1] for v in MODELOS.values()}
CON_EXOG = [k for k, v in MODELOS.items() if v[2] != "base"]

# (configuracion, contra cual se compara) -- efecto de las exogenas en el diseno incremental
PASOS = [("Temp", "base"), ("IGAE", "base"), ("Gen", "base"), ("Imp", "base"), ("Exp", "base"),
         ("Temp-IGAE", "base"), (COMUN, "base"),
         (COMUN, "Temp-IGAE"), ("Temp-IGAE-Gen-Imp-Exp", COMUN), ("Temp-IGAE-Gen-Exp", COMUN),
         ("Temp-IGAE-Gen-Imp-Exp", "base"), ("Temp-IGAE-Gen-Exp", "base")]

PARES_STL = [
    ("FCNN: sobre residuo STL frente a directa", "FCNN directa", "FCNN sobre residuo STL"),
    ("LSTM: sobre residuo STL frente a directa", "LSTM directa", "LSTM sobre residuo STL"),
    ("LSTM directa frente a Ensemble STL", "LSTM directa", "Ensemble STL"),
    ("AR: sobre residuo STL frente a directo", "AR", "AR sobre residuo STL"),
    ("Naive + tendencia: con estacionalidad (STL) frente a sin ella", "Naive + tendencia", "Naive + tendencia + estacionalidad"),
]


def cargar(ruta=LARGAS):
    df = pd.read_csv(ruta, encoding="utf-8-sig")
    df = df[df["familia"].isin(MODELOS)].copy()
    df["modelo_nombre"] = df["familia"].map(NOMBRE)
    df["tipo"] = df["modelo_nombre"].map(FAMILIA)
    return df.rename(columns={"semana": "ventana"})


def seleccionar_referencia(df):
    partes, informe = [], []
    for fam, (nombre, tipo, exog) in MODELOS.items():
        sub = df[(df["familia"] == fam) & (df["exog"] == exog)]
        informe.append({"modelo": nombre, "familia": tipo, "exogenas_referencia": exog, "filas": len(sub), "esperadas": 32})
        partes.append(sub)
    inf = pd.DataFrame(informe)
    assert (inf["filas"] == inf["esperadas"]).all(), "cada modelo debe tener 32 filas de referencia:\n%s" % inf
    return pd.concat(partes, ignore_index=True), inf


def con_posiciones(ref):
    ref = ref.copy()
    ref["posicion"] = 0
    for _, idx in ref.groupby(["region", "ventana"]).groups.items():
        g = ref.loc[idx]
        assert len(g) == len(MODELOS)
        ref.loc[idx, "posicion"] = posiciones(g["MAPE"].to_numpy(), g["MAE"].to_numpy())
    return ref


def tabla_global(ref):
    filas = []
    for nombre, g in ref.groupby("modelo_nombre"):
        por_sem = g.groupby("ventana")["MAPE"].mean()
        por_reg = g.groupby("region")["MAPE"].mean()
        filas.append({
            "modelo": nombre, "familia": FAMILIA[nombre], "exogenas": MODELOS[[k for k, v in MODELOS.items() if v[0] == nombre][0]][2],
            "MAPE_media": g["MAPE"].mean(), "MAPE_mediana": g["MAPE"].median(),
            "sd_entre_semanas": por_sem.std(ddof=1), "semana_min": por_sem.min(), "semana_max": por_sem.max(),
            "sd_entre_regiones": por_reg.std(ddof=1),
            "MAE_media": g["MAE"].mean(), "MAE_mediana": g["MAE"].median(),
            "RMSE_media": g["RMSE"].mean(), "sMAPE_media": g["sMAPE"].mean(),
            "primeros_lugares": int((g["posicion"] == 1).sum()), "entre_los_3_primeros": int((g["posicion"] <= 3).sum()),
            "posicion_media": g["posicion"].mean(), "posicion_mediana": g["posicion"].median(),
            "peor_MAPE": g["MAPE"].max(), "casos_MAPE_mayor_30": int((g["MAPE"] > UMBRAL).sum()),
        })
    t = pd.DataFrame(filas).sort_values(["MAPE_media", "MAE_media"]).reset_index(drop=True)
    t.insert(0, "orden_por_MAPE_media", range(1, len(t) + 1))
    return t


def tabla_por_semana(ref):
    out = []
    for (nombre, sem), g in ref.groupby(["modelo_nombre", "ventana"]):
        out.append({"modelo": nombre, "familia": FAMILIA[nombre], "semana": sem, "MAPE_media_regional": g["MAPE"].mean(),
                    "MAPE_mediana_regional": g["MAPE"].median(), "MAE_media_regional": g["MAE"].mean()})
    return pd.DataFrame(out)


def tabla_estabilidad(ref):
    sem = tabla_por_semana(ref)
    filas, pos = [], {}
    for s in SEMANAS:
        g = sem[sem["semana"] == s].reset_index(drop=True)
        g["pos"] = posiciones(g["MAPE_media_regional"].to_numpy(), g["MAE_media_regional"].to_numpy())
        pos[s] = dict(zip(g["modelo"], g["pos"]))
    for nombre in sorted(FAMILIA):
        v = [pos[s][nombre] for s in SEMANAS]
        m = sem[sem["modelo"] == nombre]["MAPE_media_regional"]
        filas.append({"modelo": nombre, "familia": FAMILIA[nombre], **{"pos_" + s: pos[s][nombre] for s in SEMANAS},
                      "rango_de_posiciones": max(v) - min(v), "MAPE_media_4_semanas": m.mean(),
                      "coef_variacion_entre_semanas": m.std(ddof=1) / m.mean()})
    t = pd.DataFrame(filas).sort_values("MAPE_media_4_semanas").reset_index(drop=True)
    spearman = pd.DataFrame(pos).rank(axis=0).corr(method="pearson")
    return t, spearman


def tabla_ganadores(ref):
    filas = []
    for (reg, sem), g in ref.groupby(["region", "ventana"]):
        g = g.sort_values(["posicion", "MAPE", "MAE"]).reset_index(drop=True)
        primeros, segundo = g[g["posicion"] == 1], g[g["posicion"] > 1].head(1)
        filas.append({"region": reg, "semana": sem, "primer_lugar": " | ".join(primeros["modelo_nombre"]),
                      "MAPE_1": primeros["MAPE"].iloc[0], "empate_en_primer_lugar": len(primeros) > 1,
                      "segundo_lugar": segundo["modelo_nombre"].iloc[0] if len(segundo) else "",
                      "MAPE_2": segundo["MAPE"].iloc[0] if len(segundo) else np.nan,
                      "brecha_pp": (segundo["MAPE"].iloc[0] - primeros["MAPE"].iloc[0]) if len(segundo) else np.nan})
    return pd.DataFrame(filas)


def mejor_modelo_por_region(ref):
    """MAPE medio de las 4 semanas por region: mejor modelo y cuantas veces gana cada uno."""
    media = ref.pivot_table(index="region", columns="modelo_nombre", values="MAPE", aggfunc="mean")
    filas = []
    for reg in REGIONES:
        o = media.loc[reg].sort_values()
        filas.append({"region": reg, "mejor": o.index[0], "MAPE_mejor": o.iloc[0], "segundo": o.index[1], "MAPE_segundo": o.iloc[1],
                      "mediana_entre_modelos": media.loc[reg].median()})
    return pd.DataFrame(filas)


def efecto_exogenas(df):
    """Efecto de las exogenas (alt - ref, en pp de MAPE) por modelo, mismo modelo, region y semana."""
    filas = []
    for fam in CON_EXOG:
        nombre, tipo, _ = MODELOS[fam]
        sub = df[df["familia"] == fam]
        for alt, ref_ in PASOS:
            a = sub[sub["exog"] == alt].set_index(["region", "ventana"])[["MAPE", "MAE"]]
            r = sub[sub["exog"] == ref_].set_index(["region", "ventana"])[["MAPE", "MAE"]]
            j = a.join(r, lsuffix="_alt", rsuffix="_ref", how="inner")
            if j.empty:
                continue
            d = j["MAPE_alt"] - j["MAPE_ref"]
            ra, rr = j["MAPE_alt"].round(DEC), j["MAPE_ref"].round(DEC)
            idem = (j["MAPE_alt"] == j["MAPE_ref"]) & (j["MAE_alt"] == j["MAE_ref"])
            filas.append({"modelo": nombre, "familia": tipo, "configuracion": alt, "contra": ref_, "n_pares": len(j),
                          "dif_MAPE_media": d.mean(), "dif_MAPE_mediana": d.median(),
                          "mejora": int((ra < rr).sum()), "empeora": int((ra > rr).sum()), "empate_a_2_decimales": int((ra == rr).sum()),
                          "identicas": int(idem.sum()), "MAPE_media_config": j["MAPE_alt"].mean(), "MAPE_media_contra": j["MAPE_ref"].mean()})
    return pd.DataFrame(filas)


def comparacion_stl(ref):
    filas = []
    piv = ref.pivot_table(index=["region", "ventana"], columns="modelo_nombre", values=["MAPE", "MAE"])
    for etiqueta, directa, stl in PARES_STL:
        d = piv["MAPE"][stl] - piv["MAPE"][directa]
        rd, rs = piv["MAPE"][directa].round(DEC), piv["MAPE"][stl].round(DEC)
        filas.append({"comparacion": etiqueta, "directa": directa, "variante_STL": stl, "n_pares": len(d),
                      "dif_MAPE_media": d.mean(), "dif_MAPE_mediana": d.median(),
                      "STL_mejor": int((rs < rd).sum()), "STL_peor": int((rs > rd).sum()), "empate_a_2_decimales": int((rs == rd).sum()),
                      "MAPE_media_directa": piv["MAPE"][directa].mean(), "MAPE_media_STL": piv["MAPE"][stl].mean()})
    return pd.DataFrame(filas)


def inestabilidad(df):
    """Casos con MAPE mayor al umbral, de cualquier modelo/configuracion (la inestabilidad esta en las redes)."""
    x = df[df["MAPE"] > UMBRAL][["modelo_nombre", "ventana", "region", "exog", "MAPE", "MAE", "origen"]]
    return x.sort_values("MAPE", ascending=False).reset_index(drop=True)


def resumen_inestabilidad(df):
    g = df.assign(explosion=df["MAPE"] > UMBRAL).groupby("modelo_nombre").agg(
        filas=("MAPE", "size"), casos_mayor_30=("explosion", "sum"), MAPE_media=("MAPE", "mean"), MAPE_mediana=("MAPE", "median"),
        MAPE_maximo=("MAPE", "max")).reset_index()
    g["porcentaje_mayor_30"] = 100 * g["casos_mayor_30"] / g["filas"]
    return g.sort_values("casos_mayor_30", ascending=False)


def todas_las_tablas(df=None):
    df = cargar() if df is None else df
    ref, sel = seleccionar_referencia(df)
    ref = con_posiciones(ref)
    est, spearman = tabla_estabilidad(ref)
    media = ref.pivot_table(index="region", columns="modelo_nombre", values="MAPE", aggfunc="mean")
    mediana = ref.pivot_table(index="region", columns="modelo_nombre", values="MAPE", aggfunc="median")
    comp = df.pivot_table(index=["modelo_nombre", "tipo", "exog", "ventana"], columns="region", values="MAPE").reset_index()
    comp["media_regiones"] = comp[[r for r in REGIONES if r in comp]].mean(axis=1)
    comp["mediana_regiones"] = comp[[r for r in REGIONES if r in comp]].median(axis=1)
    t = {"seleccion_D1": sel, "global_T6_2": tabla_global(ref), "ganadores_T6_3": tabla_ganadores(ref),
         "por_semana_T6_4": tabla_por_semana(ref), "exogenas_T6_5": efecto_exogenas(df),
         "estabilidad_T6_6": est, "spearman_semanas": spearman.reset_index(), "comparacion_STL_T6_7": comparacion_stl(ref),
         "mejor_por_region": mejor_modelo_por_region(ref), "matriz_region_modelo_media": media.reset_index(),
         "matriz_region_modelo_mediana": mediana.reset_index(), "inestabilidad_casos": inestabilidad(df),
         "inestabilidad_resumen": resumen_inestabilidad(df), "completa_modelo_exogenas_semana_region_MAPE": comp}
    return df, ref, t


def main():
    df, ref, t = todas_las_tablas()
    os.makedirs(SALIDA, exist_ok=True)
    for nombre, tabla in t.items():
        tabla.to_csv(os.path.join(SALIDA, nombre + ".csv"), index=False, encoding="utf-8-sig")
    ref.to_csv(os.path.join(SALIDA, "referencia_D1_con_posiciones.csv"), index=False, encoding="utf-8-sig")
    print("tablas escritas en", SALIDA, "|", len(t), "tablas | filas de referencia:", len(ref))
    return 0


if __name__ == "__main__":
    sys.exit(main())
