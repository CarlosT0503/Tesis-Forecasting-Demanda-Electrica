"""Tablas (LaTeX) y figuras del Capitulo 6 de la tesis con la campana V2. Solo lectura de datos.

Entradas:  resultados_locales/analisis_cap6_v2/tablas/*.csv  (scripts/tablas_cap6_v2.py)
           resultados_locales/consolidado_v2/metricas_largas_v2.csv
           resultados_locales/analisis_t30/*.csv  (scripts/comparar_t30.py)
           datos_locales_v2/<REGION>_long.csv
Salidas:   <DESTINO>/tablas_v2/*.tex  y  <DESTINO>/img/F6v2_*.png   (DESTINO = la carpeta de tesis.tex)
           <DESTINO>/tablas_v2/_cifras.txt  (cifras citadas en el texto, para revisarlas)

    python scripts/figuras_tablas_tesis_v2.py [carpeta_destino]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import spearmanr

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RL = os.path.join(RAIZ, "resultados_locales")
DEST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RL, "tesis_integracion", "integracion_v2")
TAB = os.path.join(DEST, "tablas_v2")
IMG = os.path.join(DEST, "img")
os.makedirs(TAB, exist_ok=True)
T = os.path.join(RL, "analisis_cap6_v2", "tablas")

AZUL, NARANJA, GRIS, VERDE, MORADO, ROJO = "#14325c", "#c4590f", "#8a94a6", "#1d6b34", "#6b3fa0", "#b3261e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
CIFRAS = []


def cifra(txt):
    CIFRAS.append(txt)


def rd(f):
    return pd.read_csv(os.path.join(T, f), encoding="utf-8-sig")


def f2(x):
    return f"{x:.2f}"


def sg(x):
    """Diferencia con signo para LaTeX (menos matematico; cero sin signo)."""
    if abs(x) < 0.005:
        return "0.00"
    return f"{x:+.2f}".replace("-", "$-$")


def esc(s):
    return s.replace("&", r"\&").replace("%", r"\%")


glob = rd("global_T6_2.csv")
exo = rd("exogenas_T6_5.csv")
gan = rd("ganadores_T6_3.csv")
mr = rd("mejor_por_region.csv")
stl = rd("comparacion_STL_T6_7.csv")
est = rd("estabilidad_T6_6.csv")
sp = rd("spearman_semanas.csv").set_index("index")
inest = rd("inestabilidad_resumen.csv")
inest_c = rd("inestabilidad_casos.csv")
mat = rd("matriz_region_modelo_media.csv").set_index("region")
larg = pd.read_csv(os.path.join(RL, "consolidado_v2", "metricas_largas_v2.csv"), encoding="utf-8-sig")
t30f = pd.read_csv(os.path.join(RL, "analisis_t30", "resumen_por_familia.csv"))
t30s = pd.read_csv(os.path.join(RL, "analisis_t30", "resumen_por_semana.csv"))
t30r = pd.read_csv(os.path.join(RL, "analisis_t30", "vs_referencias.csv"))

CORTO = {"AR": "AR", "AR sobre residuo STL": "AR-STL", "LSTM sobre residuo STL": "LSTM-STL", "SARIMAX": "SARIMAX",
         "XGBoost": "XGBoost", "LightGBM": "LightGBM", "FCNN sobre residuo STL": "FCNN-STL", "FCNN directa": "FCNN-d",
         "Ensemble STL": "Ens.", "LSTM directa": "LSTM-d", "Naive + tendencia + estacionalidad": "N+T+E",
         "Naive + tendencia": "N+T", "Naive": "Naive"}
FAM = {"AR": "Estadístico", "SARIMAX": "Estadístico", "XGBoost": "Aprendizaje automático", "LightGBM": "Aprendizaje automático",
       "FCNN directa": "Aprendizaje profundo", "LSTM directa": "Aprendizaje profundo", "AR sobre residuo STL": "Híbrido con STL",
       "FCNN sobre residuo STL": "Híbrido con STL", "LSTM sobre residuo STL": "Híbrido con STL", "Ensemble STL": "Híbrido con STL",
       "Naive": "Referencia", "Naive + tendencia": "Referencia", "Naive + tendencia + estacionalidad": "Referencia"}
COL = {"Referencia": GRIS, "Estadístico": AZUL, "Aprendizaje automático": VERDE, "Aprendizaje profundo": NARANJA, "Híbrido con STL": MORADO}
LEYENDA = [Patch(color=c, label=k) for k, c in COL.items()]


def guardar(tex, nombre):
    with open(os.path.join(TAB, nombre), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(tex)


# ======================================================================== T1 ranking global
g = glob.sort_values("MAPE_media").reset_index(drop=True)
filas = []
for i, r in g.iterrows():
    filas.append(f"{i + 1} & {esc(r['modelo'])} & {f2(r['MAPE_media'])} & {f2(r['MAPE_mediana'])} & {f2(r['sd_entre_semanas'])} & "
                 f"{r['MAE_media']:.1f} & {r['RMSE_media']:.1f} & {int(r['primeros_lugares'])} & {int(r['entre_los_3_primeros'])}\\\\")
guardar("\n".join(filas) + "\n", "ranking_global.tex")
cifra("RANKING: " + "; ".join(f"{r['modelo']} {r['MAPE_media']:.2f}/{r['MAPE_mediana']:.2f}" for _, r in g.iterrows()))
cifra("primeros lugares: " + "; ".join(f"{r['modelo']} {int(r['primeros_lugares'])}" for _, r in g.iterrows()))
n_con_primero = int((g.primeros_lugares > 0).sum())
cifra(f"modelos con al menos un primer lugar: {n_con_primero}")
fam_pl = g.assign(f=g.modelo.map(FAM)).groupby("f").primeros_lugares.sum()
cifra("primeros por familia: " + str(fam_pl.to_dict()))

# ordenes por otras metricas
for col in ["MAE_media", "RMSE_media", "sMAPE_media"]:
    o = g.sort_values(col).modelo.tolist()
    rho = spearmanr(g.MAPE_media, g[col])[0]
    cifra(f"orden por {col}: {o[:4]} ... rho con MAPE = {rho:.2f}")

# ======================================================================== F1 distribucion MAPE
modelo_a_clave = {"AR": ("AR", "base"), "AR sobre residuo STL": ("AR_Resid_Trend_Seasonal", "base"),
                  "Naive": ("Naive", "base"), "Naive + tendencia": ("Naive_Trend", "base"),
                  "Naive + tendencia + estacionalidad": ("Naive_Trend_Seasonal", "base"),
                  "SARIMAX": ("SARIMAX_1_1_0__1_0_0_168", "Temp-IGAE-Gen"), "XGBoost": ("XGBoost_Tuned", "Temp-IGAE-Gen"),
                  "LightGBM": ("LightGBM_Tuned", "Temp-IGAE-Gen"), "FCNN directa": ("FCNN_Multivariada_EXOG_Lag168", "Temp-IGAE-Gen"),
                  "LSTM directa": ("LSTM_Directa", "Temp-IGAE-Gen"),
                  "FCNN sobre residuo STL": ("STL_FCNN_Multivariada_Residuos_EXOG_Lag168", "Temp-IGAE-Gen"),
                  "LSTM sobre residuo STL": ("LSTM_Resid_Trend_Seasonal", "Temp-IGAE-Gen"),
                  "Ensemble STL": ("ENSEMBLE_STL_LSTMtrend_FCNNseason_ARresid_EXOG_ALL_Lag168", "Temp-IGAE-Gen")}
clave_a_modelo = {v[0]: k for k, v in modelo_a_clave.items()}
larg["nombre"] = larg["modelo"].map(clave_a_modelo)
principal = larg[[(modelo_a_clave[n][1] == e) for n, e in zip(larg["nombre"], larg["exog"])]].copy()
assert len(principal) == 13 * 32, len(principal)

orden = g.modelo.tolist()[::-1]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
data = [principal[principal.nombre == m].MAPE.values for m in orden]
bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=0.6, showfliers=True, whis=1.5,
                medianprops=dict(color="white", lw=1.6), flierprops=dict(marker="o", markersize=3, markerfacecolor="#555", markeredgecolor="none"))
for patch, m in zip(bp["boxes"], orden):
    patch.set_facecolor(COL[FAM[m]])
    patch.set_edgecolor(COL[FAM[m]])
ax.plot([np.mean(d) for d in data], range(1, len(orden) + 1), "D", color="black", markersize=4, label="media")
ax.set_yticks(range(1, len(orden) + 1))
ax.set_yticklabels(orden, fontsize=8.5)
ax.set_xlabel("MAPE (%) en las 32 combinaciones región--semana")
ax.legend(handles=LEYENDA + [plt.Line2D([], [], marker="D", color="black", ls="", markersize=4, label="media")], loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(IMG, "F6v2_mape_modelo.png"), dpi=200)
plt.close(fig)

# ======================================================================== T2/F2 con y sin exogenas (mismo modelo)
nombres_exo = ["SARIMAX", "XGBoost", "LightGBM", "FCNN directa", "FCNN sobre residuo STL", "LSTM sobre residuo STL", "LSTM directa", "Ensemble STL"]
filas, resumen = [], {}
for m in nombres_exo:
    clave = modelo_a_clave[m][0]
    b = larg[(larg.modelo == clave) & (larg.exog == "base")].set_index(["semana", "region"]).MAPE
    c = larg[(larg.modelo == clave) & (larg.exog == "Temp-IGAE-Gen")].set_index(["semana", "region"]).MAPE
    b, c = b.sort_index(), c.sort_index()
    d = c - b
    inest_b = int((b > 30).sum())
    resumen[m] = dict(mb=b.mean(), mc=c.mean(), medb=b.median(), medc=c.median(), dmed=d.median(), mej=int((d < 0).sum()), inb=inest_b, inc=int((c > 30).sum()))
    r = resumen[m]
    filas.append(f"{esc(m)} & {f2(r['mb'])} & {f2(r['mc'])} & {f2(r['medb'])} & {f2(r['medc'])} & {sg(r['dmed'])} & {r['mej']} & {r['inb']}\\\\")
guardar("\n".join(filas) + "\n", "exogenas_modelo.tex")
cifra("EXOG base->comun: " + "; ".join(f"{m}: media {v['mb']:.2f}->{v['mc']:.2f}, mediana {v['medb']:.2f}->{v['medc']:.2f}, dif.mediana {v['dmed']:+.2f}, mejora {v['mej']}/32, inestables base {v['inb']}" for m, v in resumen.items()))

fig, ax = plt.subplots(figsize=(6.4, 3.0))
x = np.arange(len(nombres_exo))
w = 0.38
ax.bar(x - w / 2, [resumen[m]["medb"] for m in nombres_exo], w, color=GRIS, label="sin variables exógenas (base)")
ax.bar(x + w / 2, [resumen[m]["medc"] for m in nombres_exo], w, color=NARANJA, label="temperatura + IGAE + generación")
for i, m in enumerate(nombres_exo):
    ax.text(i - w / 2, resumen[m]["medb"] + 0.15, f"{resumen[m]['medb']:.1f}", ha="center", fontsize=7)
    ax.text(i + w / 2, resumen[m]["medc"] + 0.15, f"{resumen[m]['medc']:.1f}", ha="center", fontsize=7, fontweight="bold")
armed = float(glob[glob.modelo == "AR"].MAPE_mediana.iloc[0])
ax.axhline(armed, color=AZUL, ls="--", lw=1.2, label=f"AR (sin variables exógenas): {armed:.2f}")
ax.set_xticks(x)
ax.set_xticklabels([CORTO[m] for m in nombres_exo], fontsize=8)
ax.set_ylabel("MAPE mediano (%)")
ax.set_ylim(0, 14)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(IMG, "F6v2_exogenas.png"), dpi=200)
plt.close(fig)

# ======================================================================== T3 por variable (contra base)
cols = ["Temp", "IGAE", "Temp-IGAE", "Gen"]
filas = []
for m in nombres_exo:
    ms = {"SARIMAX": "SARIMAX", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "FCNN directa": "FCNN directa", "LSTM directa": "LSTM directa",
          "FCNN sobre residuo STL": "FCNN sobre residuo STL", "LSTM sobre residuo STL": "LSTM sobre residuo STL", "Ensemble STL": "Ensemble STL"}[m]
    cel = []
    for c in cols + ["Temp-IGAE-Gen"]:
        e = exo[(exo.modelo == ms) & (exo.configuracion == c) & (exo.contra == "base")].iloc[0]
        cel.append(f"{sg(e['dif_MAPE_mediana'])} ({int(e['mejora'])})")
    filas.append(f"{esc(m)} & " + " & ".join(cel) + "\\\\")
guardar("\n".join(filas) + "\n", "exogenas_variables.tex")

# Imp / Exp
filas = []
for m in nombres_exo:
    cel = []
    for c, n in [("Imp", 12), ("Exp", 16)]:
        e = exo[(exo.modelo == m) & (exo.configuracion == c) & (exo.contra == "base")].iloc[0]
        cel.append(f"{sg(e['dif_MAPE_mediana'])} ({int(e['mejora'])}/{int(e['n_pares'])})")
    e = exo[(exo.modelo == m) & (exo.configuracion == "Temp-IGAE-Gen-Imp-Exp") & (exo.contra == "Temp-IGAE-Gen")].iloc[0]
    cel.append(f"{sg(e['dif_MAPE_mediana'])} ({int(e['mejora'])}/{int(e['n_pares'])})")
    filas.append(f"{esc(m)} & " + " & ".join(cel) + "\\\\")
guardar("\n".join(filas) + "\n", "exogenas_impexp.tex")

# resumen global de pares (variables individuales y combinaciones contra base)
sub = exo[exo.contra == "base"]
tot = int(sub.n_pares.sum())
cifra(f"pares contra base: {tot}; mejora {int(sub.mejora.sum())} ({100*sub.mejora.sum()/tot:.0f}%), empeora {int(sub.empeora.sum())}, empate {int(sub.empate_a_2_decimales.sum())}")
cifra("combinaciones (modelo,config) con dif.mediana<0: " + str(int((sub.dif_MAPE_mediana < 0).sum())) + " de " + str(len(sub)))
com = exo[(exo.configuracion == "Temp-IGAE-Gen") & (exo.contra == "base")]
cifra("modelos con dif.mediana<0 en comun vs base: " + str(int((com.dif_MAPE_mediana < 0).sum())) + " de " + str(len(com)))
ide = exo[exo.identicas > 0]
cifra("filas con resultados identicos: " + str(len(ide)))

# ======================================================================== T4 inestables
filas = []
for m in ["FCNN directa", "FCNN sobre residuo STL", "LSTM sobre residuo STL", "LSTM directa"]:
    clave = modelo_a_clave[m][0]
    d = larg[larg.modelo == clave]
    n_tot = len(d)
    n_in = int((d.MAPE > 30).sum())
    n_base = int(((d.exog == "base") & (d.MAPE > 30)).sum())
    n_com = int(((d.exog == "Temp-IGAE-Gen") & (d.MAPE > 30)).sum())
    nes = int(((d.region == "NES") & (d.MAPE > 30)).sum())
    mx = d.MAPE.max()
    filas.append(f"{esc(m)} & {n_tot} & {n_in} & {n_base} & {n_com} & {nes} & {mx:.1f}\\\\")
    cifra(f"INESTABLES {m}: {n_in}/{n_tot}, base {n_base}, comun {n_com}, en NES {nes}, max {mx:.1f}")
guardar("\n".join(filas) + "\n", "inestables.tex")
tot_in = int((larg[larg.nombre.notna()].MAPE > 30).sum())
cifra(f"pronosticos con MAPE>30 en toda la campana: {tot_in} de {len(larg)}")
cifra(f"pronosticos con MAPE>30 en configuracion principal: {int((principal.MAPE > 30).sum())}")

# ======================================================================== T5 ganadores por region y semana
gp = gan.pivot(index="region", columns="semana", values="primer_lugar")
mp = gan.pivot(index="region", columns="semana", values="MAPE_1")
filas = []
for r in gp.index:
    filas.append(f"{r} & " + " & ".join(f"{CORTO[gp.loc[r, s]]} ({mp.loc[r, s]:.2f})" for s in gp.columns) + "\\\\")
guardar("\n".join(filas) + "\n", "ganadores_region_semana.tex")
cifra("ganadores distintos (32 combinaciones): " + str(gan.primer_lugar.nunique()) + " ; conteo " + str(gan.primer_lugar.value_counts().to_dict()))
cifra("brecha mediana 1o-2o: " + f"{gan.brecha_pp.median():.2f}; brecha<0.5 en {int((gan.brecha_pp < 0.5).sum())} de 32")

# ======================================================================== T6 mejor por region
filas = []
for _, r in mr.iterrows():
    filas.append(f"{r['region']} & {esc(r['mejor'])} & {f2(r['MAPE_mejor'])} & {esc(r['segundo'])} & {f2(r['MAPE_segundo'])} & {r['mediana_entre_modelos']:.1f}\\\\")
guardar("\n".join(filas) + "\n", "mejor_por_region.tex")
cifra("mejor por region: " + "; ".join(f"{r['region']} {r['mejor']} {r['MAPE_mejor']:.2f}" for _, r in mr.iterrows()) + f"; distintos {mr.mejor.nunique()}")
rho_v = sp.values[np.triu_indices(4, k=1)]
cifra(f"spearman entre semanas: {rho_v.min():.2f} a {rho_v.max():.2f}")

# F3 mapa de calor region x modelo
orden_h = g.modelo.tolist()
M = mat[orden_h]
fig, ax = plt.subplots(figsize=(6.6, 3.3))
im = ax.imshow(M.values, cmap="YlOrRd", aspect="auto", vmin=2, vmax=18)
ax.set_xticks(range(len(orden_h)))
ax.set_xticklabels([CORTO[m] for m in orden_h], rotation=40, ha="right", fontsize=7.5)
ax.set_yticks(range(len(M.index)))
ax.set_yticklabels(M.index, fontsize=8)
for i in range(M.shape[0]):
    j_best = int(np.nanargmin(M.values[i]))
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M.values[i, j]:.1f}", ha="center", va="center", fontsize=6.3,
                fontweight="bold" if j == j_best else "normal", color="black" if M.values[i, j] < 13 else "white")
    ax.add_patch(plt.Rectangle((j_best - 0.5, i - 0.5), 1, 1, fill=False, ec=AZUL, lw=1.6))
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("MAPE medio (%)", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(IMG, "F6v2_regiones.png"), dpi=200)
plt.close(fig)
dif_reg = mat.median(axis=1)
cifra("dificultad region (mediana entre modelos de la media): " + "; ".join(f"{k} {v:.1f}" for k, v in dif_reg.sort_values().items()))

# ======================================================================== T7/F4 STL vs directo
filas = []
etiqueta = {"FCNN: sobre residuo STL frente a directa": "FCNN directa $\\rightarrow$ FCNN sobre residuo STL",
            "LSTM: sobre residuo STL frente a directa": "LSTM directa $\\rightarrow$ LSTM sobre residuo STL",
            "LSTM directa frente a Ensemble STL": "LSTM directa $\\rightarrow$ Ensemble STL",
            "AR: sobre residuo STL frente a directo": "AR $\\rightarrow$ AR sobre residuo STL",
            "Naive + tendencia: con estacionalidad (STL) frente a sin ella": "Naive + tendencia $\\rightarrow$ Naive + tendencia + estacionalidad"}
for _, r in stl.iterrows():
    filas.append(f"{etiqueta[r['comparacion']]} & {f2(r['MAPE_media_directa'])} & {f2(r['MAPE_media_STL'])} & {sg(r['dif_MAPE_media'])} & {int(r['STL_mejor'])} de {int(r['n_pares'])}\\\\")
    cifra(f"STL {r['comparacion']}: {r['MAPE_media_directa']:.2f} -> {r['MAPE_media_STL']:.2f} ({r['dif_MAPE_media']:+.2f}); mediana dif {r['dif_MAPE_mediana']:+.2f}; mejor {int(r['STL_mejor'])}/{int(r['n_pares'])}")
guardar("\n".join(filas) + "\n", "stl.tex")
fila = {r["variante_STL"]: r for _, r in stl.iterrows()}
pares = [("Naive + tend.\n(+ estacionalidad)", fila["Naive + tendencia + estacionalidad"]), ("AR", fila["AR sobre residuo STL"]),
         ("FCNN", fila["FCNN sobre residuo STL"]), ("LSTM\n(directa vs residuo)", fila["LSTM sobre residuo STL"])]
fig, ax = plt.subplots(figsize=(6.0, 3.0))
x = np.arange(len(pares))
ax.bar(x - 0.2, [r["MAPE_media_directa"] for _, r in pares], 0.4, color=GRIS, label="modelo directo")
ax.bar(x + 0.2, [r["MAPE_media_STL"] for _, r in pares], 0.4, color=MORADO, label="con STL")
for i, (_, r) in enumerate(pares):
    ax.text(i - 0.2, r["MAPE_media_directa"] + 0.15, f"{r['MAPE_media_directa']:.2f}", ha="center", fontsize=7.5)
    ax.text(i + 0.2, r["MAPE_media_STL"] + 0.15, f"{r['MAPE_media_STL']:.2f}", ha="center", fontsize=7.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([n + "\nSTL mejor en %d de 32" % int(r["STL_mejor"]) for n, r in pares], fontsize=7.5)
ax.set_ylabel("MAPE medio (%)")
ax.set_ylim(0, 14)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(IMG, "F6v2_stl.png"), dpi=200)
plt.close(fig)

# ======================================================================== T8 estabilidad entre semanas
filas = []
e2 = est.merge(glob[["modelo", "sd_entre_semanas", "semana_min", "semana_max"]], on="modelo")
for _, r in e2.sort_values("MAPE_media_4_semanas").iterrows():
    filas.append(f"{esc(r['modelo'])} & {int(r['pos_S1'])} & {int(r['pos_S2'])} & {int(r['pos_S3'])} & {int(r['pos_S4'])} & {int(r['rango_de_posiciones'])} & {r['coef_variacion_entre_semanas']:.2f}\\\\")
guardar("\n".join(filas) + "\n", "estabilidad.tex")
cifra("estabilidad rango posiciones: " + "; ".join(f"{r['modelo']} {int(r['rango_de_posiciones'])}" for _, r in est.iterrows()))
pw = pd.read_csv(os.path.join(T, "por_semana_T6_4.csv"), encoding="utf-8-sig")
med_sem = pw.groupby("semana").MAPE_media_regional.mean()
cifra("MAPE medio de los 13 modelos por semana: " + str(med_sem.round(2).to_dict()))

# ======================================================================== T9/F5 T30
nom_t30 = {"FCNN": "FCNN directa", "STL-FCNN": "FCNN sobre residuo STL", "LSTM-Resid": "LSTM sobre residuo STL", "LSTM-Directa": "LSTM directa", "Ensemble-STL": "Ensemble STL"}
orden_t30 = ["FCNN", "STL-FCNN", "LSTM-Resid", "LSTM-Directa", "Ensemble-STL"]
filas = []
t30f = t30f.set_index("familia")
for f_ in orden_t30:
    r = t30f.loc[f_]
    filas.append(f"{nom_t30[f_]} & {int(r['pares'])} & {f2(r['MAPE_5'])} & {f2(r['MAPE_30'])} & {sg(r['dif_media'])} & {int(r['mejora_en'])} de {int(r['pares'])}\\\\")
    cifra(f"T30 {f_}: pares {int(r['pares'])}, {r['MAPE_5']:.2f}->{r['MAPE_30']:.2f} ({r['dif_media']:+.2f}), mediana dif {r['dif_mediana']:+.2f}, mejora {int(r['mejora_en'])}")
guardar("\n".join(filas) + "\n", "t30.tex")
cifra(f"T30 pares totales: {int(t30f.pares.sum())}")
t30r = t30r.set_index("familia")
fig, ax = plt.subplots(figsize=(6.0, 3.0))
x = np.arange(len(orden_t30))
ax.bar(x - 0.2, [t30f.loc[f_, "MAPE_5"] for f_ in orden_t30], 0.4, color=GRIS, label="5 intentos (10 en LSTM directa)")
ax.bar(x + 0.2, [t30f.loc[f_, "MAPE_30"] for f_ in orden_t30], 0.4, color=NARANJA, label="30 intentos")
for i, f_ in enumerate(orden_t30):
    ax.text(i - 0.2, t30f.loc[f_, "MAPE_5"] + 0.12, f"{t30f.loc[f_, 'MAPE_5']:.2f}", ha="center", fontsize=7.5)
    ax.text(i + 0.2, t30f.loc[f_, "MAPE_30"] + 0.12, f"{t30f.loc[f_, 'MAPE_30']:.2f}", ha="center", fontsize=7.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([f"{CORTO[nom_t30[f_]]}\n({int(t30f.loc[f_, 'pares'])} pares)" for f_ in orden_t30], fontsize=8)
ax.set_ylabel("MAPE medio (%) en los mismos pares")
ax.set_ylim(0, 13.5)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(IMG, "F6v2_t30.png"), dpi=200)
plt.close(fig)
cifra("T30 vs referencias: " + "; ".join(f"{k}: 30t {v['MAPE_30_trials']}, AR {v['MAPE_AR']}, SARIMAX {v['MAPE_SARIMAX']}" for k, v in t30r.iterrows()))

# ======================================================================== F6 salto de nivel vs error
filas_j = []
ini = {"S1": "2026-04-26", "S2": "2026-05-03", "S3": "2026-05-10", "S4": "2026-05-17"}
# sin las series de demanda (no se redistribuyen) se usa el cambio de nivel ya calculado
HAY_DEMANDA = os.path.isfile(os.path.join(RAIZ, "datos_locales_v2", "BCA_long.csv"))
if not HAY_DEMANDA:
    filas_j = pd.read_csv(os.path.join(RL, "salto_nivel_publicado.csv"))[["region", "semana", "salto"]].to_dict("records")
for r in ["BCA", "CEN", "NES", "NOR", "NTE", "OCC", "ORI", "PEN"] if HAY_DEMANDA else []:
    df = pd.read_csv(os.path.join(RAIZ, "datos_locales_v2", f"{r}_long.csv"), encoding="utf-8-sig")
    df["dt"] = pd.to_datetime(df["fecha"]) + pd.to_timedelta(df["Hora"].astype(int) - 1, unit="h")
    s = df.set_index("dt")["Estimacion de Demanda por Balance (MWh)"].astype(float).sort_index()
    for w, d in ini.items():
        t0 = pd.Timestamp(d)
        prueba = s[s.index >= t0].iloc[:168]
        tr = s[s.index < t0].iloc[-3600:]
        filas_j.append(dict(region=r, semana=w, salto=100 * (prueba.mean() / tr.iloc[-168:].mean() - 1)))
J = pd.DataFrame(filas_j)
medm = principal.groupby(["region", "semana"]).MAPE.median().rename("mape_mediano").reset_index()
J = J.merge(medm, on=["region", "semana"])
rho_j = spearmanr(J.salto.abs(), J.mape_mediano)[0]
cifra(f"salto de nivel: |salto| mediana {J.salto.abs().median():.1f}%, max {J.salto.abs().max():.1f}%; spearman(|salto|, MAPE mediano entre modelos) = {rho_j:.2f}")
rhos = {}
for m in orden:
    d = principal[principal.nombre == m].merge(J[["region", "semana", "salto"]], on=["region", "semana"])
    rhos[m] = spearmanr(d.salto.abs(), d.MAPE)[0]
cifra("spearman por modelo: " + "; ".join(f"{k} {v:.2f}" for k, v in rhos.items()))
cifra("saltos mayores: " + "; ".join(f"{r.region}-{r.semana} {r.salto:+.1f}% (MAPE mediano {r.mape_mediano:.1f})" for r in J.reindex(J.salto.abs().sort_values(ascending=False).index).head(6).itertuples()))
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.scatter(J.salto.abs(), J.mape_mediano, s=22, color=AZUL, alpha=0.85)
for r in J.reindex(J.salto.abs().sort_values(ascending=False).index).head(4).itertuples():
    ax.annotate(f"{r.region}-{r.semana}", (abs(r.salto), r.mape_mediano), textcoords="offset points", xytext=(4, 3), fontsize=7)
ax.set_xlabel("|cambio de nivel| respecto de la última semana de entrenamiento (%)")
ax.set_ylabel("MAPE mediano entre los 13 modelos (%)")
ax.text(0.97, 0.05, f"Spearman = {rho_j:.2f}", transform=ax.transAxes, ha="right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(IMG, "F6v2_nivel.png"), dpi=200)
plt.close(fig)
J.to_csv(os.path.join(TAB, "salto_nivel.csv"), index=False)

with open(os.path.join(TAB, "_cifras.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(CIFRAS))
print("\n".join(CIFRAS))
