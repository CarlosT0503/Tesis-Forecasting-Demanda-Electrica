"""
Genera {REGION}_IMP.csv y {REGION}_EXP.csv para las regiones con flujo internacional (BCA, NES, ORI, PEN)
a partir de los reportes diarios de CENACE (Archivozip.zip). Solo escribe en la carpeta de salida; no toca
los archivos existentes.

Regla de extraccion (igual a la usada para verificar la procedencia de las series):
  - Por dia se toma la version de liquidacion mas alta que sea legible y tenga filas de la region.
  - Filtro por (Sistema, Area): BCA -> Sistema BCA; las demas -> Sistema SIN.
  - Columna de importacion/exportacion: 'Importacion Total'/'Exportacion Total' (2020 en adelante) o
    'Flujo Real de Importacion'/'Exportacion' (2019).
Ademas comprueba la ecuacion de balance Estimacion = Generacion + Importacion - Exportacion + Intercambio neto
y compara 2019 con los archivos existentes.

Uso: python scripts/generar_imp_exp_v2.py <Archivozip.zip> <datos_locales> <carpeta_salida>
"""
import zipfile, re, csv, collections, sys, os
import numpy as np, pandas as pd

Z, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
REG = ["BCA", "NES", "ORI", "PEN"]
DEM = "Estimacion de Demanda por Balance (MWh)"
z = zipfile.ZipFile(Z)
pat = re.compile(r"Demanda Real Balance_(\d)(?:_v(\d))? Dia Operacion (\d{4}-\d{2}-\d{2}) ")
files = collections.defaultdict(dict)
for n in z.namelist():
    m = pat.match(n)
    if m:
        files[m.group(3)][int(m.group(1))] = n


def leer(n):
    t = z.read(n).decode("utf-8-sig", "replace").splitlines()
    i = next((k for k, l in enumerate(t) if "Sistema" in l and "Hora" in l), None)
    if i is None:
        return None
    cols = [c.strip() for c in next(csv.reader([t[i]]))]
    f = [r for r in csv.reader(t[i + 1:]) if len(r) == len(cols)]
    d = pd.DataFrame(f, columns=cols)
    d["Sistema"] = d["Sistema"].str.strip()
    d["Area"] = d["Area"].str.strip()
    for c in d.columns[2:]:
        d[c] = pd.to_numeric(d[c].str.strip().replace("---", np.nan), errors="coerce")
    return d


filas = {r: [] for r in REG}
bal = []
sin_datos = collections.defaultdict(list)
for dia in sorted(files):
    leg = {}
    for v, n in files[dia].items():
        d = leer(n)
        if d is not None and len(d):
            leg[v] = d
    for r in REG:
        sis = "BCA" if r == "BCA" else "SIN"
        g = None
        for v in sorted(leg, reverse=True):
            x = leg[v][(leg[v]["Sistema"] == sis) & (leg[v]["Area"] == r)]
            if len(x):
                g, vv = x.sort_values("Hora"), v
                break
        if g is None:
            sin_datos[r].append(dia)
            continue
        imp = [c for c in g.columns if c.startswith("Importacion Total") or c.startswith("Flujo Real de Importacion")][0]
        exp = [c for c in g.columns if c.startswith("Exportacion Total") or c.startswith("Flujo Real de Exportacion")][0]
        neto = [c for c in g.columns if c.startswith("Intercambio neto")]
        n_ = g[neto[0]].fillna(0).values if neto else 0.0
        res = g["Generacion (MWh)"].values + g[imp].values - g[exp].values + n_ - g[DEM].values
        bal.append(dict(region=r, dia=dia, version=vv, col=imp, max_abs=float(np.nanmax(np.abs(res))), media_abs=float(np.nanmean(np.abs(res)))))
        for h, a, b in zip(g["Hora"].values, g[imp].values, g[exp].values):
            filas[r].append((dia, int(h), a, b))

resumen = []
for r in REG:
    d = pd.DataFrame(filas[r], columns=["fecha", "hora", "imp", "exp"])
    for k, nom in (("imp", "IMP"), ("exp", "EXP")):
        # Sin la "hora 25" del dia del cambio de horario (CENACE la registra ese dia): misma convencion
        # que {region}_GEN.csv y los IMP/EXP anteriores; los modelos solo aceptan horas 1-24 (27/11/2026).
        o = d[d["hora"] <= 24][["fecha", "hora", k]].rename(columns={k: "valor"})
        o.to_csv(os.path.join(OUT, f"{r}_{nom}.csv"), index=False, encoding="utf-8-sig")
    # comparacion 2019 con archivos existentes
    for k, nom in (("imp", "IMP"), ("exp", "EXP")):
        old = pd.read_csv(os.path.join(DATA, f"{r}_{nom}.csv"), encoding="utf-8-sig")
        old.columns = [c.strip().lower() for c in old.columns]
        old["fecha"] = pd.to_datetime(old["fecha"]).dt.strftime("%Y-%m-%d")
        old = old[old["fecha"] < "2020-01-01"].dropna(subset=["valor"])
        new = d[d["fecha"] < "2020-01-01"][["fecha", "hora", k]]
        m = old.merge(new, on=["fecha", "hora"], how="inner")
        ok = np.isclose(m["valor"].astype(float), m[k].astype(float), atol=1e-6, equal_nan=True).mean()
        # cobertura frente al archivo de demanda
        lg = pd.read_csv(os.path.join(DATA, f"{r}_long.csv"), encoding="utf-8-sig")
        lg.columns = [c.strip() for c in lg.columns]
        lg["fecha"] = pd.to_datetime(lg["fecha"]).dt.strftime("%Y-%m-%d")
        kk = lg[["fecha", "Hora"]].rename(columns={"Hora": "hora"}).merge(d[["fecha", "hora", k]], on=["fecha", "hora"], how="left")
        resumen.append(dict(region=r, var=nom, filas=len(d), faltan_vs_demanda=int(kk[k].isna().sum()), filas_demanda=len(lg),
                            coincide_2019_con_actual=round(float(ok), 4), n_comparadas=len(m),
                            nulos=int(d[k].isna().sum()), dist_2026=int(d[d.fecha >= "2026-04-26"][k].nunique())))
pd.DataFrame(resumen).to_csv(os.path.join(OUT, "_resumen_extraccion.csv"), index=False)
b = pd.DataFrame(bal)
b.to_csv(os.path.join(OUT, "_balance_por_dia.csv"), index=False)
print(pd.DataFrame(resumen).to_string())
print("\nBalance (Estimacion = Gen + Imp - Exp + Neto) por region y formato (MWh):")
b["formato"] = np.where(b.col.str.startswith("Flujo"), "2019", "2020+")
print(b.groupby(["region", "formato"]).agg(dias=("dia", "count"), media_abs=("media_abs", "mean"), peor_max_abs=("max_abs", "max")).round(4).to_string())
print("\ndias sin datos de la region:", {r: len(v) for r, v in sin_datos.items()})
