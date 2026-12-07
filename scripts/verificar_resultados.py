"""Ruta A: verifica, SIN entrenar modelos, que los resultados guardados en `results/` reproducen las tablas, las figuras y las metricas
de la tesis.

Comprobaciones:
  1. Cobertura: 2 048 conjuntos de metricas de la comparacion principal y 160 del experimento de 30 intentos.
  2. (Con --reales) Recalculo de esas metricas (MAE, RMSE, MAPE, sMAPE) desde las predicciones publicadas.
  3. Regeneracion de las tablas del Capitulo 6 y comparacion con `results/referencia_tesis/tablas/`.
  4. Regeneracion de las figuras del Capitulo 6 y comparacion con `results/referencia_tesis/figuras/`.

Los valores reales de demanda (CENACE) NO se distribuyen, y tampoco las predicciones del modelo Naive (repiten un dato de CENACE).
Sin --reales la verificacion es PARCIAL: hace 1, 3 y 4, y toma de la referencia el cambio de nivel de la demanda (se calcula con los
valores reales). Con --reales es COMPLETA: los valores se comparan primero con las huellas SHA-256 de `docs/huellas_valores_reales.csv`.

Uso:  python scripts/verificar_resultados.py [--reales valores_reales_prueba.csv.gz] [--tolerancia 1e-6]
Codigo de salida: 0 si todo lo comprobado coincide; 1 si alguna comprobacion falla.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(RAIZ, "src"))
from tesis_forecast.metrics import calcular_metricas  # noqa: E402

RES = os.path.join(RAIZ, "results")
COLS = ["MAE", "RMSE", "MAPE", "sMAPE"]
SCRIPTS = ["consolidar_v2.py", "tablas_cap6.py", "tablas_cap6_v2.py", "comparar_t30.py", "figuras_tablas_tesis_v2.py"]
SEMANA_ANTERIOR = {"S1": "PREVIA", "S2": "S1", "S3": "S2", "S4": "S3"}


def leer(*partes):
    return pd.read_csv(os.path.join(RES, *partes), encoding="utf-8-sig")


def huella_serie(fechas, valores):
    """SHA-256 de la serie en forma canonica: una linea 'fecha,valor' (5 decimales) por hora, en orden cronologico."""
    orden = sorted(range(len(fechas)), key=lambda i: fechas[i])
    texto = "\n".join("%s,%.5f" % (fechas[i], valores[i]) for i in orden)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def comprobar_huellas(real):
    ref = pd.read_csv(os.path.join(RAIZ, "docs", "huellas_valores_reales.csv"))
    malas = []
    for _, f in ref.iterrows():
        g = real[(real["ventana"] == f["ventana"]) & (real["region"] == f["region"])]
        if len(g) != f["n"] or huella_serie(g["fecha"].astype(str).tolist(), g["real"].astype(float).tolist()) != f["sha256"]:
            malas.append((f["ventana"], f["region"]))
    print("[0] Valores reales: %d de %d series coinciden con las huellas publicadas -> %s" % (
        len(ref) - len(malas), len(ref), "OK" if not malas else "FALLA"))
    return not malas


def recalcular(nombre, metricas, col_run, pred, real, tol):
    """Recalcula las metricas de cada fila desde sus 168 predicciones."""
    reales = {(v, r, f): y for v, r, f, y in zip(real["ventana"], real["region"], real["fecha"], real["real"])}
    grupos = {k: g for k, g in pred.groupby(["semana", "run", "modelo", "region"], sort=False)}
    peor, n, faltan, malas = 0.0, 0, 0, 0
    for _, f in metricas.iterrows():
        k = (f["semana"], f[col_run], f["modelo"], f["region"])
        if f["modelo"] == "Naive":   # el pronostico es la ultima hora observada antes de la semana de prueba
            previa = real[(real["ventana"] == SEMANA_ANTERIOR[f["semana"]]) & (real["region"] == f["region"])].sort_values("fecha")
            fechas = sorted(real[(real["ventana"] == f["semana"]) & (real["region"] == f["region"])]["fecha"])
            yhat = np.full(len(fechas), float(previa["real"].iloc[-1]))
        elif k in grupos:
            g = grupos[k].sort_values("fecha")
            fechas, yhat = g["fecha"].tolist(), g["prediccion"].to_numpy(float)
        else:
            faltan += 1
            continue
        y = np.array([reales[(f["semana"], f["region"], x)] for x in fechas], dtype=float)
        m = calcular_metricas(y, yhat)
        dif = max(abs(m[c] - f[c]) / max(abs(f[c]), 1e-12) for c in COLS)
        peor = max(peor, dif)
        malas += int(dif > tol)
        n += 1
    ok = faltan == 0 and malas == 0
    print("[2] %s: %d de %d recalculadas | sin predicciones: %d | con diferencia: %d | diferencia relativa maxima %.1e -> %s" % (
        nombre, n, len(metricas), faltan, malas, peor, "OK" if ok else "FALLA"))
    return ok


def montar(tmp, real):
    """Copia los programas y las metricas publicadas a un directorio temporal con la estructura que esperan."""
    os.makedirs(os.path.join(tmp, "scripts"))
    for s in SCRIPTS:
        shutil.copy(os.path.join(RAIZ, "scripts", s), os.path.join(tmp, "scripts", s))
    rl = os.path.join(tmp, "resultados_locales")
    os.makedirs(os.path.join(rl, "consolidado_v2"))
    shutil.copy(os.path.join(RES, "consolidado", "metricas_largas_v2.csv"), os.path.join(rl, "consolidado_v2"))
    os.makedirs(os.path.join(tmp, "tesis", "img"))
    if real is None:
        shutil.copy(os.path.join(RES, "referencia_tesis", "tablas", "salto_nivel.csv"), os.path.join(rl, "salto_nivel_publicado.csv"))
    else:
        os.makedirs(os.path.join(tmp, "datos_locales_v2"))
        for reg, g in real.groupby("region"):
            t = pd.to_datetime(g["fecha"])
            pd.DataFrame({"fecha": t.dt.strftime("%Y-%m-%d"), "Hora": t.dt.hour + 1,
                          "Estimacion de Demanda por Balance (MWh)": g["real"]}).to_csv(
                os.path.join(tmp, "datos_locales_v2", "%s_long.csv" % reg), index=False)


def ejecutar(tmp, script, *args):
    r = subprocess.run([sys.executable, os.path.join("scripts", script), *args], cwd=tmp, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg"))
    if r.returncode != 0:
        print("    %s fallo (codigo %d):\n%s" % (script, r.returncode, (r.stderr or r.stdout)[-900:]))
    return r.returncode == 0


def comparar_tablas(tmp):
    ref = os.path.join(RES, "referencia_tesis", "tablas")
    nombres = sorted(n for n in os.listdir(ref) if n.endswith(".tex"))
    difieren = []
    for n in nombres:
        gen = os.path.join(tmp, "tesis", "tablas_v2", n)
        if not os.path.exists(gen) or open(gen, encoding="utf-8").read().split() != open(os.path.join(ref, n), encoding="utf-8").read().split():
            difieren.append(n)
    print("[3] Tablas del Capitulo 6: %d de %d coinciden con las de la tesis%s" % (
        len(nombres) - len(difieren), len(nombres), " | difieren: %s" % difieren if difieren else ""))
    return not difieren


def version_matplotlib_png(ruta):
    import re
    m = re.search(rb"Matplotlib version([0-9][0-9.]*)", open(ruta, "rb").read())
    return m.group(1).decode() if m else None


def comparar_figuras(tmp):
    import matplotlib.image as mpimg
    ref = os.path.join(RES, "referencia_tesis", "figuras")
    iguales, otras, malas = 0, [], []
    for n in sorted(os.listdir(ref)):
        gen = os.path.join(tmp, "tesis", "img", n)
        if not os.path.exists(gen):
            malas.append(n + " (no generada)")
            continue
        if version_matplotlib_png(gen) != version_matplotlib_png(os.path.join(ref, n)):
            otras.append(n)
            continue
        a, b = mpimg.imread(gen), mpimg.imread(os.path.join(ref, n))
        if a.shape == b.shape and np.array_equal(a, b):
            iguales += 1
        else:
            malas.append(n)
    print("[4] Figuras: %d identicas pixel a pixel | %d no comparables (otra version de matplotlib) | %d con diferencias" % (
        iguales, len(otras), len(malas)))
    for m in malas:
        print("    difiere:", m)
    return not malas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reales", default=None, help="archivo con las columnas ventana, region, fecha y real (ver docs/DATOS.md)")
    ap.add_argument("--tolerancia", type=float, default=1e-6)
    a = ap.parse_args()
    real = pd.read_csv(a.reales, encoding="utf-8-sig") if a.reales else None

    larg = leer("consolidado", "metricas_largas_v2.csv")
    t30 = leer("t30", "metricas_t30.csv")
    ok = [len(larg) == 2048 and len(t30) == 160]
    print("[1] Cobertura: %d metricas principales y %d del experimento de 30 intentos (se esperan 2048 y 160) -> %s" % (
        len(larg), len(t30), "OK" if ok[0] else "FALLA"))

    if real is None:
        print("[2] Recalculo de las metricas: NO REALIZADO (requiere los valores reales; ver docs/DATOS.md)")
    else:
        if not comprobar_huellas(real):
            print("\nRESULTADO: los valores reales aportados no son los del estudio; no se continua.")
            return 1
        ok.append(recalcular("Comparacion principal", larg, "run", leer("predicciones_prueba.csv.gz"), real, a.tolerancia))
        ok.append(recalcular("Experimento de 30 intentos", t30, "config", leer("t30", "predicciones_t30.csv.gz"), real, a.tolerancia))

    tmp = tempfile.mkdtemp(prefix="verificacion_")
    try:
        montar(tmp, real)
        pasos = (ejecutar(tmp, "tablas_cap6_v2.py")
                 and ejecutar(tmp, "comparar_t30.py", os.path.join(RES, "t30", "metricas_t30.csv"))
                 and ejecutar(tmp, "figuras_tablas_tesis_v2.py", os.path.join(tmp, "tesis")))
        ok.append(pasos)
        if pasos:
            ok.append(comparar_tablas(tmp))
            ok.append(comparar_figuras(tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if not all(ok):
        print("\nRESULTADO: HAY DIFERENCIAS (ver arriba)")
        return 1
    print("\nRESULTADO: TODO COINCIDE (verificacion %s)" % ("completa" if real is not None else "PARCIAL: sin valores reales"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
