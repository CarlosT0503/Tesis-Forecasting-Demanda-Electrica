"""Genera notebooks/run_v2.ipynb (Colab: redes neuronales de la campana V2). Uso: python scripts/build_run_v2_notebook.py"""

import json
import os

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def md(texto):
    return {"cell_type": "markdown", "metadata": {}, "source": texto.strip("\n").splitlines(keepends=True)}


def code(texto):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": texto.strip("\n").splitlines(keepends=True)}


CELDAS = [
    md("""
# Campana V2 - redes neuronales en Colab

Corre **FCNN, LSTM residual, LSTM directa y Ensemble STL** con los datos nuevos (exogenas actualizadas a mayo
de 2026), **5 meses de entrenamiento (3600 h)** y la semana de prueba de 168 h, en las 4 semanas S1-S4.
SARIMAX, XGBoost y LightGBM corren en la PC (`scripts/cola_local_v2.py`).

Diseno incremental (por modelo y semana): 0 sin exogenas -> 1 cada variable sola (importacion solo en BCA, NES,
ORI; exportacion en BCA, NES, ORI y PEN) -> 2 temperatura + IGAE -> 3 comun (temperatura + IGAE + generacion,
8 regiones) -> 4 comun + importacion + exportacion (BCA, NES, ORI) y comun + exportacion (PEN).
"Generacion sola" de FCNN, LSTM residual y Ensemble no se repite (ya existe con 3600 h).

**148 corridas** repartidas en tres sesiones: `docs/asignacion_v2/PRINCIPAL.csv`, `W2.csv`, `W3.csv`
(~23 h estimadas cada una). Resultados en `Pipeline_Resultados_V2/<S#>/<RUN_NAME>/` de tu Drive.

## Antes de empezar (una sola vez)
1. Sube a "Mi unidad" de tu Drive la carpeta **`datos_locales_v2`** (34 archivos de datos; los que empiezan con "_" sobran).
2. Entorno de ejecucion: **GPU (T4)**.

## Que ejecutar
- **Celda 1** (setup). Si pide reiniciar, hazlo y vuelve a ejecutarla.
- **Celda 3** (lanzamiento) con tu `TRABAJADOR`, y dejarla corriendo. Una sesion por pestana; nunca el mismo
  trabajador en dos pestanas.
- **Celda 2** (progreso, solo lectura) cuando quieras ver cuanto falta.

**Si se corta** (desconexion, 12 h): *Entorno de ejecucion > Reiniciar sesion*, celda 1 y celda 3 con el mismo
`TRABAJADOR`. Lo completo se salta y lo parcial continua desde la ultima region guardada.
"""),
    md("## Celda 1 - Setup"),
    code("""
import os
import sys
import subprocess

from google.colab import drive
drive.mount("/content/drive")

!pip install -q optuna lightgbm

REPO_URL = "https://github.com/CarlosT0503/Tesis-Forecasting-Demanda-Electrica.git"
REPO_DIR = "/content/tesis_repo"
if not os.path.exists(REPO_DIR):
    !git clone {REPO_URL} {REPO_DIR}
else:
    !git -C {REPO_DIR} pull

SRC_DIR = os.path.join(REPO_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DATA_DIR = "/content/drive/MyDrive/datos_locales_v2"
VENT_DIR = "/content/drive/MyDrive/Pipeline_Resultados_V2"
os.makedirs(os.path.join(VENT_DIR, "_auditoria"), exist_ok=True)

from tesis_forecast import io_drive, windows
from tesis_forecast import ventanas_tools as vt
from tesis_forecast import distribuido as dist
from tesis_forecast import colab_aislado as ca

io_drive.BASE_DIR_VENTANAS = VENT_DIR   # resultados de la campana V2 (separados de la campana original)
commit = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print("Version del repositorio:", commit)
assert hasattr(vt, "construir_configs_v2"), "Codigo desactualizado: Entorno de ejecucion > Reiniciar sesion y vuelve a ejecutar esta celda"

DATA_DIR = dist.preparar_datos(DATA_DIR, REPO_DIR, archivo_id="datos_v2_carpeta_id.txt",
                               archivo_md5="datos_locales_v2_MD5SUMS.txt")
RUTA_MD5 = os.path.join(REPO_DIR, "docs", "datos_locales_v2_MD5SUMS.txt")
v = dist.verificar_datos(DATA_DIR, RUTA_MD5)
print("Datos: %s de %s archivos coinciden con la referencia V2" % (v["coinciden"], v["archivos_referencia"]))
if not v["ok"]:
    print("AVISO: distintos %s | faltan %s. Revisa la carpeta de datos antes de lanzar." % (v["distintos"], v["faltan"]))
"""),
    md("## Celda 2 - Progreso (solo lectura)"),
    code("""
import pandas as pd
from tesis_forecast.runner import resolve_run
from tesis_forecast.validator import validar_resultado

filas = []
for s in sorted(windows.VENTANAS):
    for c in vt.filtrar_por_entorno(vt.construir_configs(vt.NIVEL_V2, s), "colab"):
        r = resolve_run(c)
        rep = validar_resultado(r.run_dir) if os.path.isdir(r.run_dir) else None
        estado = "completa" if rep and rep.es_completo else ("parcial" if rep and rep.regiones_encontradas else "sin iniciar")
        filas.append({"ventana": s, "modelo": c.modelo, "run_name": r.run_name, "estado": estado,
                      "regiones_ok": len(rep.regiones_encontradas) if rep else 0, "regiones": len(r.regiones)})
prog = pd.DataFrame(filas)
print(prog.pivot_table(index="modelo", columns="estado", values="run_name", aggfunc="count", fill_value=0))
print("\\nCompletas: %d de %d" % ((prog["estado"] == "completa").sum(), len(prog)))
prog[prog["estado"] != "completa"].head(40)
"""),
    md("""
## Celda 3 - LANZAMIENTO (dejar corriendo)

Cambia `TRABAJADOR` por el de esta sesion (`PRINCIPAL`, `W2` o `W3`). Cada configuracion corre en su propio
subproceso; lo completo se salta y lo parcial continua. Registros en `Pipeline_Resultados_V2/_auditoria/`.
"""),
    code("""
TRABAJADOR = "PRINCIPAL"   # "PRINCIPAL", "W2" o "W3"
MAX_INTENTOS = 3
assert TRABAJADOR in ("PRINCIPAL", "W2", "W3")

ASIGNACION = os.path.join(REPO_DIR, "docs", "asignacion_v2", TRABAJADOR + ".csv")
assert os.path.exists(ASIGNACION), "No existe %s: vuelve a ejecutar la celda 1" % ASIGNACION
try:
    amb = dist.registrar_ambiente(VENT_DIR, TRABAJADOR, REPO_DIR, DATA_DIR, ruta_md5=RUTA_MD5)
    print("Entorno registrado | commit:", amb["commit"], "| GPU:", amb["gpu"])
except Exception as e:
    print("AVISO: no se pudo registrar el entorno (%s: %s). Se entrena igual." % (type(e).__name__, e))

registros, motivo = dist.ejecutar_asignacion(ASIGNACION, trabajador=TRABAJADOR, vent_dir=VENT_DIR,
                                             data_dir=DATA_DIR, max_intentos=MAX_INTENTOS)
if motivo:
    print("\\nLA COLA SE DETUVO: " + motivo)
"""),
]

nb = {"cells": CELDAS, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}

ruta = os.path.join(RAIZ, "notebooks", "run_v2.ipynb")
with open(ruta, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("Escrito", ruta)
