"""
Cola local de la PC para configuraciones que hoy corren en Colab (FCNN, LSTM directa, LSTM sobre residuos y Ensemble STL).

Reutiliza SIN cambios la ejecucion aislada de Colab (`colab_aislado.ejecutar_config_aislada`: un subproceso por
configuracion, reintentos acotados, reanudacion por region, registro de errores, guardado atomico) y solo anade lo que
la PC necesita:

  * ASIGNACION EXCLUSIVA: la cola se construye SOLO con las configuraciones listadas en `--asignacion` (CSV con
    ventana, nivel, run_name). Se rechaza si alguna esta tambien en `--colab-asignado`, y se omiten las que ya esten
    completas en cualquier carpeta de `--no-duplicar-con`.
  * CARPETA INDEPENDIENTE: `--out` debe llevar "_PC" en el nombre y nunca puede ser `Pipeline_Resultados_Ventanas` ni
    estar dentro de una carpeta de Drive. Los resultados originales (Drive o locales) no se tocan.
  * RAM: antes de cada configuracion espera a que haya `--ram-min-gb` libres; si no los hay en `--ram-espera-min`
    minutos, se detiene (sin lanzar nada).
  * AUTONOMIA: un archivo STOP en `--out` detiene la cola entre configuraciones; el estado se guarda en
    `<out>/_auditoria/estado_pc.json`; al relanzar, lo completo se salta y lo parcial se reanuda por region.
  * PRIORIDAD BAJA por defecto (los procesos hijos la heredan): la PC sigue usable.

El subproceso hijo corre con `--python` (un entorno con TensorFlow); este proceso padre no necesita TensorFlow.

    python scripts/cola_pc_neural.py --asignacion asignacion_pc.csv --out resultados_locales/Pipeline_Resultados_Ventanas_PC \
        --python .venv_tf/Scripts/python.exe --limite 1 --listar
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from unittest import mock

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(RAIZ, "src"))

# Este proceso solo orquesta: si TensorFlow/Optuna/etc. no estan instalados aqui, se sustituyen por stubs para poder
# importar el runner (los subprocesos hijos usan --python, que si debe tenerlos).
for _nombre in ["optuna", "optuna.samplers", "xgboost", "lightgbm", "tensorflow", "tensorflow.keras",
                "tensorflow.keras.models", "tensorflow.keras.layers", "tensorflow.keras.callbacks",
                "tensorflow.keras.optimizers", "tensorflow.keras.backend"]:
    try:
        __import__(_nombre)
    except ImportError:
        sys.modules[_nombre] = mock.MagicMock()

from tesis_forecast import colab_aislado as ca  # noqa: E402
from tesis_forecast import io_drive, telemetria  # noqa: E402
from tesis_forecast.distribuido import cargar_asignacion, construir_cola  # noqa: E402,F401
from tesis_forecast import ventanas_tools as vt  # noqa: E402
from tesis_forecast.runner import resolve_run  # noqa: E402
from tesis_forecast.validator import validar_resultado  # noqa: E402

PARTES_DRIVE = ("my drive", "mi unidad", "google drive", "googledrive", "/content/drive")


# ---------------------------------------------------------------------------------------------------------
# validaciones
# ---------------------------------------------------------------------------------------------------------

def validar_out(out):
    ruta = os.path.abspath(out)
    base = os.path.basename(ruta.rstrip("\\/"))
    if base == "Pipeline_Resultados_Ventanas":
        raise ValueError("--out no puede llamarse Pipeline_Resultados_Ventanas (es el nombre de las carpetas originales)")
    if "_PC" not in base:
        raise ValueError("--out debe llevar '_PC' en el nombre para no confundirse con resultados de Colab o locales: %s" % ruta)
    bajo = ruta.lower().replace("\\", "/")
    if any(p in bajo for p in PARTES_DRIVE):
        raise ValueError("--out no puede estar dentro de una carpeta de Drive: %s" % ruta)
    return ruta


def verificar_exclusividad(asignacion, ruta_colab):
    """Rechaza la asignacion si alguna configuracion esta tambien asignada a Colab."""
    colab = {(f["ventana"], f["run_name"]) for f in cargar_asignacion(ruta_colab)}
    solapadas = sorted((f["ventana"], f["run_name"]) for f in asignacion if (f["ventana"], f["run_name"]) in colab)
    if solapadas:
        raise ValueError("%d configuraciones estan asignadas a la PC y a Colab: %s ..." % (len(solapadas), solapadas[:3]))


def completa_en(dirs, ventana, run_name):
    for d in dirs or []:
        ruta = os.path.join(d, ventana, run_name)
        if os.path.isdir(ruta) and validar_resultado(ruta).es_completo:
            return d
    return None


# ---------------------------------------------------------------------------------------------------------
# soporte
# ---------------------------------------------------------------------------------------------------------

def ram_libre_gb():
    return telemetria.snapshot(gpu=False)["ram_disponible_gb"]


def esperar_ram(minimo_gb, max_espera_min, sondeo_s=20, registro=None):
    """Espera hasta que la RAM libre sea >= minimo_gb. Devuelve la RAM libre, o None si se agoto la espera."""
    t0 = time.time()
    while True:
        libre = ram_libre_gb()
        if libre >= minimo_gb:
            return libre
        if registro is not None:
            registro.append({"utc": datetime.now().strftime("%H:%M:%S"), "ram_disponible_gb": libre})
        if time.time() - t0 > max_espera_min * 60:
            return None
        time.sleep(sondeo_s)


def prioridad_baja():
    """BELOW_NORMAL: los procesos hijos la heredan (solo Windows; en otros sistemas no hace nada)."""
    if os.name != "nt":
        return False
    import ctypes
    return bool(ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000))


def escribir_estado(ruta, estado):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(estado, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, ruta)


# ---------------------------------------------------------------------------------------------------------
# cola
# ---------------------------------------------------------------------------------------------------------

def ejecutar_cola_pc(cola, *, out, data_dir, python, max_intentos=3, timeout_min=None, ram_min_gb=1.5, ram_espera_min=30,
                     no_duplicar_con=(), limite=None, max_fallos_ram_consecutivos=3, comando_hijo=None, stubs=False,
                     intervalo_telemetria_s=60, sondeo_ram_s=20):
    """Recorre la cola, una configuracion por subproceso. Devuelve (registros, motivo_de_parada | None)."""
    out = validar_out(out)
    io_drive.BASE_DIR_VENTANAS = out
    aud = os.path.join(out, "_auditoria")
    os.makedirs(aud, exist_ok=True)
    ruta_estado = os.path.join(aud, "estado_pc.json")
    ruta_registro = os.path.join(aud, "subprocesos_pc.csv")
    ruta_tiempos = os.path.join(aud, "tiempos_pc.csv")
    stop = os.path.join(out, "STOP")
    tmp_dir = os.path.join(out, "_tmp")
    cola = list(cola if limite is None else cola[:limite])
    estado = {"inicio": datetime.now().isoformat(timespec="seconds"), "total": len(cola), "hechas": 0, "falladas": 0,
              "saltadas": 0, "en_curso": None, "ultima_actualizacion": None, "motivo_parada": None, "pausas_ram": []}
    registros, ram_seguidos, motivo = [], 0, None
    monitor = telemetria.Monitor(os.path.join(aud, "telemetria_pc.csv"), intervalo_s=intervalo_telemetria_s,
                                 etiqueta=lambda: ca.CONTEXTO_ACTUAL["txt"]).iniciar()
    try:
        for i, config in enumerate(cola, 1):
            nombre = resolve_run(config).run_name
            if os.path.exists(stop):
                motivo = "archivo STOP encontrado"
                break
            otra = completa_en(no_duplicar_con, config.ventana, nombre)
            if otra:
                print("  YA COMPLETA en %s, se omite: %s/%s" % (otra, config.ventana, nombre))
                estado["saltadas"] += 1
                continue
            libre = esperar_ram(ram_min_gb, ram_espera_min, sondeo_ram_s, estado["pausas_ram"])
            if libre is None:
                motivo = "RAM libre < %.2f GB durante %d min: no se lanza nada" % (ram_min_gb, ram_espera_min)
                break
            estado.update(en_curso="%s/%s" % (config.ventana, nombre), ram_libre_gb_al_lanzar=libre,
                          ultima_actualizacion=datetime.now().isoformat(timespec="seconds"))
            escribir_estado(ruta_estado, estado)
            print("\n# %d/%d %s/%s (RAM libre %.2f GB)" % (i, len(cola), config.ventana, nombre, libre))
            registro, clase = ca.ejecutar_config_aislada(
                config, data_dir=data_dir, vent_dir=out, sesion="PC", max_intentos=max_intentos,
                timeout_s=None if timeout_min is None else timeout_min * 60, python=python, stubs=stubs,
                allow_growth_gpu=False, tmp_dir=tmp_dir, ruta_registro=ruta_registro, comando_hijo=comando_hijo)
            registros.append(registro)
            vt.guardar_tiempos([registro], ruta_tiempos)
            if clase is None:
                estado["hechas"] += 1
            else:
                estado["falladas"] += 1
            ram_seguidos = ram_seguidos + 1 if clase in ca.CLASES_RAM else 0
            estado.update(en_curso=None, ultima_actualizacion=datetime.now().isoformat(timespec="seconds"))
            escribir_estado(ruta_estado, estado)
            if ram_seguidos >= max_fallos_ram_consecutivos:
                motivo = "%d configuraciones seguidas fallaron por RAM: se detiene la cola" % ram_seguidos
                break
    finally:
        monitor.detener()
        estado.update(en_curso=None, motivo_parada=motivo, fin=datetime.now().isoformat(timespec="seconds"))
        escribir_estado(ruta_estado, estado)
    return registros, motivo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--asignacion", required=True, help="CSV con ventana, nivel, run_name (las configuraciones de la PC)")
    ap.add_argument("--colab-asignado", help="CSV de lo asignado a Colab: si se solapa con la PC, se rechaza")
    ap.add_argument("--no-duplicar-con", nargs="*", default=[], help="carpetas con resultados existentes: lo completo alli se omite")
    ap.add_argument("--out", default=os.path.join(RAIZ, "resultados_locales", "Pipeline_Resultados_Ventanas_PC"))
    ap.add_argument("--data-dir", default=os.path.join(RAIZ, "datos_locales"))
    ap.add_argument("--python", default=sys.executable, help="python del entorno con TensorFlow para los subprocesos hijos")
    ap.add_argument("--entorno", default="colab", choices=["colab", "local"])
    ap.add_argument("--limite", type=int, help="procesar solo las primeras N configuraciones de la cola")
    ap.add_argument("--max-intentos", type=int, default=3)
    ap.add_argument("--timeout-min", type=float, help="tiempo maximo por intento de una configuracion")
    ap.add_argument("--ram-min-gb", type=float, default=1.5)
    ap.add_argument("--ram-espera-min", type=float, default=30)
    ap.add_argument("--hilos", type=int, help="hilos de TensorFlow/OpenMP por proceso hijo (por defecto: los de la biblioteca)")
    ap.add_argument("--prioridad", choices=["baja", "normal"], default="baja")
    ap.add_argument("--stubs-pesados", action="store_true", help="solo pruebas con modelos sin redes")
    ap.add_argument("--listar", action="store_true", help="muestra la cola y sale sin ejecutar nada")
    args = ap.parse_args(argv)

    out = validar_out(args.out)
    io_drive.BASE_DIR_VENTANAS = out
    asignacion = cargar_asignacion(args.asignacion)
    if args.colab_asignado:
        verificar_exclusividad(asignacion, args.colab_asignado)
    cola = construir_cola(asignacion, args.entorno)
    if args.limite:
        cola = cola[:args.limite]
    print("Cola de la PC: %d configuraciones (entorno %s) -> %s" % (len(cola), args.entorno, out))
    for c in cola:
        print("  %s  %s" % (c.ventana, resolve_run(c).run_name))
    if args.listar:
        return 0
    if args.hilos:
        for v in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = str(args.hilos)
    if args.prioridad == "baja":
        print("Prioridad baja:", "aplicada" if prioridad_baja() else "no disponible")
    registros, motivo = ejecutar_cola_pc(
        cola, out=out, data_dir=os.path.abspath(args.data_dir), python=args.python, max_intentos=args.max_intentos,
        timeout_min=args.timeout_min, ram_min_gb=args.ram_min_gb, ram_espera_min=args.ram_espera_min,
        no_duplicar_con=args.no_duplicar_con, stubs=args.stubs_pesados)
    print("\nMotivo de parada:", motivo or "cola terminada")
    return 0 if all(r.status in ("completed", "skipped_ya_completo") for r in registros) else 2


if __name__ == "__main__":
    sys.exit(main())
