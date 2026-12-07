"""
Cola local de la campana V2: SARIMAX, XGBoost y LightGBM
en la PC. Las redes neuronales se corren en Colab (notebooks/run_v2.ipynb).

    python scripts/cola_local_v2.py                 # 4 procesos a la vez
    python scripts/cola_local_v2.py --max-workers 3

Cada trabajo = UNA configuracion (modelo x paso x semana), ejecutada en su propio subproceso con
scripts/run_config_aislada.py (un hilo de BLAS por proceso). Lo completo se salta y lo parcial se
reanuda region por region (checkpoint): se puede detener y volver a lanzar sin perder nada.

Orden: mientras queden arboles (XGBoost/LightGBM, rapidos) un proceso se reserva para ellos y el
resto corre SARIMAX; despues todos los procesos corren SARIMAX.

Protecciones: no lanza trabajos nuevos con RAM libre < --min-ram-gb, ni con bateria por debajo de
--min-bateria % sin corriente. Mantiene la PC despierta mientras trabaja (no cambia ajustes de energia).

Estado en vivo: resultados_locales/cola_v2/estado.json y supervisor.log
Avance por modelo: python scripts/estado_v2.py
Detener: cerrar la ventana o terminar el proceso (lo guardado no se pierde).
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes
from dataclasses import asdict
from datetime import datetime

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(RAIZ, "src"))

# El supervisor solo planea y valida: no entrena nada, asi que no carga TensorFlow (runner.py
# importa todos los modelos). Los subprocesos tampoco lo cargan (--sin-tensorflow).
from unittest import mock  # noqa: E402

for _n in ["tensorflow", "tensorflow.keras", "tensorflow.keras.models", "tensorflow.keras.layers",
           "tensorflow.keras.callbacks", "tensorflow.keras.optimizers", "tensorflow.keras.backend"]:
    sys.modules[_n] = mock.MagicMock()

from tesis_forecast import io_drive, ventanas_tools as vt  # noqa: E402
from tesis_forecast.runner import resolve_run  # noqa: E402
from tesis_forecast.validator import validar_resultado  # noqa: E402

BASE = os.path.join(RAIZ, "resultados_locales", "Pipeline_Resultados_V2")
DATOS = os.path.join(RAIZ, "datos_locales_v2")
DIR_COLA = os.path.join(RAIZ, "resultados_locales", "cola_v2")
VENTANAS = ["S1", "S2", "S3", "S4"]
MODELOS = ["xgboost", "lightgbm", "sarimax"]
ARBOLES = {"xgboost", "lightgbm"}
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class _PowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]


def ram_libre_gb():
    s = _MemStatus()
    s.dwLength = ctypes.sizeof(_MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPhys / 1024 ** 3


def energia():
    p = _PowerStatus()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return p.ACLineStatus == 1, int(min(p.BatteryLifePercent, 100))


def log(msg):
    linea = datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "  " + msg
    print(linea, flush=True)
    with open(os.path.join(DIR_COLA, "supervisor.log"), "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def construir_trabajos(modelos, ventanas):
    """[(clave, config)] en orden de prioridad: arboles primero, luego SARIMAX; semana por semana."""
    trabajos = []
    for grupo in (ARBOLES, {"sarimax"}):
        for v in ventanas:
            for c in vt.construir_configs_v2(v, [m for m in modelos if m in grupo]):
                trabajos.append(("%s/%s" % (v, resolve_run(c).run_name), c))
    return trabajos


def completo(config):
    run_dir = resolve_run(config).run_dir
    return os.path.isdir(run_dir) and validar_resultado(run_dir).es_completo


def lanzar(py, clave, config):
    nombre = clave.replace("/", "__")
    cfg_json = os.path.join(DIR_COLA, "cfg", nombre + ".json")
    res_json = os.path.join(DIR_COLA, "cfg", nombre + ".resultado.json")
    with open(cfg_json, "w", encoding="utf-8") as f:
        json.dump(asdict(config), f)
    env = dict(os.environ)
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    out = open(os.path.join(DIR_COLA, "logs", nombre + ".log"), "a", encoding="utf-8")
    cmd = [py, os.path.join(RAIZ, "scripts", "run_config_aislada.py"), "--config-json", cfg_json,
           "--resultado", res_json, "--data-dir", DATOS, "--base-ventanas", BASE, "--sin-tensorflow"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(cmd, cwd=RAIZ, stdout=out, stderr=subprocess.STDOUT, env=env, creationflags=flags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--min-ram-gb", type=float, default=1.0)
    ap.add_argument("--min-bateria", type=int, default=30)
    ap.add_argument("--modelos", nargs="+", default=MODELOS, choices=MODELOS)
    ap.add_argument("--ventanas", nargs="+", default=VENTANAS, choices=VENTANAS)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    io_drive.BASE_DIR_VENTANAS = BASE
    for d in (DIR_COLA, os.path.join(DIR_COLA, "cfg"), os.path.join(DIR_COLA, "logs"), BASE):
        os.makedirs(d, exist_ok=True)

    pid_file = os.path.join(DIR_COLA, "supervisor.pid")
    if os.path.exists(pid_file):
        try:
            viejo = int(open(pid_file).read().strip())
            if str(viejo) in subprocess.run(["tasklist", "/FI", "PID eq %d" % viejo], capture_output=True, text=True).stdout:
                print("Ya hay una cola V2 activa (PID %d). Salgo." % viejo)
                return 1
        except (OSError, ValueError):
            pass
    with open(pid_file, "w") as f:
        f.write(str(os.getpid()))

    trabajos = construir_trabajos(args.modelos, args.ventanas)
    hechos, en_curso, fallos = set(), {}, {}
    log("Cola V2 iniciada (PID %d): %d configuraciones, max %d procesos, datos %s" % (
        os.getpid(), len(trabajos), args.max_workers, DATOS))

    try:
        while True:
            for clave in list(en_curso):
                p, t0, config = en_curso[clave]
                rc = p.poll()
                if rc is None:
                    continue
                del en_curso[clave]
                dur = (time.time() - t0) / 60
                if rc == 0 or completo(config):
                    hechos.add(clave)
                    log("TERMINADO %s (%.1f min)" % (clave, dur))
                else:
                    fallos[clave] = fallos.get(clave, 0) + 1
                    log("FALLO rc=%s %s (%.1f min), intento %d/3" % (rc, clave, dur, fallos[clave]))
                    if fallos[clave] >= 3:
                        hechos.add(clave)
                        log("ABANDONADO %s tras 3 intentos (relanzar la cola lo reintenta)" % clave)

            ram = ram_libre_gb()
            ac, bat = energia()
            sano, motivo = True, ""
            if ram < args.min_ram_gb:
                sano, motivo = False, "RAM libre %.1f GB < %.1f" % (ram, args.min_ram_gb)
            elif not ac and bat < args.min_bateria:
                sano, motivo = False, "bateria %d%% sin corriente" % bat
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if sano else 0))

            quedan_arboles = any(c.modelo in ARBOLES and k not in hechos for k, c in trabajos)
            while sano and len(en_curso) < args.max_workers:
                n_sar = sum(1 for _, _, c in en_curso.values() if c.modelo == "sarimax")
                tope_sar = args.max_workers - 1 if quedan_arboles else args.max_workers
                elegido = None
                for clave, config in trabajos:
                    if clave in hechos or clave in en_curso:
                        continue
                    if config.modelo == "sarimax" and n_sar >= tope_sar:
                        continue
                    if completo(config):
                        hechos.add(clave)
                        continue
                    elegido = (clave, config)
                    break
                if elegido is None:
                    break
                clave, config = elegido
                en_curso[clave] = (lanzar(args.python, clave, config), time.time(), config)
                log("LANZADO %s (procesos=%d, RAM libre %.1f GB)" % (clave, len(en_curso), ram_libre_gb()))
                time.sleep(15)  # escalonar arranques

            estado = {
                "actualizado": datetime.now().isoformat(timespec="seconds"),
                "en_curso": {k: round((time.time() - v[1]) / 60, 1) for k, v in en_curso.items()},
                "terminadas": len(hechos), "total": len(trabajos),
                "ram_libre_gb": round(ram, 2), "en_corriente": ac, "bateria_pct": bat,
                "pausado_por": None if sano else motivo,
            }
            with open(os.path.join(DIR_COLA, "estado.json"), "w", encoding="utf-8") as f:
                json.dump(estado, f, indent=1, ensure_ascii=False)

            if not en_curso and all(k in hechos for k, _ in trabajos):
                log("COLA V2 COMPLETA")
                break
            if not en_curso and not sano:
                log("En pausa: %s" % motivo)
            time.sleep(30)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        try:
            os.remove(pid_file)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
