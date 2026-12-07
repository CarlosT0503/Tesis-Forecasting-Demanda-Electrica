# Guía de ejecución

## Semanas de prueba

S1: 26 de abril al 2 de mayo; S2: 3 al 9 de mayo; S3: 10 al 16 de mayo; S4: 17 al 23 de mayo de 2026 (168 horas cada una).

## Ruta A: verificación sin entrenar

```bash
pip install -r requirements-verificacion.txt
python scripts/verificar_resultados.py
```

Verificación completa (requiere los valores reales, ver [`DATOS.md`](DATOS.md), sección 6):

```bash
python scripts/extraer_valores_reales.py --data-dir datos_locales_v2 --salida valores_reales_prueba.csv.gz
python scripts/verificar_resultados.py --reales valores_reales_prueba.csv.gz
```

## Ruta B: repetir los experimentos

Requiere los archivos de datos descritos en [`DATOS.md`](DATOS.md) en `datos_locales_v2/`. No se distribuyen con el repositorio.

### PC

```bash
pip install -r requirements-pc.txt
python scripts/run_local_estadisticos.py --help       # modelos de referencia, AR y AR sobre residuo STL
python scripts/cola_local_v2.py --help                # SARIMAX, XGBoost y LightGBM
```

### Colab

Las sesiones del estudio usaron GPU T4 o solo CPU, según la disponibilidad (registro en `results/ambiente/`).

- `notebooks/run_v2.ipynb`: redes de la comparación principal. El reparto entre sesiones está en `docs/asignacion_v2/`.
- `notebooks/run_t30.ipynb`: experimento de 30 intentos (`docs/asignacion_t30/`).

En la primera celda ajuste la ruta de sus datos en Drive. Las corridas son reanudables: si la sesión se corta, repita las celdas y
continúa desde la última región guardada.

### Ejecución previa

`notebooks/run_ventanas.ipynb` es el cuaderno de la ejecución anterior de la que provienen los resultados marcados como `ejecucion_previa`
(véase [`../REPRODUCIBILIDAD.md`](../REPRODUCIBILIDAD.md), sección 3). Sus datos se comprueban con `datos_locales_MD5SUMS.txt`.

## Pruebas automatizadas

```bash
python scripts/ejecutar_pruebas.py
```

No entrenan modelos reales. Algunas requieren TensorFlow (`requirements-colab.txt`).
