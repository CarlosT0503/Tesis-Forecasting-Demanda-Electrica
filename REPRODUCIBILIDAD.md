# Reproducibilidad

## 1. Ruta A: verificación sin entrenar

`python scripts/verificar_resultados.py` comprueba la cobertura, regenera las 10 tablas y las 6 figuras del Capítulo 6 y las compara con
las de la tesis. Con `--reales` (ver [`docs/DATOS.md`](docs/DATOS.md), sección 6) recalcula además MAE, RMSE, MAPE y sMAPE desde las
predicciones publicadas; las del modelo Naive se reconstruyen desde esos valores. Las figuras se comparan píxel a píxel solo si se usa
la misma versión de matplotlib que en la tesis.

## 2. Ruta B: qué esperar al repetir

| Modelo | Qué esperar |
|---|---|
| Naive, Naive con tendencia, Naive con tendencia y estacionalidad | Mismos números: no tienen aleatoriedad. |
| AR, AR sobre residuo STL | Mismos números con **statsmodels 0.14**; usan un argumento que la versión 0.15 eliminó. |
| SARIMAX | Determinista; la optimización numérica puede diferir en los últimos decimales entre equipos. |
| XGBoost, LightGBM | Semilla 42; los resultados dependen de las versiones y del equipo. |
| Redes neuronales | **No** se obtienen cifras idénticas: el entrenamiento de TensorFlow no es determinista entre ejecuciones ni entre hardware. |

**Semillas.** El entrenamiento usa la semilla 42. En la comparación principal, la búsqueda de Optuna de XGBoost, LightGBM y la LSTM
directa también tiene semilla 42; la de la FCNN, la FCNN sobre residuo STL, la LSTM sobre residuo STL y el Ensemble STL no la fijaba. En el experimento de 30
intentos la búsqueda tiene semilla en todas las redes. El código publicado fija la semilla de búsqueda en todos los casos.

## 3. Procedencia de las corridas

- `results/configuracion_corridas.csv` guarda, por corrida, sus variables, horas de entrenamiento, intentos, semilla y fecha. La columna
  `commit_desarrollo` identifica la versión del repositorio de desarrollo, que no se publica.
- Los resultados de los cinco modelos sin variables exógenas y de la configuración «generación» de la FCNN, la FCNN sobre residuo STL, la
  LSTM sobre residuo STL y el Ensemble STL provienen de una ejecución anterior con las mismas semanas, las mismas 3 600 horas y los mismos
  datos de demanda y generación (columna `origen` de las métricas: `ejecucion_previa`).
- La comparación principal usó dos entornos: PC (referencia, AR, SARIMAX, XGBoost, LightGBM) y Google Colab (redes). Versiones en
  `results/ambiente/`.

## 4. No comprobado

- La Ruta B no se ha ejecutado de principio a fin desde este repositorio.
- La verificación completa se probó con valores extraídos de los archivos procesados del estudio, no con una descarga nueva de CENACE.
- El procedimiento que convirtió los reportes de CENACE en los archivos de demanda y generación por región no se conserva como código.
