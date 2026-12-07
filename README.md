# Pronóstico de la demanda eléctrica horaria por región de México: código y resultados verificables

Material complementario de la tesis de maestría **«Series de Tiempo para la predicción de Consumo Eléctrico»**
(Carlos Augusto Torres Ramos, Maestría en Investigación en Ciencia de Datos, Facultad de Ciencias Físico Matemáticas, BUAP).

El estudio compara **13 modelos** (referencia, estadísticos, aprendizaje automático, aprendizaje profundo e híbridos con STL) para
pronosticar **168 horas** de demanda eléctrica en **ocho regiones** del Sistema Eléctrico Nacional, en **cuatro semanas de prueba
consecutivas** (26 de abril al 23 de mayo de 2026). Todos los modelos entrenan con las mismas **3 600 horas** anteriores a cada semana.

- **Comparación principal:** 2 048 pronósticos de una semana. Cinco modelos usan solo la demanda; ocho se ejecutan en diez
  configuraciones de variables exógenas (temperatura, IGAE, generación, importación y exportación).
- **Experimento de búsqueda de hiperparámetros:** las cinco redes con 30 intentos de Optuna (160 pronósticos).

Este repositorio contiene el código de los modelos, las configuraciones y los hiperparámetros, las métricas, las predicciones de las
semanas de prueba y los programas que regeneran las tablas y las figuras del Capítulo 6. **No redistribuye datos de terceros**
(CENACE, INEGI, CONAGUA-SMN), tampoco los valores reales de demanda ni las predicciones del modelo Naive (repiten un dato de CENACE):
[`docs/DATOS.md`](docs/DATOS.md) indica de dónde obtenerlos.

## Dos rutas

| Ruta | Qué hace | Requiere | Entrena modelos |
|---|---|---|---|
| **A. Verificación desde resultados guardados** | Regenera las tablas y figuras del Capítulo 6; con los valores reales, además recalcula las métricas desde las predicciones | Python (`requirements-verificacion.txt`) | No |
| **B. Repetición de los experimentos** | Vuelve a ejecutar las corridas | Datos procesados, entornos de PC y Colab, horas de cómputo | Sí |

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements-verificacion.txt
python scripts/verificar_resultados.py
```

Antes de repetir experimentos lea [`REPRODUCIBILIDAD.md`](REPRODUCIBILIDAD.md). Los comandos están en [`docs/EJECUCION.md`](docs/EJECUCION.md).

## Estructura

```
src/tesis_forecast/    modelos (models/), datos, ventanas, métricas y ejecución
scripts/               ejecución, consolidación, tablas y figuras del Capítulo 6, verificación
notebooks/             cuadernos de Colab: run_v2, run_t30 y run_ventanas (ejecución previa)
tests/                 pruebas automatizadas
docs/                  datos, ejecución y plan de corridas de Colab
results/               configuraciones, hiperparámetros, métricas, predicciones y referencia de la tesis
```

| Archivo de `results/` | Contenido |
|---|---|
| `consolidado/metricas_largas_v2.csv` | 2 048 filas: semana, modelo, variables, región y las cuatro métricas |
| `predicciones_prueba.csv.gz` | predicciones horarias de la comparación principal (sin Naive) |
| `configuracion_corridas.csv`, `hiperparametros_por_corrida.csv.gz`, `trials_optuna.csv.gz` | configuración, hiperparámetros elegidos e intentos de búsqueda |
| `t30/` | lo mismo para el experimento de 30 intentos |
| `referencia_tesis/` | tablas y figuras tal como aparecen en la tesis |
| `ambiente/` | versiones de las bibliotecas |

## Licencia y cita

Código bajo licencia MIT (`LICENSE`). Resultados y documentación bajo CC BY 4.0 (`LICENSE-RESULTADOS.md`), que no se aplica a datos
de terceros. Para citar este material use [`CITATION.cff`](CITATION.cff).
