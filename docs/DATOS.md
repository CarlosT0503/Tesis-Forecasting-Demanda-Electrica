# Datos: fuentes, preparación, verificación y condiciones de uso

Este repositorio **no redistribuye las series originales**. Documenta de dónde provienen, cómo deben estar organizadas para la Ruta B y cómo
comprobar que se dispone de los mismos archivos que usó el estudio.

## 1. Fuentes

| Variable | Fuente | Resolución |
|---|---|---|
| Demanda eléctrica (variable pronosticada): *Estimación de Demanda por Balance* | CENACE, Sistema de Información del Mercado, reportes diarios «Estimación de la Demanda Real» (https://www.cenace.gob.mx/Paginas/SIM/Reportes/EstimacionDemandaReal.aspx) | horaria, por región |
| Generación, importación y exportación | CENACE, los mismos reportes | horaria, por región |
| Índice Global de Actividad Económica (IGAE) y sus componentes primario, secundario y terciario | INEGI, Sistema de Cuentas Nacionales de México, año base 2018 (https://www.inegi.org.mx/app/tabulados/default.aspx?cno=1&idrt=3251&in=2&opc=p&pr=10&tp=20&vr=1&wr=1) | mensual, nacional |
| Temperatura media | CONAGUA, Servicio Meteorológico Nacional, «Temperatura Media por Entidad Federativa y Nacional» (fila «Nacional») | mensual, nacional |

Regiones: Baja California (BCA), Central (CEN), Noreste (NES), Noroeste (NOR), Norte (NTE), Occidental (OCC), Oriental (ORI) y Peninsular (PEN).
Cada serie horaria abarca del 1 de enero de 2019 al 23 de mayo de 2026 (64 800 registros; 64 799 en BCA). Las semanas de prueba usan la
versión de liquidación 0 de CENACE, de carácter preliminar.

## 2. Archivos esperados por la Ruta B

Los 34 archivos siguientes deben estar en una carpeta `datos_locales_v2/` en la raíz del repositorio (o indicarse con `--data-dir`):

```
IGAE_2.xlsx
Temperaturas promedio.csv
{REGION}_long.csv   {REGION}_GEN.csv   {REGION}_IMP.csv   {REGION}_EXP.csv      (para cada una de las 8 regiones)
```

El esquema columna por columna está en [`DATOS_REQUERIDOS.md`](DATOS_REQUERIDOS.md). `datos_locales_v2_MD5SUMS.txt` contiene la suma MD5
de cada archivo usado en el estudio:

```bash
cd datos_locales_v2
md5sum -c ../docs/datos_locales_v2_MD5SUMS.txt        # en Windows: certutil -hashfile <archivo> MD5
```

## 3. Preparación de los datos

- El código que lee los archivos, alinea las variables exógenas con la demanda, construye las ventanas y evita usar información posterior
  al inicio de cada semana de prueba está en `src/tesis_forecast/`.
- `scripts/generar_imp_exp_v2.py` construye los archivos de importación y exportación desde los reportes de CENACE.
- El procedimiento que generó los archivos de demanda y de generación por región no se conserva como código.
  `scripts/verificar_procedencia_series.py` comprueba sobre una muestra que coinciden con los reportes.

## 4. Cómo entran las variables

- Temperatura e IGAE son series nacionales mensuales; cada hora usa el valor observado de su mes (temperatura hasta mayo de 2026; IGAE
  descargado en noviembre de 2026, con datos hasta septiembre).
- Generación, importación y exportación son horarias por región. En el horizonte no se conocen y se sustituyen por valores de semanas
  anteriores (ver la tesis, Sección 5.2).
- Importación y exportación solo tienen flujo en Baja California, Noreste y Oriental (ambas) y Peninsular (exportación).
- La variable pronosticada es una estimación de demanda por balance; las semanas de prueba usan la liquidación 0, preliminar.

## 5. Condiciones de redistribución (revisión del 29/10/2026)

| Fuente | Condición encontrada | Decisión |
|---|---|---|
| INEGI | «Términos de Libre Uso de la Información del INEGI»: uso libre citando la fuente; no presentar el producto como oficial del INEGI (https://www.inegi.org.mx/inegi/terminos.html) | No se incluyen los archivos; podrían redistribuirse citando la fuente |
| CENACE | No se encontró una licencia o términos de reutilización del portal del Sistema de Información del Mercado | No se incluyen las series ni los valores reales de demanda de las semanas de prueba (ni siquiera como extracto). Se publican solo huellas SHA-256 (véase la sección 6) |
| CONAGUA-SMN | No se encontró una licencia oficial de reutilización para la temperatura media | No se incluyen los archivos |
| SENER (SIE) | No verificada (solo se usó en el contexto descriptivo de la tesis) | No se incluye |

Quien necesite los datos debe obtenerlos de las fuentes oficiales citadas arriba y respetar sus términos de uso.

## 6. Valores reales de las semanas de prueba (para la verificación completa)

La verificación completa de la Ruta A recalcula las métricas de los 2 048 pronósticos (y los 160 del experimento de 30 intentos) desde las predicciones publicadas y los valores reales de demanda de las cuatro semanas de prueba
(8 regiones × 5 semanas × 168 horas = 6 720 valores: las cuatro de prueba y la anterior a S1). Esos valores son datos de CENACE y **no se incluyen**. Para obtenerlos:

1. Descargue de CENACE los reportes «Estimación de la Demanda Real» (enlace de la sección 1) y organícelos en los archivos `{REGION}_long.csv` descritos en
   [`DATOS_REQUERIDOS.md`](DATOS_REQUERIDOS.md). **El procedimiento original que hizo esa transformación no está disponible como código** (sección 3); deberá rehacerlo y
   comprobar el resultado. Las semanas de prueba usan la versión de liquidación 0 (preliminar), que puede haber sido sustituida por versiones posteriores en el portal.
2. Genere el archivo de valores reales:
   `python scripts/extraer_valores_reales.py --data-dir datos_locales_v2 --salida valores_reales_prueba.csv.gz`
   (columnas `ventana`, `region`, `fecha`, `real`; la demanda es la columna «Estimacion de Demanda por Balance (MWh)» y la hora `Hora` corresponde a `fecha + (Hora − 1)` horas).
3. Ejecute `python scripts/verificar_resultados.py --reales valores_reales_prueba.csv.gz`. El script compara primero cada una de las 40 series (32 de semana × región y 8 de la semana anterior a S1) con las huellas
   SHA-256 de [`huellas_valores_reales.csv`](huellas_valores_reales.csv) y se detiene si alguna difiere, por ejemplo porque el portal ya publicó una versión de liquidación distinta.

Las huellas son códigos de verificación de 64 caracteres: permiten confirmar que dos series son idénticas, pero no reconstruir los valores.

**Predicciones del modelo Naive.** El pronóstico del modelo Naive es una línea constante: repite la última hora observada antes de cada semana de prueba, es decir, un dato de CENACE.
Por eso **las predicciones del modelo Naive no se publican** en `results/predicciones_prueba.csv.gz` ; el resto de las predicciones sí se publica.
Con los valores reales de este apartado (que incluyen la semana anterior a S1, ventana `PREVIA`) el script de verificación **reconstruye exactamente** esas predicciones y recalcula sus métricas.
Sin esos valores, las métricas del Naive solo pueden compararse con la tabla publicada, no recalcularse.
