# Esquema de los archivos de datos

Archivos que lee la Ruta B desde la carpeta de datos (`datos_locales_v2/`). Los datos no se distribuyen (véase [`DATOS.md`](DATOS.md)).

## Series nacionales

### `IGAE_2.xlsx`

- Se lee la primera hoja.
- Cada serie mensual ocupa una fila (posiciones contadas desde 0, como las ve pandas): `6` IGAE total, `7` actividades primarias,
  `10` secundarias, `15` terciarias.
- Se descartan las primeras 118 columnas y la última (ver `src/tesis_forecast/data/loaders.py`). La lectura es por posición: si INEGI cambia
  el formato del tabulado, hay que revisar estos índices.

### `Temperaturas promedio.csv`

- Se ignoran las dos primeras líneas.
- La primera fila de datos es la serie mensual nacional; su primera columna es la etiqueta.

## Series por región (BCA, CEN, NES, NOR, NTE, OCC, ORI, PEN)

### `{REGION}_long.csv`

Columnas con estos nombres exactos: `fecha`, `Hora` (1 a 24) y `Estimacion de Demanda por Balance (MWh)`, la variable pronosticada.

### `{REGION}_GEN.csv`, `{REGION}_IMP.csv`, `{REGION}_EXP.csv`

Generación, importación y exportación. Columnas `fecha`, `hora` (1 a 24 o 0 a 23) y `valor`; no distinguen mayúsculas.

## Total

34 archivos: `IGAE_2.xlsx`, `Temperaturas promedio.csv` y cuatro por cada una de las ocho regiones.
