# Documentación: Pipeline de Extracción de Variables de Nubosidad desde Cámaras de Cielo

## Índice

1. [Visión general](#visión-general)
2. [Estructura del proyecto](#estructura-del-proyecto)
3. [Flujo de trabajo](#flujo-de-trabajo)
4. [Módulos en detalle](#módulos-en-detalle)
   - [config.py](#configpy)
   - [image_io.py](#image_iopy)
   - [preprocessing.py](#preprocessingpy)
   - [cloud_segmentation.py](#cloud_segmentationpy)
   - [optical_flow.py](#optical_flowpy)
   - [sun_occlusion.py](#sun_occlusionpy)
   - [export.py](#exportpy)
   - [main.py](#mainpy)
5. [Decisiones de diseño](#decisiones-de-diseño)
6. [Limitaciones y trabajo futuro](#limitaciones-y-trabajo-futuro)
7. [Dependencias](#dependencias)
8. [Uso](#uso)

---

## Visión general

Este pipeline procesa imágenes PNG de una cámara de cielo (*sky camera*) tomadas cada 5 segundos (~11 520 imágenes por día) y genera un CSV con una fila por par de fotogramas consecutivos. El objetivo es extraer variables relacionadas con la nubosidad para alimentar un modelo de predicción de irradiancia solar fotovoltaica.

Las variables calculadas son:

| Columna | Descripción |
|---|---|
| `timestamp` | Instante del fotograma actual |
| `cloud_fraction` | Fracción de píxeles de cielo clasificados como nube [0, 1] |
| `occlusion_index` | Índice de oclusión solar ponderado por proximidad al sol [0, 1] |
| `flow_vx` | Desplazamiento medio horizontal de las nubes (píxeles/fotograma) |
| `flow_vy` | Desplazamiento medio vertical de las nubes (píxeles/fotograma) |
| `flow_speed` | Módulo de la velocidad de movimiento de las nubes |
| `flow_direction` | Dirección meteorológica del movimiento (0° = Norte, sentido horario) |
| `confidence` | Puntuación de confianza del flujo óptico [0, 1] |

---

## Estructura del proyecto

```
vectorial-image-analysis/
├── main.py                 # Punto de entrada CLI y bucle de orquestación
├── config.py               # Todos los parámetros configurables
├── image_io.py             # Listado, parseo de timestamps y carga de imágenes
├── preprocessing.py        # Redimensionado, máscara circular y espacios de color
├── cloud_segmentation.py   # Máscara binaria de nubes por umbralización de color
├── optical_flow.py         # Flujo óptico Farneback + correlación de fase
├── sun_occlusion.py        # Posición solar, mapa de pesos gaussiano, índice de oclusión
└── export.py               # Construcción de filas y escritura del CSV
```

---

## Flujo de trabajo

```
Carpeta de imágenes PNG
        │
        ▼
┌───────────────────┐
│   image_io.py     │  Ordena imágenes, extrae timestamps de los nombres de archivo.
│  list_images()    │  Si no hay timestamp en el nombre, asigna tiempos sintéticos
│  assign_timestamps│  a partir de una hora de inicio configurable.
└────────┬──────────┘
         │  Lista de (ruta, datetime) ordenada
         ▼
┌───────────────────────────────────────────────────────┐
│                   main.py (bucle de pares)            │
│                                                       │
│  Para cada par consecutivo (prev, curr):              │
│                                                       │
│  1. load_image()  ──► BGR numpy array                 │
│                                                       │
│  2. preprocessing.preprocess()                        │
│     resize → máscara circular → canales de color      │
│     (RGB, HSV, escala de grises, rb_ratio, norm_r…)   │
│                                                       │
│  3. cloud_segmentation.compute_cloud_mask()           │
│     Votación de 3 criterios de color → máscara binaria│
│     cloud_fraction() → fracción [0, 1]                │
│                                                       │
│  4. optical_flow.compute_farneback_flow()             │
│     → campo de flujo (H, W, 2)                        │
│     compute_cloud_motion() → vx, vy, speed, direction │
│     compute_phase_correlation() → vx_pc, vy_pc        │
│     compute_flow_confidence() → score [0, 1]          │
│                                                       │
│  5. sun_occlusion.get_sun_pixel()  (si hay CSV solar) │
│     build_sun_weight_map() → mapa gaussiano           │
│     compute_occlusion_index() → índice [0, 1]         │
│                                                       │
│  6. export.build_row() → dict                         │
│     acumula en lista de filas                         │
│                                                       │
└───────────────────────────────────────────────────────┘
         │
         ▼
┌───────────────┐
│  export.py    │  Escribe el CSV final con pandas.
│  write_csv()  │
└───────────────┘
         │
         ▼
   cloud_features.csv
```

El bucle es **secuencial**: sólo hay dos imágenes en memoria a la vez, lo que permite procesar días completos (~11 520 imágenes) sin saturar la RAM. Una barra de progreso `tqdm` muestra el avance en tiempo real.

---

## Módulos en detalle

### config.py

Centraliza **todos** los hiperparámetros y rutas en un único fichero. Esto permite ajustar umbrales sin tocar la lógica de ningún módulo.

**Parámetros principales:**

| Parámetro | Valor por defecto | Significado |
|---|---|---|
| `RESIZE_DIM` | 256 | Lado del cuadrado al que se reduce cada imagen |
| `SKY_MASK_MARGIN` | 0.0 | Encogimiento de la máscara circular (0 = círculo inscrito completo) |
| `RB_RATIO_THRESH` | 0.6 | Umbral de ratio R/B para votar como nube |
| `NORM_R_THRESH` | 0.30 | Umbral de rojo normalizado para votar como nube |
| `SAT_THRESH` | 60 | Umbral de saturación HSV por debajo del cual se vota como nube |
| `BRIGHT_THRESH` | 40 | Brillo mínimo (canal V de HSV) para considerar un píxel como cielo/nube |
| `CLOUD_VOTE_MIN` | 2 | Votos mínimos (de 3) para clasificar un píxel como nube |
| `SUN_GAUSSIAN_SIGMA` | 30.0 | Desviación estándar del mapa de pesos solar (en píxeles) |
| `ZENITH_MAX_DEG` | 80.0 | Ángulo zenital máximo de la proyección ojo de pez |
| `PHASE_CORR_ANGLE_THRESH` | 30.0 | Desacuerdo angular máximo (grados) antes de penalizar la confianza |

---

### image_io.py

**Responsabilidad:** descubrir las imágenes, extraer su timestamp y cargarlas de forma segura.

**Funciones principales:**

- `list_images(folder)` — Devuelve todas las PNG de una carpeta, ordenadas por nombre de fichero (orden lexicográfico, estable con nombres derivados de timestamps con relleno de ceros).

- `parse_timestamp(filename)` — Intenta cuatro patrones de expresión regular en orden de especificidad:
  1. `YYYYMMDD_HHMMSS` (más común en cámaras de bajo coste)
  2. `YYYY-MM-DD_HH-MM-SS`
  3. `YYYY-MM-DDTHH:MM:SS` (ISO 8601)
  4. Unix timestamp de 10 dígitos

  Devuelve `None` si ninguno coincide, dejando al caller decidir el fallback.

- `assign_timestamps(entries, start_time, interval_seconds)` — Para las entradas sin timestamp parseado, asigna tiempos sintéticos: `start_time + índice × interval`. La lista resultante siempre está ordenada por tiempo.

- `load_image(path)` — Envuelve `cv2.imread` con manejo de errores. Devuelve `None` y escribe un aviso en `stderr` en lugar de lanzar excepción, permitiendo que el bucle principal continúe.

- `iter_frame_pairs(entries)` — Generador de pares consecutivos `(prev_path, prev_ts, curr_path, curr_ts)`. No carga imágenes; sólo itera la lista de metadatos.

---

### preprocessing.py

**Responsabilidad:** transformar la imagen bruta en un diccionario de arrays listos para el análisis.

**Funciones principales:**

- `resize(img, dim)` — Redimensiona a `dim × dim` con `INTER_AREA`, el interpolador más adecuado para reducción de tamaño (antialiasing natural).

- `build_circular_sky_mask(dim, margin)` — Crea una máscara booleana con forma de disco inscrito en el cuadrado. La cámara ojo de pez proyecta el hemisferio en un círculo; las esquinas de la imagen son físicamente irrelevantes y deben excluirse del análisis.

- `apply_sky_mask(img, mask)` — Pone a cero los píxeles fuera de la máscara circular.

- `compute_channels(bgr)` — Calcula y devuelve en un diccionario:
  - `bgr`, `rgb`, `hsv`, `gray` — representaciones estándar
  - `r`, `g`, `b` — canales individuales uint8
  - `h`, `s`, `v` — canales HSV
  - `rb_ratio` — R / (B + ε): discriminador clásico cielo azul vs. nube blanca
  - `norm_r`, `norm_g`, `norm_b` — RGB normalizado (suma a 1 por píxel), invariante a la iluminación absoluta

- `preprocess(bgr_raw, dim, sky_mask)` — Combina los tres pasos anteriores.

---

### cloud_segmentation.py

**Responsabilidad:** producir una máscara binaria (255 = nube, 0 = cielo/fondo) a partir del diccionario de canales.

**Criterios de color:**

El cielo despejado tiene predominancia de azul (canal B alto, saturación alta en HSV). Las nubes son blancas o grises: el ratio R/B se acerca a 1, el rojo normalizado sube y la saturación cae. Se usan tres criterios independientes y se aplica un sistema de **votación mayoritaria** para reducir el ruido de cualquier canal individualmente:

| Criterio | Condición | Fundamento |
|---|---|---|
| 1 | `rb_ratio > RB_RATIO_THRESH` | Nube = rojo y azul similares |
| 2 | `norm_r > NORM_R_THRESH` | Nube = rojo relativamente alto |
| 3 | `saturation < SAT_THRESH` | Nube = blanco/gris = baja saturación |

Un píxel se clasifica como nube si cumple al menos `CLOUD_VOTE_MIN` (por defecto 2 de 3) criterios **y** supera el umbral mínimo de brillo (excluye píxeles oscuros como sombras u obstrucciones).

`cloud_fraction(mask, sky_mask)` — Calcula la fracción de píxeles de cielo válido clasificados como nube, usando `sky_mask` como denominador.

---

### optical_flow.py

**Responsabilidad:** estimar el movimiento de las nubes entre dos fotogramas consecutivos.

**Flujo Farneback:**

`compute_farneback_flow(prev_gray, curr_gray)` calcula el flujo óptico denso con el algoritmo de Gunnar Farneback (implementado en OpenCV). Devuelve un array `(H, W, 2)` donde cada píxel tiene un vector `(dx, dy)`. Los parámetros (escala piramidal, niveles, tamaño de ventana, etc.) son todos configurables desde `config.py`.

Se eligió Farneback sobre Lucas-Kanade disperso porque:
- Produce un campo denso: se puede calcular el movimiento medio **sólo sobre los píxeles de nube**, descartando movimiento de fondo.
- Es robusto a texturas suaves (nubes homogéneas).
- Está bien optimizado en OpenCV (C++, SIMD), suficientemente rápido a 256px.

`compute_cloud_motion(flow, cloud_mask)` — Promedia el campo de flujo **únicamente sobre los píxeles clasificados como nube**. Devuelve:
- `vx`, `vy` — desplazamiento medio en píxeles/fotograma
- `speed` — módulo euclídeo
- `direction` — rumbo meteorológico (0° = Norte = arriba en imagen, creciente en sentido horario)

Si no hay píxeles de nube, devuelve `(0, 0, 0, 0)` en lugar de lanzar error.

**Correlación de fase (fallback de confianza):**

`compute_phase_correlation(prev_gray, curr_gray)` estima un desplazamiento global usando la correlación de fase en el dominio de la frecuencia, con ventana de Hanning para reducir artefactos de borde.

`compute_flow_confidence(farneback_vec, phase_vec)` — Compara el vector medio de Farneback con el de la correlación de fase. Si los dos métodos apuntan en la misma dirección, la confianza es alta. Si discrepan más de `PHASE_CORR_ANGLE_THRESH` grados, la confianza cae a 0. Si alguno de los dos vectores tiene magnitud casi nula, se devuelve 0.5 (confianza neutra, movimiento no determinable).

---

### sun_occlusion.py

**Responsabilidad:** calcular un índice de oclusión solar ponderado por la proximidad al disco solar.

**Motivación:** la irradiancia directa (DNI) cae bruscamente cuando una nube cubre el sol, aunque la fracción total de nube sea moderada. El `cloud_fraction` global no captura esto; el `occlusion_index` sí.

**Funciones principales:**

- `load_solar_positions(csv_path)` — Carga un CSV con columnas `timestamp`, `azimuth`, `zenith` y lo indexa por tiempo para búsquedas rápidas.

- `get_sun_pixel(timestamp, solar_df, img_dim, zenith_max_deg)` — Convierte azimut y cenit solares a coordenadas de píxel usando una **proyección equidistante ojo de pez** como placeholder:

  ```
  r_px = (zenith_deg / zenith_max_deg) * (dim / 2)
  px   = centro + r_px * sin(azimut)
  py   = centro - r_px * cos(azimut)
  ```

  Devuelve `None` si el sol está por debajo del horizonte o fuera del campo de visión útil. **Esta proyección es un placeholder**: debe sustituirse por una LUT de calibración real una vez que se conozcan los intrínsecos de la cámara y su orientación.

- `build_sun_weight_map(sun_px, img_dim, sigma)` — Genera un mapa de pesos gaussiano centrado en la posición del sol. Los píxeles cerca del sol tienen peso próximo a 1; los lejanos, próximo a 0. Si `sun_px` es `None` (sol no visible o no disponible), devuelve un mapa uniforme de unos, haciendo que `occlusion_index` = `cloud_fraction`.

- `compute_occlusion_index(cloud_mask, weight_map, sky_mask)` — Calcula:

  ```
  occlusion_index = sum(weight[píxeles de nube]) / sum(weight[píxeles de cielo])
  ```

---

### export.py

**Responsabilidad:** construir filas de resultado y escribir el CSV final.

- `build_row(...)` — Crea un dict con todas las columnas de salida. Los valores flotantes se redondean para evitar precisión excesiva en el CSV.

- `write_csv(rows, output_path)` — Usa pandas para escribir el CSV. Siempre crea el directorio padre si no existe. Si la lista de filas está vacía, escribe igualmente el fichero con la cabecera, lo que evita errores silenciosos en pipelines posteriores.

---

### main.py

**Responsabilidad:** orquestación completa, interfaz de línea de comandos y manejo de errores global.

**CLI (`argparse`):**

| Argumento | Descripción |
|---|---|
| `--images` / `-i` | Carpeta con los PNG |
| `--output` / `-o` | Ruta del CSV de salida |
| `--solar-csv` | CSV opcional con posiciones solares |
| `--start-time` | Datetime ISO de inicio para timestamps sintéticos |
| `--resize` | Dimensión del cuadrado redimensionado |
| `--interval` | Segundos entre fotogramas (para timestamps sintéticos) |

**Bucle principal:**

1. Descubrir y asignar timestamps.
2. Construir la máscara circular una sola vez (reutilizada en cada par).
3. Iterar pares con `tqdm`.
4. Para cada par: cargar → preprocesar → segmentar → flujo → oclusión → acumular fila.
5. Cualquier excepción en el bloque de un par se captura, se imprime un aviso y se continúa con el siguiente par. Esto hace el pipeline **robusto a imágenes corruptas o faltantes sin interrumpir el procesado de todo el día**.
6. Escribir el CSV al finalizar.

---

## Decisiones de diseño

### 1. Procesado secuencial de pares, sin acumular imágenes en memoria

Con ~11 520 imágenes de resolución completa por día, cargar todo en RAM sería impracticable. El bucle carga exactamente dos imágenes a la vez, procesa el par y descarta los arrays antes de pasar al siguiente. La lista de metadatos (rutas + timestamps) sí se mantiene en memoria, pero ocupa bytes despreciables.

### 2. Redimensionado a 256×256 como tamaño de trabajo

Reducir a 256px tiene tres ventajas:
- **Velocidad:** el flujo Farneback escala cuadráticamente con el área. 256px vs. una imagen típica de 1280px supone ~25× menos píxeles.
- **Suavizado:** la interpolación `INTER_AREA` actúa como filtro antialiasing, reduciendo ruido de alta frecuencia que confundiría al segmentador de color.
- **Consistencia:** independiza el pipeline del tamaño original de la cámara.

El parámetro `--resize` permite ajustarlo sin tocar el código.

### 3. Segmentación por votación de color, sin ML en la primera versión

El segmentador ML basado en Random Forest o U-Net requiere datos etiquetados que aún no están disponibles. La umbralización de color (ratio R/B, rojo normalizado, saturación HSV) es:
- **Interpretable**: cada umbral tiene significado físico claro.
- **Sin entrenamiento**: funciona desde el primer día con cualquier cámara.
- **Ajustable**: todos los umbrales están en `config.py`.

El esquema de **votación mayoritaria** (2 de 3 criterios) reduce falsos positivos con respecto a aplicar un único umbral.

### 4. Flujo óptico denso sobre píxeles de nube (no sobre toda la imagen)

Promediar el flujo sobre **sólo los píxeles de nube** elimina el sesgo que introduciría el movimiento aparente del suelo, estructuras o artefactos de compresión JPEG en las esquinas de la imagen. Si no hay nubes, se devuelven ceros en lugar de un vector de flujo sin sentido físico.

### 5. Correlación de fase como verificador de confianza, no como estimador principal

La correlación de fase estima un desplazamiento global único (toda la imagen). Es adecuada para detectar movimientos rígidos de cuerpo entero pero no para movimientos locales de nubes frente a un fondo estático. Se usa exclusivamente para **validar** el resultado de Farneback: si ambos métodos apuntan en direcciones similares, la confianza es alta; si discrepan, algo inusual ocurre (cambio de iluminación brusco, imagen corrupta, niebla densa) y la confianza se reduce.

### 6. Proyección ojo de pez equidistante como placeholder

La calibración geométrica real de una cámara ojo de pez requiere un proceso de calibración con un patrón conocido o con observaciones del sol/luna. Sin esta calibración, la posición del sol en píxeles es sólo una aproximación. Se marcó explícitamente como `# PLACEHOLDER` en el código para que el punto de mejora sea fácil de encontrar. Mientras tanto, el índice de oclusión sigue siendo útil: en ausencia de CSV solar, cae al `cloud_fraction` global.

### 7. Tolerancia a errores por diseño

Cada imagen se carga con manejo de excepciones; cada par de fotogramas se procesa dentro de un `try/except` que imprime un aviso y continúa. Esto garantiza que una imagen corrupta, un fichero vacío o un error numérico puntual no aborten el procesado de miles de fotogramas restantes.

---

## Limitaciones y trabajo futuro

| Limitación | Mejora propuesta |
|---|---|
| Proyección ojo de pez sin calibrar | Calibrar con `cv2.fisheye` y observaciones solares; sustituir `get_sun_pixel()` por LUT |
| Segmentación solo por color | Añadir modelo pixel-wise (Random Forest o U-Net ligera) una vez haya máscaras etiquetadas |
| Sin persistencia de nubes entre días | Añadir identificador de día al nombre del fichero de salida; reiniciar estado entre días |
| Flujo en coordenadas de píxel | Convertir a velocidad angular (°/s) tras calibrar la proyección |
| Sin procesado paralelo | Añadir `--workers N` con `multiprocessing.Pool` o `concurrent.futures` para múltiples núcleos |
| Posición solar externa necesaria | Integrar `pvlib` para calcular azimut/cenit a partir de latitud, longitud y timestamp |

---

## Dependencias

```txt
opencv-python
numpy
pandas
tqdm
```

Instalar con:

```bash
pip install opencv-python numpy pandas tqdm
```

---

## Uso

```bash
# Uso mínimo
python3 main.py --images /ruta/a/imagenes --output cloud_features.csv

# Con posiciones solares para índice de oclusión ponderado
python3 main.py --images /ruta/a/imagenes \
                --output cloud_features.csv \
                --solar-csv solar_positions.csv

# Redimensionar a 128px para mayor velocidad
python3 main.py --images /ruta/a/imagenes \
                --output cloud_features.csv \
                --resize 128

# Con hora de inicio explícita (si los nombres de fichero no contienen timestamp)
python3 main.py --images /ruta/a/imagenes \
                --output cloud_features.csv \
                --start-time "2025-04-03 08:00:00"
```

**Formato esperado del CSV solar (`--solar-csv`):**

```csv
timestamp,azimuth,zenith
2025-04-03 08:00:00,95.3,72.1
2025-04-03 08:05:00,96.1,71.4
...
```

**Ejemplo de salida (`cloud_features.csv`):**

```csv
timestamp,cloud_fraction,occlusion_index,flow_vx,flow_vy,flow_speed,flow_direction,confidence
2025-04-03 10:08:05,0.312400,0.451200,1.2340,-0.8710,1.5103,125.23,0.8750
2025-04-03 10:08:10,0.318100,0.463000,1.1980,-0.9020,1.5007,127.01,0.8920
...
```
