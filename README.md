# Sky Camera Cloud Analysis

Este proyecto implementa un pipeline de procesamiento de imágenes para la extracción de variables de nubosidad y movimiento de nubes a partir de fotografías tomadas por una cámara de cielo (*sky camera*) de tipo ojo de pez (*fisheye*). Su objetivo final es generar datos estructurados que puedan alimentar modelos de predicción de irradiancia solar y energía fotovoltaica.

## Características Principales

- **Procesamiento de imágenes eficiente**: Diseñado para procesar lotes masivos de imágenes de forma secuencial sin colapsar la memoria RAM.
- **Segmentación robusta de nubes**: Método basado en la votación mayoritaria de tres criterios físicos e interpretables (canal rojo normalizado, contraste rojo-azul y saturación de color en el espacio HSV).
- **Cálculo de flujo óptico**: Estimación de la velocidad y dirección del movimiento de las nubes entre fotogramas consecutivos utilizando el algoritmo continuo de Farneback y correlación de fases en el plano frecuencial para evaluar la confianza.
- **Calibración y detección de oclusión solar**: Cálculo de un índice de oclusión solar ponderado mediante un mapa de interpolación gaussiano centrado en la posición real del sol.

## Estructura del Proyecto

El código está estructurado en los siguientes módulos:

- `main.py`: Punto de entrada CLI y orquestación del procesamiento secuencial.
- `config.py`: Definición y centralización de todos los hiperparámetros del procesamiento y umbrales.
- `image_io.py`: Utilidades para buscar imágenes y extraer/asignar las marcas temporales basándose en patrones comunes de nombres o secuencia temporal.
- `preprocessing.py`: Módulo que realiza el redimensionamiento, aplicación de la máscara circular de horizonte, y cálculo de los canales de color.
- `cloud_segmentation.py`: Lógica para clasificar píxeles como nube mediante votaciones multinivel.
- `optical_flow.py`: Métodos de cálculo de flujo óptico denso sobre la segmentación y correlación de fases frecuencia-espacio.
- `sun_occlusion.py`: Estimador del índice de tapado u oclusión del sol aplicando un mapa ponderado de distancias tras mapear azimut y cenit solares.
- `export.py`: Rutinas de almacenamiento ordenado de resultados y exportación a archivos CSV.
- `DOCUMENTATION.md`: Reporte técnico detallado con explicaciones completas de diseño, algoritmos, y fórmulas.

## Requisitos de Ejecución

La herramienta requiere los siguientes paquetes de Python:

- OpenCV (`opencv-python`)
- NumPy (`numpy`)
- Pandas (`pandas`)
- Tqdm (`tqdm`)

### Instalación de dependencias

```bash
pip install opencv-python numpy pandas tqdm
```

## Guía de Uso

El pipeline procesa recursivamente una carpeta de fotogramas PNG consecutivos.

### 1. Ejecución Básica
```bash
python main.py --images /ruta/a/imagenes --output cloud_features.csv
```

### 2. Con Datos de Posición Solar (Índice de Oclusión)
Si dispones de un archivo CSV con las posiciones del sol para realizar la ponderación gaussiana de oclusión, ejecuta:
```bash
python main.py --images /ruta/a/imagenes --output cloud_features.csv --solar-csv solar_positions.csv
```

### 3. Con Tiempos Sintéticos
Si tus archivos de imágenes no disponen de una marca temporal parseable en sus nombres, puedes indicar una hora de inicio y un intervalo entre fotogramas (por defecto 5 segundos):
```bash
python main.py --images /ruta/a/imagenes --output cloud_features.csv --start-time "2025-04-03 08:00:00" --interval 5.0
```

### 4. Ajustes Alternativos
Por ejemplo, si necesitas aumentar la velocidad de ejecución sacrificando mínima precisión, puedes forzar un tamaño de imagen inferior (en píxeles):
```bash
python main.py --images /ruta/a/imagenes --output cloud_features.csv --resize 128
```

## Formato del Archivo del Sol (`--solar-csv`)
El CSV que describe la posición solar debe incluir, al menos, las siguientes columnas:
```csv
timestamp,azimuth,zenith
2025-04-03 08:00:00,95.3,72.1
```

## Formato del CSV Extraído
El pipeline devuelve un archivo CSV (`cloud_features.csv`) con las siguientes columnas por cada par consecutivo de imágenes procesadas:

- `timestamp`: Instante del fotograma de cielo analizado.
- `cloud_fraction`: Porcentaje de cobertura nubosa en el cielo visible (entre 0 y 1).
- `occlusion_index`: Índice ponderado de ocultación solar propenso a valores extremos si una nube cubre directamente el sol (con mapa gaussiano).
- `flow_vx`: Movimiento horizontal medio medido de las nubes (píxeles/fotograma).
- `flow_vy`: Movimiento vertical medio medido de las nubes (píxeles/fotograma).
- `flow_speed`: Intensidad del vector del movimiento calculado.
- `flow_direction`: Rumbo meteorológico de las nubes (grados, 0° = Norte, sentido horario).
- `confidence`: Confianza o fiabilidad espacial del cálculo del flujo óptico (comparando con correlación frecuencial).

---
Para más detalles técnicos y elecciones de algoritmos, dirígete directamente al archivo [DOCUMENTATION.md](DOCUMENTATION.md).
