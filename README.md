# Merge Scans

Un script en Python diseñado para combinar ("cser") de forma inteligente dos imágenes escaneadas de un mismo documento en una sola. Es especialmente útil cuando se necesita escanear un documento grande (como tamaño Oficio o Legal) pero se cuenta únicamente con un escáner de tamaño estándar (A4/Carta), lo que requiere escanearlo en dos mitades.

El script detectará automáticamente los puntos en común donde las dos partes se superponen y las unirá invisiblemente resolviendo diferencias de fondo e iluminación.

## Características

- 🧩 **Unión inteligente (Stitching)**: Utiliza **SIFT** de OpenCV para detectar características claves en el texto e irregularidades del papel para alinear las dos mitades. 
- 🪶 **Feathering y Compensación de color**: Realiza una difuminación o gradiente en la costura de ambos escaneos y ajusta las diferencias de iluminación globales, para que no se note dónde termina uno y empieza el otro.
- 🛡️ **Tolerancia a fallas (Fallback)**: Si no puede encontrar texto o puntos suficientes para empalmar el documento (ej. zonas en blanco), automáticamente ajustará los anchos de página y los unirá de forma consecutiva (uno debajo de otro).
- 🚀 **Corrección de Límite SIFT**: Optimizado para soportar imágenes de muy alta resolución (ej. 300 - 600 DPI) sin corromper la memoria del motor del buscador utilizando un tope interno de características.
- 📄 **Múltiples Formatos**: Genera la salida final tanto en un archivo de imagen (`output.png`) como en formato de documento (`output.pdf`).

## Requisitos y Dependencias

Para poder usar esta herramienta se requiere tener Python 3 instalado, junto a las siguientes librerías:

```bash
pip install opencv-python opencv-contrib-python numpy Pillow
```

## Uso de la Herramienta

La herramienta se usa directamente desde la línea de comandos / terminal pasándole la ruta de la parte de arriba del documento seguida por la de abajo como argumentos.

```bash
python3 merge_scans.py <ruta_mitad_superior.jpg> <ruta_mitad_inferior.jpg>
```

**Ejemplo:**
```bash
python3 merge_scans.py documento_parte1.jpg documento_parte2.jpg
```

### Resultados
El script leerá ambas imágenes, intentará unirlas y finalmente guardará en esa misma carpeta donde se encontraban tus imágenes de entrada:
- `output.png` (Alta calidad)
- `output.pdf` (Listo para imprimir o mandar por correo)

## Funcionamiento Interno

1. **Lectura y Conversión**: Lee ambas imágenes y convierte una copia a escala de grises para el análisis.
2. **Keypoints**: Mediante el despachador de SIFT (hasta 100,000 puntos clave), encuentra los bordes, uniones de letras e irregularidades de página.
3. **Matcher**: A través de `cv2.BFMatcher()` y usando el Ratio de Validaciones de Lowe, descarta coincidencias erróneas.
4. **Transformación (Homografía)**: Si se encontraron más de 10 correspondencias buenas, deforma y traduce (mediante una matriz) la parte inferior para que siga la línea de la primera superponiéndolas en un lienzo combinado.
5. **Composición Visual (Color y Alfa)**: Empalma las dos extrayendo las medias de color, balanceándolo y aplicando una rampa de fundido iterativa.
6. **Fallback de Seguridad**: Si fracasa el proceso o las páginas carecen de texto solapado, detecta el ancho base y une verticalmente (`np.vstack`) ambos documentos.
