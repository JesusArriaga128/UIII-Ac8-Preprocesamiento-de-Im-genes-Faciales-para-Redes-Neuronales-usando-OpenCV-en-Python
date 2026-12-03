# Jesus Arriaga NC = 0019 | Fecha 30/11/2026
print("Jesus Arriaga NC = 0019 | Fecha 30/11/2026")

import sys
import subprocess
import importlib
import os
import math
import numpy as np

# --- SOLUCIÓN AUTOMÁTICA: FORZAR OPENCV 4 ESTABLE ---
def cargar_opencv():
    try:
        import cv2
        if not hasattr(cv2, "CascadeClassifier"):
            raise AttributeError("cv2 incompleto (posible OpenCV 5 incompatible)")
        return cv2
    except (ImportError, AttributeError) as e:
        print(f"Aviso: {e}. Instalando OpenCV 4 estable...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "uninstall", "-y",
            "opencv-python", "opencv-python-headless", "opencv-contrib-python"
        ])
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "--no-cache-dir", "opencv-python<5"
        ])
        importlib.invalidate_caches()
        if "cv2" in sys.modules:
            del sys.modules["cv2"]
        import cv2
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                "Python 3.14 no logró cargar CascadeClassifier. "
                "Ejecuta el script con Python 3.12 o 3.11 (ej. py -3.12 tu_archivo.py)."
            )
        return cv2

cv2 = cargar_opencv()
# -----------------------------------------------------

# --- FUNCIÓN PARA MOSTRAR 1:1 SIN DISTORSIÓN NI PIXELADO ---
def mostrar_imagen(titulo, imagen):
    nombre_ventana = f"{titulo} (Presiona una tecla)"
    alto, ancho = imagen.shape[:2]

    # Solo reducir si la foto es gigantesca (mayor a la pantalla); nunca estirar hacia arriba
    max_pantalla = 700
    if max(alto, ancho) > max_pantalla:
        escala = max_pantalla / max(alto, ancho)
        vista = cv2.resize(
            imagen,
            (int(ancho * escala), int(alto * escala)),
            interpolation=cv2.INTER_AREA
        )
    else:
        # Tamaño nativo 1:1 exacto (máxima nitidez posible)
        vista = imagen

    cv2.namedWindow(nombre_ventana, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(nombre_ventana, vista)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# --- FUNCIÓN PARA DIBUJAR CUADROS ULTRANÍTIDOS (SUPERSAMPLING 4X) ---
def dibujar_cuadros_nitidos(imagen, lista_rectangulos):
    """
    lista_rectangulos: lista de tuplas (x1, y1, x2, y2, color_bgr)
    Dibuja a 4x de resolución y reduce con INTER_AREA para bordes perfectos.
    """
    factor = 4
    alto, ancho = imagen.shape[:2]
    lienzo = cv2.resize(imagen, (ancho * factor, alto * factor), interpolation=cv2.INTER_CUBIC)
    grosor_fino = max(2, int(min(alto, ancho) * 0.005 * factor))

    for (x1, y1, x2, y2, color) in lista_rectangulos:
        cv2.rectangle(
            lienzo,
            (int(x1 * factor), int(y1 * factor)),
            (int(x2 * factor), int(y2 * factor)),
            color,
            grosor_fino,
            lineType=cv2.LINE_AA
        )

    return cv2.resize(lienzo, (ancho, alto), interpolation=cv2.INTER_AREA)

# Guardar JPG sin pérdida perceptible (100% calidad)
CALIDAD_JPG = [cv2.IMWRITE_JPEG_QUALITY, 100]
# -------------------------------------------------------------------

# Crear carpeta de resultados
os.makedirs("resultados", exist_ok=True)

# 1. Cargar imagen
ruta_imagen = "Meryl Streep.jpeg"
img = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)

if img is None:
    print(f"Error: No se pudo cargar {ruta_imagen}")
    exit()

alto_orig, ancho_orig = img.shape[:2]
print(f"Resolución original de la imagen: {ancho_orig}x{alto_orig} píxeles")
if max(alto_orig, ancho_orig) < 250:
    print("AVISO: Tu archivo 'Meryl Streep.jpeg' es una miniatura de muy baja resolución.")
    print("Para mejor calidad visual, descarga una foto de al menos 600x600 píxeles.")

cv2.imwrite("resultados/01_original.jpg", img, CALIDAD_JPG)
mostrar_imagen("1. Imagen original", img)

# 2. Convertir a escala de grises
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imwrite("resultados/02_grises.jpg", gray, CALIDAD_JPG)
mostrar_imagen("2. Escala de grises", gray)

# 3. Detectar rostro y ojos
ruta_haarcascades = getattr(
    cv2.data,
    "haarcascades",
    os.path.join(os.path.dirname(cv2.__file__), "data") + os.sep
)

face_cascade = cv2.CascadeClassifier(
    ruta_haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    ruta_haarcascades + "haarcascade_eye.xml"
)

if face_cascade.empty() or eye_cascade.empty():
    print("Error: No se pudieron cargar los archivos XML de Haar Cascades.")
    exit()

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

if len(faces) == 0:

    print("No se detectaron rostros.")

    rotated = img.copy()
    face_boxes = rotated.copy()
    crop = rotated.copy()

else:

    # Tomar el primer rostro detectado
    (x, y, w, h) = faces[0]

    # Dibujar rectangulo del rostro con bordes limpios
    face_img = dibujar_cuadros_nitidos(img, [(x, y, x + w, y + h, (0, 255, 0))])

    cv2.imwrite("resultados/03_rostro.jpg", face_img, CALIDAD_JPG)
    mostrar_imagen("3. Rostro detectado", face_img)

    # Detectar ojos dentro del rostro
    roi_gray = gray[y:y+h, x:x+w]

    eyes = eye_cascade.detectMultiScale(
        roi_gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    # Dibujar cuadros en los ojos
    rects_ojos = [
        (x + ex, y + ey, x + ex + ew, y + ey + eh, (255, 0, 0))
        for (ex, ey, ew, eh) in eyes
    ]
    eyes_img = dibujar_cuadros_nitidos(img, rects_ojos)

    cv2.imwrite("resultados/04_ojos.jpg", eyes_img, CALIDAD_JPG)
    mostrar_imagen("4. Deteccion de ojos", eyes_img)

    # 4. Imagen con rostro y ojos detectados
    rects_combinados = [(x, y, x + w, y + h, (0, 255, 0))] + [
        (x + ex, y + ey, x + ex + ew, y + ey + eh, (255, 255, 255))
        for (ex, ey, ew, eh) in eyes
    ]
    face_eyes_img = dibujar_cuadros_nitidos(img, rects_combinados)

    cv2.imwrite("resultados/05_rostro_y_ojos.jpg", face_eyes_img, CALIDAD_JPG)
    mostrar_imagen("5. Rostro y ojos detectados", face_eyes_img)

    # 5. Enderezar imagen usando los ojos
    if len(eyes) >= 2:

        # Ordenar ojos de izquierda a derecha
        eyes = sorted(eyes, key=lambda e: e[0])

        eye1 = eyes[0]
        eye2 = eyes[1]

        # Obtener centros de los ojos
        x1 = eye1[0] + eye1[2] / 2
        y1 = eye1[1] + eye1[3] / 2

        x2 = eye2[0] + eye2[2] / 2
        y2 = eye2[1] + eye2[3] / 2

        # Calcular angulo de inclinacion
        angle = math.degrees(
            math.atan2(y2 - y1, x2 - x1)
        )

        rows, cols = img.shape[:2]

        # Crear matriz de rotacion
        M = cv2.getRotationMatrix2D(
            (cols / 2, rows / 2),
            angle,
            1
        )

        # Rotar imagen con interpolacion Lanczos4
        rotated = cv2.warpAffine(
            img,
            M,
            (cols, rows),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT_101
        )

    else:

        print("No se encontraron suficientes ojos.")
        print("Se conserva la imagen original.")

        rotated = img.copy()

    cv2.imwrite("resultados/06_enderezada.jpg", rotated, CALIDAD_JPG)
    mostrar_imagen("6. Imagen enderezada", rotated)

    # 6. Detectar nuevamente el rostro en imagen enderezada
    rotated_gray = cv2.cvtColor(
        rotated,
        cv2.COLOR_BGR2GRAY
    )

    rotated_faces = face_cascade.detectMultiScale(
        rotated_gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    if len(rotated_faces) > 0:

        # Obtener coordenadas del rostro
        (rx, ry, rw, rh) = rotated_faces[0]

        # Calcular margenes del segundo cuadro
        margin_x = int(rw * 0.10)
        margin_y = int(rh * 0.10)

        face_boxes = dibujar_cuadros_nitidos(rotated, [
            (rx, ry, rx + rw, ry + rh, (0, 255, 0)),
            (rx + margin_x, ry + margin_y, rx + rw - margin_x, ry + rh - margin_y, (0, 255, 0))
        ])

    else:

        print("No se detecto el rostro despues de enderezar.")
        face_boxes = rotated.copy()

    cv2.imwrite("resultados/07_enderezada_dos_cuadros.jpg", face_boxes, CALIDAD_JPG)
    mostrar_imagen("7. Imagen enderezada con dos cuadros", face_boxes)

    # 7. Recortar rostro con margen
    if len(rotated_faces) > 0:

        padding = 10

        x_start = max(0, rx - padding)
        y_start = max(0, ry - padding)

        x_end = min(rotated.shape[1], rx + rw + padding)
        y_end = min(rotated.shape[0], ry + rh + padding)

        # Recortar desde la imagen sin cuadros
        crop = rotated[y_start:y_end, x_start:x_end]

    else:

        print("No se pudo recortar el rostro.")
        crop = rotated.copy()

    cv2.imwrite("resultados/08_recortada.jpg", crop, CALIDAD_JPG)
    mostrar_imagen("8. Rostro recortado", crop)

    # 8. Redimensionar imagen (evita sobre-ampliar si el recorte original es menor a 300px)
    interp_resize = cv2.INTER_LANCZOS4 if crop.shape[0] >= 300 else cv2.INTER_CUBIC
    resized = cv2.resize(
        crop,
        (300, 300),
        interpolation=interp_resize
    )

    cv2.imwrite("resultados/09_redimensionada.jpg", resized, CALIDAD_JPG)
    mostrar_imagen("9. Imagen redimensionada", resized)

    # 9. Normalizar imagen
    normalized = cv2.normalize(
        resized,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    cv2.imwrite("resultados/10_normalizada.jpg", normalized, CALIDAD_JPG)
    mostrar_imagen("10. Imagen normalizada", normalized)

    # 10. Aplicar filtro verde
    green = img.copy()

    green[:, :, 0] = 0  # Eliminar azul
    green[:, :, 2] = 0  # Eliminar rojo

    cv2.imwrite("resultados/11_canal_verde.jpg", green, CALIDAD_JPG)
    mostrar_imagen("11. Imagen con filtro verde", green)

    # 11. Aplicar filtro rojo
    red = img.copy()

    red[:, :, 0] = 0  # Eliminar azul
    red[:, :, 1] = 0  # Eliminar verde

    cv2.imwrite("resultados/12_canal_rojo.jpg", red, CALIDAD_JPG)
    mostrar_imagen("12. Imagen con filtro rojo", red)

    # 12. Aplicar filtro azul
    blue = img.copy()

    blue[:, :, 1] = 0  # Eliminar verde
    blue[:, :, 2] = 0  # Eliminar rojo

    cv2.imwrite("resultados/13_canal_azul.jpg", blue, CALIDAD_JPG)
    mostrar_imagen("13. Imagen con filtro azul", blue)


print("Procesamiento terminado.")
print("Revisa la carpeta resultados.")
print("Jesus Arriaga NC = 0019 | Fecha 30/11/2026")