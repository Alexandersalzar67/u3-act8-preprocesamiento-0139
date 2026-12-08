
import cv2
import numpy as np

# Alexander Salazar 0139

print("======================================")
print(" PREPROCESAMIENTO DE IMAGENES FACIALES")
print(" Alexander Salazar 0139")
print("======================================")

# 1. Cargar imagen a color

img = cv2.imread("image.jpg")

if img is None:
    print("Error: No se pudo cargar la imagen")
    exit()

face_orig = img.copy()

h, w = img.shape[:2]

# 2. Convertir imagen a escala de grises

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imshow("Imagen en escala de grises", gray)

# 3. Separar los tres canales de color

azul, verde, rojo = cv2.split(img)

# Mostrar los canales conservando su color

ceros = np.zeros_like(azul)

imagen_azul = cv2.merge([azul, ceros, ceros])
imagen_verde = cv2.merge([ceros, verde, ceros])
imagen_roja = cv2.merge([ceros, ceros, rojo])

cv2.imshow("Color Azul", imagen_azul)
cv2.imshow("Color Verde", imagen_verde)
cv2.imshow("Color Rojo", imagen_roja)

# 4. Cargar clasificadores de rostro y ojos

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eyes_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

if face_cascade.empty() or eyes_cascade.empty():
    print("Error al cargar los clasificadores")
    exit()

print("Clasificadores cargados correctamente")

# 5. Detectar rostros y ojos

faces_detected = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

img_detected = face_orig.copy()

print("Rostros detectados:", len(faces_detected))

for (x, y, fw, fh) in faces_detected:

    cv2.rectangle(
        img_detected,
        (x, y),
        (x + fw, y + fh),
        (0, 255, 0),
        2
    )

    face_gray = gray[y:y+fh, x:x+fw]

    eyes = eyes_cascade.detectMultiScale(
        face_gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(15, 15)
    )

    for (ex, ey, ew, eh) in eyes:

        cv2.rectangle(
            img_detected,
            (x + ex, y + ey),
            (x + ex + ew, y + ey + eh),
            (255, 0, 0),
            2
        )

# 6. Enderezar imagen utilizando los ojos

if len(faces_detected) > 0:

    x, y, fw, fh = faces_detected[0]

    p = 20

    x1 = max(0, x - p)
    y1 = max(0, y - p)
    x2 = min(w, x + fw + p)
    y2 = min(h, y + fh + p)

    face_crop = face_orig[y1:y2, x1:x2].copy()

    crop_gray = cv2.cvtColor(
        face_crop,
        cv2.COLOR_BGR2GRAY
    )

    eyes_crop = eyes_cascade.detectMultiScale(
        crop_gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(15, 15)
    )

    if len(eyes_crop) >= 2:

        eyes_ordered = sorted(
            eyes_crop,
            key=lambda eye: eye[0]
        )

        ex1, ey1, ew1, eh1 = eyes_ordered[0]
        ex2, ey2, ew2, eh2 = eyes_ordered[1]

        center1 = (ex1 + ew1 / 2, ey1 + eh1 / 2)
        center2 = (ex2 + ew2 / 2, ey2 + eh2 / 2)

        angle = np.degrees(
            np.arctan2(
                center2[1] - center1[1],
                center2[0] - center1[0]
            )
        )

        rows, cols = face_crop.shape[:2]

        M = cv2.getRotationMatrix2D(
            (cols / 2, rows / 2),
            angle,
            1
        )

        rows, cols = face_orig.shape[:2]

M = cv2.getRotationMatrix2D(
    (cols / 2, rows / 2),
    angle,
    1
)

img_rotated = cv2.warpAffine(
    face_orig,
    M,
    (cols, rows)
)

cv2.imshow("Imagen completa enderezada", img_rotated)
print("Rostro enderezado")



cv2.imshow("Rostro enderezado", img_rotated)

    # 7. Recortar rostro

crop = face_orig[y1:y2, x1:x2].copy()

cv2.imshow("Rostro recortado", crop)

cv2.imwrite("crop.jpg", crop)

    # 8. Cambiar tamaño y normalizar

resized = cv2.resize(
        img_rotated,
        (300, 300),
        interpolation=cv2.INTER_LINEAR
    )

cv2.imshow("Imagen redimensionada", resized)

cv2.imwrite("resized.jpg", resized)
 
norm_img = cv2.normalize(
        resized,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

norm_img = norm_img.astype(np.uint8)

cv2.imshow("Imagen normalizada", norm_img)

cv2.imwrite("normalized.jpg", norm_img)



# 9. Mostrar imagen original y detecciones

cv2.imshow("Imagen original a color", face_orig)

cv2.imshow("Rostros y ojos detectados", img_detected)

print("======================================")
print(" PROGRAMA FINALIZADO")
print(" Alexander Salazar 0139")
print("======================================")

cv2.waitKey(0)
cv2.destroyAllWindows()
