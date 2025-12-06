import cv2 # type: ignore
import face_recognition # type: ignore
import os

# Cargar imágenes conocidas
ruta = "conocidos"
known_encodings = []
known_names = []

for archivo in os.listdir(ruta):
    img = face_recognition.load_image_file(f"{ruta}/{archivo}")
    img_encoding = face_recognition.face_encodings(img)[0]
    known_encodings.append(img_encoding)
    known_names.append(os.path.splitext(archivo)[0])

# Iniciar cámara
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Ubicación y codificación de caras detectadas
    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        name = "Desconocido"

        if True in matches:
            i = matches.index(True)
            name = known_names[i]

        # Dibujar
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Reconocimiento Facial", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Esc para salir
        break

cap.release()
cv2.destroyAllWindows()
 