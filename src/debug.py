from picamera2 import Picamera2
import face_recognition
import cv2

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()

import time
time.sleep(2)  # esperar que la camara se estabilice

frame = picam2.capture_array()
picam2.stop()

print(f"Frame shape: {frame.shape}")
print(f"Frame dtype: {frame.dtype}")
print(f"Frame min/max: {frame.min()}/{frame.max()}")

# guardar imagen para revisar
cv2.imwrite("/tmp/test_frame.jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
print("Imagen guardada en /tmp/test_frame.jpg")

# intentar detectar con HOG
print("\nDetectando con HOG...")
locations_hog = face_recognition.face_locations(frame, model="hog")
print(f"Rostros HOG: {len(locations_hog)} -> {locations_hog}")

# intentar detectar con CNN
print("\nDetectando con CNN...")
locations_cnn = face_recognition.face_locations(frame, model="cnn")
print(f"Rostros CNN: {len(locations_cnn)} -> {locations_cnn}")
