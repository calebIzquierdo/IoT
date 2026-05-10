from picamera2 import Picamera2
import cv2

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()

print("Camara iniciada. Presiona ESC para salir.")

while True:
    frame = picam2.capture_array()
    cv2.imshow("Test Camara", frame)
    if cv2.waitKey(1) == 27:
        break

picam2.stop()
cv2.destroyAllWindows()
print("OK - camara funciona correctamente")
