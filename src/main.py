import cv2
import sys
import os
import threading
sys.path.insert(0, os.path.dirname(__file__))

from camera import Camera
from detector import FaceDetector

latest_detections = []
detector_lock = threading.Lock()
stop_event = threading.Event()

def detection_thread(detector, cam_ref):
    while not stop_event.is_set():
        frame = cam_ref.read()
        # escalar a 75% para mejor detección a distancia
        small = cv2.resize(frame, (0, 0), fx=0.75, fy=0.75)
        detections = detector.process(small)
        scale = 1 / 0.75
        scaled = [((int(t*scale), int(r*scale), int(b*scale), int(l*scale)), n)
                  for (t, r, b, l), n in detections]
        with detector_lock:
            latest_detections[:] = scaled

def draw_faces(frame, detections, count):
    for (top, right, bottom, left), is_new in detections:
        color = (0, 180, 0) if is_new else (0, 120, 255)
        label = "NUEVO" if is_new else "Ya contado"
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, label, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, f"Personas: {count}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

def main():
    cam = Camera(width=640, height=480)
    detector = FaceDetector(tolerance=0.6)
    cam.start()

    t = threading.Thread(target=detection_thread, args=(detector, cam), daemon=True)
    t.start()

    print("Camara iniciada. Presiona ESC para salir.")
    while True:
        frame = cam.read()
        with detector_lock:
            dets = list(latest_detections)
        draw_faces(frame, dets, detector.count)
        cv2.imshow("Contador de Personas", frame)
        if cv2.waitKey(1) == 27:
            break

    stop_event.set()
    cam.stop()
    cv2.destroyAllWindows()
    print(f"Total personas contadas: {detector.count}")

if __name__ == "__main__":
    main()
