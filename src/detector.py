import face_recognition
import numpy as np
import cv2

MIN_FACE_SIZE = 40
CONFIRM_THRESHOLD = 4  # debe aparecer 4 veces seguidas para contar

class FaceDetector:
    def __init__(self, tolerance=0.6):
        self.tolerance = tolerance
        self.known_embeddings = []
        self.count = 0
        self.candidates = []  # [(embedding, hits)]

    def get_embeddings(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(frame_rgb, model="hog")
        locations = [loc for loc in locations
                     if (loc[2] - loc[0]) >= MIN_FACE_SIZE and (loc[1] - loc[3]) >= MIN_FACE_SIZE]
        embeddings = face_recognition.face_encodings(frame_rgb, locations)
        return locations, embeddings

    def is_known(self, embedding):
        if not self.known_embeddings:
            return False
        distances = face_recognition.face_distance(self.known_embeddings, embedding)
        return np.min(distances) < self.tolerance

    def match_candidate(self, embedding):
        for i, (cand_emb, hits) in enumerate(self.candidates):
            dist = face_recognition.face_distance([cand_emb], embedding)[0]
            if dist < self.tolerance:
                return i
        return -1

    def register(self, embedding):
        self.known_embeddings.append(embedding)
        self.count += 1

    def process(self, frame):
        locations, embeddings = self.get_embeddings(frame)

        # decrementar hits de candidatos no vistos (se van enfriando)
        surviving = []
        for cand_emb, hits in self.candidates:
            found = any(
                face_recognition.face_distance([cand_emb], emb)[0] < self.tolerance
                for emb in embeddings
            )
            if found:
                surviving.append((cand_emb, hits))
            else:
                if hits > 1:
                    surviving.append((cand_emb, hits - 1))
        self.candidates = surviving

        new_detections = []
        for loc, emb in zip(locations, embeddings):
            if self.is_known(emb):
                new_detections.append((loc, False))
                continue

            idx = self.match_candidate(emb)
            if idx == -1:
                self.candidates.append((emb, 1))
                new_detections.append((loc, False))
            else:
                cand_emb, hits = self.candidates[idx]
                hits += 1
                if hits >= CONFIRM_THRESHOLD:
                    self.register(emb)
                    self.candidates.pop(idx)
                    new_detections.append((loc, True))
                else:
                    self.candidates[idx] = (cand_emb, hits)
                    new_detections.append((loc, False))

        return new_detections
